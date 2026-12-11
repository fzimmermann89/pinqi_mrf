"""Train the HYDRA mapper on simulated DELICS fingerprints. No subject data is read."""

import argparse
import math
from pathlib import Path

import lightning.pytorch as pl
import torch
import yaml
from hydra_mrf import HydraMapper
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger

from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup


@torch.no_grad()
def simulate_dictionary(
    delics: ReleasedDelics,
    bounds: list[list[float]],
    n_timepoints: int,
    grid_step_ms: int,
    grid_offset_ms: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate unit-M0 fingerprints on a regular grid, omitting T2 > T1 as the original does.

    Parameters
    ----------
    delics
        Interpolant of the released DELICS dictionary.
    bounds
        Lower and upper bound in seconds for T1 and for T2. The table range of `delics` also applies.
    n_timepoints
        Number of leading echoes to retain.
    grid_step_ms
        Grid increment of T1 and T2 in milliseconds.
    grid_offset_ms
        Shift of the grid from the lower bounds in milliseconds.

    Returns
    -------
        Complex fingerprints `(entries, time)` and T1 and T2 labels in milliseconds `(entries, 2)`.
    """
    tables = (delics.get_buffer('t1'), delics.get_buffer('t2'))
    axes = [
        torch.arange(
            math.ceil(1000 * max(lower, float(table[0])) - 1e-3) + grid_offset_ms,
            math.floor(1000 * min(upper, float(table[-1])) + 1e-3) + 1,
            grid_step_ms,
        )
        for (lower, upper), table in zip(bounds, tables, strict=True)
    ]
    labels = torch.cartesian_prod(*axes)
    labels = labels[labels[:, 1] <= labels[:, 0]].float()
    (signal,) = delics(torch.tensor(1.0 + 0j), *(labels / 1000).unbind(-1))
    return signal[:n_timepoints].mT.contiguous(), labels


def main() -> None:
    """Train the mapper and keep the checkpoint with the lowest validation loss."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Fold configuration; all folds share one mapper.')
    parser.add_argument('--checkpoint_dir', type=Path, default=Path('checkpoints'), help='Base checkpoint directory.')
    parser.add_argument('--run_name', default='HYDRA-mapper-320', help='W&B run and checkpoint directory name.')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    model, recipe = config['model'], config['hydra']['mapper']
    pl.seed_everything(config['seed_everything'])
    torch.set_float32_matmul_precision('high')

    # Simulate both grids from the released recipe before splitting the mapper inputs.
    acquisition = model['acquisition']
    delics = ReleasedDelics(Path(acquisition['reference_dictionary']))
    grids = [
        simulate_dictionary(
            delics, acquisition['relaxation_bounds'], acquisition['n_timepoints'], recipe['grid_step_ms'], offset
        )
        for offset in (0, recipe['grid_step_ms'] // 2)
    ]
    dictionary, labels = (torch.cat(tensors) for tensors in zip(*grids, strict=True))
    noise_std = float(recipe.get('noise_std', 0.0))
    use_subspace_noise = noise_std > 0 and bool(config['hydra']['restoration'].get('subspace_projection', True))
    n_subspace = int(acquisition['n_subspace_coefficients']) if use_subspace_noise else 0
    mapper = HydraMapper(
        n_timepoints=acquisition['n_timepoints'],
        lr=recipe['lr'],
        lr_decay_factor=recipe['lr_decay_factor'],
        lr_decay_epochs=recipe['lr_decay_epochs'],
        kernel_weight_decay=recipe['kernel_weight_decay'],
        head_max_norm=recipe['head_max_norm'],
        noise_std=noise_std,
        n_subspace_coefficients=n_subspace,
    )
    if use_subspace_noise:
        subspace = SubspaceLookup(
            signalmodel=delics,
            n_subspace_coefficients=n_subspace,
            parameter_transform=LogRelaxationTransform(bounds=tuple(map(tuple, acquisition['relaxation_bounds']))),
            parameter_ranges=tuple(map(tuple, acquisition['parameter_ranges'])),
            n_timepoints=acquisition['n_timepoints'],
        )
        mapper.subspace_basis.copy_(subspace.pca.compression_matrix.mH.reshape(-1, n_subspace))
    imaginary_fraction, reference_correlation = mapper.set_phase_reference(dictionary)
    if not math.isfinite(reference_correlation) or reference_correlation < 1e-6:
        raise ValueError(f'The HYDRA phase reference is undefined for some fingerprints ({reference_correlation:g}).')
    diagnostics = {
        'n_fingerprints': len(labels),
        'imaginary_energy_fraction': imaginary_fraction,
        'min_reference_correlation': reference_correlation,
    }
    print(diagnostics, flush=True)  # noqa: T201

    n_train = round((1 - recipe['validation_fraction']) * len(labels))
    dataset = torch.utils.data.TensorDataset(dictionary, labels)
    train, validation = torch.utils.data.random_split(
        dataset, [n_train, len(labels) - n_train], generator=torch.Generator().manual_seed(config['seed_everything'])
    )
    run_dir = args.checkpoint_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(
        accelerator='auto',
        devices=1,
        max_epochs=recipe['max_epochs'],
        precision='32-true',
        default_root_dir=run_dir,
        logger=WandbLogger(project='pinqi-mrf', name=args.run_name, save_dir='logs', log_model=False),
        callbacks=[
            LearningRateMonitor(logging_interval='epoch'),
            ModelCheckpoint(
                dirpath=str(run_dir),
                filename='best',
                monitor='val/loss',
                mode='min',
                save_last=True,
                enable_version_counter=False,
            ),
        ],
    )
    trainer.logger.log_hyperparams({'config': config, **diagnostics})
    trainer.fit(
        mapper,
        torch.utils.data.DataLoader(train, batch_size=recipe['batch_size'], shuffle=True),
        torch.utils.data.DataLoader(validation, batch_size=4096),
    )


if __name__ == '__main__':
    main()
