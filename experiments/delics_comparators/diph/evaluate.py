"""Reconstruct one subject with unconditional MRF-DiPh and export the per-slice thesis metrics."""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import mr2
import numpy as np
import torch

from diph.model import DiphModule, temporal_basis
from pinqi_mrf.data import DelicsRadialDataset, check_cache_dictionaries
from pinqi_mrf.pinqi import PINQI, ParameterTuple


@torch.no_grad()
def canonical_cg(model: DiphModule, kspace: torch.Tensor) -> ParameterTuple:
    """Return the shared CG plus dictionary control of ``BaseModule.reconstruct_full_kspace``.

    It uses the canonical Toeplitz system and is not part of MRF-DiPh or its timing. Its
    metrics must equal the CG rows of the PINQI evaluation, which verifies matched inputs.
    """
    acquisition = model.acquisition.to(model.device)
    nufft = mr2.operators.NonUniformFastFourierOp(
        direction=(-2, -1),
        recon_matrix=model.matrix_size,
        encoding_matrix=model.matrix_size,
        traj=acquisition.trajectory,
    )
    coil_rhs = model.build_coil_rhs(kspace, acquisition, temporal_basis(model), nufft)
    rhs, normal_op = PINQI.get_normal_equations(coil_rhs, model.estimate_initial_csm(coil_rhs), model.subspace_gram)
    return model.baseline(*PINQI.scale_linear_system(rhs, normal_op, model.subspace_gram_scale))


def evaluate(
    case: str,
    checkpoint: Path,
    folder: Path,
    output: Path,
    *,
    noise: float = 0.008,
    slice_trim: tuple[int, int] = (7, 3),
    tuning: bool = False,
    seed: int = 0,
    **sampling: float | int,
) -> None:
    """Write unclipped masked MAE, SSIM and HFEN for unconditional MRF-DiPh and the CG control.

    Parameters
    ----------
    case
        Subject to reconstruct. It must be absent from the checkpoint's training subjects,
        or present if ``tuning`` selects sampling parameters on training subjects.
    checkpoint
        Final checkpoint of ``diph.train`` for the matching fold.
    folder
        Canonical radial cache with k-space, masks and reference maps.
    output
        Folder receiving ``metrics.csv``, ``metadata.json`` and ``maps.npz``.
    noise
        Complex k-space noise RMS; the draw per slice is that of the canonical dataset.
    slice_trim
        Inferior and superior slices omitted, as in the canonical evaluation.
    tuning
        Require a training subject instead of a held-out subject.
    seed
        Seed of the diffusion noise, combined with the slice index.
    **sampling
        Overrides of ``sampling_steps``, ``lmbda``, ``tau``, ``xi`` or ``cg_iterations``.
    """
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    train_cases = state['datamodule_hyper_parameters']['train_case_ids']
    if (case in train_cases) != tuning:
        raise ValueError(f'{case} must be {"a training" if tuning else "no training"} subject of this checkpoint.')
    model = DiphModule.load_from_checkpoint(checkpoint, map_location='cpu', weights_only=False, **sampling)
    model = model.cuda().eval()
    model.setup_encoding()
    model.setup_acquisition()  # Toeplitz system of the CG control only
    dataset = DelicsRadialDataset(
        folder, case_ids=[case], slice_trim=slice_trim, delics_noise_std=noise, include_references=True
    )
    check_cache_dictionaries(dataset.files, model.reference_dictionary_sha256)
    generator = torch.Generator(model.device)
    rows, maps, seconds = [], [], []
    for item in dataset:
        z = int(item['slice_index'])
        batch = {key: value[None].cuda() for key, value in item.items()}
        generator.manual_seed(1000 * seed + z)
        torch.cuda.synchronize()
        start = time.perf_counter()
        diph = model.reconstruct(batch['kspace'], generator)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
        cg = canonical_cg(model, batch['kspace'])
        # From here on identical to the canonical evaluation of PINQI against CG.
        ref_t1 = batch['reference_t1'][:, None, None]
        ref_t2 = batch['reference_t2'][:, None, None]
        mask = model._parameter_mask(
            batch['mask'].bool(), batch['reference_t1'], batch['reference_t2'], batch['reference_m0']
        )
        cg_times = model.parameter_transform.normalized_to_physical(cg[1], cg[2])
        diph_times = model.parameter_transform.normalized_to_physical(diph[1], diph[2])
        for name, ref, base, pred, display in (
            ('t1', ref_t1, cg_times[0], diph_times[0], (0, 2)),
            ('t2', ref_t2, cg_times[1], diph_times[1], (0, 0.2)),
        ):
            scores = model._evaluate_relaxation_time_validation(ref, base, pred, mask, display)
            for method, prefix in (('cg', 'baseline_'), ('diph', '')):
                row = {
                    'case': case,
                    'slice': z,
                    'parameter': name,
                    'method': method,
                    'ssim': float(getattr(scores, prefix + 'ssim')),
                    'hfen': float(getattr(scores, prefix + 'hfen')),
                    'mae_ms': 1000 * float(getattr(scores, prefix + 'mae')),
                }
                if not all(math.isfinite(row[key]) for key in ('ssim', 'mae_ms')):
                    raise ValueError(f'Nonfinite metric: {row}')
                rows.append(row)
        maps.append([value.squeeze().cpu().numpy() for value in (diph[0], *diph_times, mask)])
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    m0, t1, t2, masks = (np.stack(values) for values in zip(*maps, strict=True))
    slices = [z for _, z in dataset.samples]
    np.savez_compressed(output / 'maps.npz', m0=m0, t1=t1, t2=t2, mask=masks, slice_index=slices)
    metadata = {
        'method': 'MRF-DiPh, unconditional prior (Mode D)',
        'case': case,
        'checkpoint': str(checkpoint),
        'global_step': state['global_step'],
        'train_case_ids': list(train_cases),
        'tuning': tuning,
        'noise': noise,
        'slices': slices,
        'seed': seed,
        'scale': float(model.scale),
        'seconds_per_slice': float(np.mean(seconds)),
        'device': torch.cuda.get_device_name(),
        **{key: model.hparams[key] for key in ('sampling_steps', 'lmbda', 'tau', 'xi', 'cg_iterations')},
    }
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--noise', type=float, default=0.008)
    parser.add_argument('--slice-trim', type=int, nargs=2, default=(7, 3))
    parser.add_argument('--tuning', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    for name, kind in (
        ('sampling_steps', int),
        ('lmbda', float),
        ('tau', float),
        ('xi', float),
        ('cg_iterations', int),
    ):
        parser.add_argument(f'--{name}', type=kind, default=argparse.SUPPRESS)
    arguments = vars(parser.parse_args())
    arguments['slice_trim'] = tuple(arguments['slice_trim'])
    torch.set_float32_matmul_precision('high')
    evaluate(**arguments)
