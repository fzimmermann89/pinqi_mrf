"""Pretrain the PGD-Net fingerprint decoder on simulated DELICS fingerprints.

The targets are the fingerprints of the experiment's signal model, i.e. the observed echoes
after two preparatory trains, compressed with the common temporal subspace. No subject data
are used, so one decoder serves all folds that share the model section of the config.
"""

# Imported first: the temporal basis is then computed with the thread and matmul settings of training.
import pinqi_mrf.cli  # noqa: F401  # isort: skip

import argparse
from pathlib import Path

import torch
import yaml
from pgdnet import BlochDecoder

from pinqi_mrf.parameters import LogRelaxationTransform
from pinqi_mrf.signal_models import ReleasedDelics, SubspaceLookup


def train_decoder(
    config: Path,
    output: Path,
    n_steps: int = 20000,
    batch_size: int = 500,
    lr: float = 1e-2,
    seed: int = 0,
) -> None:
    """Fit the decoder to fingerprints drawn uniformly in log relaxation time.

    Parameters
    ----------
    config
        Training config whose model section defines dictionary, bounds, grid, echoes and subspace.
    output
        File receiving the decoder state.
    n_steps
        Number of Adam updates with a cosine learning-rate decay.
    batch_size
        Number of fingerprints per update.
    lr
        Initial learning rate.
    seed
        Seed of initialization and sampling.
    """
    model = yaml.safe_load(config.read_text())['model']
    acq = model.get('acquisition', model)
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = LogRelaxationTransform(tuple(map(tuple, acq['relaxation_bounds'])))
    signalmodel = SubspaceLookup(
        signalmodel=ReleasedDelics(Path(acq['reference_dictionary'])),
        n_subspace_coefficients=acq['n_subspace_coefficients'],
        parameter_transform=transform,
        parameter_ranges=tuple(map(tuple, acq['parameter_ranges'])),
        n_timepoints=acq['n_timepoints'],
    ).to(device)
    basis = signalmodel.pca.compression_matrix.mH
    decoder = BlochDecoder(
        basis.reshape(-1, basis.shape[-1]), transform.bounds, model.get('n_hidden_decoder', (300,))
    ).to(device)
    lower, upper = torch.tensor(acq['parameter_ranges'], device=device)[:, :2].T

    def sample(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t1, t2 = (lower + (upper - lower) * torch.rand(n, 2, device=device)).unbind(-1)
        (signal,) = signalmodel(torch.ones(n, dtype=torch.complex64, device=device), t1, t2)
        t1, t2 = transform.normalized_to_physical(t1, t2)
        return t1, t2, signal.reshape(len(signal), n).T

    *_, validation = validation_sample = sample(2**16)
    decoder.scale.copy_(torch.linalg.vector_norm(validation, dim=1).square().mean().sqrt())
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_steps)
    for _ in range(n_steps):
        t1, t2, target = sample(batch_size)
        loss = torch.nn.functional.mse_loss(
            torch.view_as_real(decoder(t1, t2)), torch.view_as_real(target / decoder.scale)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        error = torch.linalg.vector_norm(decoder.scale * decoder(*validation_sample[:2]) - validation, dim=1)
        relative = error / torch.linalg.vector_norm(validation, dim=1)
    print(f'relative fingerprint error: median {relative.median():.4f}, 99th percentile {relative.quantile(0.99):.4f}')  # noqa: T201
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({key: value.cpu() for key, value in decoder.state_dict().items()}, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--n_steps', type=int, default=20000)
    parser.add_argument('--batch_size', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-2)
    parser.add_argument('--seed', type=int, default=0)
    train_decoder(**vars(parser.parse_args()))
