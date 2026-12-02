# The command-line progress is recorded in the reconstruction logs.
# ruff: noqa: T201
"""Generate 500 acquired echoes after two preceding DELICS RF trains."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from mrpro.operators.models.EPG import FispBlock, InversionBlock, Parameters, initial_state
from scipy.io import loadmat, savemat


@torch.inference_mode()
def main() -> None:
    """Simulate the three trains, check the released controls and save the last train."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source_bytes = args.source.read_bytes()
    source = loadmat(BytesIO(source_bytes))
    if source['FA'].size != 500 or source['OR'].size != 1 or np.any(source['OR']):
        raise ValueError('Expected a 500-position dictionary with one zero off-resonance entry')
    shape = (source['T1'].size, source['T2'].size, 1, 500)
    if source['I_a'].shape != shape or source['I_b'].shape != shape:
        raise ValueError(f'Expected both control tables to have shape {shape}')
    device = torch.device('cuda')
    fa = torch.as_tensor(np.deg2rad(source['FA'].ravel()), device=device)
    phase = torch.as_tensor(np.deg2rad(source['FA_i'].ravel().astype(np.float64)), device=device)
    tr, te = (torch.as_tensor(source[key].ravel() / 1000, device=device) for key in ('TR', 'TE'))
    inversion = InversionBlock(torch.tensor(0.015, dtype=tr.dtype, device=device))
    fisp = FispBlock(fa, phase, te, tr)
    t1, t2 = (torch.as_tensor(source[key].ravel() / 1000, device=device) for key in ('T1', 'T2'))
    fingerprints = np.empty_like(source['I_b'])
    errors = [[], [], []]
    for begin in range(0, len(t1), 40):
        end = begin + 40
        t1_batch, t2_batch = torch.broadcast_tensors(t1[begin:end, None], t2[None])
        params = Parameters(torch.ones_like(t1_batch, dtype=torch.complex128), t1_batch, t2_batch)
        state = initial_state(t1_batch.shape, 256, device=device, dtype=torch.complex128)
        for preceding in range(3):
            state, _ = inversion(params, state)
            state, echoes = fisp(params, state)
            signal = torch.stack(echoes, dim=-1).cpu().numpy()
            expected = source['I_a' if preceding == 0 else 'I_b'][begin:end, :, 0]
            error = np.linalg.norm(signal - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
            errors[preceding].append(error.ravel())
            if preceding == 2:
                fingerprints[begin:end, :, 0] = signal
            longitudinal = state[..., 2, 0].clone()
            state.zero_()
            state[..., 2, 0] = longitudinal
        print(f'Completed T1 rows {begin}-{min(end, len(t1)) - 1}', flush=True)

    metrics = np.stack([np.quantile(np.concatenate(values), [0.5, 0.95, 1.0]) for values in errors])
    if not np.isfinite(fingerprints).all() or np.any(fingerprints.real):
        raise ValueError('Expected finite purely imaginary fingerprints')
    if not np.isfinite(metrics[:2]).all() or np.max(metrics[:2]) > 1e-5:
        raise ValueError(f'Equilibrium and one-train control failed: {metrics[:2]}')
    print(f'Relative errors median/p95/max for 0 vs I_a, 1 vs I_b, 2 vs I_b:\n{metrics}', flush=True)
    output = {key: source[key] for key in ('T1', 'T2', 'FA', 'FA_i', 'TR', 'TE', 'OR')}
    output.update(
        I_two=fingerprints,
        TI_ms=15.0,
        preceding_trains=2,
        boundary_state='longitudinal Z0 only',
        release_sha256=hashlib.sha256(source_bytes).hexdigest(),
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        control_relative_errors=metrics,
    )
    with TemporaryDirectory(dir=args.output.parent) as temp:
        partial = Path(temp) / args.output.name
        with partial.open('xb') as stream:
            savemat(stream, output, appendmat=False)
        args.output.hardlink_to(partial)


if __name__ == '__main__':
    main()
