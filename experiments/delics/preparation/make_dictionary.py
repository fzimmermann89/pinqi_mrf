"""Simulate the DELICS dictionary for the acquired train after two preparatory trains.

The released dictionary starts each fingerprint from equilibrium. The scanner
repeats the inversion-prepared FISP train, so the stored train starts from the
magnetization left by the trains before it. Between trains only the longitudinal
Z0 state is kept. The T1 and T2 grids of the released dictionary are refined by
inserting the midpoint of every step, which halves all step sizes. The output
contains T1 and T2 in ms and I_two (T1, T2, 1, 500).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from mr2.operators.models.EPG import FispBlock, InversionBlock, Parameters, initial_state
from scipy.io import loadmat, savemat

N_PRECEDING_TRAINS = 2
INVERSION_TIME = 0.015  # s


def halve_steps(grid: np.ndarray) -> np.ndarray:
    """Insert the midpoint between every pair of neighbouring grid values."""
    grid = grid.ravel().astype(np.float64)
    return np.insert(grid, np.arange(1, len(grid)), (grid[1:] + grid[:-1]) / 2)


@torch.inference_mode()
def main() -> None:
    """Simulate the acquired train for every dictionary entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('released', type=Path, help='Released Deli-CS dictionary with FA, FA_i, TR, TE, T1, T2.')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    released = loadmat(args.released)
    device = torch.device('cuda')
    flip_angle = torch.as_tensor(np.deg2rad(released['FA'].ravel()), device=device)
    phase = torch.as_tensor(np.deg2rad(released['FA_i'].ravel().astype(np.float64)), device=device)
    tr, te = (torch.as_tensor(released[key].ravel() / 1000, device=device) for key in ('TR', 'TE'))
    t1_ms, t2_ms = halve_steps(released['T1']), halve_steps(released['T2'])
    t1, t2 = (torch.as_tensor(grid / 1000, device=device) for grid in (t1_ms, t2_ms))
    inversion = InversionBlock(torch.tensor(INVERSION_TIME, dtype=tr.dtype, device=device))
    fisp = FispBlock(flip_angle, phase, te, tr)

    fingerprints = np.empty((len(t1), len(t2), 1, len(flip_angle)), dtype=np.complex64)
    for begin in range(0, len(t1), 40):
        t1_batch, t2_batch = torch.broadcast_tensors(t1[begin : begin + 40, None], t2[None])
        parameters = Parameters(torch.ones_like(t1_batch, dtype=torch.complex128), t1_batch, t2_batch)
        state = initial_state(t1_batch.shape, 256, device=device, dtype=torch.complex128)
        for _ in range(N_PRECEDING_TRAINS + 1):
            longitudinal = state[..., 2, 0].clone()
            state.zero_()
            state[..., 2, 0] = longitudinal
            state, _ = inversion(parameters, state)
            state, echoes = fisp(parameters, state)
        fingerprints[begin : begin + 40, :, 0] = torch.stack(echoes, dim=-1).cpu().numpy()

    savemat(args.output, {'T1': t1_ms[None], 'T2': t2_ms[None], 'I_two': fingerprints})


if __name__ == '__main__':
    main()
