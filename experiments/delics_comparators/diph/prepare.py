"""Cache Bloch-synthesized reference coefficient images for the unconditional MRF-DiPh prior.

As in the paper, each target is a dictionary signal of the reference relaxation maps scaled
by a complex proton density. T1 and T2 are the reference maps. The proton density is refitted
to the reference coil frames combined with the sensitivity maps of the inference path, because
the stored reference M0 uses the phase convention of other sensitivity maps. A subject's cache
is independent of the fold; only training subjects of a fold are read during training.
"""

import argparse
import inspect
from pathlib import Path

import h5py
import mr2
import numpy as np
import torch
import yaml

from diph.model import RadialSubspaceEncoding, temporal_basis
from pinqi_mrf.train import BaseModule


@torch.no_grad()
def prepare_case(module: BaseModule, frames_path: Path, output: Path) -> None:
    """Write the synthesized subspace coefficients of all cached slices of one subject.

    Parameters
    ----------
    module
        Canonical module on the preparation device, defining basis, dictionary and sensitivity estimation.
    frames_path
        Subject file written by ``pinqi_mrf.prepare_delics_frames`` with frames and reference maps.
    output
        Destination with ``coefficients`` (slice, coefficient, y, x), ``slice_index`` and ``basis``.
    """
    encoding = RadialSubspaceEncoding(module)
    basis = temporal_basis(module)
    # One spoke per frame: the radial samples from which the evaluation inputs are derived.
    frame_nufft = mr2.operators.NonUniformFastFourierOp(
        direction=(-2, -1),
        recon_matrix=module.matrix_size,
        encoding_matrix=module.matrix_size,
        traj=module.acquisition.trajectory.to(module.device),
    )
    coefficients, slices = [], []
    with h5py.File(frames_path, 'r') as cached:
        for name in sorted(cached):
            packed = cached[name]['frames'][: len(basis)]
            frames = torch.view_as_complex(torch.from_numpy(packed.view(np.float16).reshape(*packed.shape, 2)))
            frames = frames.to(device=module.device, dtype=torch.complex64)
            # Sensitivities as estimated at inference, without noise.
            (kspace,) = frame_nufft(frames[None, :, :, None])
            csm = module.estimate_initial_csm(encoding.adjoint(kspace.squeeze(-2).movedim(1, -2), weighted=False))
            csm = csm[0, :, 0]
            combined = (csm.conj() * torch.einsum('tk,tcyx->kcyx', basis.conj(), frames)).sum(1)
            combined = combined / csm.abs().square().sum(0).clamp_min(1e-12)
            # Unit-density dictionary signal of the reference relaxation times.
            t1 = torch.from_numpy(cached[name]['t1'][()]).to(module.device)
            t2 = torch.from_numpy(cached[name]['t2'][()]).to(module.device)
            valid = torch.isfinite(t1) & torch.isfinite(t2)
            times = module.parameter_transform.physical_to_normalized(
                torch.where(valid, t1, 1.0)[None, None, None], torch.where(valid, t2, 0.1)[None, None, None]
            )
            (atoms,) = module.signalmodel(torch.ones_like(times[0], dtype=torch.complex64), *times)
            atoms = atoms[:, 0, 0, 0]
            density = (atoms.conj() * combined).sum(0) / atoms.abs().square().sum(0).clamp_min(1e-12)
            coefficients.append((torch.where(valid, density, 0.0) * atoms).cpu().numpy())
            slices.append(int(cached[name].attrs['slice_index']))
            source = {key: cached[name].attrs[key] for key in ('case', 'signal_scale', 'source_file')}
    if not np.isfinite(np.stack(coefficients)).all():
        raise ValueError(f'Nonfinite synthesized targets for {frames_path}.')
    temporary = output.with_suffix('.h5.tmp')
    with h5py.File(temporary, 'w') as target:
        target.create_dataset('coefficients', data=np.stack(coefficients), compression='lzf', shuffle=True)
        target.create_dataset('slice_index', data=np.array(slices))
        target.create_dataset('basis', data=basis.cpu().resolve_conj().numpy())
        target.attrs.update(source, frames_file=str(frames_path))
    temporary.replace(output)


def main() -> None:
    """Prepare explicitly named subjects with the acquisition arguments of a training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='Training YAML; any fold has the same model.')
    parser.add_argument('--frame-folder', type=Path, required=True, help='Cache of pinqi_mrf.prepare_delics_frames.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-ids', nargs='+', required=True)
    parser.add_argument('--device', default='cuda')
    arguments = parser.parse_args()
    config = yaml.safe_load(arguments.config.read_text())['model']
    # Only the canonical acquisition and dictionary arguments; no diffusion network is built.
    shared = inspect.signature(BaseModule.__init__).parameters
    module = BaseModule(**{key: value for key, value in config.items() if key in shared})
    module = module.to(arguments.device)
    arguments.output.mkdir(parents=True, exist_ok=True)
    for case in arguments.case_ids:
        frames_path = arguments.frame_folder / f'{case}-t352-c{module.acquisition_config.n_coils}.h5'
        prepare_case(module, frames_path, arguments.output / f'{case}.h5')


if __name__ == '__main__':
    main()
