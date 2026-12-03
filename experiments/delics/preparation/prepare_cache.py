"""Prepare X3 inputs from the corrected references, without refitting any maps."""

import argparse
import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import mr2
import numpy as np
import torch

from pinqi_mrf.acquisition import create_radial_trajectory
from pinqi_mrf.data import DelicsRadialDataset
from pinqi_mrf.delics_frames import DelicsFrameDataset
from pinqi_mrf.prepare_delics_frames import save_slice
from pinqi_mrf.prepare_delics_kspace import create_output_file, write_trajectory_and_dcf


def prepare(case: str, source_folder: Path, output: Path) -> None:
    """Scale frames with their fitted M0 and keep one common eight-coil basis."""
    device = torch.device('cuda')
    source_path = (source_folder / f'reconstructions_rovir_{case}.h5').resolve()
    reference_path = (source_folder / f'reference_maps_{case}.h5').resolve()
    with reference_path.open('rb') as reference_file:
        reference_sha256 = hashlib.file_digest(reference_file, 'sha256').hexdigest()
        reference_file.seek(0)
        with h5py.File(source_path) as source, h5py.File(reference_file) as reference:
            if not source.attrs.get('complete', False) or not reference.attrs.get('complete', False):
                raise ValueError(f'Incomplete source: {case}')
            if source.attrs['case'] != case or reference.attrs['case'] != case:
                raise ValueError(f'Subject does not match the source or reference: {case}.')
            reconstruction_id = source.attrs.get('reconstruction_id')
            if reconstruction_id is None or reconstruction_id != reference.attrs.get('reconstruction_id'):
                raise ValueError(f'Reference maps were fitted from a different reconstruction: {case}.')
            if source.attrs['dictionary_sha256'] != reference.attrs['dictionary_sha256']:
                raise ValueError('Frame/reference dictionaries differ.')
            np.testing.assert_array_equal(source['slab_indices'][:], reference['slab_indices'][:])
            radial_path = output / 'radial' / f'delics_radial_{case}.h5'
            frame_path = output / 'frames' / f'{case}-t352-c8.h5'
            if radial_path.exists() and frame_path.exists():
                with h5py.File(radial_path) as radial:
                    if radial.attrs.get('reference_sha256') != reference_sha256:
                        raise ValueError(f'Incompatible existing output: {radial_path}')
                dataset = DelicsRadialDataset(
                    radial_path.parent, case_glob=radial_path.name, case_ids=(case,), include_references=True
                )
                DelicsFrameDataset(dataset, frame_path.parent, image_size=256)
                logging.info('%s: already prepared', case)
                return
            if radial_path.exists() or frame_path.exists():
                raise FileExistsError(f'Partial case outputs exist for {case}; preserve and inspect them.')
            if 'compression' not in reference:
                raise ValueError('Refit the reference maps to save their coil compression before building new caches.')
            for path in (radial_path, frame_path):
                path.parent.mkdir(parents=True, exist_ok=True)
            acquisition = create_radial_trajectory(n_spokes=352, n_readout_samples=256)
            matrix = mr2.data.SpatialDimension(1, 256, 256)
            nufft = mr2.operators.NonUniformFastFourierOp(
                direction=(-2, -1),
                recon_matrix=matrix,
                encoding_matrix=matrix,
                traj=acquisition.trajectory.to(device),
            )
            with (
                TemporaryDirectory(dir=radial_path.parent) as radial_temp,
                TemporaryDirectory(dir=frame_path.parent) as frame_temp,
            ):
                radial_tmp = Path(radial_temp) / radial_path.name
                frame_tmp = Path(frame_temp) / frame_path.name
                with (
                    torch.inference_mode(),
                    h5py.File(radial_tmp, 'x') as target,
                    h5py.File(frame_tmp, 'x') as cached,
                ):
                    n_slabs = len(source['slices'])
                    create_output_file(
                        target,
                        case=case,
                        source_file=source_path,
                        source=source,
                        n_slices=n_slabs,
                        n_timepoints=352,
                        n_coils=8,
                        n_source_coils=source['slices'].shape[2],
                        size_y=256,
                        size_x=256,
                        n_readout_samples=256,
                    )
                    target.attrs.update(
                        complete=False,
                        kspace_scale=1.0,
                        reference_file=str(reference_path),
                        reference_sha256=reference_sha256,
                        dictionary_sha256=reference.attrs['dictionary_sha256'],
                        frame_scaling='per-slab source frames multiplied by reference slab_scale',
                    )
                    write_trajectory_and_dcf(target, traj=acquisition.trajectory, dcf=acquisition.dcf.data.numpy())
                    target.create_dataset('slab_scale', data=reference['slab_scale'][:])
                    target.create_dataset('slab_indices', data=reference['slab_indices'][:])
                    cached.attrs.update(
                        complete=False,
                        reference_file=str(reference_path),
                        reference_sha256=reference_sha256,
                        n_timepoints=352,
                        n_coils=8,
                    )
                    for z in range(n_slabs):
                        # Reuse the fitted reference's coil basis, including its complex phase.
                        frames = torch.as_tensor(source['slices'][z, :352], device=device)
                        compression = torch.as_tensor(reference['compression'][z], device=device, dtype=frames.dtype)
                        frames = torch.einsum('oc,tczyx->tozyx', compression, frames).squeeze(2)
                        frames.mul_(float(reference['slab_scale'][z]))
                        if not torch.isfinite(frames).all():
                            raise ValueError(f'Nonfinite scaled frames: {case}, slab {z}')
                        kspace = nufft(frames[:, :, None])[0]
                        target['kspace'][z] = kspace.cpu().numpy()
                        for name in ('reference_m0', 'reference_t1', 'reference_t2', 'mask'):
                            target[name][z] = reference[name][z]
                        target['csm_initial'][z] = reference['csm'][z]
                        target['valid'][z] = bool(reference['mask'][z].any())
                        target['csm_valid'][z] = (
                            bool(reference['csm_valid'][z]) if 'csm_valid' in reference else target['valid'][z]
                        )
                        if target['valid'][z]:
                            group = cached.create_group(f'z{z:03d}')
                            save_slice(group, frames, compression, target, z)
                            group.attrs['slab_scale'] = float(reference['slab_scale'][z])
                        logging.info('%s: slab %d/%d, scale=%.5g', case, z + 1, n_slabs, reference['slab_scale'][z])
                        del frames, kspace
                    target.attrs['complete'] = True
                    cached.attrs['complete'] = True
                radial_path.hardlink_to(radial_tmp)
                try:
                    frame_path.hardlink_to(frame_tmp)
                except BaseException:
                    radial_path.unlink()
                    raise
    logging.info('%s: complete', case)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.set_num_threads(4)
    prepare(args.case, args.source, args.output)
