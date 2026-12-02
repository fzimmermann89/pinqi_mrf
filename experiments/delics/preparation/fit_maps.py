# The command-line progress is recorded in the reconstruction logs.
# ruff: noqa: T201
"""Fit all 500 DELICS frames to the supplied Deli-CS quantification dictionary."""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import mr2
import numpy as np
import torch
from scipy.io import loadmat

from pinqi_mrf import prepare_delics_kspace
from pinqi_mrf.prepare_delics_kspace import compress_coils, create_mask, estimate_csm


def fit_signal(
    fingerprints: torch.Tensor, norms: torch.Tensor, matched_filter: torch.Tensor, combined: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit the dictionary entry and complex scale for each voxel."""
    coefficients, indices, residuals = [], [], []
    for signal in combined.split(256, dim=1):
        correlations = matched_filter @ signal
        index = correlations.abs().argmax(dim=0)
        amplitude = correlations.gather(0, index[None]).squeeze(0) / norms[index]
        fit = fingerprints[index].mT * amplitude
        denominator = torch.linalg.vector_norm(signal, dim=0).clamp_min(1e-12)
        residual = torch.linalg.vector_norm(signal - fit, dim=0) / denominator
        coefficients.append(amplitude)
        indices.append(index)
        residuals.append(residual)
    return torch.cat(coefficients), torch.cat(indices), torch.cat(residuals)


def main() -> None:
    """Load the acquisition, fit every slab and write the reference maps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frames', type=Path)
    parser.add_argument('dictionary', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    dictionary_bytes = args.dictionary.read_bytes()
    dictionary_sha256 = hashlib.sha256(dictionary_bytes).hexdigest()
    with torch.inference_mode(), h5py.File(args.frames, 'r') as source:
        slices = source['slices']
        if slices.shape[1] != 500:
            raise ValueError('Map fitting requires all 500 acquired frames')
        if not source.attrs.get('complete', False):
            raise ValueError('Source reconstruction is incomplete')
        if dictionary_sha256 != source.attrs['dictionary_sha256']:
            raise ValueError('Reconstruction and fitting dictionaries differ')
        device = torch.device('cuda')
        dictionary = loadmat(BytesIO(dictionary_bytes), variable_names=['I_two', 'T1', 'T2'])
        t1, t2 = (
            torch.from_numpy(x.copy()).to(device)
            for x in np.meshgrid(dictionary['T1'].ravel() / 1000, dictionary['T2'].ravel() / 1000, indexing='ij')
        )
        signals = dictionary['I_two']
        if signals.shape != (dictionary['T1'].size, dictionary['T2'].size, 1, 500):
            raise ValueError(f'Unexpected fingerprint table shape: {signals.shape}.')
        fingerprints = torch.as_tensor(signals.reshape(-1, 500).copy(), device=device, dtype=torch.complex64)
        norms = torch.linalg.vector_norm(fingerprints, dim=1)
        if not torch.isfinite(fingerprints).all() or (norms <= 0).any():
            raise ValueError('Dictionary contains nonfinite or zero fingerprints')
        matched_filter = (fingerprints / norms[:, None]).conj().contiguous()

        with TemporaryDirectory(dir=args.output.parent) as temp:
            partial = Path(temp) / args.output.name
            with h5py.File(partial, 'x') as target:
                target.attrs['source'] = str(args.frames.resolve())
                target.attrs['case'] = source.attrs['case']
                target.attrs['reconstruction_id'] = source.attrs['reconstruction_id']
                target.attrs['dictionary'] = str(args.dictionary) + ':I_two'
                target.attrs['dictionary_sha256'] = dictionary_sha256
                target.attrs['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                target.attrs['reconstruction_source_sha256'] = source.attrs['source_sha256']
                target.attrs['coil_processing_source_sha256'] = hashlib.sha256(
                    Path(prepare_delics_kspace.__file__).read_bytes()
                ).hexdigest()
                target.attrs['command'] = json.dumps(sys.argv)
                target.attrs['torch_version'] = str(torch.__version__)
                target.attrs['mr2_path'] = mr2.__file__
                target.attrs['m0_normalisation'] = (
                    'per slab: P95 of |M0| is 1 inside the mask, or across the slab if the mask is empty'
                )
                target.attrs['relaxation_units'] = 's'
                target['slab_indices'] = source['slab_indices'][:]
                shape = (len(slices), *slices.shape[-2:])
                m0 = target.create_dataset('reference_m0', shape, dtype='complex64')
                t1_map = target.create_dataset('reference_t1', shape, dtype='float32')
                t2_map = target.create_dataset('reference_t2', shape, dtype='float32')
                mask_map = target.create_dataset('mask', shape, dtype='bool')
                residual_map = target.create_dataset('relative_fit_residual', shape, dtype='float32')
                csm_valid = target.create_dataset('csm_valid', (shape[0],), dtype='bool')
                csm_map = target.create_dataset('csm', (shape[0], 8, 1, *shape[-2:]), dtype='complex64')
                compression_map = target.create_dataset(
                    'compression', (shape[0], 8, slices.shape[2]), dtype='complex64'
                )
                # reference_m0 = slab_scale * fitted M0. Multiply the source frames of a slab by the same
                # factor (e.g. before simulating k-space) to keep frames and M0 consistent.
                slab_scale = target.create_dataset('slab_scale', (shape[0],), dtype='float64')

                for z, slab in enumerate(slices):
                    frames = torch.as_tensor(slab, device=device)
                    if not torch.isfinite(frames).all():
                        raise ValueError(f'Nonfinite image values on slab {z}')
                    frames, compression = compress_coils(frames)
                    compression_map[z] = compression.cpu().resolve_conj().numpy()
                    mask, _ = create_mask(frames.squeeze(2))
                    csm, valid = estimate_csm(frames.squeeze(2))
                    if mask.any() and not valid:
                        raise RuntimeError(f'Inati calibration failed on slab {z}')
                    csm_map[z] = csm
                    csm_valid[z] = valid
                    weights = torch.as_tensor(csm, device=device).conj()
                    combined = (frames * weights).sum(dim=1).flatten(1)
                    coefficients, index, residuals = fit_signal(fingerprints, norms, matched_filter, combined)
                    magnitude = coefficients.abs().reshape(shape[-2:]).cpu().numpy()
                    amplitude_p95 = np.percentile(magnitude[mask] if mask.any() else magnitude, 95)
                    if not np.isfinite(amplitude_p95) or amplitude_p95 <= 0:
                        raise ValueError(f'Cannot normalize M0 on slab {z}: p95 is {amplitude_p95}.')
                    scale = 1 / amplitude_p95
                    slab_scale[z] = scale
                    m0[z] = (scale * coefficients).reshape(shape[-2:]).cpu().numpy()
                    t1_map[z] = t1.flatten()[index].reshape(shape[-2:]).cpu().numpy()
                    t2_map[z] = t2.flatten()[index].reshape(shape[-2:]).cpu().numpy()
                    mask_map[z] = mask
                    residual_map[z] = residuals.reshape(shape[-2:]).cpu().numpy()
                    median_residual = np.median(residual_map[z][mask]) if mask.any() else np.nan
                    print(
                        f'slab {source["slab_indices"][z]}: mask voxels={mask.sum()}, '
                        f'CSM valid={valid}, median in-mask residual={median_residual:.6g}, scale={scale:.6g}',
                        flush=True,
                    )
                target.attrs['complete'] = True
            args.output.hardlink_to(partial)


if __name__ == '__main__':
    main()
