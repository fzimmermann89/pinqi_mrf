"""Fit DELICS reference maps and write the radial and frame caches for training.

For every slab, the 12 reconstructed coils are compressed to eight by PCA over
all 500 frames, combined with Walsh coil maps and matched to the dictionary.
M0 is normalized per slab so that its 95th percentile inside the head mask is
one, and the frames are scaled by the same factor. The first 352 frames are kept:
the frame cache stores them as complex half precision for training, and the radial
file samples them with one golden-angle spoke per frame for validation.
"""

import argparse
from pathlib import Path

import h5py
import mr2
import numpy as np
import torch
from scipy import ndimage
from scipy.io import loadmat
from tqdm import tqdm

from pinqi_mrf.acquisition import create_radial_trajectory

N_COILS = 8
N_FRAMES = 352
SIZE = 256
SUBSTEPS = 8  # refinement positions per dictionary step along T1 and T2
COMPLEX32 = np.dtype([('r', '<f2'), ('i', '<f2')])


def compress_coils(frames: torch.Tensor) -> torch.Tensor:
    """Project (frame, coil, 1, y, x) onto the N_COILS principal coil components over all frames."""
    data = frames.movedim(1, 0).flatten(1)
    compression = torch.linalg.eigh(data @ data.mH)[1][:, -N_COILS:].mH
    return torch.einsum('oc,tczyx->tozyx', compression, frames)[:, :, 0].contiguous()


def head_mask(frames: torch.Tensor) -> np.ndarray:
    """Return the largest connected region above 8% of the peak root-sum-of-squares, slightly dilated."""
    energy = frames.abs().square().sum(dim=(0, 1)).sqrt().cpu().numpy()
    mask = ndimage.gaussian_filter(energy / energy.max(), sigma=1.0) > 0.08
    mask = ndimage.binary_closing(ndimage.binary_opening(ndimage.binary_fill_holes(mask)), iterations=2)
    labels, n_labels = ndimage.label(mask)
    if n_labels > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        mask = labels == counts.argmax()
    return ndimage.binary_dilation(mask, iterations=3)


def coil_maps(frames: torch.Tensor) -> torch.Tensor:
    """Estimate unit-RSS Walsh coil maps (coil, 1, y, x) from the energy-weighted mean frame."""
    energy = frames.abs().square().sum(dim=(1, 2, 3)).sqrt()
    calibration = (frames * (energy / energy.sum())[:, None, None, None]).sum(dim=0)
    return mr2.algorithms.csm.walsh(calibration[:, None], mr2.data.SpatialDimension(1, 31, 31))


class Dictionary:
    """Dictionary matching with a complex M0 per voxel, refined between the grid points."""

    def __init__(self, path: Path, device: torch.device) -> None:
        """Load the 500-frame dictionary of make_dictionary.py."""
        data = loadmat(path, variable_names=['I_two', 'T1', 'T2'])
        self.t1 = torch.as_tensor(data['T1'].ravel() / 1000, device=device, dtype=torch.float32)
        self.t2 = torch.as_tensor(data['T2'].ravel() / 1000, device=device, dtype=torch.float32)
        self.fingerprints = torch.as_tensor(data['I_two'], device=device, dtype=torch.complex64)[:, :, 0]
        fingerprints = self.fingerprints.flatten(0, 1)
        self.matched_filter = (fingerprints / torch.linalg.vector_norm(fingerprints, dim=1)[:, None]).conj()
        offsets = torch.linspace(-1, 1, 2 * SUBSTEPS + 1, device=device)
        self.offsets = torch.stack(torch.meshgrid(offsets, offsets, indexing='ij'), dim=-1).flatten(0, 1)

    def match(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return M0, T1 and T2 [s] for signals (frame, voxel).

        After the grid match, bilinearly interpolated fingerprints within one grid step
        of the best entry are matched, with SUBSTEPS positions per step along T1 and T2.
        """
        m0, t1, t2 = [], [], []
        for chunk in signal.split(256, dim=1):
            best = (self.matched_filter @ chunk).abs().argmax(dim=0)
            grid = torch.stack((best // len(self.t2), best % len(self.t2)), dim=-1)
            position = (grid[:, None] + self.offsets).clamp_min(0)
            position = torch.minimum(position, position.new_tensor([len(self.t1) - 1, len(self.t2) - 1]))
            lower = position.floor().long().clamp_max(position.new_tensor([len(self.t1) - 2, len(self.t2) - 2]).long())
            weight = position - lower
            i, j, wi, wj = lower[..., 0], lower[..., 1], weight[..., 0, None], weight[..., 1, None]
            candidates = (1 - wi) * ((1 - wj) * self.fingerprints[i, j] + wj * self.fingerprints[i, j + 1]) + wi * (
                (1 - wj) * self.fingerprints[i + 1, j] + wj * self.fingerprints[i + 1, j + 1]
            )
            correlation = torch.einsum('vcf,fv->vc', candidates.conj(), chunk)
            energy = candidates.abs().square().sum(dim=-1)
            pick = (correlation.abs().square() / energy).argmax(dim=1, keepdim=True)
            m0.append((correlation.gather(1, pick) / energy.gather(1, pick))[:, 0])
            i, j, wi, wj = (x.gather(1, pick)[:, 0] for x in (i, j, wi[..., 0], wj[..., 0]))
            t1.append(self.t1[i] + wi * (self.t1[i + 1] - self.t1[i]))
            t2.append(self.t2[j] + wj * (self.t2[j + 1] - self.t2[j]))
        return torch.cat(m0), torch.cat(t1), torch.cat(t2)


def write_frames(group: h5py.Group, frames: torch.Tensor) -> None:
    """Store (frame, coil, y, x) as LZF-compressed complex half precision."""
    dataset = group.create_dataset(
        'frames', shape=frames.shape, dtype=COMPLEX32, chunks=(8, *frames.shape[1:]), compression='lzf', shuffle=True
    )
    for start in range(0, len(frames), 8):
        block = torch.view_as_real(frames[start : start + 8].cpu()).numpy().astype(np.float16)
        dataset[start : start + len(block)] = block.view(COMPLEX32)[..., 0]


def main() -> None:
    """Prepare one subject."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('--reconstructions', type=Path, required=True, help='Output folder of reconstruct.py.')
    parser.add_argument('--dictionary', type=Path, required=True, help='Output of make_dictionary.py.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    device = torch.device('cuda')
    dictionary = Dictionary(args.dictionary, device)
    acquisition = create_radial_trajectory(n_spokes=N_FRAMES, n_readout_samples=SIZE)
    matrix = mr2.data.SpatialDimension(1, SIZE, SIZE)
    nufft = mr2.operators.NonUniformFastFourierOp(
        direction=(-2, -1), recon_matrix=matrix, encoding_matrix=matrix, traj=acquisition.trajectory.to(device)
    )
    (args.output / 'radial').mkdir(parents=True, exist_ok=True)
    (args.output / 'frames').mkdir(parents=True, exist_ok=True)

    with (
        torch.inference_mode(),
        h5py.File(args.reconstructions / f'reconstructions_rovir_{args.case}.h5', 'r') as source,
        h5py.File(args.output / 'radial' / f'delics_radial_{args.case}.h5', 'x') as radial,
        h5py.File(args.output / 'frames' / f'{args.case}-t{N_FRAMES}-c{N_COILS}.h5', 'x') as cache,
    ):
        n_slabs = len(source['slices'])
        radial.attrs['case'] = args.case
        radial['slab_indices'] = source['slab_indices'][:]
        radial.create_dataset('kspace', (n_slabs, N_FRAMES, N_COILS, 1, 1, SIZE), np.complex64, compression='lzf')
        radial.create_dataset('csm_initial', (n_slabs, N_COILS, 1, SIZE, SIZE), np.complex64, compression='lzf')
        radial.create_dataset('reference_m0', (n_slabs, SIZE, SIZE), np.complex64, compression='lzf')
        radial.create_dataset('reference_t1', (n_slabs, SIZE, SIZE), np.float32, compression='lzf')
        radial.create_dataset('reference_t2', (n_slabs, SIZE, SIZE), np.float32, compression='lzf')
        radial.create_dataset('mask', (n_slabs, SIZE, SIZE), bool, compression='lzf')
        radial.create_dataset('valid', (n_slabs,), bool)
        radial.create_dataset('slab_scale', (n_slabs,), np.float64)

        for z in tqdm(range(n_slabs), desc=args.case):
            frames = compress_coils(torch.as_tensor(source['slices'][z], device=device))
            mask = head_mask(frames)
            csm = coil_maps(frames)
            m0, t1, t2 = dictionary.match((frames * csm[:, 0].conj()).sum(dim=1).flatten(1))
            magnitude = m0.abs().reshape(SIZE, SIZE).cpu().numpy()
            scale = float(1 / np.percentile(magnitude[mask] if mask.any() else magnitude, 95))
            frames = frames[:N_FRAMES] * scale
            m0, t1, t2 = (x.reshape(SIZE, SIZE).cpu().numpy() for x in (scale * m0, t1, t2))

            radial['kspace'][z] = nufft(frames[:, :, None])[0].cpu().numpy()
            radial['csm_initial'][z] = csm.cpu().numpy()
            radial['reference_m0'][z] = m0
            radial['reference_t1'][z] = t1
            radial['reference_t2'][z] = t2
            radial['mask'][z] = mask
            radial['valid'][z] = mask.any()
            radial['slab_scale'][z] = scale
            if mask.any():
                group = cache.create_group(f'z{z:03d}')
                group.attrs.update(case=args.case, slice_index=z)
                write_frames(group, frames)
                for name, value in (('m0', m0), ('t1', t1), ('t2', t2), ('mask', mask)):
                    group.create_dataset(name, data=value, compression='lzf', shuffle=True)


if __name__ == '__main__':
    main()
