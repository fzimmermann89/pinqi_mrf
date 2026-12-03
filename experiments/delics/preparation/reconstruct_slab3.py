# The command-line progress is recorded in the reconstruction logs.
# ruff: noqa: T201
"""Reconstruct the full Deli-CS acquisition and retain 40 three-millimetre slabs."""

import argparse
import copy
import gc
import hashlib
import importlib
import json
import math
import resource
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from uuid import uuid4

import h5py
import mrpro
import numpy as np
import scipy.ndimage as ndimage
import torch
from einops import rearrange
from scipy.io import loadmat
from tqdm import tqdm

# NUFFT adjoint with cufinufft's non-uniform-driven spreading (gpu_method 1) instead of its type-1 default
# (shared-memory method); together with oversampling 1.25 (set below) this halves the NUFFT time,
# relative difference to the defaults about 2e-4.
nufft_module = importlib.import_module(
    'mrpro.operators.NonUniformFastFourierOp'
)  # the module, not the class of the same name
nufft_module.finufft_type1 = partial(nufft_module.finufft_type1, gpu_method=1)

parser = argparse.ArgumentParser()
parser.add_argument('case', type=str)
parser.add_argument('--input_path', type=Path, required=True)
parser.add_argument('--output_path', type=Path, required=True)
parser.add_argument('--dictionary', type=Path, required=True)
parser.add_argument('--lambda_perp', type=float, default=0.15)
parser.add_argument('--lambda_mask', type=float, default=0.03)
parser.add_argument('--lambda_global', type=float, default=1e-6)
parser.add_argument('--lambda_csm', type=float, default=0.005)
parser.add_argument('--batchsize', type=int, default=5)
parser.add_argument('--n_compressed_coils', type=int, default=12)
parser.add_argument('--n_components', type=int, default=10)
parser.add_argument('--n_iterations', type=int, default=15)


args = parser.parse_args()
for name in ('lambda_perp', 'lambda_mask', 'lambda_global', 'lambda_csm'):
    if not math.isfinite(getattr(args, name)):
        parser.error(f'--{name} must be finite')
if args.batchsize <= 0 or 500 % args.batchsize:
    parser.error('--batchsize must be a positive divisor of 500')
if args.n_iterations < 1:
    parser.error('--n_iterations must be positive')
if args.n_compressed_coils < 8:
    parser.error('--n_compressed_coils must retain at least eight coils for reference fitting')

# Check provenance before starting the expensive reconstruction.
mrpro_source = Path(mrpro.__file__).resolve().parent
try:
    mrpro_git = ['git', '-C', str(mrpro_source)]
    subprocess.run(  # noqa: S603
        [*mrpro_git, 'ls-files', '--error-unmatch', '__init__.py'],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run([*mrpro_git, 'diff', '--quiet', 'HEAD', '--', '.'], check=True)  # noqa: S603
    mrpro_commit = subprocess.check_output(  # noqa: S603
        [*mrpro_git, 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL
    ).strip()
except subprocess.CalledProcessError:
    raise SystemExit('Install MRpro from a clean source checkout before reconstructing.') from None
if mrpro_commit != '4d201903d841de70dddc9d55595c9f4c0cf5ddff':
    raise SystemExit('Check out the MRpro revision specified in the preparation README.')

input_path = args.input_path
output_path = args.output_path
lambda_perp = args.lambda_perp
lambda_mask = args.lambda_mask
lambda_global = args.lambda_global
batchsize = args.batchsize
n_compressed_coils = args.n_compressed_coils
n_components = args.n_components
case = args.case
out_file = output_path / f'reconstructions_rovir_{case}.h5'
dictionary_path = args.dictionary
if out_file.exists():
    raise FileExistsError(out_file)
n_iterations = args.n_iterations
lambda_csm = args.lambda_csm
# 3 mm slabs centred between voxels; the profile is sampled at the voxel offsets +-0.5, +-1.5,
# giving weights 0.5 1 1 0.5, so neighbouring slabs share one voxel and every voxel has the same total weight.
slice_width = 3
slice_profile = mrpro.utils.slice_profiles.SliceInterpolate(
    torch.tensor([-2.0, -1.0, 1.0, 2.0]), torch.tensor([0.0, 1.0, 1.0, 0.0])
)
rovir_reg = 1.0  # ROVir background-covariance loading (relative to its mean power); keeps the lower head
keep_top_mm, n_keep = 30.0, 40  # saved: 40 slabs, the first centred at least 30 mm below the GRE vertex


def load(
    path: Path,
    case: str = 'case000',
) -> tuple[mrpro.data.KData, mrpro.data.DcfData, mrpro.data.KNoise, str]:
    """Load the 3D acquisition, density weights, noise and trajectory digest."""
    matrix = mrpro.data.SpatialDimension(256, 256, 256)

    noise = torch.as_tensor(np.load(path / f'training/{case}/noise.npy'), dtype=torch.complex64)
    noise = rearrange(noise, 'coil k0 -> 1 coil 1 1 k0')
    knoise = mrpro.data.KNoise(noise)

    trajectory_bytes = (path / 'shared/traj_grp48_inacc1.mat').read_bytes()
    f = loadmat(BytesIO(trajectory_bytes))
    dcf = torch.as_tensor(rearrange(f['DCF'], 'k0 repeat tr ->  1 1  repeat tr k0'))
    dcf_data = mrpro.data.DcfData(dcf).rearrange('... coil k2 k1 k0-> (k1 ...) coil 1 k2 k0 ')

    traj = torch.as_tensor(rearrange(f['k_3d'], 'k0 xyz repeat tr -> xyz  1 1 repeat tr  k0'))
    ktraj = mrpro.data.KTrajectory.from_tensor(traj, scaling_matrix=matrix, axes_order='xyz')

    mrf = np.load(path / f'training/{case}/raw_mrf.npy')
    k = torch.as_tensor(
        rearrange(mrf[: traj.shape[-1]], 'k0 coils (repeat tr ) -> 1 coils repeat tr k0', repeat=traj.shape[-3]),
        dtype=torch.complex64,
    )
    kdata = mrpro.data.KData(
        data=k,
        traj=ktraj,
        header=mrpro.data.KHeader(
            recon_matrix=matrix,
            encoding_matrix=matrix,
            recon_fov=matrix,
            encoding_fov=matrix,
        ),
    )
    kdata = kdata.rearrange('... coil k2 k1 k0-> (k1 ...) coil 1 k2 k0 ')

    return kdata, dcf_data, knoise, hashlib.sha256(trajectory_bytes).hexdigest()


print(f'Loading data ({input_path!s}, {case}) ...')
kdata, dcf_data, knoise, trajectory_sha256 = load(input_path, case)
print('Whitening & Compressing coils...')
kdata = kdata.prewhiten(knoise)


def get_rovir(
    input_path: Path, case: str, n_compressed_coils: int, reg: float
) -> tuple[mrpro.operators.EinsumOp, torch.Tensor]:
    """Build the GRE-based ROVir projection and return its foreground region."""

    def load_gre(gre_path: Path | str, noise_path: Path | str) -> torch.Tensor:
        noise = torch.as_tensor(np.load(noise_path), dtype=torch.complex64)

        raw = torch.as_tensor(
            rearrange(np.load(gre_path), 'k0 coils (k1 i s) ->coils k0 k1 (s i) ', k1=64, i=2), dtype=torch.complex64
        )
        fft_xy = mrpro.operators.FastFourierOp(dim=(-2, -3))
        (img,) = fft_xy(raw)
        cov = noise @ noise.conj().mT / noise.shape[-1]
        eye = torch.eye(len(raw), dtype=cov.dtype, device=cov.device)
        scale = cov.diagonal().real.mean().clamp_min(1e-12)
        cov = cov + 1e-6 * scale * eye
        cholesky = torch.linalg.cholesky(cov)
        flat = img.flatten(1)
        flat = torch.linalg.solve_triangular(cholesky, flat, upper=False)
        return flat.reshape(img.shape)

    def get_roi(
        img: torch.Tensor, *, target_fov_mm: float = 256.0, gre_fov_mm: float = 440.0, threshold: float = 0.15
    ) -> torch.Tensor:
        rss = torch.linalg.norm(img, dim=0)
        nz, ny, nx = rss.shape
        vol = rss.cpu().numpy().astype(np.float32)
        peak = vol.max()
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError('GRE calibration must contain finite, nonzero signal')
        vol /= peak + 1e-12
        mask = ndimage.gaussian_filter(vol, sigma=1) > threshold
        mask = ndimage.binary_fill_holes(mask)
        # GRE axis 0 runs from the neck (index 0) to the vertex. Anchor the box at the
        # vertex so the neck falls outside the ROI and is suppressed.
        depth = min(nz, 30)
        occupied_planes = np.flatnonzero(mask.any(axis=(1, 2)))
        if not len(occupied_planes):
            raise ValueError('GRE calibration has no foreground after smoothing and thresholding')
        z_end = int(occupied_planes[-1]) + 1
        z_start = max(z_end - depth, 0)
        head_part = vol[z_start:z_end]
        axial_proj = head_part.max(axis=0)
        axial_proj /= axial_proj.max() + 1e-12
        mask_2d = ndimage.gaussian_filter(axial_proj, sigma=1) > threshold
        mask_2d = ndimage.binary_fill_holes(mask_2d)
        mask_2d = ndimage.binary_opening(mask_2d, iterations=1)
        mask_2d = ndimage.binary_closing(mask_2d, iterations=2)
        labels, n_labels = ndimage.label(mask_2d)
        if n_labels > 1:
            mask_2d = labels == np.bincount(labels.ravel())[1:].argmax() + 1
        coords = np.argwhere(mask_2d)
        cy, cx = coords.mean(axis=0).round().astype(int) if len(coords) else (ny // 2, nx // 2)
        side = max(8, min(round(target_fov_mm / gre_fov_mm * min(ny, nx)), ny, nx))
        # Preserve the historical symmetric width and keep the box inside the calibration grid.
        half = side // 2
        cy = min(max(cy, half), ny - half)
        cx = min(max(cx, half), nx - half)
        roi = torch.zeros((nz, ny, nx), dtype=torch.bool, device=img.device)
        roi[z_start:z_end, cy - half : cy + half, cx - half : cx + half] = True
        return roi

    def rovir(
        img: torch.Tensor, roi: torch.Tensor, *, n_compressed_coils: int, reg: float = 1e-6
    ) -> mrpro.operators.EinsumOp:
        """Create an orthonormal ROVir coil compression operator.

        The returned operator applies compression along the coil dimension of data
        shaped `(..., coil, z, y, x)`.

        Parameters
        ----------
        img
            Prewhitened coil images with shape `(coil, z, y, x)`.
        roi
            Boolean mask with shape `(z, y, x)`. Voxels inside the mask define the
            region to preserve.
        n_compressed_coils
            Number of virtual coils.
        reg
            Relative diagonal loading for the background covariance.

        Returns
        -------
            Operator mapping `(..., coil, z, y, x)` to `(..., compressed_coil, z, y, x)`.
        """
        if img.ndim != 4:
            raise ValueError(f'img must have shape (coil, z, y, x), got {tuple(img.shape)}')

        n_coils = img.shape[0]

        if roi.shape != img.shape[1:]:
            raise ValueError(f'roi must have shape {tuple(img.shape[1:])}, got {tuple(roi.shape)}')

        if not 1 <= n_compressed_coils <= n_coils:
            raise ValueError(f'n_compressed_coils must be in [1, {n_coils}], got {n_compressed_coils}')

        data = rearrange(img, 'coil ... -> (...) coil')
        roi_mask = roi.to(device=img.device, dtype=torch.bool).flatten()

        if not roi_mask.any():
            raise ValueError('roi does not contain any voxels')

        if roi_mask.all():
            raise ValueError('roi covers the full image; ROVir needs background voxels')

        roi_data = data[roi_mask]
        background_data = data[~roi_mask]

        roi_covariance = roi_data.mT @ roi_data.conj() / roi_data.shape[0]
        background_covariance = background_data.mT @ background_data.conj() / background_data.shape[0]

        identity = torch.eye(n_coils, dtype=img.dtype, device=img.device)

        # Stabilizes the generalized eigenvalue problem when the background covariance is close to singular.
        background_scale = background_covariance.diagonal().real.mean().clamp_min(1e-10)
        background_covariance = background_covariance + reg * background_scale * identity

        background_cholesky = torch.linalg.cholesky(background_covariance)
        background_whitener = torch.linalg.solve_triangular(background_cholesky, identity, upper=False)

        whitened_roi_covariance = background_whitener @ roi_covariance @ background_whitener.conj().mT
        whitened_roi_covariance = 0.5 * (whitened_roi_covariance + whitened_roi_covariance.conj().mT)

        eigenvalues, eigenvectors = torch.linalg.eigh(whitened_roi_covariance)
        component_order = torch.argsort(eigenvalues.real, descending=True)

        rovir_vectors = background_whitener.conj().mT @ eigenvectors[:, component_order[:n_compressed_coils]]
        rovir_vectors = rovir_vectors / (torch.linalg.norm(rovir_vectors, dim=0, keepdim=True) + 1e-12)

        orthonormal_vectors, _ = torch.linalg.qr(rovir_vectors, mode='reduced')
        compression_matrix = orthonormal_vectors.conj().mT.to(img.dtype)

        return mrpro.operators.EinsumOp(
            compression_matrix,
            'compressed_coil coil, ... coil z y x -> ... compressed_coil z y x',
        )

    gre_img = load_gre(input_path / f'training/{case}/raw_gre.npy', input_path / f'training/{case}/noise.npy')
    roi = get_roi(gre_img)
    return rovir(gre_img, roi, n_compressed_coils=n_compressed_coils, reg=reg), roi


rovir, gre_roi = get_rovir(input_path, case, n_compressed_coils, rovir_reg)
kdata.data = rovir(kdata.data)[0]

# Shift the recon FOV along z so it starts at the GRE vertex and extends down into the neck,
# below the ROVir box. GRE axis 0 is the recon z axis (440 mm over 64 voxels, centred).
# Multiplying by exp(2i pi kz s / N) moves the object by -s voxels: the new grid covers old z in [s - N/2, s + N/2).
vertex_mm = (int(gre_roi.any(dim=(1, 2)).nonzero()[-1]) + 1 - gre_roi.shape[0] / 2) * 440 / gre_roi.shape[0]
n_z = kdata.header.recon_matrix.z
fov_shift = round(vertex_mm - n_z / 2)
kdata.data *= torch.exp(2j * torch.pi * kdata.traj.kz * fov_shift / n_z).to(torch.complex64)
print(
    f'GRE vertex {vertex_mm:+.1f} mm, recon FOV shifted by {fov_shift:+d} mm: '
    f'{fov_shift - n_z / 2:+.0f} to {fov_shift + n_z / 2:+.0f} mm'
)

print('Creating projection operator...')

shifts = (torch.arange(0, n_z, slice_width) + 2 - n_z // 2).float()  # integer shifts: slab centres between voxels
# Reconstruct all slabs to account for lower head and neck signal; save only the brain slabs.
depth = vertex_mm - (shifts + fov_shift)  # slab centre, mm below the GRE vertex
first = int(torch.nonzero(depth >= keep_top_mm)[-1])
save_slabs = slice(first - n_keep + 1, first + 1)
print(
    f'saving slabs {save_slabs.start}-{first}: {depth[first]:.1f} to {depth[save_slabs.start]:.1f} mm below the vertex'
)


def create_proj(device: torch.device, input_shape: mrpro.data.SpatialDimension) -> mrpro.operators.LinearOperator:
    """Build the sparse slab projection on its owning GPU."""
    # The sparse projection matrices cannot be deep-copied.
    proj_op = mrpro.operators.SliceProjectionOp(
        input_shape=input_shape,
        slice_shift=shifts,
        slice_profile=slice_profile,
        optimize_for='both',
    )
    return (mrpro.operators.RearrangeOp('z time coil 1 y x -> time coil z y x') @ proj_op).to(device)


print('Creating dictionary...')


def create_subspace(n_components: int) -> tuple[mrpro.operators.PCACompressionOp, str]:
    """Build the temporal PCA basis and hash the dictionary used for it."""
    dictionary_bytes = dictionary_path.read_bytes()
    signals = loadmat(BytesIO(dictionary_bytes), variable_names=['I_two'])['I_two']
    if signals.shape[-1] != 500 or not np.isfinite(signals).all() or signals.real.any():
        raise ValueError('Expected a 500-frame, purely imaginary two-train dictionary')
    d = torch.from_numpy(np.ascontiguousarray(signals.reshape(-1, 500))).to(device='cuda', dtype=torch.complex64)
    return mrpro.operators.PCACompressionOp(d, n_components, centering=False).cpu(), hashlib.sha256(
        dictionary_bytes
    ).hexdigest()


pca, dictionary_sha256 = create_subspace(n_components)


print('Prepare batching...')
devices = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
kdata = kdata.rearrange('(n batchsize) ... -> n batchsize ...', batchsize=batchsize)
n_batches = kdata.shape[0]
# Each GPU owns a contiguous block of frame batches, with its own Fourier and DCF operators.
owner = [devices[i * len(devices) // n_batches] for i in range(n_batches)]
fourier_ops = [mrpro.operators.FourierOp.from_kdata(k).to(d) for k, d in zip(kdata, owner, strict=True)]
for fourier in fourier_ops:
    fourier._non_uniform_fast_fourier_op.oversampling = 1.25
dcf_ops = [dcf.as_operator().to(d) for dcf, d in zip(dcf_data.split(0, batchsize), owner, strict=True)]
proj_on = {d: create_proj(d, kdata.header.recon_matrix) for d in devices}
basis = pca._compression_matrix[0]  # (component, frame); subspace coefficients c = B x along frames
basis_on = {d: basis.to(d) for d in devices}
print(f'{n_batches} frame batches on {len(devices)} GPU(s)')


def frames(i: int) -> slice:
    """Return the acquired frame indices for one batch."""
    return slice(i * batchsize, (i + 1) * batchsize)


Result = TypeVar('Result')


def run_parallel(work: Callable[[torch.device, list[int]], Result]) -> list[Result]:
    """Run work(device, batches) for every GPU in its own thread and return the results."""

    def run(device: torch.device) -> Result:
        with torch.inference_mode(), torch.cuda.device(device):
            return work(device, [i for i in range(n_batches) if owner[i] == device])

    with ThreadPoolExecutor(len(devices)) as pool:
        return list(pool.map(run, devices))


print('Adjoint reconstruction...')


def reco(kdata: mrpro.data.KData, recon_shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-hand side A^H y and its subspace coefficients B A^H y."""
    rhs = torch.empty(*kdata.shape[:-3], *recon_shape, dtype=torch.complex64)

    def work(device: torch.device, batches: list[int]) -> torch.Tensor:
        coeff = torch.zeros(n_components, *rhs.shape[2:], dtype=torch.complex64, device=device)
        for i in batches:
            (ri,) = proj_on[device](*fourier_ops[i].H(*dcf_ops[i](kdata.data[i].to(device))))
            coeff += torch.tensordot(basis_on[device][:, frames(i)], ri, dims=1)
            rhs[i].copy_(ri)
        return coeff.cpu()

    return rhs, sum(run_parallel(work))


rhs, rhs_coeff = reco(kdata, (len(shifts), kdata.header.recon_matrix.y, kdata.header.recon_matrix.x))
del kdata, dcf_data
print('Estimating CSMs')


def estimate_csm(rhs: torch.Tensor, pca: mrpro.operators.PCACompressionOp) -> mrpro.operators.SensitivityOp:
    """Estimate coil sensitivities from the projected adjoint images."""
    csm = torch.empty(1, *rhs.shape[-4:], dtype=torch.complex64)
    for z in tqdm(range(rhs.shape[-3]), leave=False):
        slice_rhs = rhs[..., z, None, :, :].flatten(0, 1).moveaxis(0, -1).to(pca._compression_matrix.device)
        coeff = pca(slice_rhs)[0][..., 0]
        coeff /= coeff.abs().max().clamp_min(torch.finfo(coeff.real.dtype).tiny)
        csm[0, :, z, :, :] = mrpro.algorithms.csm.inati(coeff, smoothing_width=31).squeeze()
    return mrpro.operators.SensitivityOp(csm)


csm = estimate_csm(rhs, pca)


print('Creating mask...')


def create_mask(rhs: torch.Tensor, pca: mrpro.operators.PCACompressionOp) -> torch.Tensor:
    """Build the soft penalty outside the head."""
    opening_iters = 1
    dilation_iters = 10
    closing_iters = 7
    sigma = 8
    rhs_view = rearrange(rhs, 'n batch coil z y x -> z coil y x (n batch)')
    mask = torch.zeros(rhs.shape[-3:], dtype=torch.float32)
    for z, data in enumerate(tqdm(rhs_view, leave=False)):
        img = pca(data.to(pca._compression_matrix.device))[0].norm(dim=-1).norm(dim=0).cpu().numpy()
        threshold = 1.42 * img[:20, :20].max()
        img = img > threshold
        img = ndimage.binary_fill_holes(img)
        img = ndimage.binary_closing(img, iterations=closing_iters)
        img = ndimage.binary_opening(img, iterations=opening_iters)
        img = ndimage.binary_fill_holes(img)
        labels, n_labels = ndimage.label(img)
        if n_labels > 2:
            img = labels == np.bincount(labels.ravel())[1:].argmax() + 1
        img = ndimage.binary_dilation(img, iterations=dilation_iters)
        img = ndimage.gaussian_filter((~img).astype(np.float32), sigma=sigma)
        mask[z] = torch.as_tensor(img, dtype=torch.float32)
    return mask


mask = create_mask(rhs, pca)
print('mask ratio:', mask.mean())
gc.collect()
torch.cuda.empty_cache()

sigma_max = 0.05
print(f'sigma_max: {sigma_max}')


def squared_norm(x: torch.Tensor) -> float:
    """Squared norm of a large CPU tensor, float32 within chunks and float64 across them."""
    return sum(torch.linalg.vector_norm(chunk).item() ** 2 for chunk in x.view(-1).split(2**26))


class NormalOp:
    """Normal operator of the regularised problem, one pass over the frame batches on all GPUs.

    Data consistency, coil penalty, Tikhonov term and the temporal penalty lam (x - B^H B x) are
    applied while a batch is on its GPU. The temporal penalty uses the subspace coefficients
    c = B x of the input, which CG keeps up to date, so no pass over all frames per slab is needed.
    Returns A x, B A x and <x, A x>. The output buffer is reused between calls.
    """

    def __init__(
        self,
        x_like: torch.Tensor,
        csm: mrpro.operators.SensitivityOp,
        lam_csm: float,
        lam_perp: float,
        tikonov: torch.Tensor,
    ) -> None:
        """Allocate the output buffer and copy the fixed inputs onto each GPU."""
        self.out = torch.empty_like(x_like)
        self.csm = {d: copy.deepcopy(csm).to(d) for d in devices}
        self.tikonov = {d: tikonov.to(d) for d in devices}
        self.lam_csm = lam_csm
        self.lam_perp = lam_perp

    def __call__(self, x: torch.Tensor, coeff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Apply the normal operator and return its projection and curvature."""
        coeff_on = {d: coeff.to(d) for d in devices}

        def work(device: torch.device, batches: list[int]) -> tuple[torch.Tensor, float]:
            proj, csm, basis_d, coeff_in = proj_on[device], self.csm[device], basis_on[device], coeff_on[device]
            coeff_out = torch.zeros_like(coeff_in)
            dot = torch.zeros((), dtype=torch.float64, device=device)
            for i in batches:
                data = x[i].to(device)
                (res,) = proj.adjoint(data)
                (res,) = fourier_ops[i].adjoint(*dcf_ops[i](*fourier_ops[i](res)))
                (res,) = proj(res)
                res += self.lam_csm * (data - csm(*csm.adjoint(data))[0])
                res += self.tikonov[device] * data
                b = basis_d[:, frames(i)]
                res += self.lam_perp * (data - torch.tensordot(b.mH, coeff_in, dims=1))
                coeff_out += torch.tensordot(b, res, dims=1)
                dot += (torch.view_as_real(data) * torch.view_as_real(res)).sum(dtype=torch.float64)
                self.out[i].copy_(res)
            return coeff_out.cpu(), dot.item()

        parts = run_parallel(work)
        return self.out, sum(c for c, _ in parts), sum(d for _, d in parts)


def cg(
    operator: NormalOp,
    right_hand_side: torch.Tensor,
    right_hand_side_coeff: torch.Tensor,
    *,
    n_iterations: int,
) -> tuple[torch.Tensor, dict[str, list[float]], float]:
    """Conjugate gradients that also carries the subspace coefficients of x, r and p."""
    solution = torch.zeros_like(right_hand_side)
    solution_coeff = torch.zeros_like(right_hand_side_coeff)
    residual = right_hand_side.clone()
    residual_coeff = right_hand_side_coeff.clone()
    conjugate = residual.clone()
    conjugate_coeff = residual_coeff.clone()
    residual_dot_residual = squared_norm(residual)

    initial_norm = residual_dot_residual**0.5
    if not np.isfinite(initial_norm) or initial_norm <= 0:
        raise ValueError('Reconstruction right-hand side must have finite positive norm')
    log = {'relative_residual': [1.0], 'alpha': [], 'beta': [], 'curvature': [], 'seconds': [], 'operator_seconds': []}

    for iteration in range(n_iterations):
        tic = time.perf_counter()
        operator_conjugate, operator_conjugate_coeff, curvature = operator(conjugate, conjugate_coeff)
        operator_seconds = time.perf_counter() - tic
        if not np.isfinite(curvature) or curvature <= 0:
            raise RuntimeError(f'CG curvature breakdown at iteration {iteration + 1}')
        alpha = residual_dot_residual / curvature

        solution.add_(conjugate, alpha=alpha)
        solution_coeff.add_(conjugate_coeff, alpha=alpha)
        residual.sub_(operator_conjugate, alpha=alpha)
        residual_coeff.sub_(operator_conjugate_coeff, alpha=alpha)

        residual_dot_residual_new = squared_norm(residual)
        relative_residual = residual_dot_residual_new**0.5 / initial_norm
        if not np.isfinite(relative_residual):
            raise RuntimeError(f'Nonfinite CG residual at iteration {iteration + 1}')
        beta = residual_dot_residual_new / residual_dot_residual
        residual_dot_residual = residual_dot_residual_new
        conjugate.mul_(beta).add_(residual)
        conjugate_coeff.mul_(beta).add_(residual_coeff)
        seconds = time.perf_counter() - tic
        for key, value in (
            ('relative_residual', relative_residual),
            ('alpha', alpha),
            ('beta', beta),
            ('curvature', curvature),
            ('seconds', seconds),
            ('operator_seconds', operator_seconds),
        ):
            log[key].append(value)
        print(
            f'CG {iteration + 1}: relative residual {relative_residual:.8g}, alpha {alpha:.6g}, beta {beta:.6g}, '
            f'{seconds:.0f} s (operator {operator_seconds:.0f} s), '
            f'peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} GiB, '
            f'peak GPU {max(torch.cuda.max_memory_allocated(d) for d in devices) / 2**30:.1f} GiB',
            flush=True,
        )

        if residual_dot_residual_new == 0:
            break

    del residual, conjugate
    true_residual = operator(solution, solution_coeff)[0].sub_(right_hand_side)
    true_relative_residual = squared_norm(true_residual) ** 0.5 / initial_norm
    if not np.isfinite(true_relative_residual):
        raise RuntimeError('Nonfinite recomputed CG residual')
    print(f'CG recomputed relative residual {true_relative_residual:.8g}', flush=True)
    return solution, log, true_relative_residual


tikonov = sigma_max * (lambda_mask * mask + lambda_global)
op = NormalOp(rhs, csm, lambda_csm * sigma_max, lambda_perp * sigma_max, tikonov)


def write_slices(f: h5py.File, solution: torch.Tensor) -> None:
    """Write the retained slabs and their physical positions."""
    res_slices = rearrange(solution, 'n batch coil z y x -> z (n batch) coil 1 y x')[save_slabs]
    dset = f.create_dataset(
        'slices',
        shape=res_slices.shape,
        dtype=np.complex64,
        chunks=(1, min(32, res_slices.shape[1]), *res_slices.shape[2:]),
        compression='lzf',
    )
    for z, slicedata in enumerate(tqdm(res_slices, leave=True)):
        dset[z] = slicedata.numpy()
    f.create_dataset('slab_indices', data=np.arange(len(shifts))[save_slabs])
    f.create_dataset(
        'slab_center_mm', data=(shifts[save_slabs] + fov_shift).numpy()
    )  # from isocentre, + = towards vertex


source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


print('Running optimization...')
start_time = time.perf_counter()
with torch.inference_mode():
    res, cg_log, true_relative_residual = cg(op, rhs, rhs_coeff, n_iterations=n_iterations)
solve_seconds = time.perf_counter() - start_time


print('Saving results...')
print(f'Saving to {out_file}')
with TemporaryDirectory(dir=out_file.parent) as temp:
    partial_file = Path(temp) / out_file.name
    with h5py.File(partial_file, 'x') as f:
        write_slices(f, res)

        f.create_dataset(
            'coil_compression',
            data=rovir.matrix.cpu().resolve_conj().numpy(),
            dtype=np.complex64,
        )
        f.attrs['gre_rovir_roi_definition'] = '30 GRE slices ending at the vertex, historical head-centred in-plane box'
        f.attrs['rovir_reg'] = rovir_reg
        f.attrs['gre_vertex_mm'] = vertex_mm
        f.attrs['fov_shift_mm'] = fov_shift
        f.attrs['slice_profile'] = '0.5 1 1 0.5 per voxel, centres between voxels'
        f.attrs['case'] = case
        f.attrs['reconstruction_id'] = uuid4().hex
        f.attrs['lambda_perp'] = lambda_perp
        f.attrs['lambda_mask'] = lambda_mask
        f.attrs['lambda_global'] = lambda_global
        f.attrs['lambda_csm'] = lambda_csm
        f.attrs['batchsize'] = batchsize
        f.attrs['n_compressed_coils'] = n_compressed_coils
        f.attrs['n_components'] = n_components
        f.attrs['n_iterations'] = n_iterations
        f.attrs['slice_width'] = slice_width
        f.attrs['sigma_max'] = sigma_max
        #

        f.attrs['solve_slab_count'] = len(shifts)
        f.create_dataset('gre_rovir_roi', data=gre_roi.cpu().numpy(), compression='lzf')
        f.create_dataset('relative_cg_residual', data=cg_log['relative_residual'])
        for key in ('alpha', 'beta', 'curvature', 'seconds', 'operator_seconds'):
            f.create_dataset(f'cg_{key}', data=cg_log[key])
        f.attrs['solve_seconds'] = solve_seconds
        f.attrs['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        f.attrs['peak_gpu_gib'] = max(torch.cuda.max_memory_allocated(d) for d in devices) / 2**30
        f.attrs['n_gpus'] = len(devices)
        f.attrs['host'] = socket.gethostname()
        f.attrs['gpu'] = torch.cuda.get_device_name()
        f.attrs['true_relative_cg_residual'] = true_relative_residual
        f.attrs['complete'] = True
        f.attrs['command'] = json.dumps(sys.argv)
        f.attrs['source_sha256'] = source_sha256
        f.attrs['torch_version'] = str(torch.__version__)
        f.attrs['mrpro_commit'] = mrpro_commit
        f.attrs['temporal_dictionary'] = str(dictionary_path) + ':I_two'
        f.attrs['preceding_trains_in_dictionary'] = 2
        f.attrs['dictionary_sha256'] = dictionary_sha256
        f.attrs['trajectory_sha256'] = trajectory_sha256
        f.attrs['acquired_frames'] = '0:500; no stored frames discarded'
        f.attrs['acquired_groups'] = '0:48; shared temporal signal across groups'
    out_file.hardlink_to(partial_file)
