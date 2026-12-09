# ruff: noqa: T201
"""Reconstruct 3 mm DELICS slabs from the full 3D acquisition.

All 500 frames are reconstructed with a soft rank-10 temporal subspace penalty.
The raw data are prewhitened and ROVir-compressed with a region anchored at the
vertex of the GRE calibration, which suppresses signal from the neck. The field
of view is shifted to start at the vertex, all slabs down into the neck are
solved, and the 40 brain slabs from 30 mm below the vertex are written.
"""

import argparse
import copy
import importlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import TypeVar

import h5py
import mr2
import numpy as np
import torch
from einops import einsum, rearrange
from scipy import ndimage
from scipy.io import loadmat
from tqdm import tqdm

# cuFINUFFT's non-uniform-driven spreading (gpu_method 1) and an oversampling of 1.25 halve
# the NUFFT time; the relative difference to the defaults is about 2e-4.
nufft_module = importlib.import_module('mr2.operators.NonUniformFastFourierOp')
nufft_module.finufft_type1 = partial(nufft_module.finufft_type1, gpu_method=1)

BATCH_SIZE = 5  # frames per NUFFT batch
N_COILS = 12  # ROVir virtual coils
N_COMPONENTS = 10  # temporal subspace rank
N_ITERATIONS = 15
SIGMA_MAX = 0.05  # approximate largest eigenvalue of the data term; scales all penalties
LAMBDA_PERP = 0.15  # distance from the temporal subspace
LAMBDA_CSM = 0.005  # distance from the coil-sensitivity range
LAMBDA_MASK = 0.03  # Tikhonov weight outside the head
LAMBDA_GLOBAL = 1e-6  # Tikhonov weight everywhere
ROVIR_REG = 1.0  # background-covariance loading relative to its mean power
GRE_FOV_MM = 440.0
SLAB_WIDTH = 3  # mm, one voxel per mm
# Slab centres lie between voxels. The profile sampled at offsets +-0.5 and +-1.5 gives weights
# 0.5 1 1 0.5, so neighbouring slabs share one voxel and every voxel has the same total weight.
SLAB_PROFILE = mr2.utils.slice_profiles.SliceInterpolate(
    torch.tensor([-2.0, -1.0, 1.0, 2.0]), torch.tensor([0.0, 1.0, 1.0, 0.0])
)
TOP_MM = 30.0  # centre of the first saved slab, at least this far below the vertex
N_SAVED = 40

Result = TypeVar('Result')
NormalOperator = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, float]]


def load(folder: Path, case: str) -> tuple[mr2.data.KData, mr2.data.DcfData]:
    """Load the prewhitened 3D acquisition with one frame per batch entry."""
    matrix = mr2.data.SpatialDimension(256, 256, 256)
    trajectory = loadmat(folder / 'shared/traj_grp48_inacc1.mat')
    dcf = torch.as_tensor(rearrange(trajectory['DCF'], 'k0 repeat tr -> 1 1 repeat tr k0'))
    dcf = mr2.data.DcfData(dcf).rearrange('... coil k2 k1 k0 -> (k1 ...) coil 1 k2 k0')
    k = torch.as_tensor(rearrange(trajectory['k_3d'], 'k0 xyz repeat tr -> xyz 1 1 repeat tr k0'))
    traj = mr2.data.KTrajectory.from_tensor(k, scaling_matrix=matrix, axes_order='xyz')
    raw = np.load(folder / f'training/{case}/raw_mrf.npy')
    data = rearrange(raw[: k.shape[-1]], 'k0 coil (repeat tr) -> 1 coil repeat tr k0', repeat=k.shape[-3])
    header = mr2.data.KHeader(recon_matrix=matrix, encoding_matrix=matrix, recon_fov=matrix, encoding_fov=matrix)
    kdata = mr2.data.KData(data=torch.as_tensor(data, dtype=torch.complex64), traj=traj, header=header)
    kdata = kdata.rearrange('... coil k2 k1 k0 -> (k1 ...) coil 1 k2 k0')
    noise = torch.as_tensor(np.load(folder / f'training/{case}/noise.npy'), dtype=torch.complex64)
    return kdata.prewhiten(mr2.data.KNoise(rearrange(noise, 'coil k0 -> 1 coil 1 1 k0'))), dcf


def load_gre(folder: Path, case: str) -> torch.Tensor:
    """Return prewhitened GRE calibration images (coil, z, y, x); z runs from the neck to the vertex."""
    raw = np.load(folder / f'training/{case}/raw_gre.npy')
    raw = torch.as_tensor(rearrange(raw, 'k0 coil (k1 i s) -> coil k0 k1 (s i)', k1=64, i=2), dtype=torch.complex64)
    (image,) = mr2.operators.FastFourierOp(dim=(-2, -3))(raw)
    noise = torch.as_tensor(np.load(folder / f'training/{case}/noise.npy'), dtype=torch.complex64)
    covariance = noise @ noise.mH / noise.shape[-1]
    covariance += 1e-6 * covariance.diagonal().real.mean() * torch.eye(len(covariance))
    whitened = torch.linalg.solve_triangular(torch.linalg.cholesky(covariance), image.flatten(1), upper=False)
    return whitened.reshape(image.shape)


def vertex_roi(gre: torch.Tensor, threshold: float = 0.15) -> tuple[torch.Tensor, int]:
    """Return a 30-plane, 256 mm wide box ending at the vertex, and the plane just above the vertex."""
    volume = torch.linalg.norm(gre, dim=0).numpy()
    volume /= volume.max()
    head = ndimage.binary_fill_holes(ndimage.gaussian_filter(volume, sigma=1) > threshold)
    _, n_y, n_x = volume.shape
    z_end = int(np.flatnonzero(head.any(axis=(1, 2)))[-1]) + 1
    z_start = max(z_end - 30, 0)
    projection = volume[z_start:z_end].max(axis=0)
    projection /= projection.max()
    head_2d = ndimage.binary_fill_holes(ndimage.gaussian_filter(projection, sigma=1) > threshold)
    head_2d = ndimage.binary_closing(ndimage.binary_opening(head_2d, iterations=1), iterations=2)
    labels, n_labels = ndimage.label(head_2d)
    if n_labels > 1:
        head_2d = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    cy, cx = np.argwhere(head_2d).mean(axis=0).round().astype(int)
    half = round(256 / GRE_FOV_MM * min(n_y, n_x)) // 2
    cy, cx = min(max(cy, half), n_y - half), min(max(cx, half), n_x - half)
    roi = torch.zeros(volume.shape, dtype=torch.bool)
    roi[z_start:z_end, cy - half : cy + half, cx - half : cx + half] = True
    return roi, z_end


def rovir(gre: torch.Tensor, roi: torch.Tensor) -> torch.Tensor:
    """Return the orthonormal (virtual coil, coil) ROVir compression maximizing signal in the ROI."""
    data = rearrange(gre, 'coil ... -> (...) coil')
    inside, outside = data[roi.flatten()], data[~roi.flatten()]
    signal = inside.mT @ inside.conj() / len(inside)
    background = outside.mT @ outside.conj() / len(outside)
    identity = torch.eye(len(gre), dtype=gre.dtype)
    background += ROVIR_REG * background.diagonal().real.mean() * identity
    whitener = torch.linalg.solve_triangular(torch.linalg.cholesky(background), identity, upper=False)
    whitened = whitener @ signal @ whitener.mH
    eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (whitened + whitened.mH))
    vectors = whitener.mH @ eigenvectors[:, eigenvalues.argsort(descending=True)[:N_COILS]]
    vectors = vectors / torch.linalg.norm(vectors, dim=0, keepdim=True)
    return torch.linalg.qr(vectors, mode='reduced')[0].mH


def temporal_basis(path: Path) -> mr2.operators.PCACompressionOp:
    """Return the rank-N_COMPONENTS PCA basis of the 500-frame dictionary."""
    signals = loadmat(path, variable_names=['I_two'])['I_two'].reshape(-1, 500)
    signals = torch.from_numpy(np.ascontiguousarray(signals)).to(device='cuda', dtype=torch.complex64)
    return mr2.operators.PCACompressionOp(signals, N_COMPONENTS, centering=False).cpu()


def head_penalty(rhs: torch.Tensor, pca: mr2.operators.PCACompressionOp) -> torch.Tensor:
    """Return a smooth weight that is one outside a dilated head mask and zero inside, per slab."""
    penalty = torch.zeros(rhs.shape[-3:])
    for z, data in enumerate(tqdm(rearrange(rhs, 'n batch coil z y x -> z coil y x (n batch)'), leave=False)):
        image = pca(data)[0].norm(dim=-1).norm(dim=0).numpy()
        head = ndimage.binary_fill_holes(image > 1.42 * image[:20, :20].max())
        head = ndimage.binary_opening(ndimage.binary_closing(head, iterations=7), iterations=1)
        head = ndimage.binary_fill_holes(head)
        labels, n_labels = ndimage.label(head)
        if n_labels > 2:
            head = labels == np.bincount(labels.ravel())[1:].argmax() + 1
        head = ndimage.binary_dilation(head, iterations=10)
        penalty[z] = torch.as_tensor(ndimage.gaussian_filter((~head).astype(np.float32), sigma=8))
    return penalty


def inati(image: torch.Tensor, width: int = 31) -> torch.Tensor:
    """Covariance-based Inati coil maps (2013) for one slab (coil, 1, y, x).

    This is the method the references were built with; mr2's inati is the iterative 2014 variant.
    """
    half = width // 2
    padded = torch.nn.functional.pad(image, (half, half, half, half, 0, 0), mode='replicate')
    windows = mr2.utils.sliding_window(padded, (1, width, width), dim=(-3, -2, -1)).flatten(-3)
    covariance = einsum(windows.conj(), windows, '... c1 w, ... c2 w -> ... c1 c2')
    vector = windows.sum(dim=-1)
    vector /= vector.norm(dim=-1, keepdim=True) + 1e-8
    for _ in range(10):  # power iterations for the dominant eigenvector
        vector = einsum(covariance, vector, '... c1 c2, ... c2 -> ... c1')
        vector /= vector.norm(dim=-1, keepdim=True) + 1e-8
    phase = einsum(windows, vector, '... c w, ... c -> ... w').sum(-1)
    phase /= phase.abs() + 1e-8
    return einsum(vector.conj(), phase, '... c, ... -> c ...')


def coil_maps(rhs: torch.Tensor, pca: mr2.operators.PCACompressionOp) -> mr2.operators.SensitivityOp:
    """Estimate Inati coil maps per slab from the first subspace coefficient of the adjoint."""
    csm = torch.empty(1, *rhs.shape[-4:], dtype=torch.complex64)
    for z in tqdm(range(rhs.shape[-3]), leave=False):
        coefficient = pca(rhs[..., z, None, :, :].flatten(0, 1).moveaxis(0, -1))[0][..., 0]
        coefficient /= coefficient.abs().max()
        csm[0, :, z] = inati(coefficient).squeeze()
    return mr2.operators.SensitivityOp(csm)


class Problem:
    """Frame batches distributed over all GPUs, with the operators of the regularized normal equation.

    Each GPU owns a contiguous block of frame batches with its own Fourier and DCF operators.
    The temporal penalty lam (x - B^H B x) uses the subspace coefficients c = B x, which CG
    carries along, so one pass over the frame batches applies the whole normal operator.
    """

    def __init__(self, kdata: mr2.data.KData, dcf: mr2.data.DcfData, shifts: torch.Tensor, basis: torch.Tensor) -> None:
        """Distribute the operators over the GPUs."""
        self.devices = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
        kdata = kdata.rearrange('(n batch) ... -> n batch ...', batch=BATCH_SIZE)
        self.kdata = kdata.data
        self.n_batches = len(kdata.data)
        self.owner = [self.devices[i * len(self.devices) // self.n_batches] for i in range(self.n_batches)]
        self.fourier = [mr2.operators.FourierOp.from_kdata(k).to(d) for k, d in zip(kdata, self.owner, strict=True)]
        for fourier in self.fourier:
            fourier._non_uniform_fast_fourier_op.oversampling = 1.25
        self.dcf = [w.as_operator().to(d) for w, d in zip(dcf.split(0, BATCH_SIZE), self.owner, strict=True)]
        self.shape = (len(shifts), kdata.header.recon_matrix.y, kdata.header.recon_matrix.x)
        # The sparse projection matrices cannot be deep-copied, so build one per GPU.
        self.projection = {
            d: (
                mr2.operators.RearrangeOp('z time coil 1 y x -> time coil z y x')
                @ mr2.operators.SliceProjectionOp(
                    input_shape=kdata.header.recon_matrix,
                    slice_shift=shifts,
                    slice_profile=SLAB_PROFILE,
                    optimize_for='both',
                )
            ).to(d)
            for d in self.devices
        }
        self.basis = {d: basis.to(d) for d in self.devices}

    def frames(self, i: int) -> slice:
        """Return the frame indices of batch i."""
        return slice(i * BATCH_SIZE, (i + 1) * BATCH_SIZE)

    def run(self, work: Callable[[torch.device, list[int]], Result]) -> list[Result]:
        """Run work(device, batches) for every GPU in its own thread."""

        def run(device: torch.device) -> Result:
            with torch.inference_mode(), torch.cuda.device(device):
                return work(device, [i for i in range(self.n_batches) if self.owner[i] == device])

        with ThreadPoolExecutor(len(self.devices)) as pool:
            return list(pool.map(run, self.devices))

    def adjoint(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return A^H y and its subspace coefficients."""
        rhs = torch.empty(*self.kdata.shape[:2], N_COILS, *self.shape, dtype=torch.complex64)

        def work(device: torch.device, batches: list[int]) -> torch.Tensor:
            coefficients = torch.zeros(N_COMPONENTS, N_COILS, *self.shape, dtype=torch.complex64, device=device)
            for i in batches:
                (image,) = self.projection[device](*self.fourier[i].H(*self.dcf[i](self.kdata[i].to(device))))
                coefficients += torch.tensordot(self.basis[device][:, self.frames(i)], image, dims=1)
                rhs[i].copy_(image)
            return coefficients.cpu()

        return rhs, sum(self.run(work))

    def normal(self, csm: mr2.operators.SensitivityOp, tikhonov: torch.Tensor) -> NormalOperator:
        """Return x, c -> (A x, B A x, <x, A x>) for the regularized normal operator."""
        csm_on = {d: copy.deepcopy(csm).to(d) for d in self.devices}
        tikhonov_on = {d: tikhonov.to(d) for d in self.devices}
        output = torch.empty(*self.kdata.shape[:2], N_COILS, *self.shape, dtype=torch.complex64)

        def apply(x: torch.Tensor, coefficients: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
            def work(device: torch.device, batches: list[int]) -> tuple[torch.Tensor, float]:
                projection, csm = self.projection[device], csm_on[device]
                coefficients_in = coefficients.to(device)
                coefficients_out = torch.zeros_like(coefficients_in)
                dot = torch.zeros((), dtype=torch.float64, device=device)
                for i in batches:
                    data = x[i].to(device)
                    (result,) = projection.adjoint(data)
                    (result,) = self.fourier[i].adjoint(*self.dcf[i](*self.fourier[i](result)))
                    (result,) = projection(result)
                    result += LAMBDA_CSM * SIGMA_MAX * (data - csm(*csm.adjoint(data))[0])
                    result += tikhonov_on[device] * data
                    basis = self.basis[device][:, self.frames(i)]
                    result += LAMBDA_PERP * SIGMA_MAX * (data - torch.tensordot(basis.mH, coefficients_in, dims=1))
                    coefficients_out += torch.tensordot(basis, result, dims=1)
                    dot += (torch.view_as_real(data) * torch.view_as_real(result)).sum(dtype=torch.float64)
                    output[i].copy_(result)
                return coefficients_out.cpu(), dot.item()

            parts = self.run(work)
            return output, sum(c for c, _ in parts), sum(d for _, d in parts)

        return apply


def squared_norm(x: torch.Tensor) -> float:
    """Squared norm of a large CPU tensor, float32 within chunks and float64 across them."""
    return sum(torch.linalg.vector_norm(chunk).item() ** 2 for chunk in x.view(-1).split(2**26))


def cg(operator: NormalOperator, rhs: torch.Tensor, rhs_coefficients: torch.Tensor) -> torch.Tensor:
    """Conjugate gradients that also carries the subspace coefficients of x, r and p."""
    solution, solution_coefficients = torch.zeros_like(rhs), torch.zeros_like(rhs_coefficients)
    residual, residual_coefficients = rhs.clone(), rhs_coefficients.clone()
    conjugate, conjugate_coefficients = rhs.clone(), rhs_coefficients.clone()
    residual_norm = initial_norm = squared_norm(residual)
    for iteration in range(N_ITERATIONS):
        product, product_coefficients, curvature = operator(conjugate, conjugate_coefficients)
        alpha = residual_norm / curvature
        solution.add_(conjugate, alpha=alpha)
        solution_coefficients.add_(conjugate_coefficients, alpha=alpha)
        residual.sub_(product, alpha=alpha)
        residual_coefficients.sub_(product_coefficients, alpha=alpha)
        new_residual_norm = squared_norm(residual)
        beta, residual_norm = new_residual_norm / residual_norm, new_residual_norm
        conjugate.mul_(beta).add_(residual)
        conjugate_coefficients.mul_(beta).add_(residual_coefficients)
        print(f'CG {iteration + 1}: relative residual {(residual_norm / initial_norm) ** 0.5:.6g}', flush=True)
    return solution


def main() -> None:
    """Reconstruct one subject and write its brain slabs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    parser.add_argument('--input', type=Path, required=True, help='Deli-CS release with training/ and shared/.')
    parser.add_argument('--dictionary', type=Path, required=True, help='Output of make_dictionary.py.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    kdata, dcf = load(args.input, args.case)
    gre = load_gre(args.input, args.case)
    roi, gre_vertex = vertex_roi(gre)
    (kdata.data,) = mr2.operators.EinsumOp(rovir(gre, roi), 'out coil, ... coil z y x -> ... out z y x')(kdata.data)

    # GRE axis 0 is the recon z axis (440 mm over 64 planes, centred). Multiplying by exp(2i pi kz s / N)
    # moves the object by -s voxels, so the recon grid covers the old z in [s - N/2, s + N/2).
    vertex_mm = (gre_vertex - len(roi) / 2) * GRE_FOV_MM / len(roi)
    n_z = kdata.header.recon_matrix.z
    fov_shift = round(vertex_mm - n_z / 2)
    kdata.data *= torch.exp(2j * torch.pi * kdata.traj.kz * fov_shift / n_z).to(torch.complex64)
    shifts = (torch.arange(0, n_z, SLAB_WIDTH) + 2 - n_z // 2).float()
    depth = vertex_mm - (shifts + fov_shift)  # slab centre below the vertex in mm
    first = int(torch.nonzero(depth >= TOP_MM)[-1])
    saved = slice(first - N_SAVED + 1, first + 1)
    print(f'{len(shifts)} slabs; saving {saved.start}-{first}, {depth[first]:.1f} to {depth[saved.start]:.1f} mm')

    pca = temporal_basis(args.dictionary)
    problem = Problem(kdata, dcf, shifts, pca._compression_matrix[0])
    del kdata, dcf
    rhs, rhs_coefficients = problem.adjoint()
    csm = coil_maps(rhs, pca)
    tikhonov = SIGMA_MAX * (LAMBDA_MASK * head_penalty(rhs, pca) + LAMBDA_GLOBAL)
    solution = cg(problem.normal(csm, tikhonov), rhs, rhs_coefficients)

    slabs = rearrange(solution, 'n batch coil z y x -> z (n batch) coil 1 y x')[saved]
    with h5py.File(args.output / f'reconstructions_rovir_{args.case}.h5', 'x') as file:
        file.attrs['case'] = args.case
        dataset = file.create_dataset(
            'slices', shape=slabs.shape, dtype=np.complex64, chunks=(1, 32, *slabs.shape[2:]), compression='lzf'
        )
        for z, slab in enumerate(tqdm(slabs)):
            dataset[z] = slab.numpy()
        file['slab_indices'] = np.arange(len(shifts))[saved]
        file['slab_center_mm'] = (shifts[saved] + fov_shift).numpy()  # from the isocentre, positive towards vertex


if __name__ == '__main__':
    main()
