"""Load compressed DELICS frames and prepare augmented training inputs on CUDA."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

import h5py
import mr2
import numpy as np
import torch
import torch.nn.functional as functional
from packaging.version import Version
from scipy import ndimage

from pinqi_mrf.data import DelicsRadialDataset


@torch.no_grad()
def walsh_coil_maps(calibration: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate eight-coil fields and their measured support from a calibration-frame subset."""
    csm = mr2.algorithms.csm.walsh(
        calibration[:, :, None], smoothing_width=11, align_phase=True, extrapolate=True, pool_dim=0
    ).squeeze(0)
    rms = calibration.abs().square().mean(0).sum(0).sqrt()
    labels, _ = ndimage.label((rms > 0.05 * torch.quantile(rms, 0.99)).cpu().numpy())
    counts = np.bincount(labels.ravel())
    if len(counts) < 2:
        raise ValueError('DELICS calibration contains no connected signal support.')
    counts[0] = 0
    support = ndimage.binary_fill_holes(labels == counts.argmax())
    return csm, torch.from_numpy(support).to(calibration.device)[None]


@torch.no_grad()
def resize_coil_maps(csms: torch.Tensor, support: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Zoom complex fields to cover BrainWeb tissue, then restore unit coil RSS.

    Choose the smallest centred zoom from 1 to 2 covering 99.5% of the brain mask
    with the original calibration support. If none reaches 99.5%, use the
    smallest zoom with the highest coverage.
    """
    height, width = masks.shape[-2:]
    zooms = torch.linspace(1, 2, 41, device=csms.device)
    theta = torch.zeros(len(zooms), 2, 3, device=csms.device)
    theta[:, 0, 0] = theta[:, 1, 1] = zooms.reciprocal()
    grid = functional.affine_grid(theta, [len(zooms), 1, height, width], align_corners=False)
    resized = []
    for csm, measured, mask in zip(csms, support, masks, strict=True):
        expanded = (
            functional.grid_sample(
                measured[None].float().expand(len(zooms), -1, -1, -1),
                grid,
                padding_mode='border',
                align_corners=False,
            )[:, 0]
            > 0.5
        )
        coverage = (expanded & mask).sum((-2, -1)) / mask.sum().clamp_min(1)
        candidates = (coverage >= 0.995).nonzero()
        index = int(candidates[0, 0]) if len(candidates) else int(coverage.argmax())
        n_coils = len(csm)
        channels = torch.view_as_real(csm[:, 0]).permute(0, 3, 1, 2).reshape(1, 2 * n_coils, *csm.shape[-2:])
        channels = functional.grid_sample(channels, grid[index : index + 1], padding_mode='border', align_corners=False)
        result = torch.view_as_complex(channels.reshape(n_coils, 2, height, width).permute(0, 2, 3, 1).contiguous())[
            :, None
        ]
        resized.append(result / result.norm(dim=0, keepdim=True).clamp_min(1e-12))
    return torch.stack(resized)


class DelicsFrameBatch(TypedDict):
    """Unbatched worker output; frames have dimensions time, coil, y, x."""

    frames: NotRequired[torch.Tensor]
    m0: torch.Tensor
    t1: torch.Tensor
    t2: torch.Tensor
    mask: torch.Tensor
    noise_std: torch.Tensor
    bias_field: torch.Tensor
    bias_strength: torch.Tensor


class DelicsFrameDataset(torch.utils.data.Dataset[DelicsFrameBatch]):
    """Load prepared frames and the original full-acquisition reference maps."""

    def __init__(
        self,
        reference: DelicsRadialDataset[Literal[True]],
        folder: Path,
        *,
        image_size: int,
        n_timepoints: int = 352,
        n_coils: int = 8,
        noise: tuple[float, float] = (0.002, 0.006),
    ) -> None:
        """Require a complete frame cache for the explicitly selected training slices.

        Parameters
        ----------
        reference
            Radial dataset supplying the training partition, valid slices and reference maps.
        folder
            Directory of prepared subject HDF5 caches.
        image_size
            Expected square in-plane reconstruction size.
        n_timepoints
            Number of initial RF pulses retained in the simulated acquisition.
        n_coils
            Number of virtual coils stored in the prepared cache.
        noise
            Uniform range within [0, 1] for complex k-space noise RMS after the cached signal scaling.
        """
        if image_size < 2:
            raise ValueError('Frame reconstruction size must be at least two for reflected shifts.')
        if n_timepoints < 1:
            raise ValueError('The frame prefix must contain at least one time point.')
        if not 0 <= noise[0] <= noise[1] <= 1:
            raise ValueError('Frame noise RMS bounds must be ordered and within [0, 1] in scaled signal units.')
        self.files = reference.files
        self.samples = reference.samples
        self.folder = folder
        self.n_timepoints = n_timepoints
        self.n_coils = n_coils
        self.noise = noise
        for file_index, (path, case) in enumerate(self.files):
            with h5py.File(path, 'r') as radial, h5py.File(self.cache_path(case), 'r') as cached:
                if not all(handle.attrs.get('complete', False) for handle in (radial, cached)):
                    raise ValueError(f'Incomplete radial or frame cache: {case}.')
                if radial.attrs['reference_file'] != cached.attrs['reference_file']:
                    raise ValueError(f'Frame and radial caches use different references: {case}.')
                reference_sha256 = radial.attrs.get('reference_sha256')
                if not reference_sha256 or reference_sha256 != cached.attrs.get('reference_sha256'):
                    raise ValueError(f'Frame and radial caches require matching fitted reference digests: {case}.')
                provenance = (radial.attrs['kspace_scale'], radial.attrs['source_file'])
                slab_scales = radial['slab_scale'][:] if 'slab_scale' in radial else None
                for file, slice_index in self.samples:
                    if file != file_index:
                        continue
                    key = f'z{slice_index:03d}'
                    if key not in cached:
                        raise ValueError(f'Missing frame cache for {case}, slice {slice_index}.')
                    group = cached[key]
                    if (group.attrs['signal_scale'], group.attrs['source_file']) != provenance:
                        raise ValueError(
                            f'Frame cache provenance differs from the radial cache: {case}, slice {slice_index}.'
                        )
                    if slab_scales is not None and not np.isclose(
                        group.attrs.get('slab_scale', np.nan), slab_scales[slice_index], atol=0.0
                    ):
                        raise ValueError(f'Frame and radial slab scales differ: {case}, slice {slice_index}.')
                    frames = group['frames']
                    if len(frames.shape) != 4 or frames.shape[0] < n_timepoints or frames.shape[1] != n_coils:
                        raise ValueError(f'Unexpected frame shape {frames.shape}: {case}, slice {slice_index}.')
                    if frames.shape[-2:] != (image_size, image_size):
                        raise ValueError(
                            f'Expected {image_size} x {image_size} frames: {case}, slice {slice_index}; '
                            f'got {frames.shape[-2:]}.'
                        )
                    for name, dtype in (
                        ('m0', np.complex64),
                        ('t1', np.float32),
                        ('t2', np.float32),
                        ('mask', np.bool_),
                    ):
                        if name not in group or group[name].shape != frames.shape[-2:]:
                            raise ValueError(f'Invalid {name} dimensions: {case}, slice {slice_index}.')
                        if group[name].dtype != np.dtype(dtype):
                            raise ValueError(
                                f'Invalid {name} dtype: {case}, slice {slice_index}; expected {np.dtype(dtype)}.'
                            )
                    if frames.dtype != np.dtype([('r', '<f2'), ('i', '<f2')]):
                        raise ValueError(f'Expected packed complex32 frames: {case}, slice {slice_index}.')

    def cache_path(self, case: str) -> Path:
        """Return the existing 352-frame cache path for this coil count."""
        return self.folder / f'{case}-t352-c{self.n_coils}.h5'

    def __len__(self) -> int:
        """Return the number of valid training slices."""
        return len(self.samples)

    def __getitem__(self, index: int) -> DelicsFrameBatch:
        """Read frames on CPU and draw fresh noise strength and a degree-four bias field."""
        file_index, slice_index = self.samples[index]
        _path, case = self.files[file_index]
        with h5py.File(self.cache_path(case), 'r') as handle:
            cache = handle[f'z{slice_index:03d}']
            packed = cache['frames'][: self.n_timepoints]
            frames = torch.view_as_complex(torch.from_numpy(packed.view(np.float16).reshape(*packed.shape, 2)))
            m0 = torch.from_numpy(cache['m0'][()])
            t1 = torch.from_numpy(cache['t1'][()])
            t2 = torch.from_numpy(cache['t2'][()])
            mask = torch.from_numpy(cache['mask'][()])
        seed = int(torch.randint(2**31, ()))
        coefficients = mr2.phantoms.random_b0_sh_coefficients(max_degree=4, sigma=1.0, seed=seed)
        field = mr2.phantoms.b0map_from_sh_coefficients(
            mr2.data.SpatialDimension(1, *mask.shape),
            mr2.data.SpatialDimension(0.0, 1.0, 1.0),
            coefficients,
        )[0].float()
        return {
            'frames': frames,
            'm0': m0,
            't1': t1,
            't2': t2,
            'mask': mask,
            'noise_std': self.noise[0] + (self.noise[1] - self.noise[0]) * torch.rand(()),
            'bias_field': field,
            'bias_strength': 0.3 * torch.rand(()),
        }


@dataclass
class _Transform:
    """One shared spatial transform for all coil frames and target maps."""

    y: torch.Tensor
    x: torch.Tensor
    grid: torch.Tensor | None


def _draw_transform(shape: tuple[int, int], device: torch.device) -> _Transform:
    """Draw a left-right flip, integer translations and occasional mild affine transform."""
    height, width = shape
    shift_y, shift_x = torch.randint(-10, 11, (2,)).tolist()
    y = torch.arange(height, device=device) - shift_y
    x = torch.arange(width, device=device) - shift_x
    if torch.rand(()) < 0.5:
        x = width - 1 - x
    # Reflection without a validity mask; index gathering keeps integer shifts exact.
    y = y.remainder(2 * (height - 1))
    x = x.remainder(2 * (width - 1))
    y = torch.where(y >= height, 2 * (height - 1) - y, y)
    x = torch.where(x >= width, 2 * (width - 1) - x, x)
    grid = None
    if torch.rand(()) < 0.3:
        angle = (torch.rand(()) * 20 - 10) * torch.pi / 180
        scale = 0.95 + 0.15 * torch.rand(())
        translation = torch.rand(2) * 2 - 1
        theta = torch.tensor(
            [
                [angle.cos() / scale, -angle.sin() / scale, 2 * translation[0] / width],
                [angle.sin() / scale, angle.cos() / scale, 2 * translation[1] / height],
            ],
            device=device,
        )
        grid = functional.affine_grid(theta[None], [1, 1, height, width], align_corners=False)
    return _Transform(y, x, grid)


def _warp(data: torch.Tensor, transform: _Transform, *, nearest: bool = False) -> torch.Tensor:
    """Apply the same reflection-padded geometry to a stack of real or complex images."""
    data = data.index_select(-2, transform.y).index_select(-1, transform.x)
    if transform.grid is None:
        return data
    is_complex = data.is_complex()
    if is_complex:
        n_images, n_channels, height, width = data.shape
        data = torch.view_as_real(data).permute(0, 1, 4, 2, 3).reshape(n_images, 2 * n_channels, height, width)
    data = functional.grid_sample(
        data,
        transform.grid.expand(len(data), -1, -1, -1),
        mode='nearest' if nearest else 'bilinear',
        padding_mode='reflection',
        align_corners=False,
    )
    if is_complex:
        data = torch.view_as_complex(
            data.reshape(n_images, n_channels, 2, height, width).permute(0, 1, 3, 4, 2).contiguous()
        )
    return data


class DelicsFramePreparation:
    """Build a subspace RHS without retaining time images or synthesizing signal k-space.

    The signal uses each frame's Toeplitz normal operator before subspace projection.
    Added noise is independent complex white k-space noise passed through the actual
    adjoint. Only fixed kernels, trajectory, basis and cuFINUFFT plans persist.
    """

    def __init__(self, nufft: mr2.operators.NonUniformFastFourierOp, basis: torch.Tensor) -> None:
        """Prepare the fixed trajectory and frame-normal kernels on the training device."""
        if basis.ndim != 2 or basis.device.type != 'cuda':
            raise ValueError('Full-frame preparation requires a two-dimensional CUDA subspace basis.')
        # Older plans retain every setpts input until destruction.
        try:
            installed = Version(version('cufinufft'))
        except PackageNotFoundError as error:
            raise RuntimeError("Install the DELICS extra with pip install '.[delics]'.") from error
        if installed < Version('2.5.1'):
            raise RuntimeError('DELICS frame preparation requires cuFINUFFT 2.5.1 or later.')
        self.nufft = nufft
        self.basis = basis
        # MR2 exposes the frame normal through its Gram operator; reuse its scaled kernel.
        gram = nufft.toeplitz()
        kernel = cast(torch.Tensor, gram._kernel)
        self.kernel = kernel.reshape(len(basis), *kernel.shape[-2:])
        self.omega = nufft._omega.contiguous()
        self.plans: dict[tuple[str, int, int], Any] = {}

    def close(self) -> None:
        """Destroy native plans while the CUDA context is still active."""
        if self.plans:
            torch.cuda.current_stream(self.basis.device).synchronize()
            self.plans.clear()

    @torch.no_grad()
    def noise_rhs(
        self,
        standard_deviation: torch.Tensor,
        n_coils: int,
        *,
        source: Literal['delics', 'brainweb'] = 'delics',
    ) -> torch.Tensor:
        """Project exact white k-space noise through a reusable type-one NUFFT plan."""
        import cufinufft  # type: ignore[import-untyped]

        n_timepoints, n_coefficients = self.basis.shape
        height, width = self.kernel.shape[-2] // 2, self.kernel.shape[-1] // 2
        batch_size = len(standard_deviation)
        n_transforms = batch_size * n_coils
        stream = torch.cuda.current_stream(self.basis.device)
        key = (source, n_transforms, stream.cuda_stream)
        if key not in self.plans:
            self.plans[key] = cufinufft.Plan(
                1,
                (height, width),
                n_transforms,
                eps=1e-6,
                isign=1,
                dtype='complex64',
                upsampfac=2.0,
                modeord=0,
                gpu_device_id=self.basis.device.index,
                gpu_stream=stream.cuda_stream,
                gpu_method=1,
                gpu_maxbatchsize=n_transforms,
            )
        plan = self.plans[key]
        noise = torch.randn(
            (n_timepoints, batch_size, n_coils, self.omega.shape[-1]),
            dtype=torch.complex64,
            device=self.basis.device,
        )
        # Complex randn already has unit total variance; do not divide by sqrt(2) again.
        noise.mul_(standard_deviation[None, :, None, None])
        noise = noise.reshape(n_timepoints, n_transforms, -1)
        rhs = torch.zeros(
            (n_coefficients, n_transforms, height, width), device=self.basis.device, dtype=torch.complex64
        )
        for start in range(0, n_timepoints, 16):
            end = min(start + 16, n_timepoints)
            images = torch.empty(
                (end - start, n_transforms, height, width), device=self.basis.device, dtype=torch.complex64
            )
            for time in range(start, end):
                plan.setpts(self.omega[time, 0], self.omega[time, 1])
                plan.execute(noise[time], out=images[time - start])
            rhs.add_(torch.einsum('tk,tcyx->kcyx', self.basis[start:end].conj() * self.nufft.scale, images))
            del images
        return rhs.reshape(n_coefficients, batch_size, n_coils, 1, height, width).movedim(1, 0).contiguous()

    @torch.no_grad()
    def __call__(self, batch: DelicsFrameBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Consume frames and return augmented targets plus the compressed subspace RHS."""
        frames = batch.pop('frames')
        batch_size, n_timepoints, n_coils, height, width = frames.shape
        if n_timepoints != len(self.basis) or frames.device != self.basis.device:
            raise ValueError('Frame prefix and device must match the signal-model basis.')
        if (height * 2, width * 2) != self.kernel.shape[-2:]:
            raise ValueError('Frame size must match the reconstruction matrix.')
        transforms = [_draw_transform((height, width), frames.device) for _ in range(batch_size)]
        targets = {
            'm0': batch['m0'].clone(),
            't1': batch['t1'].clone(),
            't2': batch['t2'].clone(),
            'mask': batch['mask'].clone(),
            'noise_std': batch['noise_std'],
        }
        multipliers = []
        for index, transform in enumerate(transforms):
            # M0 follows the same bilinear warp as the frames, including partially covered boundary pixels.
            m0 = _warp(batch['m0'][index][None, None], transform)[0, 0]
            t1, t2, mask = _warp(
                torch.stack((batch['t1'][index], batch['t2'][index], batch['mask'][index]))[None],
                transform,
                nearest=True,
            )[0]
            mask = mask.bool()
            field = batch['bias_field'][index]
            if mask.any():
                field = field - field[mask].mean()
                field = (field / field[mask].abs().max().clamp_min(1e-6)).clamp(-1, 1)
            else:
                field = torch.zeros_like(field)
            multiplier = 1 + batch['bias_strength'][index] * field
            multipliers.append(multiplier)
            targets['m0'][index] = m0 * multiplier
            targets['t1'][index], targets['t2'][index] = t1, t2
            targets['mask'][index] = mask
        rhs = torch.zeros(
            (len(self.basis[0]), batch_size * n_coils, height, width), device=frames.device, dtype=torch.complex64
        )
        # Bound workspaces to eight frames, without allocating a second full frame batch.
        for start in range(0, n_timepoints, 8):
            end = min(start + 8, n_timepoints)
            images = torch.empty(
                (end - start, batch_size, n_coils, height, width), device=frames.device, dtype=torch.complex64
            )
            for index, transform in enumerate(transforms):
                images[:, index] = _warp(frames[index, start:end].to(torch.complex64), transform) * multipliers[index]
            images = images.reshape(end - start, batch_size * n_coils, height, width)
            spectrum = torch.fft.fftn(images, s=self.kernel.shape[-2:], dim=(-2, -1))
            spectrum.mul_(self.kernel[start:end, None])
            torch.fft.ifftn(spectrum, dim=(-2, -1), out=spectrum)
            normal = spectrum[..., :height, :width]
            rhs.add_(torch.einsum('tk,tcyx->kcyx', self.basis[start:end].conj(), normal))
            del images, spectrum, normal
        del frames
        rhs = rhs.reshape(len(self.basis[0]), batch_size, n_coils, 1, height, width).movedim(1, 0).contiguous()
        if targets['noise_std'].any():
            rhs.add_(self.noise_rhs(targets['noise_std'], n_coils))
        return rhs, targets
