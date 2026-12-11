"""Load compressed DELICS frames and prepare augmented training inputs on CUDA."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

import h5py
import mr2
import numpy as np
import torch
import torch.nn.functional as functional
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
        n_timepoints: int = 352,
        n_coils: int = 8,
        noise: tuple[float, float] = (0.002, 0.006),
    ) -> None:
        """Initialize the prepared DELICS frame dataset."""
        self.files = reference.files
        self.samples = reference.samples
        self.folder = folder
        self.n_timepoints = n_timepoints
        self.n_coils = n_coils
        self.noise = noise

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
        with h5py.File(self.cache_path(case), 'r', locking=False) as handle:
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


@torch.no_grad()
def augment_delics_frames(sample: DelicsFrameBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Apply canonical DELICS geometric and bias-field augmentation to full coil frames."""
    frames = sample.pop('frames').to(torch.complex64)
    targets = {key: sample[key].clone() for key in ('m0', 't1', 't2', 'mask')}
    targets['noise_std'] = sample['noise_std']
    for index in range(len(frames)):
        transform = _draw_transform((frames.shape[-2], frames.shape[-1]), frames.device)
        m0 = _warp(sample['m0'][index][None, None], transform)[0, 0]
        maps = torch.stack((sample['t1'][index], sample['t2'][index], sample['mask'][index]))
        t1, t2, mask = _warp(maps[None], transform, nearest=True)[0].unbind()
        mask = mask.bool()
        field = sample['bias_field'][index]
        if mask.any():
            field = field - field[mask].mean()
            field = (field / field[mask].abs().max().clamp_min(1e-6)).clamp(-1, 1)
        else:
            field = torch.zeros_like(field)
        multiplier = 1 + sample['bias_strength'][index] * field
        targets['m0'][index] = m0 * multiplier
        targets['t1'][index], targets['t2'][index], targets['mask'][index] = t1, t2, mask
        for start in range(0, frames.shape[1], 32):
            chunk = slice(start, start + 32)
            frames[index, chunk] = _warp(frames[index, chunk], transform) * multiplier
    return frames, targets


class DelicsFramePreparation:
    """Build a subspace RHS without retaining time images or synthesizing signal k-space.

    The signal uses each frame's Toeplitz normal operator before subspace projection.
    Added noise is independent complex white k-space noise passed through the actual
    adjoint. Only fixed kernels, trajectory, basis and cuFINUFFT plans persist.
    """

    def __init__(
        self,
        nufft: mr2.operators.NonUniformFastFourierOp,
        basis: torch.Tensor,
        *,
        weight: torch.Tensor | None = None,
    ) -> None:
        """Prepare the fixed trajectory and frame-normal kernels on the training device."""
        self.nufft = nufft
        self.basis = basis
        # MR2 exposes the frame normal through its Gram operator; reuse its scaled kernel.
        gram = nufft.toeplitz(weight=weight)
        kernel = cast(torch.Tensor, gram._kernel)
        self.kernel = kernel.reshape(len(basis), *kernel.shape[-2:])
        omega = nufft._omega.contiguous()
        self.n_readout = int(omega.shape[-1])
        self.omega_x = omega[:, 0].reshape(-1).contiguous()
        self.omega_y = omega[:, 1].reshape(-1).contiguous()
        self.weighted_basis = (basis.conj() * nufft.scale.to(basis.device)).T.contiguous()
        self.sample_weight: torch.Tensor | None = (
            torch.broadcast_to(weight.squeeze().to(basis.device), (len(basis), self.n_readout)).contiguous()
            if weight is not None
            else None
        )
        self.plans: dict[tuple[int, int], Any] = {}

    def close(self) -> None:
        """Destroy native plans while the CUDA context is still active."""
        if self.plans:
            torch.cuda.current_stream(self.basis.device).synchronize()
            self.plans.clear()

    @torch.no_grad()
    def noise_rhs(self, standard_deviation: torch.Tensor, n_coils: int) -> torch.Tensor:
        """Project exact white k-space noise through a reusable type-one NUFFT plan."""
        import cufinufft  # type: ignore[import-untyped]

        n_timepoints, n_coefficients = self.basis.shape
        height, width = self.kernel.shape[-2] // 2, self.kernel.shape[-1] // 2
        batch_size = len(standard_deviation)
        n_transforms = n_coefficients * batch_size * n_coils
        stream = torch.cuda.current_stream(self.basis.device)
        key = (n_transforms, stream.cuda_stream)
        if key not in self.plans:
            plan = cufinufft.Plan(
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
            plan.setpts(self.omega_x, self.omega_y)
            self.plans[key] = plan
        plan = self.plans[key]
        noise = torch.randn(
            (n_timepoints, batch_size, n_coils, self.n_readout),
            dtype=torch.complex64,
            device=self.basis.device,
        )
        # Complex randn already has unit total variance; do not divide by sqrt(2) again.
        noise.mul_(standard_deviation[None, :, None, None])
        if self.sample_weight is not None:
            noise.mul_(self.sample_weight[:, None, None, :])
        weighted = (self.weighted_basis[:, None, None, :, None] * noise.permute(1, 2, 0, 3)[None]).reshape(
            n_transforms, -1
        )
        out = torch.empty((n_transforms, height, width), device=self.basis.device, dtype=torch.complex64)
        plan.execute(weighted, out=out)
        return out.reshape(n_coefficients, batch_size, n_coils, 1, height, width).movedim(1, 0).contiguous()

    @torch.no_grad()
    def __call__(
        self,
        batch: DelicsFrameBatch,
        *,
        augment: bool = True,
        return_projection: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Consume frames and return targets plus the compressed subspace RHS."""
        frames = batch.pop('frames')
        batch_size, n_timepoints, n_coils, height, width = frames.shape
        targets = {
            'm0': batch['m0'].clone() if augment else batch['m0'],
            't1': batch['t1'].clone() if augment else batch['t1'],
            't2': batch['t2'].clone() if augment else batch['t2'],
            'mask': batch['mask'].clone() if augment else batch['mask'],
            'noise_std': batch['noise_std'],
        }
        transforms: list[_Transform] = []
        multipliers: list[torch.Tensor] = []
        if augment:
            transforms = [_draw_transform((height, width), frames.device) for _ in range(batch_size)]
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
        n_coefficients = len(self.basis[0])
        shape = (n_coefficients, batch_size * n_coils, height, width)
        rhs = torch.zeros(shape, device=frames.device, dtype=torch.complex64)
        projection = torch.zeros(shape, device=frames.device, dtype=torch.complex64) if return_projection else None
        # Bound workspaces to eight frames, without allocating a second full frame batch.
        for start in range(0, n_timepoints, 8):
            end = min(start + 8, n_timepoints)
            if augment:
                images = torch.empty(
                    (end - start, batch_size, n_coils, height, width), device=frames.device, dtype=torch.complex64
                )
                for index, transform in enumerate(transforms):
                    warped = _warp(frames[index, start:end].to(torch.complex64), transform)
                    images[:, index] = warped * multipliers[index]
            else:
                images = frames[:, start:end].movedim(0, 1).to(torch.complex64)
            images = images.reshape(end - start, batch_size * n_coils, height, width)
            if projection is not None:
                projection.add_(torch.einsum('tk,tcyx->kcyx', self.basis[start:end].conj(), images))
            spectrum = torch.fft.fftn(images, s=self.kernel.shape[-2:], dim=(-2, -1))
            spectrum.mul_(self.kernel[start:end, None])
            torch.fft.ifftn(spectrum, dim=(-2, -1), out=spectrum)
            normal = spectrum[..., :height, :width]
            rhs.add_(torch.einsum('tk,tcyx->kcyx', self.basis[start:end].conj(), normal))
            del images, spectrum, normal
        del frames
        rhs = rhs.reshape(n_coefficients, batch_size, n_coils, 1, height, width).movedim(1, 0).contiguous()
        if projection is not None:
            targets['projection'] = (
                projection.reshape(n_coefficients, batch_size, n_coils, 1, height, width).movedim(1, 0).contiguous()
            )
        if targets['noise_std'].any():
            rhs.add_(self.noise_rhs(targets['noise_std'], n_coils))
        return rhs, targets
