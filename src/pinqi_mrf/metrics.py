"""Validation metrics for PINQI-MRF."""

from dataclasses import dataclass

import mr2
import torch


@dataclass(frozen=True)
class MapMetrics:
    """Validation metrics for one predicted relaxation-time map."""

    mae: torch.Tensor
    nrmse: torch.Tensor
    rmse: torch.Tensor
    ssim: torch.Tensor
    ssim_plotrange: torch.Tensor
    hfen: torch.Tensor

    def export_scores(self) -> dict[str, float]:
        """Return per-slice summary scores."""
        return {
            'ssim': float(self.ssim),
            'hfen': float(self.hfen),
            'mae_ms': 1000 * float(self.mae),
        }


def parameter_mask(
    mask: torch.Tensor,
    target_t1: torch.Tensor,
    target_t2: torch.Tensor,
    target_m0: torch.Tensor,
) -> torch.Tensor:
    """Keep finite tissue above ten percent of its per-slice reference M0 P99."""
    magnitude = target_m0.abs()
    thresholds = torch.stack(
        [
            0.1 * torch.quantile(values[valid], 0.99) if valid.any() else values.new_tensor(0.0)
            for values, valid in zip(magnitude, mask & torch.isfinite(magnitude), strict=True)
        ]
    ).detach()
    thresholds = thresholds.reshape(-1, *([1] * (mask.ndim - 1)))
    return (
        mask
        & torch.isfinite(target_t1)
        & torch.isfinite(target_t2)
        & torch.isfinite(magnitude)
        & (magnitude > thresholds)
    )


def hfen(prediction: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Return mean HFEN with the MRpro 15x15, sigma-1.5 LoG definition."""
    if min(reference.shape[-2:]) < 15:
        return reference.new_full((), float('nan'))
    axis = torch.arange(-7, 8, dtype=torch.float64, device=reference.device)
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    radius_squared = x.square() + y.square()
    sigma = 1.5
    kernel = (
        ((radius_squared - 2 * sigma**2) / sigma**4)
        * torch.exp(-radius_squared / (2 * sigma**2))
        / (2 * torch.pi * sigma**2)
    )
    kernel = (kernel - kernel.mean())[None, None]
    valid = torch.nn.functional.conv2d(mask[:, None].double(), torch.ones_like(kernel)) == 225
    predicted_edges = torch.nn.functional.conv2d(prediction[:, None].double(), kernel)
    reference_edges = torch.nn.functional.conv2d(reference[:, None].double(), kernel)
    error = torch.where(valid, predicted_edges - reference_edges, 0.0).flatten(1).norm(dim=1)
    norm = torch.where(valid, reference_edges, 0.0).flatten(1).norm(dim=1).clamp_min(1e-8)
    return (error / norm).mean().to(reference.dtype)


def evaluate_map(
    prediction: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor,
    display_range: tuple[float, float],
    *,
    clip_to_target_range: bool = False,
) -> MapMetrics:
    """Evaluate one relaxation-time map against a reference inside ``mask``."""
    target_map = reference.squeeze(1, 2) if reference.ndim == 5 else reference
    prediction_map = prediction.squeeze(1, 2) if prediction.ndim == 5 else prediction
    target_min = target_map.masked_fill(~mask, torch.inf).flatten(start_dim=1).amin(dim=1)[:, None, None]
    target_max = target_map.masked_fill(~mask, -torch.inf).flatten(start_dim=1).amax(dim=1)[:, None, None]
    if clip_to_target_range:
        prediction_map = prediction_map.clamp(min=target_min, max=target_max)

    mask_ssim = mask[:, None]
    target_plot = torch.where(mask_ssim, target_map.clamp(*display_range)[:, None], 0.0)
    prediction_plot = torch.where(mask_ssim, prediction_map.clamp(*display_range)[:, None], 0.0)
    plot_data_range = torch.tensor(display_range[1] - display_range[0], dtype=target_map.dtype, device=mask.device)
    (ssim_plotrange,) = mr2.operators.functionals.SSIM(
        target_plot, mask_ssim, data_range=plot_data_range, reduction='volume'
    )(prediction_plot)

    target_masked_vol = torch.where(mask_ssim, target_map[:, None], 0.0)
    prediction_masked_vol = torch.where(mask_ssim, prediction_map[:, None], 0.0)
    target_data_range = (target_max - target_min).clamp_min(torch.finfo(target_map.dtype).eps)[:, None]
    (ssim,) = mr2.operators.functionals.SSIM(
        target_masked_vol, mask_ssim, data_range=target_data_range, reduction='volume'
    )(prediction_masked_vol)

    difference = torch.where(mask, prediction_map - target_map, 0.0).flatten(1)
    counts = mask.flatten(1).sum(1)
    scored = counts > 0
    reference_norm = torch.where(mask, target_map, 0.0).flatten(1).norm(dim=1).clamp_min(1e-8)
    return MapMetrics(
        mae=(difference.abs().sum(1)[scored] / counts[scored]).mean(),
        nrmse=(difference.norm(dim=1)[scored] / reference_norm[scored]).mean(),
        rmse=torch.sqrt(torch.nn.functional.mse_loss(prediction_map[mask], target_map[mask])),
        ssim=ssim[scored].mean(),
        ssim_plotrange=ssim_plotrange[scored].mean(),
        hfen=hfen(prediction_map[scored], target_map[scored], mask[scored]),
    )
