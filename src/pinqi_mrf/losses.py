"""Loss functions for PINQI-MRF training."""

from collections.abc import Sequence

import mr2
import torch


@torch.compile
def charbonnier_loss(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    mask: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Compute masked Charbonnier loss for a sequence of maps."""
    loss = torch.tensor(0.0)
    mask = mask[:, None, None]
    for prediction, target in zip(predictions, targets, strict=True):
        difference = prediction[mask] - target[mask]
        loss = loss + torch.sqrt(difference.abs().square() + eps**2).mean()
    return loss


def ssim_window_shape(mask: torch.Tensor) -> tuple[int, ...] | None:
    """Return MR2's window shape, or None if the image is too small."""
    spatial = mask.shape[-3:]
    return None if any(size < 7 and size != 1 for size in spatial) else tuple(1 if size == 1 else 7 for size in spatial)


def has_ssim_window(mask: torch.Tensor) -> torch.Tensor:
    """Return whether each volume has at least one full SSIM window inside its mask."""
    window = ssim_window_shape(mask)
    if window is None:
        return mask.new_zeros(mask.shape[:-3], dtype=torch.bool)
    pooled = torch.nn.functional.avg_pool3d(mask.reshape(-1, 1, *mask.shape[-3:]).float(), window, stride=1)
    return (pooled == 1).flatten(1).any(1).reshape(mask.shape[:-3])


@torch.compile
def ssim_loss(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    mask: torch.Tensor,
    clamp: tuple[float, float] = (-3.0, 3.0),
) -> torch.Tensor:
    """Compute masked SSIM loss for a sequence of normalized maps."""
    lower, upper = clamp
    loss = torch.tensor(0.0)
    mask = mask[:, None, None]
    if ssim_window_shape(mask) is None:
        return sum((p.flatten()[:0].sum() for p in predictions), start=loss)
    valid = has_ssim_window(mask)
    for prediction, target in zip(predictions, targets, strict=True):
        prediction = torch.where(mask, prediction.clamp(lower, upper), 0.0)
        target = torch.where(mask, target.clamp(lower, upper), 0.0)
        data_range = torch.tensor(upper - lower)
        (ssim,) = mr2.operators.functionals.SSIM(target, mask, data_range=data_range, reduction='volume')(prediction)
        loss = loss + torch.where(valid, 1 - ssim, 0.0).sum() / valid.sum().clamp_min(1)
    return loss
