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


def has_ssim_window(mask: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Return whether each volume has at least one full SSIM window inside its mask."""
    spatial = mask.shape[-3:]
    window = tuple(1 if size == 1 else window_size for size in spatial)
    pooled = torch.nn.functional.avg_pool3d(mask.reshape(-1, 1, *spatial).float(), window, stride=1)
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
    valid = has_ssim_window(mask)
    for prediction, target in zip(predictions, targets, strict=True):
        prediction = torch.where(mask, prediction.clamp(lower, upper), 0.0)
        target = torch.where(mask, target.clamp(lower, upper), 0.0)
        data_range = torch.tensor(upper - lower)
        (ssim,) = mr2.operators.functionals.SSIM(target, mask, data_range=data_range, reduction='volume')(prediction)
        loss = loss + torch.where(valid, 1 - ssim, 0.0).sum() / valid.sum().clamp_min(1)
    return loss
