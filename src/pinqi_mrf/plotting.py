"""Validation plotting helpers for PINQI-MRF."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from scipy import ndimage

T1_DISPLAY_RANGE = (0.0, 2.0)
T2_DISPLAY_RANGE = (0.0, 0.200)


def head_mask(m0: torch.Tensor) -> torch.Tensor:
    """Return display-only head support from reference M0, retaining skull."""
    magnitude = np.nan_to_num(m0.squeeze().abs().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
    smooth = ndimage.gaussian_filter(magnitude, sigma=1.0)
    mask = ndimage.binary_opening(smooth > 0.05 * np.quantile(smooth, 0.99), iterations=2)
    mask = ndimage.binary_closing(mask, iterations=2)
    components, _ = ndimage.label(mask)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    if not sizes.any():
        return torch.zeros_like(m0, dtype=torch.bool)
    mask = ndimage.binary_fill_holes(components == sizes.argmax())
    return torch.from_numpy(ndimage.binary_dilation(mask, iterations=1)).reshape(m0.shape)


def plot_relaxation_time(
    target: torch.Tensor,
    baseline: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    axes: Sequence[plt.Axes] | np.ndarray,
    label: str,
    vmax: float | None = None,
    vmin: float = 0.0,
    cmap: str | Colormap = 'viridis',
) -> None:
    """Plot target, baseline, prediction, and error for one relaxation-time map."""
    target = target.squeeze().detach().cpu().clone()
    baseline = baseline.squeeze().detach().cpu().clone()
    pred = pred.squeeze().detach().cpu().clone()
    mask = mask.squeeze().detach().bool().cpu()
    target[~mask] = torch.nan
    baseline[~mask] = torch.nan
    pred[~mask] = torch.nan
    difference = pred - target
    if vmax is None:
        vmax = float(np.nanpercentile(target.numpy(), 99))

    for ax, image, title in zip(axes[:3], (target, baseline, pred), ('Reference', 'Baseline', 'PINQI'), strict=True):
        im = ax.imshow(image, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)

    diff_vmax = 0.1 * vmax
    im3 = axes[3].imshow(difference, cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax)
    axes[3].set_title('PINQI - reference')
    axes[3].axis('off')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label=r'$\Delta$ [s]')


def plot_m0(
    target: torch.Tensor,
    baseline: torch.Tensor,
    pred: torch.Tensor,
    mask: torch.Tensor,
    axes: Sequence[plt.Axes] | np.ndarray,
) -> None:
    """Plot M0 magnitude target, baseline, prediction, and error."""
    target_plot = target.squeeze().detach().cpu().abs()
    baseline_plot = baseline.squeeze().detach().cpu().abs()
    pred_plot = pred.squeeze().detach().cpu().abs()
    mask = mask.squeeze().detach().bool().cpu()
    difference = pred_plot - target_plot
    vmax = float(np.nanpercentile(target_plot[mask].numpy(), 99)) if mask.any() else 1.0
    diff_vmax = 0.1 * vmax

    target_plot[~mask] = torch.nan
    baseline_plot[~mask] = torch.nan
    pred_plot[~mask] = torch.nan
    difference[~mask] = torch.nan

    for ax, image, title in zip(
        axes[:3], (target_plot, baseline_plot, pred_plot), ('Reference', 'Baseline', 'PINQI'), strict=True
    ):
        im = ax.imshow(image, vmin=0.0, vmax=vmax, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r'$|M_0|$')

    im3 = axes[3].imshow(difference, cmap='RdBu_r', vmin=-diff_vmax, vmax=diff_vmax)
    axes[3].set_title('PINQI - reference')
    axes[3].axis('off')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04, label=r'$\Delta$')


def make_relaxation_time_figure(
    target: torch.Tensor,
    baseline: torch.Tensor,
    prediction: torch.Tensor,
    mask: torch.Tensor,
    label: str,
    value_range: tuple[float, float],
    colormap: Colormap,
    epoch: int,
) -> Figure:
    """Create a multi-sample relaxation-time comparison figure."""
    samples = len(mask)
    vmin, vmax = value_range
    fig, axes = plt.subplots(4, samples, figsize=(4 * samples, 16), squeeze=False)
    for sample in range(samples):
        plot_relaxation_time(
            target[sample],
            baseline[sample],
            prediction[sample],
            mask[sample],
            axes[:, sample],
            label,
            vmin=vmin,
            vmax=vmax,
            cmap=colormap,
        )
    fig.suptitle(f'{label} Epoch {epoch}')
    return fig


def make_m0_figure(
    target: torch.Tensor,
    baseline: torch.Tensor,
    prediction: torch.Tensor,
    mask: torch.Tensor,
    epoch: int,
) -> Figure:
    """Create a multi-sample M0 magnitude comparison figure."""
    samples = len(mask)
    fig, axes = plt.subplots(4, samples, figsize=(4 * samples, 16), squeeze=False)
    for sample in range(samples):
        plot_m0(target[sample], baseline[sample], prediction[sample], mask[sample], axes[:, sample])
    fig.suptitle(f'|M0| Epoch {epoch}')
    return fig
