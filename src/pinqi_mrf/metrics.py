"""Validation metrics for PINQI-MRF."""

import torch


def hfen(prediction: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return mean HFEN and its slice count with the MRpro 15x15, sigma-1.5 LoG definition."""
    if min(reference.shape[-2:]) < 15:
        return reference.new_full((), float('nan')), 0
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
    norm = torch.where(valid, reference_edges, 0.0).flatten(1).norm(dim=1)
    scored = norm > 1e-8
    scores = error[scored] / norm[scored]
    return scores.mean().to(reference.dtype), scores.numel()
