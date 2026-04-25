"""Maximum mean discrepancy loss for invariant trend alignment."""

from __future__ import annotations

from typing import Iterable, Sequence

import torch


def _pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_norm = (x ** 2).sum(dim=1, keepdim=True)
    y_norm = (y ** 2).sum(dim=1, keepdim=True)
    return x_norm + y_norm.transpose(0, 1) - 2.0 * x @ y.transpose(0, 1)


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, bandwidth: float, multipliers: Sequence[float]) -> torch.Tensor:
    sq_dists = _pairwise_sq_dists(x, y).clamp_min(0.0)
    kernels = [torch.exp(-sq_dists / (2.0 * (bandwidth * multiplier) ** 2)) for multiplier in multipliers]
    return sum(kernels) / float(len(kernels))


def maximum_mean_discrepancy(
    x: torch.Tensor,
    y: torch.Tensor,
    kernel_multipliers: Sequence[float] = (0.5, 1.0, 2.0, 4.0),
    bandwidth: float | None = None,
) -> torch.Tensor:
    """Compute multi-kernel MMD between two batches."""
    if x.size(0) < 2 or y.size(0) < 2:
        return x.new_tensor(0.0)
    if bandwidth is None:
        combined = torch.cat([x, y], dim=0)
        sq_dists = _pairwise_sq_dists(combined, combined)
        bandwidth = torch.sqrt(torch.median(sq_dists[sq_dists > 0])).item()
        bandwidth = max(bandwidth, 1.0e-3)
    k_xx = _rbf_kernel(x, x, bandwidth, kernel_multipliers)
    k_yy = _rbf_kernel(y, y, bandwidth, kernel_multipliers)
    k_xy = _rbf_kernel(x, y, bandwidth, kernel_multipliers)
    return k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()

