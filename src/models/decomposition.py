"""Causal decomposition modules for slow trend and fast residual dynamics."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F


class CausalMovingAverage(nn.Module):
    """Depthwise causal moving average with fixed uniform kernels."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        weight = torch.ones(channels, 1, kernel_size, dtype=torch.float32) / float(kernel_size)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        padded = F.pad(x_t, (self.kernel_size - 1, 0), mode="replicate")
        smoothed = F.conv1d(padded, self.weight, groups=self.channels)
        return smoothed.transpose(1, 2)


class MultiScaleCausalDecomposition(nn.Module):
    """Learned mixture of multiple causal smoothers."""

    def __init__(
        self,
        input_dim: int,
        kernel_sizes: Sequence[int],
        init_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.smoothers = nn.ModuleList([CausalMovingAverage(input_dim, kernel) for kernel in kernel_sizes])
        initial = torch.tensor(init_weights or [1.0 / len(kernel_sizes)] * len(kernel_sizes), dtype=torch.float32)
        self.logits = nn.Parameter(initial.log())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = torch.softmax(self.logits, dim=0)
        trend = 0.0
        for weight, smoother in zip(weights, self.smoothers):
            trend = trend + weight * smoother(x)
        residual = x - trend
        return trend, residual

