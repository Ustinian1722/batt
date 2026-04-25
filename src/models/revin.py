"""Reversible instance normalization for per-sample temporal normalization."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn


class RevIN(nn.Module):
    """Normalize each sample over time and optionally learn a feature-wise affine map."""

    def __init__(self, num_features: int, eps: float = 1.0e-5, affine: bool = True) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, self.num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

    def _stats(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(self.eps)
        return {"mean": mean, "std": std}

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        stats = self._stats(x)
        normalized = (x - stats["mean"]) / stats["std"]
        if self.affine:
            normalized = normalized * self.affine_weight + self.affine_bias
        return normalized, stats

    def denormalize(self, x: torch.Tensor, stats: Dict[str, torch.Tensor]) -> torch.Tensor:
        restored = x
        if self.affine:
            restored = (restored - self.affine_bias) / self.affine_weight.clamp_min(self.eps)
        return restored * stats["std"] + stats["mean"]
