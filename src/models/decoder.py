"""Monotonic multi-horizon SOH decoder."""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn
from torch.nn import functional as F


class MonotonicHorizonDecoder(nn.Module):
    """Predict positive damage increments and convert them into SOH trajectories."""

    def __init__(
        self,
        input_dim: int,
        num_horizons: int,
        hidden_dim: int = 128,
        min_soh: float = 0.0,
        max_soh: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_horizons = num_horizons
        self.min_soh = min_soh
        self.max_soh = max_soh
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_horizons),
        )

    def forward(self, fused_latent: torch.Tensor, y_last: torch.Tensor) -> Dict[str, torch.Tensor]:
        deltas = F.softplus(self.mlp(fused_latent))
        cumulative_damage = torch.cumsum(deltas, dim=-1)
        prediction = y_last - cumulative_damage
        prediction = prediction.clamp(min=self.min_soh, max=self.max_soh)
        return {
            "prediction": prediction,
            "damage_increments": deltas,
            "cumulative_damage": cumulative_damage,
        }

