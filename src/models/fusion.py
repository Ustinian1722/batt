"""Fusion modules for trend, residual, and metadata latents."""

from __future__ import annotations

import torch
from torch import nn


class GatedFusion(nn.Module):
    """Fuse residual and metadata information before combining with trend."""

    def __init__(self, latent_dim: int, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, z_trend: torch.Tensor, z_residual: torch.Tensor, z_meta: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([z_residual, z_meta], dim=-1))
        z_env = gate * z_residual + (1.0 - gate) * z_meta
        return self.project(torch.cat([z_trend, z_env], dim=-1))

