"""Lightweight Mamba-style sequence encoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MambaBlock(nn.Module):
    """A compact selective-scan inspired residual block."""

    def __init__(self, d_model: int, expand_ratio: int = 2, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        hidden_dim = d_model * expand_ratio
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, hidden_dim * 2)
        self.depthwise = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            groups=hidden_dim,
            padding=0,
        )
        self.out_proj = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        value, gate = self.in_proj(x).chunk(2, dim=-1)
        value = value.transpose(1, 2)
        value = F.pad(value, (self.kernel_size - 1, 0), mode="replicate")
        value = self.depthwise(value).transpose(1, 2)
        x = F.silu(value) * torch.sigmoid(gate)
        x = self.out_proj(x)
        return residual + self.dropout(x)


class MambaEncoder(nn.Module):
    """Sequence encoder using stacked lightweight Mamba blocks."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layers: int,
        dropout: float = 0.1,
        pool: str = "mean",
        expand_ratio: int = 2,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.pool = pool
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [
                MambaBlock(
                    d_model=d_model,
                    expand_ratio=expand_ratio,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if self.pool == "last":
            return x[:, -1]
        return x.mean(dim=1)

