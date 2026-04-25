"""Configurable trend backbones for ablations."""

from __future__ import annotations

import torch
from torch import nn

from src.models.backbones.mamba_encoder import MambaEncoder
from src.models.backbones.patch_encoder import PatchTransformerBackbone


class ITransformerLikeEncoder(nn.Module):
    """A simple iTransformer-style encoder using variates as tokens."""

    def __init__(
        self,
        input_dim: int,
        lookback: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        pool: str = "mean",
    ) -> None:
        super().__init__()
        self.pool = pool
        self.proj = nn.Linear(lookback, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(x.transpose(1, 2))
        tokens = self.norm(self.encoder(tokens))
        if self.pool == "last":
            return tokens[:, -1]
        return tokens.mean(dim=1)


def build_trend_encoder(model_cfg, input_dim: int, lookback: int) -> nn.Module:
    """Factory for trend backbones."""
    backbone = str(model_cfg.backbone)
    if backbone == "mamba":
        return MambaEncoder(
            input_dim=input_dim,
            d_model=int(model_cfg.d_model),
            n_layers=int(model_cfg.trend_blocks),
            dropout=float(model_cfg.dropout),
            pool=str(model_cfg.trend.pool),
            expand_ratio=int(model_cfg.trend.expand_ratio),
            kernel_size=int(model_cfg.trend.state_kernel_size),
        )
    if backbone == "patchtst":
        return PatchTransformerBackbone(
            input_dim=input_dim,
            d_model=int(model_cfg.d_model),
            n_layers=int(model_cfg.trend_blocks),
            patch_len=int(model_cfg.trend.patch_len),
            stride=int(model_cfg.trend.stride),
            n_heads=int(model_cfg.trend.n_heads),
            ff_dim=int(model_cfg.trend.ff_dim),
            dropout=float(model_cfg.dropout),
            pool=str(model_cfg.trend.pool),
        )
    if backbone == "itransformer":
        return ITransformerLikeEncoder(
            input_dim=input_dim,
            lookback=lookback,
            d_model=int(model_cfg.d_model),
            n_layers=int(model_cfg.trend_blocks),
            n_heads=int(model_cfg.trend.n_heads),
            ff_dim=int(model_cfg.trend.ff_dim),
            dropout=float(model_cfg.dropout),
            pool=str(model_cfg.trend.pool),
        )
    raise ValueError(f"Unsupported backbone: {backbone}")

