"""Patch-based encoders for residual and trend branches."""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn

from src.models.backbones.mamba_encoder import MambaBlock


class PatchExtractor(nn.Module):
    """Turn a sequence into overlapping temporal patches."""

    def __init__(self, patch_len: int, stride: int) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        if seq_len < self.patch_len:
            raise ValueError("Sequence is shorter than patch length")
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        return patches.contiguous().reshape(batch, -1, self.patch_len * channels)


class PatchTransformerBackbone(nn.Module):
    """PatchTST-like encoder for long-horizon trend modeling."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layers: int,
        patch_len: int,
        stride: int,
        n_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        pool: str = "mean",
    ) -> None:
        super().__init__()
        self.pool = pool
        self.extractor = PatchExtractor(patch_len=patch_len, stride=stride)
        self.proj = nn.Linear(patch_len * input_dim, d_model)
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
        patches = self.extractor(x)
        tokens = self.norm(self.encoder(self.proj(patches)))
        if self.pool == "last":
            return tokens[:, -1]
        return tokens.mean(dim=1)


class ResidualPatchEncoder(nn.Module):
    """Local conv + shallow SSM residual branch."""

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        n_layers: int,
        patch_len: int,
        stride: int,
        conv_kernel_size: int = 3,
        dropout: float = 0.1,
        pool: str = "mean",
    ) -> None:
        super().__init__()
        self.pool = pool
        self.extractor = PatchExtractor(patch_len=patch_len, stride=stride)
        self.proj = nn.Linear(patch_len * input_dim, d_model)
        self.local_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel_size,
            groups=d_model,
            padding=conv_kernel_size // 2,
        )
        self.blocks = nn.ModuleList([MambaBlock(d_model=d_model, dropout=dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.proj(self.extractor(x))
        local = self.local_conv(tokens.transpose(1, 2)).transpose(1, 2)
        tokens = tokens + local
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        if self.pool == "last":
            return tokens[:, -1]
        return tokens.mean(dim=1)

