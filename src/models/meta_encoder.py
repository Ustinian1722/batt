"""Metadata encoder for numeric and categorical protocol attributes."""

from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn


class MetaEncoder(nn.Module):
    """Encode structured metadata into a dense latent representation."""

    def __init__(
        self,
        num_numeric: int,
        categorical_cardinalities: Sequence[int],
        output_dim: int,
        hidden_dim: int = 128,
        embedding_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, embedding_dim) for cardinality in categorical_cardinalities]
        )
        in_dim = num_numeric + len(categorical_cardinalities) * embedding_dim
        if in_dim == 0:
            self.encoder = None
            self.output_dim = output_dim
        else:
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            )
            self.output_dim = output_dim

    def forward(self, meta_num: torch.Tensor, meta_cat: torch.Tensor) -> torch.Tensor:
        parts = []
        if meta_num.numel() > 0:
            parts.append(meta_num)
        if meta_cat.numel() > 0:
            embedded = [embedding(meta_cat[:, idx]) for idx, embedding in enumerate(self.embeddings)]
            parts.append(torch.cat(embedded, dim=-1))
        if not parts:
            return meta_num.new_zeros((meta_num.shape[0], self.output_dim))
        x = torch.cat(parts, dim=-1)
        return self.encoder(x) if self.encoder is not None else x

