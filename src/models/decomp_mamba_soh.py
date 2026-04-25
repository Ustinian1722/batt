"""Main SOH forecaster with RevIN, shared backbone, and protocol adapter."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import nn

from src.models.backbones.baselines import build_trend_encoder
from src.models.decoder import MonotonicHorizonDecoder
from src.models.revin import RevIN


class ProtocolConditionedAdapter(nn.Module):
    """Residual bottleneck adapter modulated by a learned protocol embedding."""

    def __init__(
        self,
        latent_dim: int,
        num_protocols: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max(1, int(num_protocols)), int(embedding_dim))
        self.delta = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(embedding_dim, latent_dim),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor, protocol_id: torch.Tensor) -> Dict[str, torch.Tensor]:
        protocol_tokens = protocol_id.reshape(-1).long()
        protocol_embedding = self.embedding(protocol_tokens)
        delta = self.delta(torch.cat([latent, protocol_embedding], dim=-1))
        gate = self.gate(protocol_embedding)
        adapted = latent + gate * delta
        return {
            "adapted_latent": adapted,
            "protocol_embedding": protocol_embedding,
        }


class DecompMambaSOH(nn.Module):
    """Task-driven SOH forecaster for protocol few-shot adaptation."""

    def __init__(
        self,
        model_cfg,
        input_dim: int,
        lookback: int,
        horizons: Sequence[int],
        num_protocols: int,
    ) -> None:
        super().__init__()
        self.horizons = list(horizons)
        d_model = int(model_cfg.d_model)
        self.use_revin = bool(model_cfg.get("use_revin", True))
        self.revin = (
            RevIN(
                num_features=input_dim,
                eps=float(model_cfg.revin.eps),
                affine=bool(model_cfg.revin.affine),
            )
            if self.use_revin
            else None
        )
        self.backbone = build_trend_encoder(model_cfg=model_cfg, input_dim=input_dim, lookback=lookback)
        self.adapter = ProtocolConditionedAdapter(
            latent_dim=d_model,
            num_protocols=num_protocols,
            embedding_dim=int(model_cfg.adapter.embedding_dim),
            hidden_dim=int(model_cfg.adapter.hidden_dim),
            dropout=float(model_cfg.adapter.dropout),
        )
        self.decoder = MonotonicHorizonDecoder(
            input_dim=d_model,
            num_horizons=len(self.horizons),
            hidden_dim=int(model_cfg.decoder.hidden_dim),
            min_soh=float(model_cfg.decoder.min_soh),
            max_soh=float(model_cfg.decoder.max_soh),
        )
        surrogate_cfg = model_cfg.get("surrogate", {})
        self.use_surrogate = bool(surrogate_cfg.get("enabled", False))
        self.surrogate_head = (
            nn.Sequential(
                nn.Linear(d_model, int(surrogate_cfg.get("hidden_dim", d_model))),
                nn.GELU(),
                nn.Linear(int(surrogate_cfg.get("hidden_dim", d_model)), len(self.horizons)),
            )
            if self.use_surrogate
            else None
        )

    def forward(
        self,
        x_hist: torch.Tensor,
        y_last: torch.Tensor,
        protocol_id: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        revin_stats = None
        model_input = x_hist
        if self.revin is not None:
            model_input, revin_stats = self.revin.normalize(x_hist)
        backbone_latent = self.backbone(model_input)
        adapted = self.adapter(backbone_latent, protocol_id)
        decoded = self.decoder(adapted["adapted_latent"], y_last)
        outputs = {
            **decoded,
            "backbone_latent": backbone_latent,
            "adapted_latent": adapted["adapted_latent"],
            "protocol_embedding": adapted["protocol_embedding"],
        }
        if revin_stats is not None:
            outputs["revin_mean"] = revin_stats["mean"]
            outputs["revin_std"] = revin_stats["std"]
        if self.surrogate_head is not None:
            outputs["surrogate"] = self.surrogate_head(adapted["adapted_latent"])
        return outputs
