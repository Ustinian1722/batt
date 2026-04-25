"""Forecasting losses for DecompMamba-SOH."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import torch
from torch import nn
from torch.nn import functional as F


def weighted_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    delta: float,
) -> torch.Tensor:
    """Horizon-weighted Huber loss."""
    loss = F.huber_loss(prediction, target, reduction="none", delta=delta)
    return (loss * weights.view(1, -1)).mean()


def smoothness_loss(prediction: torch.Tensor) -> torch.Tensor:
    """Second-order total variation on the predicted future trajectory."""
    if prediction.shape[-1] < 3:
        return prediction.new_tensor(0.0)
    first_diff = prediction[:, 1:] - prediction[:, :-1]
    second_diff = first_diff[:, 1:] - first_diff[:, :-1]
    return second_diff.abs().mean()


def range_penalty(prediction: torch.Tensor, min_value: float = 0.0, max_value: float = 1.0) -> torch.Tensor:
    """Quadratic penalty outside a valid SOH range."""
    over = torch.relu(prediction - max_value)
    under = torch.relu(min_value - prediction)
    return (over.square() + under.square()).mean()


@dataclass
class LossConfig:
    """Scalar hyperparameters for the supervised objective."""

    huber_delta: float
    horizon_weights: Sequence[float]
    lambda_smooth: float
    lambda_range: float


class SOHLossComputer(nn.Module):
    """Compose the point forecasting objective from reusable components."""

    def __init__(self, cfg: LossConfig, min_soh: float = 0.0, max_soh: float = 1.0) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("horizon_weights", torch.tensor(cfg.horizon_weights, dtype=torch.float32))
        self.min_soh = min_soh
        self.max_soh = max_soh

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        weights = self.horizon_weights.to(prediction.device)
        pred_loss = weighted_huber_loss(prediction, target, weights, delta=self.cfg.huber_delta)
        smooth_loss = smoothness_loss(prediction)
        valid_loss = range_penalty(prediction, min_value=self.min_soh, max_value=self.max_soh)
        total = pred_loss + self.cfg.lambda_smooth * smooth_loss + self.cfg.lambda_range * valid_loss
        return {
            "loss": total,
            "loss_pred": pred_loss,
            "loss_smooth": smooth_loss,
            "loss_range": valid_loss,
        }

