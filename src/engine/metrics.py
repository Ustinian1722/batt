"""Forecasting metrics for point prediction and trajectory quality."""

from __future__ import annotations

from typing import Dict

import torch


def point_metrics(preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
    error = preds - targets
    mae = error.abs().mean(dim=0)
    rmse = torch.sqrt((error.square()).mean(dim=0))
    mape = (error.abs() / targets.abs().clamp_min(1.0e-6)).mean(dim=0)
    target_mean = targets.mean(dim=0, keepdim=True)
    ss_res = error.square().sum(dim=0)
    ss_tot = ((targets - target_mean) ** 2).sum(dim=0).clamp_min(1.0e-6)
    r2 = 1.0 - ss_res / ss_tot
    return {
        "mae_mean": mae.mean(),
        "rmse_mean": rmse.mean(),
        "mape_mean": mape.mean(),
        "r2_mean": r2.mean(),
        **{f"mae_h{i}": value for i, value in enumerate(mae)},
        **{f"rmse_h{i}": value for i, value in enumerate(rmse)},
        **{f"mape_h{i}": value for i, value in enumerate(mape)},
        **{f"r2_h{i}": value for i, value in enumerate(r2)},
    }


def monotonic_violation_rate(preds: torch.Tensor) -> torch.Tensor:
    if preds.shape[-1] < 2:
        return preds.new_tensor(0.0)
    violations = preds[:, 1:] > preds[:, :-1]
    return violations.float().mean()


def eol_crossing_error(preds: torch.Tensor, targets: torch.Tensor, threshold: float = 0.8) -> torch.Tensor:
    def first_crossing(x: torch.Tensor) -> torch.Tensor:
        crossed = x <= threshold
        any_cross = crossed.any(dim=1)
        first_idx = crossed.float().argmax(dim=1)
        return torch.where(any_cross, first_idx.float(), torch.full_like(first_idx.float(), float(x.shape[1])))

    pred_idx = first_crossing(preds)
    target_idx = first_crossing(targets)
    return (pred_idx - target_idx).abs().mean()

