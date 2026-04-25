"""Split conformal baseline for multi-horizon forecasting."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.uq.base import BaseConformalCalibrator


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> np.ndarray:
    """Finite-sample corrected conformal quantile."""
    n = scores.shape[0]
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(max(q_level, 0.0), 1.0)
    return np.quantile(scores, q_level, axis=0, method="higher")


class SplitConformalCalibrator(BaseConformalCalibrator):
    """Per-horizon split conformal intervals."""

    def __init__(self) -> None:
        self.scores: np.ndarray | None = None

    def fit(self, preds: np.ndarray, targets: np.ndarray) -> "SplitConformalCalibrator":
        self.scores = np.abs(np.asarray(preds) - np.asarray(targets))
        return self

    def predict_interval(self, preds: np.ndarray, alpha: float) -> Dict[str, np.ndarray]:
        if self.scores is None:
            raise RuntimeError("Calibrator must be fitted before prediction")
        preds = np.asarray(preds)
        quantiles = finite_sample_quantile(self.scores, alpha)
        return {
            "lower": preds - quantiles,
            "upper": preds + quantiles,
            "quantiles": np.broadcast_to(quantiles, preds.shape),
        }

