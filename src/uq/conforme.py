"""Conditional conformal baseline inspired by ConForME."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.uq.base import BaseConformalCalibrator
from src.uq.split_conformal import finite_sample_quantile


class ConForMECalibrator(BaseConformalCalibrator):
    """Scale-normalized conformal baseline for horizon-dependent uncertainty."""

    def __init__(self, eps: float = 1.0e-6) -> None:
        self.eps = eps
        self.scaled_scores: np.ndarray | None = None

    def _scale(self, preds: np.ndarray) -> np.ndarray:
        dynamic_scale = np.std(preds, axis=1, keepdims=True)
        return np.maximum(dynamic_scale, self.eps)

    def fit(self, preds: np.ndarray, targets: np.ndarray) -> "ConForMECalibrator":
        preds = np.asarray(preds)
        targets = np.asarray(targets)
        scale = self._scale(preds)
        self.scaled_scores = np.abs(preds - targets) / scale
        return self

    def predict_interval(self, preds: np.ndarray, alpha: float) -> Dict[str, np.ndarray]:
        if self.scaled_scores is None:
            raise RuntimeError("Calibrator must be fitted before prediction")
        preds = np.asarray(preds)
        scale = self._scale(preds)
        quantiles = finite_sample_quantile(self.scaled_scores, alpha)
        widths = scale * quantiles
        return {
            "lower": preds - widths,
            "upper": preds + widths,
            "quantiles": np.broadcast_to(quantiles, preds.shape),
        }

