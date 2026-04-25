"""Copula-style multi-horizon conformal intervals."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.special import erf, erfinv

from src.uq.base import BaseConformalCalibrator


def _norm_ppf(u: np.ndarray) -> np.ndarray:
    clipped = np.clip(u, 1.0e-6, 1.0 - 1.0e-6)
    return np.sqrt(2.0) * erfinv(2.0 * clipped - 1.0)


class CopulaCPTSCalibrator(BaseConformalCalibrator):
    """Gaussian-copula approximation for joint multi-horizon intervals."""

    def __init__(self, num_simulations: int = 5000, random_state: int = 42) -> None:
        self.num_simulations = num_simulations
        self.random_state = random_state
        self.abs_residuals: np.ndarray | None = None
        self.corr: np.ndarray | None = None

    def fit(self, preds: np.ndarray, targets: np.ndarray) -> "CopulaCPTSCalibrator":
        residuals = np.asarray(targets) - np.asarray(preds)
        self.abs_residuals = np.abs(residuals)
        n_samples, n_horizons = residuals.shape
        ranks = np.argsort(np.argsort(self.abs_residuals, axis=0), axis=0) + 1
        uniforms = ranks / float(n_samples + 1)
        gaussianized = _norm_ppf(uniforms)
        self.corr = np.corrcoef(gaussianized, rowvar=False)
        self.corr = np.nan_to_num(self.corr, nan=0.0)
        self.corr += np.eye(n_horizons) * 1.0e-4
        return self

    def _joint_level(self, alpha: float) -> float:
        if self.corr is None:
            raise RuntimeError("Calibrator must be fitted before prediction")
        rng = np.random.default_rng(self.random_state)
        z = rng.multivariate_normal(
            mean=np.zeros(self.corr.shape[0], dtype=np.float64),
            cov=self.corr,
            size=self.num_simulations,
        )
        uniforms = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
        max_u = uniforms.max(axis=1)
        return float(np.quantile(max_u, 1.0 - alpha))

    def predict_interval(self, preds: np.ndarray, alpha: float) -> Dict[str, np.ndarray]:
        if self.abs_residuals is None:
            raise RuntimeError("Calibrator must be fitted before prediction")
        preds = np.asarray(preds)
        joint_level = self._joint_level(alpha)
        quantiles = np.quantile(self.abs_residuals, joint_level, axis=0, method="higher")
        return {
            "lower": preds - quantiles,
            "upper": preds + quantiles,
            "quantiles": np.broadcast_to(quantiles, preds.shape),
            "joint_level": np.full_like(preds, joint_level, dtype=np.float64),
        }
