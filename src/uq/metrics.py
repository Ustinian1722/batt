"""Metrics for pointwise and joint conformal coverage."""

from __future__ import annotations

from typing import Dict

import numpy as np


def marginal_coverage(lower: np.ndarray, upper: np.ndarray, targets: np.ndarray) -> np.ndarray:
    covered = (targets >= lower) & (targets <= upper)
    return covered.mean(axis=0)


def joint_coverage(lower: np.ndarray, upper: np.ndarray, targets: np.ndarray) -> float:
    covered = (targets >= lower) & (targets <= upper)
    return float(covered.all(axis=1).mean())


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return (upper - lower).mean(axis=0)


def normalized_interval_width(lower: np.ndarray, upper: np.ndarray, targets: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(targets).mean(axis=0), 1.0e-6)
    return mean_interval_width(lower, upper) / denom


def interval_summary(lower: np.ndarray, upper: np.ndarray, targets: np.ndarray) -> Dict[str, np.ndarray | float]:
    return {
        "marginal_coverage": marginal_coverage(lower, upper, targets),
        "joint_coverage": joint_coverage(lower, upper, targets),
        "mean_interval_width": mean_interval_width(lower, upper),
        "normalized_interval_width": normalized_interval_width(lower, upper, targets),
    }

