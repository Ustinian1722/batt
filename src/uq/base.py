"""Abstract base classes for conformal calibrators."""

from __future__ import annotations

import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict

import numpy as np


class BaseConformalCalibrator(ABC):
    """Common interface for post-hoc conformal interval estimators."""

    @abstractmethod
    def fit(self, preds: np.ndarray, targets: np.ndarray) -> "BaseConformalCalibrator":
        """Fit calibrator state from calibration predictions and targets."""

    @abstractmethod
    def predict_interval(self, preds: np.ndarray, alpha: float) -> Dict[str, np.ndarray]:
        """Return lower and upper prediction intervals."""

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as handle:
            pickle.dump(self, handle)

    @staticmethod
    def load(path: str | Path) -> "BaseConformalCalibrator":
        with open(path, "rb") as handle:
            return pickle.load(handle)

