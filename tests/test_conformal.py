"""Unit tests for conformal calibrators."""

import numpy as np

from src.uq.copula_cpts import CopulaCPTSCalibrator
from src.uq.split_conformal import SplitConformalCalibrator


def test_split_conformal_interval_shapes():
    preds = np.array([[0.9, 0.88], [0.91, 0.87], [0.89, 0.86]])
    targets = np.array([[0.89, 0.87], [0.92, 0.88], [0.88, 0.85]])
    calibrator = SplitConformalCalibrator().fit(preds, targets)
    intervals = calibrator.predict_interval(preds, alpha=0.1)
    assert intervals["lower"].shape == preds.shape
    assert intervals["upper"].shape == preds.shape


def test_copula_cpts_interval_shapes():
    preds = np.array([[0.9, 0.88, 0.87], [0.91, 0.87, 0.85], [0.89, 0.86, 0.84], [0.88, 0.85, 0.83]])
    targets = preds - 0.01
    calibrator = CopulaCPTSCalibrator(num_simulations=200, random_state=7).fit(preds, targets)
    intervals = calibrator.predict_interval(preds, alpha=0.1)
    assert intervals["lower"].shape == preds.shape
    assert intervals["upper"].shape == preds.shape

