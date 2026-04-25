"""Unit tests for core forecasting losses."""

import torch

from src.models.losses import LossConfig, SOHLossComputer, range_penalty, smoothness_loss


def test_smoothness_loss_zero_for_linear_trajectory():
    preds = torch.tensor([[0.9, 0.8, 0.7, 0.6]])
    assert torch.isclose(smoothness_loss(preds), torch.tensor(0.0), atol=1.0e-6)


def test_range_penalty_positive_outside_bounds():
    preds = torch.tensor([[1.1, 0.5, -0.1]])
    assert range_penalty(preds).item() > 0.0


def test_loss_computer_returns_expected_keys():
    module = SOHLossComputer(
        LossConfig(
            huber_delta=0.05,
            horizon_weights=[1.0, 1.0, 1.2, 1.4],
            lambda_smooth=0.1,
            lambda_range=0.05,
        )
    )
    preds = torch.tensor([[0.95, 0.93, 0.91, 0.90]])
    targets = torch.tensor([[0.94, 0.92, 0.90, 0.88]])
    losses = module(preds, targets)
    assert {"loss", "loss_pred", "loss_smooth", "loss_range"} <= set(losses)
