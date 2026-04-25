"""Unit tests for monotonic decoding."""

import torch

from src.models.decoder import MonotonicHorizonDecoder


def test_decoder_outputs_non_increasing_trajectory():
    decoder = MonotonicHorizonDecoder(input_dim=8, num_horizons=4, hidden_dim=16)
    latent = torch.randn(3, 8)
    y_last = torch.full((3, 1), 0.95)
    prediction = decoder(latent, y_last)["prediction"]
    assert torch.all(prediction[:, 1:] <= prediction[:, :-1] + 1.0e-6)

