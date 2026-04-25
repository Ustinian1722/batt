"""Unit tests for protocol-conditioned task-driven SOH modeling."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf

from src.models.decomp_mamba_soh import DecompMambaSOH
from src.models.revin import RevIN


def _model_cfg():
    return OmegaConf.create(
        {
            "backbone": "mamba",
            "d_model": 16,
            "trend_blocks": 2,
            "dropout": 0.0,
            "use_revin": True,
            "trend": {"pool": "mean", "state_kernel_size": 3, "expand_ratio": 2},
            "revin": {"affine": True, "eps": 1.0e-5},
            "adapter": {"embedding_dim": 8, "hidden_dim": 16, "dropout": 0.0, "insertion_point": "post_backbone"},
            "decoder": {"hidden_dim": 16, "min_soh": 0.0, "max_soh": 1.0},
            "surrogate": {"enabled": False, "hidden_dim": 16},
        }
    )


def test_revin_round_trip_preserves_shape_and_values():
    revin = RevIN(num_features=4, affine=True)
    x = torch.randn(3, 5, 4)
    normalized, stats = revin.normalize(x)
    restored = revin.denormalize(normalized, stats)
    assert normalized.shape == x.shape
    assert restored.shape == x.shape
    assert torch.allclose(restored, x, atol=1.0e-5)


def test_protocol_adapter_changes_output():
    model = DecompMambaSOH(
        model_cfg=_model_cfg(),
        input_dim=4,
        lookback=6,
        horizons=[1, 2, 3],
        num_protocols=4,
    )
    x_hist = torch.randn(2, 6, 4)
    y_last = torch.full((2, 1), 0.95)
    protocol_a = torch.tensor([0, 0])
    protocol_b = torch.tensor([1, 1])
    pred_a = model(x_hist, y_last, protocol_a)["prediction"]
    pred_b = model(x_hist, y_last, protocol_b)["prediction"]
    assert not torch.allclose(pred_a, pred_b)


def test_model_forward_uses_only_hist_anchor_and_protocol_id():
    model = DecompMambaSOH(
        model_cfg=_model_cfg(),
        input_dim=4,
        lookback=6,
        horizons=[1, 2, 3],
        num_protocols=3,
    )
    outputs = model(
        x_hist=torch.randn(3, 6, 4),
        y_last=torch.full((3, 1), 0.94),
        protocol_id=torch.tensor([0, 1, 2]),
    )
    assert {"prediction", "damage_increments", "cumulative_damage", "backbone_latent", "adapted_latent"} <= set(outputs)
    assert outputs["prediction"].shape == (3, 3)
