"""Layer-freezing and fine-tuning policies for few-shot adaptation."""

from __future__ import annotations

from typing import Iterable

from torch import nn


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    """Toggle gradient tracking for every parameter in a module."""
    for parameter in module.parameters():
        parameter.requires_grad = enabled


def freeze_lower_backbone_layers(model: nn.Module, freeze_ratio: float = 0.5) -> None:
    """Freeze the lower portion of backbone blocks when a block list exists."""
    backbone = getattr(model, "backbone", None)
    blocks = getattr(backbone, "blocks", None)
    if not blocks:
        return
    n_freeze = int(len(blocks) * freeze_ratio)
    for block in list(blocks)[:n_freeze]:
        set_requires_grad(block, False)


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all trainable parameters."""
    for parameter in model.parameters():
        parameter.requires_grad = True


def apply_finetune_strategy(model: nn.Module, current_epoch: int, transfer_cfg) -> None:
    """Apply the requested fine-tuning schedule before each epoch."""
    freeze_policy = str(transfer_cfg.get("freeze_backbone", "none"))
    freeze_ratio = float(transfer_cfg.get("partial_freeze_ratio", 0.5))
    freeze_backbone_epochs = int(transfer_cfg.get("freeze_backbone_epochs", transfer_cfg.get("freeze_trend_epochs", 0)))
    unfreeze_all(model)
    if freeze_policy == "all":
        set_requires_grad(model.backbone, False)
    elif freeze_policy == "partial" and freeze_backbone_epochs > 0 and current_epoch < freeze_backbone_epochs:
        freeze_lower_backbone_layers(model, freeze_ratio=freeze_ratio)
