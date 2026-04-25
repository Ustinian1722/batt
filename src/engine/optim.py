"""Optimizer and scheduler factories."""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def build_optimizer(parameters, optim_cfg):
    name = str(optim_cfg.name).lower()
    if name == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=float(optim_cfg.lr),
            weight_decay=float(optim_cfg.weight_decay),
        )
    raise ValueError(f"Unsupported optimizer: {optim_cfg.name}")


def build_scheduler(optimizer, scheduler_cfg, max_epochs: int):
    name = str(scheduler_cfg.name).lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_epochs,
            eta_min=float(scheduler_cfg.min_lr),
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3)
    raise ValueError(f"Unsupported scheduler: {scheduler_cfg.name}")

