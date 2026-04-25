"""Experiment logger helpers."""

from __future__ import annotations

from pathlib import Path

from lightning.pytorch.loggers import CSVLogger


def build_logger(logging_cfg):
    """Return a CSV or W&B logger depending on configuration and availability."""
    save_dir = Path(logging_cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if bool(logging_cfg.use_wandb):
        try:
            from lightning.pytorch.loggers import WandbLogger

            return WandbLogger(project=str(logging_cfg.project), save_dir=str(save_dir))
        except Exception:
            pass
    return CSVLogger(save_dir=str(save_dir), name=str(logging_cfg.project))

