"""Lightning callback factory."""

from __future__ import annotations

from pathlib import Path
from typing import List

from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, RichProgressBar


def build_callbacks(output_dir: str, patience: int) -> List[object]:
    ckpt_dir = Path(output_dir) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="best",
            monitor="val/loss",
            mode="min",
            save_top_k=1,
            save_last=True,
        ),
        EarlyStopping(monitor="val/loss", mode="min", patience=patience),
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar(),
    ]

