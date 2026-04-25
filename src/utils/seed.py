"""Reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np
import torch
from lightning import seed_everything


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, Torch, and Lightning."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    seed_everything(seed, workers=True)

