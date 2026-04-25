"""Split helpers for few-shot adaptation and calibration."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from torch.utils.data import Subset


def split_indices(
    n_items: int,
    first_ratio: float,
    mode: str = "random",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split flat indices into two subsets."""
    if not 0.0 < first_ratio < 1.0:
        raise ValueError("first_ratio must be in (0, 1)")
    indices = np.arange(n_items, dtype=np.int64)
    if mode == "random":
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    elif mode != "prefix":
        raise ValueError(f"Unsupported split mode: {mode}")
    n_first = max(1, min(n_items - 1, int(np.ceil(n_items * first_ratio))))
    return np.sort(indices[:n_first]), np.sort(indices[n_first:])


def split_by_group_prefix(
    groups: Sequence[object],
    order_values: Sequence[int],
    first_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split each group by prefix according to an ordering signal."""
    grouped: Dict[object, List[Tuple[int, int]]] = defaultdict(list)
    for idx, (group, order_value) in enumerate(zip(groups, order_values)):
        grouped[group].append((idx, int(order_value)))

    first_indices: List[int] = []
    second_indices: List[int] = []
    for items in grouped.values():
        items = sorted(items, key=lambda pair: pair[1])
        n_items = len(items)
        if n_items < 2:
            continue
        n_first = max(1, min(n_items - 1, int(np.ceil(n_items * first_ratio))))
        first_indices.extend(idx for idx, _ in items[:n_first])
        second_indices.extend(idx for idx, _ in items[n_first:])
    return np.array(sorted(first_indices), dtype=np.int64), np.array(sorted(second_indices), dtype=np.int64)


def split_support_for_adapt_calib(
    dataset,
    adapt_ratio: float,
    calib_ratio: float,
    mode: str = "prefix",
    seed: int = 42,
):
    """Split target support into adaptation and calibration subsets."""
    if abs((adapt_ratio + calib_ratio) - 1.0) > 1.0e-6:
        raise ValueError("adapt_ratio and calib_ratio must sum to 1")

    metadata = getattr(dataset, "metadata", {})
    battery_names = metadata.get("battery_name")
    if mode == "prefix" and battery_names is not None:
        first_idx, second_idx = split_by_group_prefix(
            groups=np.asarray(battery_names).tolist(),
            order_values=np.asarray(dataset.cycle_idx).tolist(),
            first_ratio=adapt_ratio,
        )
    else:
        random_mode = "random" if mode != "prefix" else "prefix"
        first_idx, second_idx = split_indices(len(dataset), adapt_ratio, mode=random_mode, seed=seed)
    return Subset(dataset, first_idx.tolist()), Subset(dataset, second_idx.tolist())


def subset_to_numpy_indices(subset: Subset) -> np.ndarray:
    """Normalize a subset object back into a NumPy integer index array."""
    if not isinstance(subset, Subset):
        raise TypeError("Expected torch.utils.data.Subset")
    return np.asarray(subset.indices, dtype=np.int64)

