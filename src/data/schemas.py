"""Typed schema helpers for batched SOH forecasting data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence


@dataclass
class MetaFeatureSpec:
    """Description of numeric and categorical metadata features."""

    numeric_keys: Sequence[str] = field(default_factory=list)
    categorical_keys: Sequence[str] = field(default_factory=list)
    category_maps: Mapping[str, Dict[str, int]] = field(default_factory=dict)

    @property
    def num_numeric(self) -> int:
        return len(self.numeric_keys)

    @property
    def categorical_cardinalities(self) -> List[int]:
        return [len(self.category_maps[key]) for key in self.categorical_keys]


@dataclass
class NormalizationStats:
    """Per-feature normalization statistics fitted on the training split."""

    mean: List[float]
    std: List[float]


@dataclass
class BatchTensorNames:
    """Canonical batch keys used across data, model, and calibration code."""

    x_hist: str = "x_hist"
    y_future: str = "y_future"
    y_last: str = "y_last"
    protocol_id: str = "protocol_id"
    domain_id: str = "domain_id"
    cell_id: str = "cell_id"
    cycle_idx: str = "cycle_idx"
    sample_idx: str = "sample_idx"
