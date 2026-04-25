"""Dataset primitives for precomputed SOH sliding-window tensors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.features import attach_default_domain


def load_npz_payload(path: str | Path) -> Dict[str, np.ndarray]:
    """Load an `.npz` file into a plain dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(file_path)
    with np.load(file_path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _pick_key(payload: Mapping[str, np.ndarray], candidates: list[str]) -> Optional[str]:
    for key in candidates:
        if key in payload:
            return key
    return None


def _encode_identifier_array(values: np.ndarray, n_samples: int) -> np.ndarray:
    """Convert numeric or string identifiers into dense int64 ids."""
    arr = np.asarray(values).reshape(-1)
    if arr.shape[0] != n_samples:
        raise ValueError(f"Identifier length mismatch: expected {n_samples}, got {arr.shape[0]}")
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64)
    try:
        return arr.astype(np.int64)
    except (TypeError, ValueError):
        _, encoded = np.unique(arr.astype(str), return_inverse=True)
        return encoded.astype(np.int64)


@dataclass
class DatasetBuildConfig:
    """Configuration required to build a dataset from a payload."""

    soh_feature_index: Optional[int] = None
    split_name: str = "unknown"
    protocol_key: Optional[str] = None
    protocol_map: Optional[Mapping[str, int]] = None


class SOHWindowDataset(Dataset):
    """Windowed multi-horizon SOH dataset with protocol ids and domain labels."""

    def __init__(
        self,
        x_hist: np.ndarray,
        y_future: np.ndarray,
        y_last: np.ndarray,
        protocol_id: np.ndarray,
        domain_id: np.ndarray,
        cell_ids: np.ndarray,
        cycle_idx: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.x_hist = torch.as_tensor(x_hist, dtype=torch.float32)
        self.y_future = torch.as_tensor(y_future, dtype=torch.float32)
        self.y_last = torch.as_tensor(y_last, dtype=torch.float32).reshape(-1, 1)
        self.protocol_id = torch.as_tensor(protocol_id, dtype=torch.long).reshape(-1)
        self.domain_id = torch.as_tensor(domain_id, dtype=torch.long)
        self.cell_ids = np.asarray(cell_ids)
        self.cycle_idx = np.asarray(cycle_idx)
        self.metadata = metadata or {}

        n_samples = self.x_hist.shape[0]
        for tensor in [self.y_future, self.y_last, self.protocol_id, self.domain_id]:
            if tensor.shape[0] != n_samples:
                raise ValueError("All tensors must share the same first dimension")

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, np.ndarray],
        build_cfg: DatasetBuildConfig,
        domain_map: Mapping[str, int],
    ) -> "SOHWindowDataset":
        """Instantiate a dataset from a raw `npz` payload."""
        x_key = _pick_key(payload, ["x_hist", "X", "x"])
        y_key = _pick_key(payload, ["y_future", "Y", "y"])
        if x_key is None or y_key is None:
            raise KeyError("Payload must contain x_hist/X and y_future/Y arrays")

        x_hist = np.asarray(payload[x_key], dtype=np.float32)
        y_future = np.asarray(payload[y_key], dtype=np.float32)
        n_samples = x_hist.shape[0]

        mutable_payload = dict(payload)
        attach_default_domain(mutable_payload, build_cfg.split_name, n_samples)

        y_last_key = _pick_key(mutable_payload, ["y_last", "anchor_soh", "soh_last"])
        if y_last_key is not None:
            y_last = np.asarray(mutable_payload[y_last_key], dtype=np.float32).reshape(-1, 1)
        elif build_cfg.soh_feature_index is not None:
            y_last = x_hist[:, -1, build_cfg.soh_feature_index].astype(np.float32).reshape(-1, 1)
        else:
            raise KeyError("Payload is missing y_last/anchor_soh and no soh_feature_index was configured")

        domain_values = np.asarray(mutable_payload.get("domain", mutable_payload.get("domain_id")), dtype=object).reshape(-1)
        domain_id = np.array([domain_map.get(str(item), 0) for item in domain_values], dtype=np.int64)
        protocol_key = _pick_key(
            mutable_payload,
            [key for key in [build_cfg.protocol_key, "protocol_id", "protocol_name", "battery_name", "cell_ids", "cell_id"] if key],
        )
        if protocol_key is not None:
            raw_protocol = np.asarray(mutable_payload[protocol_key]).reshape(-1)
            if raw_protocol.shape[0] != n_samples:
                raise ValueError(f"Protocol identifier length mismatch: expected {n_samples}, got {raw_protocol.shape[0]}")
            if build_cfg.protocol_map is not None:
                protocol_id = np.array([build_cfg.protocol_map.get(str(item), 0) for item in raw_protocol], dtype=np.int64)
            else:
                protocol_id = _encode_identifier_array(raw_protocol, n_samples)
        else:
            protocol_id = np.zeros(n_samples, dtype=np.int64)

        cell_key = _pick_key(mutable_payload, ["cell_ids", "cell_id"])
        cycle_key = _pick_key(mutable_payload, ["cycle_idx", "anchor_cycle_idx", "cycle_indices"])
        cell_ids = (
            _encode_identifier_array(mutable_payload[cell_key], n_samples)
            if cell_key
            else np.arange(n_samples, dtype=np.int64)
        )
        cycle_idx = np.asarray(mutable_payload[cycle_key], dtype=np.int64) if cycle_key else np.full(n_samples, -1, dtype=np.int64)

        metadata = {
            key: np.asarray(value)
            for key, value in mutable_payload.items()
            if key not in {x_key, y_key, y_last_key}
        }
        return cls(
            x_hist=x_hist,
            y_future=y_future,
            y_last=y_last,
            protocol_id=protocol_id,
            domain_id=domain_id,
            cell_ids=cell_ids,
            cycle_idx=cycle_idx,
            metadata=metadata,
        )

    @property
    def input_dim(self) -> int:
        return int(self.x_hist.shape[-1])

    @property
    def num_horizons(self) -> int:
        return int(self.y_future.shape[-1])

    def __len__(self) -> int:
        return int(self.x_hist.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x_hist": self.x_hist[idx],
            "y_future": self.y_future[idx],
            "y_last": self.y_last[idx],
            "protocol_id": self.protocol_id[idx],
            "domain_id": self.domain_id[idx],
            "cell_id": torch.tensor(self.cell_ids[idx], dtype=torch.long),
            "cycle_idx": torch.tensor(self.cycle_idx[idx], dtype=torch.long),
            "sample_idx": torch.tensor(idx, dtype=torch.long),
        }
