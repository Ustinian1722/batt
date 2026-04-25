"""Feature engineering plus metadata extraction and encoding helpers."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence

import numpy as np
import pandas as pd


BASE8_FEATURE_COLUMNS = [
    "Q_discharge",
    "Q_charge",
    "CE",
    "T_CC",
    "T_CV",
    "T_seg",
    "IC_peak_pos",
    "IC_peak_amp",
]

XJTU_PLUS_EXTRA_COLUMNS = [
    "delta_Q",
    "CC_ratio",
    "local_capacity_slope",
]

HUST_IC_EXTRA_COLUMNS = [
    "IC_peak_count",
    "IC_peak_sharpness",
    "charge_plateau_dwell",
    "mid_voltage_dvdt",
]

HUST_RUNTIME_EXTRA_COLUMNS = [
    "temp_max",
    "temp_rise",
    "power_or_energy_end",
    "dVdt_discharge_early",
]

FEATURE_SET_COLUMNS = {
    "base8": BASE8_FEATURE_COLUMNS,
    "xjtu_plus": [*BASE8_FEATURE_COLUMNS, *XJTU_PLUS_EXTRA_COLUMNS],
    "hust_ic": [*BASE8_FEATURE_COLUMNS, *HUST_IC_EXTRA_COLUMNS],
    "hust_runtime": [*BASE8_FEATURE_COLUMNS, *HUST_RUNTIME_EXTRA_COLUMNS],
    "hust_full": [*BASE8_FEATURE_COLUMNS, *HUST_IC_EXTRA_COLUMNS, *HUST_RUNTIME_EXTRA_COLUMNS],
}


def available_feature_sets() -> List[str]:
    """Return the supported named feature variants."""
    return sorted(FEATURE_SET_COLUMNS)


def resolve_feature_columns(feature_set: str) -> List[str]:
    """Resolve a named feature variant into a stable ordered column list."""
    if feature_set not in FEATURE_SET_COLUMNS:
        raise ValueError(f"Unsupported feature_set '{feature_set}'. Available: {available_feature_sets()}")
    return list(FEATURE_SET_COLUMNS[feature_set])


def _rolling_slope(cycles: np.ndarray, values: np.ndarray, window: int) -> np.ndarray:
    slopes = np.zeros_like(values, dtype=np.float32)
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        x = cycles[start : idx + 1].astype(np.float32)
        y = values[start : idx + 1].astype(np.float32)
        if len(x) < 2:
            slopes[idx] = 0.0
            continue
        x = x - x.mean()
        denom = float(np.dot(x, x))
        if denom <= 0.0:
            slopes[idx] = 0.0
            continue
        y = y - y.mean()
        slopes[idx] = float(np.dot(x, y) / denom)
    return slopes


def add_xjtu_plus_features(
    frame: pd.DataFrame,
    group_key: str = "battery_id",
    order_key: str = "cycle_idx",
    slope_window: int = 5,
) -> pd.DataFrame:
    """Add low-risk XJTU derived features using only current and past cycles."""
    required = [group_key, order_key, "Q_discharge", "T_CC", "T_CV"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Cannot build xjtu_plus features, missing columns: {missing}")

    derived = frame.sort_values([group_key, order_key]).copy()
    grouped = derived.groupby(group_key, sort=False)
    derived["delta_Q"] = grouped["Q_discharge"].diff().fillna(0.0).astype(np.float32)
    denom = (derived["T_CC"].astype(np.float32) + derived["T_CV"].astype(np.float32)).to_numpy()
    cc_ratio = np.divide(
        derived["T_CC"].astype(np.float32).to_numpy(),
        denom,
        out=np.zeros_like(denom, dtype=np.float32),
        where=np.abs(denom) > 1.0e-8,
    )
    derived["CC_ratio"] = cc_ratio.astype(np.float32)
    local_capacity_slope = np.zeros(len(derived), dtype=np.float32)
    for _, group in grouped:
        local_capacity_slope[group.index.to_numpy()] = _rolling_slope(
            cycles=group[order_key].to_numpy(),
            values=group["Q_discharge"].to_numpy(),
            window=slope_window,
        )
    derived["local_capacity_slope"] = local_capacity_slope
    return derived.sort_index()


def add_hust_ic_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add HUST IC-style derived features using only current-cycle signals."""
    required = ["IC_peak_pos", "IC_peak_amp", "T_CC", "T_CV", "T_seg"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Cannot build hust_ic features, missing columns: {missing}")

    derived = frame.copy()
    peak_amp = derived["IC_peak_amp"].astype(np.float32).fillna(0.0).to_numpy()
    peak_pos = derived["IC_peak_pos"].astype(np.float32).fillna(0.0).to_numpy()
    t_cc = derived["T_CC"].astype(np.float32).fillna(0.0).to_numpy()
    t_cv = derived["T_CV"].astype(np.float32).fillna(0.0).to_numpy()
    t_seg = derived["T_seg"].astype(np.float32).fillna(0.0).to_numpy()

    total_charge = t_cc + t_cv
    derived["IC_peak_count"] = np.where(peak_amp > 0.0, 1.0, 0.0).astype(np.float32)
    derived["IC_peak_sharpness"] = np.divide(
        peak_amp,
        np.maximum(np.abs(peak_pos), 1.0e-6),
        out=np.zeros_like(peak_amp, dtype=np.float32),
        where=np.isfinite(peak_amp) & np.isfinite(peak_pos),
    ).astype(np.float32)
    derived["charge_plateau_dwell"] = np.divide(
        t_cv,
        np.maximum(total_charge, 1.0e-6),
        out=np.zeros_like(t_cv, dtype=np.float32),
        where=np.isfinite(t_cv) & np.isfinite(total_charge),
    ).astype(np.float32)
    derived["mid_voltage_dvdt"] = np.divide(
        peak_pos,
        np.maximum(t_seg, 1.0e-6),
        out=np.zeros_like(peak_pos, dtype=np.float32),
        where=np.isfinite(peak_pos) & np.isfinite(t_seg),
    ).astype(np.float32)
    return derived


def ensure_feature_columns(frame: pd.DataFrame, columns: Sequence[str], fill_value: float = 0.0) -> pd.DataFrame:
    """Materialize missing feature columns with a constant for cross-dataset alignment."""
    ensured = frame.copy()
    for column in columns:
        if column not in ensured.columns:
            ensured[column] = np.full(len(ensured), fill_value, dtype=np.float32)
    return ensured


def prepare_feature_frame(
    frame: pd.DataFrame,
    feature_set: str,
    group_key: str = "battery_id",
    order_key: str = "cycle_idx",
) -> pd.DataFrame:
    """Return a frame that contains the requested feature set in stable order."""
    feature_columns = resolve_feature_columns(feature_set)
    prepared = frame.copy()
    if feature_set == "xjtu_plus":
        prepared = add_xjtu_plus_features(prepared, group_key=group_key, order_key=order_key)
    if feature_set in {"hust_ic", "hust_full"}:
        prepared = add_hust_ic_features(prepared)
    if feature_set in {"hust_runtime", "hust_full"}:
        prepared = ensure_feature_columns(prepared, HUST_RUNTIME_EXTRA_COLUMNS, fill_value=0.0)
    missing = [column for column in feature_columns if column not in prepared.columns]
    if missing:
        raise KeyError(f"Feature frame is missing required columns for '{feature_set}': {missing}")
    return prepared


def _ensure_length(values: np.ndarray, n_samples: int, fill_value: object) -> np.ndarray:
    if values.shape[0] == n_samples:
        return values
    if values.shape[0] == 1:
        return np.repeat(values, n_samples, axis=0)
    raise ValueError(f"Metadata length mismatch: expected {n_samples}, got {values.shape[0]}")


def as_1d_array(value: object, n_samples: int, dtype: type | None = None) -> np.ndarray:
    """Convert a payload item into a sample-aligned 1D array."""
    arr = np.asarray(value if value is not None else np.array([None], dtype=object))
    if arr.ndim == 0:
        arr = arr.reshape(1)
    arr = _ensure_length(arr, n_samples, None)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def build_category_maps(
    payloads: Iterable[Mapping[str, object]],
    categorical_keys: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    """Build consistent categorical vocabularies from one or more payloads."""
    category_maps: Dict[str, Dict[str, int]] = {}
    for key in categorical_keys:
        vocab = {"<unk>": 0}
        for payload in payloads:
            if key not in payload:
                continue
            values = np.asarray(payload[key]).reshape(-1)
            for value in values:
                token = str(value)
                if token not in vocab:
                    vocab[token] = len(vocab)
        category_maps[key] = vocab
    return category_maps


def extract_numeric_metadata(
    payload: Mapping[str, object],
    numeric_keys: Sequence[str],
    n_samples: int,
) -> np.ndarray:
    """Collect numeric metadata into a dense array."""
    if not numeric_keys:
        return np.zeros((n_samples, 0), dtype=np.float32)
    columns: List[np.ndarray] = []
    for key in numeric_keys:
        raw = as_1d_array(payload.get(key), n_samples, dtype=np.float32)
        columns.append(raw.reshape(n_samples, 1))
    return np.concatenate(columns, axis=1).astype(np.float32)


def extract_categorical_metadata(
    payload: Mapping[str, object],
    categorical_keys: Sequence[str],
    category_maps: Mapping[str, Mapping[str, int]],
    n_samples: int,
) -> np.ndarray:
    """Collect categorical metadata and map tokens to integer ids."""
    if not categorical_keys:
        return np.zeros((n_samples, 0), dtype=np.int64)
    columns: List[np.ndarray] = []
    for key in categorical_keys:
        raw = as_1d_array(payload.get(key), n_samples)
        vocab = category_maps[key]
        encoded = np.array([vocab.get(str(value), 0) for value in raw], dtype=np.int64)
        columns.append(encoded.reshape(n_samples, 1))
    return np.concatenate(columns, axis=1).astype(np.int64)


def attach_default_domain(
    payload: MutableMapping[str, object],
    split_name: str,
    n_samples: int,
) -> None:
    """Fill missing domain metadata in-place."""
    if "domain" not in payload and "domain_id" not in payload:
        payload["domain"] = np.array([split_name] * n_samples, dtype=object)
