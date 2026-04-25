"""HUST raw-data parsing and canonical feature-table construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


CANONICAL_BASE_COLUMNS = [
    "dataset",
    "batch",
    "battery_id",
    "cycle_idx",
    "Q0",
    "SOH",
    "Q_discharge",
    "Q_charge",
    "CE",
    "T_CC",
    "T_CV",
    "T_seg",
    "IC_peak_pos",
    "IC_peak_amp",
    "temp_max",
    "temp_rise",
    "power_or_energy_end",
    "dVdt_discharge_early",
    "IC_peak_count",
    "IC_peak_sharpness",
    "charge_plateau_dwell",
    "mid_voltage_dvdt",
    "is_valid_cycle",
    "invalid_reason",
    "protocol_id",
]

ALIASES = {
    "battery_id": ["battery_id", "cell_id", "battery_name", "channel_id", "unit_id"],
    "cycle_idx": ["cycle_idx", "cycle_index", "cycle", "cycle_number", "Cycle number"],
    "time_s": ["time_s", "time", "test_time", "elapsed_time_s", "time_sec", "Time (s)"],
    "voltage_v": ["voltage_v", "voltage", "u_v", "v", "Voltage (V)"],
    "current_a": ["current_a", "current", "i_a", "i", "Current (mA)"],
    "temperature_c": ["temperature_c", "temperature", "temp", "temp_c"],
    "charge_capacity_ah": ["charge_capacity_ah", "charge_capacity", "chg_cap", "capacity_charge"],
    "discharge_capacity_ah": ["discharge_capacity_ah", "discharge_capacity", "dchg_cap", "capacity_discharge"],
    "capacity_ah": ["capacity_ah", "capacity", "cap_ah", "Capacity (mAh)"],
    "energy_wh": ["energy_wh", "energy", "energy_end"],
    "power_w": ["power_w", "power", "power_end"],
    "step_type": ["step_type", "status", "state", "step", "phase", "Status"],
    "Q_discharge": ["Q_discharge", "q_discharge", "discharge_capacity_ah"],
    "Q_charge": ["Q_charge", "q_charge", "charge_capacity_ah"],
    "CE": ["CE", "ce", "coulombic_efficiency"],
    "T_CC": ["T_CC", "t_cc", "cc_time"],
    "T_CV": ["T_CV", "t_cv", "cv_time"],
    "T_seg": ["T_seg", "t_seg", "discharge_time"],
    "IC_peak_pos": ["IC_peak_pos", "ic_peak_pos"],
    "IC_peak_amp": ["IC_peak_amp", "ic_peak_amp"],
    "temp_max": ["temp_max", "max_temp"],
    "temp_rise": ["temp_rise", "delta_temp"],
    "power_or_energy_end": ["power_or_energy_end", "energy_end", "power_end"],
    "dVdt_discharge_early": ["dVdt_discharge_early", "dvdt_discharge_early"],
    "IC_peak_count": ["IC_peak_count", "ic_peak_count"],
    "IC_peak_sharpness": ["IC_peak_sharpness", "ic_peak_sharpness"],
    "charge_plateau_dwell": ["charge_plateau_dwell"],
    "mid_voltage_dvdt": ["mid_voltage_dvdt"],
    "is_valid_cycle": ["is_valid_cycle"],
    "invalid_reason": ["invalid_reason"],
}


@dataclass(frozen=True)
class BatterySource:
    batch: str
    battery_id: str
    paths: tuple[Path, ...]
    file_type: str = "table"


def _normalize_name(name: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(name)).strip("_")


def _build_alias_lookup(columns: Iterable[str]) -> dict[str, str]:
    normalized = {_normalize_name(column): column for column in columns}
    lookup: dict[str, str] = {}
    for canonical, candidates in ALIASES.items():
        for candidate in candidates:
            key = _normalize_name(candidate)
            if key in normalized:
                lookup[canonical] = normalized[key]
                break
    return lookup


def _pick_column(frame: pd.DataFrame, lookup: dict[str, str], canonical: str) -> pd.Series | None:
    column = lookup.get(canonical)
    if column is None or column not in frame.columns:
        return None
    return frame[column]


def discover_hust_sources(raw_root: str | Path) -> list[BatterySource]:
    root = Path(raw_root)
    if not root.exists():
        raise FileNotFoundError(root)

    sources: list[BatterySource] = []
    file_paths = sorted(path for path in root.rglob("*") if path.is_file())
    for entry in file_paths:
        suffix = entry.suffix.lower()
        if suffix not in {".csv", ".parquet", ".pkl"}:
            continue
        if suffix == ".pkl":
            batch = entry.stem.split("-")[0] if "-" in entry.stem else entry.parent.name
            sources.append(BatterySource(batch=batch, battery_id=entry.stem, paths=(entry,), file_type="pkl_cell"))
            continue
        parent = entry.parent
        batch = parent.name
        if parent == root:
            batch = entry.stem.split("-")[0] if "-" in entry.stem else root.name
        sources.append(BatterySource(batch=batch, battery_id=entry.stem, paths=(entry,), file_type="table"))
    return sources


def _read_one_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported HUST raw file: {path}")


def _load_battery_frame(source: BatterySource) -> pd.DataFrame:
    parts = [_read_one_table(path) for path in source.paths]
    frame = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0].copy()
    if frame.empty:
        raise ValueError(f"No rows found for {source.batch}/{source.battery_id}")
    return frame


def _load_pickled_hust_cell(source: BatterySource) -> dict[str, object]:
    if len(source.paths) != 1:
        raise ValueError(f"Expected a single pickle file for {source.batch}/{source.battery_id}")
    payload = pd.read_pickle(source.paths[0])
    if isinstance(payload, dict):
        if source.battery_id in payload:
            cell = payload[source.battery_id]
        elif len(payload) == 1:
            cell = next(iter(payload.values()))
        else:
            raise KeyError(f"Cannot resolve battery_id '{source.battery_id}' inside pickle {source.paths[0]}")
    else:
        raise TypeError(f"Unexpected pickle payload type for {source.paths[0]}: {type(payload)}")
    if not isinstance(cell, dict) or "data" not in cell:
        raise KeyError(f"Pickle {source.paths[0]} is missing expected 'data' mapping")
    return cell


def _duration_seconds(time_values: np.ndarray) -> float:
    if time_values.size < 2:
        return 0.0
    return float(np.nanmax(time_values) - np.nanmin(time_values))


def _safe_last(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite[-1]) if finite.size else np.nan


def _safe_max(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.nanmax(finite)) if finite.size else np.nan


def _capacity_span(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan
    return float(np.nanmax(finite) - np.nanmin(finite))


def _classify_step(series: pd.Series | None, current: np.ndarray) -> np.ndarray:
    if series is not None:
        raw = series.astype(str).str.lower().to_numpy()
        result = np.full(raw.shape, "rest", dtype=object)
        result[np.char.find(raw.astype(str), "dis") >= 0] = "discharge"
        result[np.char.find(raw.astype(str), "chg") >= 0] = "charge"
        result[np.char.find(raw.astype(str), "char") >= 0] = "charge"
        result[np.char.find(raw.astype(str), "cv") >= 0] = "cv"
        result[np.char.find(raw.astype(str), "cc") >= 0] = "cc"
        return result
    result = np.full(current.shape, "rest", dtype=object)
    result[current > 1.0e-6] = "charge"
    result[current < -1.0e-6] = "discharge"
    return result


def _compute_ic_features(voltage: np.ndarray, capacity: np.ndarray) -> tuple[float, float, float, float]:
    finite_mask = np.isfinite(voltage) & np.isfinite(capacity)
    voltage = voltage[finite_mask]
    capacity = capacity[finite_mask]
    if voltage.size < 5:
        return np.nan, np.nan, 0.0, np.nan
    order = np.argsort(voltage)
    voltage = voltage[order]
    capacity = capacity[order]
    dv = np.diff(voltage)
    dq = np.diff(capacity)
    valid = np.abs(dv) > 1.0e-6
    if not np.any(valid):
        return np.nan, np.nan, 0.0, np.nan
    ic = (dq[valid] / dv[valid]).astype(np.float32)
    centers = voltage[:-1][valid]
    if ic.size == 0:
        return np.nan, np.nan, 0.0, np.nan
    peak_indices, _ = find_peaks(ic)
    if peak_indices.size == 0:
        peak_idx = int(np.nanargmax(ic))
        peak_count = 1.0 if np.isfinite(ic[peak_idx]) and ic[peak_idx] > 0 else 0.0
    else:
        peak_idx = int(peak_indices[np.nanargmax(ic[peak_indices])])
        peak_count = float(peak_indices.size)
    peak_pos = float(centers[peak_idx])
    peak_amp = float(ic[peak_idx])
    sharpness = float(peak_amp / max(abs(peak_pos), 1.0e-6))
    return peak_pos, peak_amp, peak_count, sharpness


def _build_cycle_from_samples(cycle_df: pd.DataFrame, batch: str, battery_id: str, dataset: str) -> dict[str, object]:
    lookup = _build_alias_lookup(cycle_df.columns)
    cycle_series = _pick_column(cycle_df, lookup, "cycle_idx")
    cycle_idx = int(pd.to_numeric(cycle_series, errors="coerce").dropna().iloc[0]) if cycle_series is not None else -1

    time_values = pd.to_numeric(_pick_column(cycle_df, lookup, "time_s"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "time_s") is not None else np.arange(len(cycle_df), dtype=np.float32)
    voltage = pd.to_numeric(_pick_column(cycle_df, lookup, "voltage_v"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "voltage_v") is not None else np.full(len(cycle_df), np.nan)
    current = pd.to_numeric(_pick_column(cycle_df, lookup, "current_a"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "current_a") is not None else np.zeros(len(cycle_df), dtype=np.float32)
    temp = pd.to_numeric(_pick_column(cycle_df, lookup, "temperature_c"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "temperature_c") is not None else np.full(len(cycle_df), np.nan)
    step = _classify_step(_pick_column(cycle_df, lookup, "step_type"), current)

    charge_capacity = pd.to_numeric(_pick_column(cycle_df, lookup, "charge_capacity_ah"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "charge_capacity_ah") is not None else None
    discharge_capacity = pd.to_numeric(_pick_column(cycle_df, lookup, "discharge_capacity_ah"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "discharge_capacity_ah") is not None else None
    base_capacity = pd.to_numeric(_pick_column(cycle_df, lookup, "capacity_ah"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "capacity_ah") is not None else None

    charge_mask = np.isin(step, ["charge", "cc", "cv"]) | (current > 1.0e-6)
    discharge_mask = (step == "discharge") | (current < -1.0e-6)

    charge_trace = charge_capacity if charge_capacity is not None else base_capacity[charge_mask] if base_capacity is not None else np.array([])
    discharge_trace = discharge_capacity if discharge_capacity is not None else base_capacity[discharge_mask] if base_capacity is not None else np.array([])

    q_charge = _safe_max(charge_trace[charge_mask] if charge_capacity is not None else charge_trace) if np.any(charge_mask) else np.nan
    if not np.isfinite(q_charge) and base_capacity is not None and np.any(charge_mask):
        q_charge = _capacity_span(base_capacity[charge_mask])
    q_discharge = _safe_max(discharge_trace[discharge_mask] if discharge_capacity is not None else discharge_trace) if np.any(discharge_mask) else np.nan
    if not np.isfinite(q_discharge) and base_capacity is not None and np.any(discharge_mask):
        q_discharge = _capacity_span(base_capacity[discharge_mask])

    charge_voltage = voltage[charge_mask]
    charge_time = time_values[charge_mask]
    discharge_voltage = voltage[discharge_mask]
    discharge_time = time_values[discharge_mask]
    max_charge_voltage = _safe_max(charge_voltage)
    if np.any(charge_mask) and np.isfinite(max_charge_voltage):
        cv_mask = charge_mask & (voltage >= max_charge_voltage - 0.01 * max_charge_voltage)
        cc_mask = charge_mask & ~cv_mask
    else:
        cv_mask = np.zeros(len(cycle_df), dtype=bool)
        cc_mask = np.zeros(len(cycle_df), dtype=bool)

    t_cc = _duration_seconds(time_values[cc_mask])
    t_cv = _duration_seconds(time_values[cv_mask])
    t_seg = _duration_seconds(discharge_time)

    plateau_dwell = float(t_cv / max(t_cc + t_cv, 1.0e-6)) if np.isfinite(t_cv) else np.nan
    if charge_capacity is not None and np.any(charge_mask):
        ic_peak_pos, ic_peak_amp, peak_count, sharpness = _compute_ic_features(
            voltage=charge_voltage,
            capacity=charge_capacity[charge_mask],
        )
    elif base_capacity is not None and np.any(charge_mask):
        ic_peak_pos, ic_peak_amp, peak_count, sharpness = _compute_ic_features(
            voltage=charge_voltage,
            capacity=base_capacity[charge_mask],
        )
    else:
        ic_peak_pos, ic_peak_amp, peak_count, sharpness = np.nan, np.nan, 0.0, np.nan

    if np.any(discharge_mask):
        early_count = max(2, int(np.ceil(np.count_nonzero(discharge_mask) * 0.1)))
        early_time = discharge_time[:early_count]
        early_voltage = discharge_voltage[:early_count]
        if early_time.size >= 2 and np.nanmax(early_time) > np.nanmin(early_time):
            d_v = float(early_voltage[-1] - early_voltage[0])
            d_t = float(early_time[-1] - early_time[0])
            dvdt = d_v / d_t if abs(d_t) > 1.0e-6 else np.nan
        else:
            dvdt = np.nan
    else:
        dvdt = np.nan

    energy = pd.to_numeric(_pick_column(cycle_df, lookup, "energy_wh"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "energy_wh") is not None else None
    power = pd.to_numeric(_pick_column(cycle_df, lookup, "power_w"), errors="coerce").to_numpy() if _pick_column(cycle_df, lookup, "power_w") is not None else None
    if energy is not None:
        power_or_energy_end = _safe_last(energy)
    elif power is not None:
        power_or_energy_end = _safe_last(power)
    else:
        power_or_energy_end = _safe_last(voltage * current)

    invalid_reasons: list[str] = []
    if cycle_idx < 0:
        invalid_reasons.append("missing_cycle_idx")
    if not np.any(charge_mask):
        invalid_reasons.append("missing_charge_segment")
    if not np.any(discharge_mask):
        invalid_reasons.append("missing_discharge_segment")
    if not np.isfinite(q_discharge) or q_discharge <= 0.0:
        invalid_reasons.append("missing_q_discharge")
    if not np.isfinite(q_charge) or q_charge <= 0.0:
        invalid_reasons.append("missing_q_charge")

    temp_max = _safe_max(temp)
    temp_rise = float(temp_max - np.nanmin(temp)) if np.isfinite(temp_max) and np.any(np.isfinite(temp)) else np.nan
    ce = float(q_discharge / q_charge) if np.isfinite(q_discharge) and np.isfinite(q_charge) and abs(q_charge) > 1.0e-8 else np.nan
    mid_voltage_dvdt = float(ic_peak_pos / max(t_seg, 1.0e-6)) if np.isfinite(ic_peak_pos) else np.nan

    return {
        "dataset": dataset,
        "batch": batch,
        "battery_id": battery_id,
        "cycle_idx": cycle_idx,
        "Q_discharge": q_discharge,
        "Q_charge": q_charge,
        "CE": ce,
        "T_CC": t_cc,
        "T_CV": t_cv,
        "T_seg": t_seg,
        "IC_peak_pos": ic_peak_pos,
        "IC_peak_amp": ic_peak_amp,
        "temp_max": temp_max,
        "temp_rise": temp_rise,
        "power_or_energy_end": power_or_energy_end,
        "dVdt_discharge_early": dvdt,
        "IC_peak_count": peak_count,
        "IC_peak_sharpness": sharpness,
        "charge_plateau_dwell": plateau_dwell,
        "mid_voltage_dvdt": mid_voltage_dvdt,
        "is_valid_cycle": len(invalid_reasons) == 0,
        "invalid_reason": ";".join(invalid_reasons),
        "protocol_id": battery_id,
    }


def _build_cycles_from_summary(frame: pd.DataFrame, batch: str, battery_id: str, dataset: str) -> pd.DataFrame:
    lookup = _build_alias_lookup(frame.columns)
    cycle_series = _pick_column(frame, lookup, "cycle_idx")
    if cycle_series is None:
        raise KeyError(f"Summary HUST table for {batch}/{battery_id} is missing cycle_idx")

    result = pd.DataFrame(
        {
            "dataset": dataset,
            "batch": batch,
            "battery_id": battery_id,
            "cycle_idx": pd.to_numeric(cycle_series, errors="coerce"),
        }
    )
    for column in CANONICAL_BASE_COLUMNS:
        if column in result.columns or column in {"Q0", "SOH", "protocol_id"}:
            continue
        source = _pick_column(frame, lookup, column)
        result[column] = source.to_numpy() if source is not None else np.nan

    result["Q_charge"] = pd.to_numeric(result["Q_charge"], errors="coerce")
    result["Q_discharge"] = pd.to_numeric(result["Q_discharge"], errors="coerce")
    result["T_CC"] = pd.to_numeric(result["T_CC"], errors="coerce")
    result["T_CV"] = pd.to_numeric(result["T_CV"], errors="coerce")
    result["T_seg"] = pd.to_numeric(result["T_seg"], errors="coerce")
    result["IC_peak_pos"] = pd.to_numeric(result["IC_peak_pos"], errors="coerce")
    result["IC_peak_amp"] = pd.to_numeric(result["IC_peak_amp"], errors="coerce")
    result["temp_max"] = pd.to_numeric(result["temp_max"], errors="coerce")
    result["temp_rise"] = pd.to_numeric(result["temp_rise"], errors="coerce")
    result["power_or_energy_end"] = pd.to_numeric(result["power_or_energy_end"], errors="coerce")
    result["dVdt_discharge_early"] = pd.to_numeric(result["dVdt_discharge_early"], errors="coerce")

    result["CE"] = pd.to_numeric(result["CE"], errors="coerce")
    ce_mask = ~np.isfinite(result["CE"].to_numpy())
    q_discharge = result["Q_discharge"].to_numpy(dtype=np.float32)
    q_charge = result["Q_charge"].to_numpy(dtype=np.float32)
    result.loc[ce_mask, "CE"] = np.divide(
        q_discharge[ce_mask],
        q_charge[ce_mask],
        out=np.full(np.count_nonzero(ce_mask), np.nan, dtype=np.float32),
        where=np.abs(q_charge[ce_mask]) > 1.0e-8,
    )

    result["T_seg"] = result["T_seg"].fillna(result["T_CC"] + result["T_CV"])
    result["IC_peak_count"] = pd.to_numeric(result["IC_peak_count"], errors="coerce")
    result["IC_peak_count"] = result["IC_peak_count"].fillna((result["IC_peak_amp"].fillna(0.0) > 0.0).astype(np.float32))
    result["IC_peak_sharpness"] = pd.to_numeric(result["IC_peak_sharpness"], errors="coerce")
    missing_sharpness = ~np.isfinite(result["IC_peak_sharpness"].to_numpy())
    result.loc[missing_sharpness, "IC_peak_sharpness"] = np.divide(
        result.loc[missing_sharpness, "IC_peak_amp"].fillna(0.0).to_numpy(dtype=np.float32),
        np.maximum(np.abs(result.loc[missing_sharpness, "IC_peak_pos"].fillna(0.0).to_numpy(dtype=np.float32)), 1.0e-6),
    )
    result["charge_plateau_dwell"] = pd.to_numeric(result["charge_plateau_dwell"], errors="coerce")
    missing_plateau = ~np.isfinite(result["charge_plateau_dwell"].to_numpy())
    result.loc[missing_plateau, "charge_plateau_dwell"] = np.divide(
        result.loc[missing_plateau, "T_CV"].fillna(0.0).to_numpy(dtype=np.float32),
        np.maximum(
            (
                result.loc[missing_plateau, "T_CC"].fillna(0.0).to_numpy(dtype=np.float32)
                + result.loc[missing_plateau, "T_CV"].fillna(0.0).to_numpy(dtype=np.float32)
            ),
            1.0e-6,
        ),
    )
    result["mid_voltage_dvdt"] = pd.to_numeric(result["mid_voltage_dvdt"], errors="coerce")
    missing_mid = ~np.isfinite(result["mid_voltage_dvdt"].to_numpy())
    result.loc[missing_mid, "mid_voltage_dvdt"] = np.divide(
        result.loc[missing_mid, "IC_peak_pos"].fillna(0.0).to_numpy(dtype=np.float32),
        np.maximum(result.loc[missing_mid, "T_seg"].fillna(0.0).to_numpy(dtype=np.float32), 1.0e-6),
    )

    if "invalid_reason" in result.columns:
        result["invalid_reason"] = result["invalid_reason"].fillna("")
    else:
        result["invalid_reason"] = ""
    if "is_valid_cycle" in result.columns:
        result["is_valid_cycle"] = result["is_valid_cycle"].map(
            lambda value: True if pd.isna(value) else bool(value)
        ).astype(bool)
    else:
        result["is_valid_cycle"] = True

    missing_charge = (~np.isfinite(result["Q_charge"])) | (result["Q_charge"] <= 0.0)
    missing_discharge = (~np.isfinite(result["Q_discharge"])) | (result["Q_discharge"] <= 0.0)
    missing_stage = (~np.isfinite(result["T_CC"])) & (~np.isfinite(result["T_CV"]))
    invalid_cycle = result["cycle_idx"].isna()
    invalid_reason = result["invalid_reason"].astype(str).tolist()
    for idx in range(len(result)):
        reasons = [token for token in invalid_reason[idx].split(";") if token]
        if bool(missing_charge.iloc[idx]):
            reasons.append("missing_q_charge")
        if bool(missing_discharge.iloc[idx]):
            reasons.append("missing_q_discharge")
        if bool(missing_stage.iloc[idx]):
            reasons.append("missing_charge_stage")
        if bool(invalid_cycle.iloc[idx]):
            reasons.append("missing_cycle_idx")
        if reasons:
            result.at[idx, "is_valid_cycle"] = False
            result.at[idx, "invalid_reason"] = ";".join(sorted(set(reasons)))

    result["protocol_id"] = battery_id
    return result


def _build_cycles_from_pickled_cell(cell: dict[str, object], batch: str, battery_id: str, dataset: str) -> pd.DataFrame:
    cycle_map = cell["data"]
    if not isinstance(cycle_map, dict):
        raise TypeError(f"Expected 'data' to be a dict for {battery_id}, got {type(cycle_map)}")
    grouped_rows = []
    for cycle_key in sorted(cycle_map):
        cycle_df = cycle_map[cycle_key]
        if not isinstance(cycle_df, pd.DataFrame):
            raise TypeError(f"Expected cycle data frame for {battery_id} cycle {cycle_key}, got {type(cycle_df)}")
        grouped_rows.append(_build_cycle_from_samples(cycle_df, batch=batch, battery_id=battery_id, dataset=dataset))
    return pd.DataFrame(grouped_rows)


def build_hust_canonical_table(raw_root: str | Path, dataset: str = "hust") -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for source in discover_hust_sources(raw_root):
        if source.file_type == "pkl_cell":
            cell = _load_pickled_hust_cell(source)
            battery_frame = _build_cycles_from_pickled_cell(cell, source.batch, source.battery_id, dataset)
        else:
            raw_frame = _load_battery_frame(source)
            lookup = _build_alias_lookup(raw_frame.columns)
            cycle_series = _pick_column(raw_frame, lookup, "cycle_idx")
            if cycle_series is None:
                raise KeyError(f"HUST raw table for {source.batch}/{source.battery_id} is missing a cycle index column")

            has_trace_columns = any(key in lookup for key in ["time_s", "voltage_v", "current_a"])
            cycle_counts = pd.to_numeric(cycle_series, errors="coerce").value_counts(dropna=False)
            looks_like_summary = (
                any(key in lookup for key in ["Q_discharge", "Q_charge", "T_CC", "T_CV", "IC_peak_pos"])
                and (not has_trace_columns or int(cycle_counts.max()) == 1)
            )
            if looks_like_summary:
                battery_frame = _build_cycles_from_summary(raw_frame, source.batch, source.battery_id, dataset)
            else:
                grouped_rows = []
                for _, cycle_df in raw_frame.groupby(pd.to_numeric(cycle_series, errors="coerce")):
                    grouped_rows.append(_build_cycle_from_samples(cycle_df, source.batch, source.battery_id, dataset))
                battery_frame = pd.DataFrame(grouped_rows)

        battery_frame = battery_frame.sort_values("cycle_idx").reset_index(drop=True)
        valid_q = battery_frame.loc[
            battery_frame["is_valid_cycle"].astype(bool) & np.isfinite(pd.to_numeric(battery_frame["Q_discharge"], errors="coerce")),
            "Q_discharge",
        ].astype(float)
        if valid_q.empty:
            q0 = np.nan
        elif len(valid_q) >= 3:
            q0 = float(np.median(valid_q.iloc[:3].to_numpy(dtype=np.float32)))
        else:
            q0 = float(valid_q.iloc[0])
        battery_frame["Q0"] = q0
        battery_frame["SOH"] = np.divide(
            battery_frame["Q_discharge"].astype(np.float32).to_numpy(),
            np.full(len(battery_frame), q0, dtype=np.float32),
            out=np.full(len(battery_frame), np.nan, dtype=np.float32),
            where=np.isfinite(q0) and abs(q0) > 1.0e-8,
        )
        tables.append(battery_frame.reindex(columns=CANONICAL_BASE_COLUMNS))

    if not tables:
        raise RuntimeError(f"No HUST raw files were discovered under {raw_root}")
    combined = pd.concat(tables, ignore_index=True)
    combined = combined.sort_values(["batch", "battery_id", "cycle_idx"]).reset_index(drop=True)
    return combined


def summarize_hust_table(frame: pd.DataFrame) -> dict[str, object]:
    valid_mask = frame["is_valid_cycle"].astype(bool) if "is_valid_cycle" in frame.columns else np.ones(len(frame), dtype=bool)
    feature_columns = [
        "Q_discharge",
        "Q_charge",
        "CE",
        "T_CC",
        "T_CV",
        "T_seg",
        "IC_peak_pos",
        "IC_peak_amp",
        "temp_max",
        "temp_rise",
        "power_or_energy_end",
        "dVdt_discharge_early",
        "IC_peak_count",
        "IC_peak_sharpness",
        "charge_plateau_dwell",
        "mid_voltage_dvdt",
    ]
    per_battery_valid_ratio = (
        frame.assign(is_valid_cycle=valid_mask)
        .groupby("battery_id", sort=True)["is_valid_cycle"]
        .mean()
        .round(6)
        .to_dict()
    )
    feature_coverage = frame.loc[:, feature_columns].notna().mean().round(6).to_dict()
    return {
        "num_batteries": int(frame["battery_id"].astype(str).nunique()),
        "num_rows": int(len(frame)),
        "num_valid_rows": int(np.count_nonzero(valid_mask)),
        "per_battery_valid_ratio": per_battery_valid_ratio,
        "feature_coverage": feature_coverage,
    }
