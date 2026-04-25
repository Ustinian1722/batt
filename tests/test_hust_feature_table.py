"""Tests for HUST canonical feature-table building."""

from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import numpy as np
import pandas as pd

from src.data.hust import build_hust_canonical_table, summarize_hust_table


def test_build_hust_feature_table_from_summary_rows():
    tmp_path = _make_local_tmp_dir("hust_table")
    raw_root = tmp_path / "raw"
    batch_dir = raw_root / "Batch-H1"
    batch_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "cycle_idx": 1,
                "Q_discharge": 1.00,
                "Q_charge": 1.02,
                "T_CC": 10.0,
                "T_CV": 2.0,
                "T_seg": 12.0,
                "IC_peak_pos": 3.5,
                "IC_peak_amp": 0.8,
                "temp_max": 27.0,
                "temp_rise": 1.0,
                "power_or_energy_end": 4.0,
                "dVdt_discharge_early": -0.12,
            },
            {
                "cycle_idx": 2,
                "Q_discharge": 0.98,
                "Q_charge": 1.01,
                "T_CC": 10.5,
                "T_CV": 2.0,
                "T_seg": 12.5,
                "IC_peak_pos": 3.4,
                "IC_peak_amp": 0.75,
                "temp_max": 27.5,
                "temp_rise": 1.1,
                "power_or_energy_end": 3.9,
                "dVdt_discharge_early": -0.13,
            },
            {
                "cycle_idx": 3,
                "Q_discharge": 0.97,
                "Q_charge": 1.00,
                "T_CC": 10.7,
                "T_CV": 2.1,
                "T_seg": 12.8,
                "IC_peak_pos": 3.3,
                "IC_peak_amp": 0.73,
                "temp_max": 28.0,
                "temp_rise": 1.2,
                "power_or_energy_end": 3.8,
                "dVdt_discharge_early": -0.14,
            },
        ]
    ).to_csv(batch_dir / "cell_A.csv", index=False)

    try:
        frame = build_hust_canonical_table(raw_root)
        assert list(frame["protocol_id"].astype(str).unique()) == ["cell_A"]
        assert np.all(np.diff(frame["cycle_idx"].to_numpy(dtype=np.int64)) > 0)
        assert bool(frame["is_valid_cycle"].all())
        expected_q0 = float(np.median([1.00, 0.98, 0.97]))
        np.testing.assert_allclose(frame["Q0"].to_numpy(dtype=np.float32), expected_q0)
        np.testing.assert_allclose(frame["SOH"].iloc[0], frame["Q_discharge"].iloc[0] / expected_q0)
        summary = summarize_hust_table(frame)
        assert summary["num_batteries"] == 1
        assert summary["num_valid_rows"] == 3
        assert summary["feature_coverage"]["Q_discharge"] == 1.0
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_build_hust_feature_table_marks_invalid_rows():
    tmp_path = _make_local_tmp_dir("hust_invalid")
    raw_root = tmp_path / "raw"
    batch_dir = raw_root / "Batch-H1"
    batch_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"cycle_idx": 1, "Q_discharge": 1.0, "Q_charge": 1.01, "T_CC": 9.0, "T_CV": 2.0, "IC_peak_pos": 3.3, "IC_peak_amp": 0.7},
            {"cycle_idx": 2, "Q_discharge": np.nan, "Q_charge": 1.00, "T_CC": 9.1, "T_CV": 2.0, "IC_peak_pos": 3.2, "IC_peak_amp": 0.6},
            {"cycle_idx": 3, "Q_discharge": 0.95, "Q_charge": 0.98, "T_CC": np.nan, "T_CV": np.nan, "IC_peak_pos": 3.1, "IC_peak_amp": 0.5},
        ]
    ).to_csv(batch_dir / "cell_B.csv", index=False)

    try:
        frame = build_hust_canonical_table(raw_root)
        invalid = frame.loc[~frame["is_valid_cycle"].astype(bool)].reset_index(drop=True)
        assert len(invalid) == 2
        assert "missing_q_discharge" in invalid.loc[0, "invalid_reason"]
        assert "missing_charge_stage" in invalid.loc[1, "invalid_reason"]
        assert frame["protocol_id"].astype(str).eq(frame["battery_id"].astype(str)).all()
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def _make_local_tmp_dir(name: str) -> Path:
    path = Path("tests") / ".tmp" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path
