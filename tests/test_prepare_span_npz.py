"""Tests for task-aware SPAN npz preparation helpers."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import shutil
import uuid

import numpy as np
import pandas as pd

from src.scripts.prepare_span_npz import _filter_batches, _infer_task_batches, run_transfer_task


def test_simple_intra_xjtu_defaults_select_batch_1_to_batch_2():
    args = Namespace(task_mode="simple_intra_xjtu", source_batches=None, target_batches=None)
    _infer_task_batches(args)
    assert args.source_batches == ["Batch-1"]
    assert args.target_batches == ["Batch-2"]


def test_advanced_intra_xjtu_defaults_select_batch_3_as_target():
    args = Namespace(task_mode="advanced_intra_xjtu", source_batches=None, target_batches=None)
    _infer_task_batches(args)
    assert args.source_batches == ["Batch-1", "Batch-2"]
    assert args.target_batches == ["Batch-3"]


def test_run_transfer_task_saves_support_and_query_without_battery_leakage():
    tmp_path = _make_local_tmp_dir("prepare_npz")
    frame = _toy_task_frame()
    args = Namespace(
        task_mode="simple_intra_xjtu",
        feature_set="base8",
        dataset_name="xjtu",
        target_dataset_name="xjtu",
        source_batches=["Batch-1"],
        target_batches=["Batch-2"],
        lookback=3,
        horizons=[1, 2],
        target_battery_budget=1,
        seed=11,
        source_val_ratio=0.5,
        source_domain_label="source",
        target_domain_label="target",
        target_prefix_ratio=0.5,
        prefix="demo",
    )

    source_frame = _filter_batches(frame, args.source_batches)
    target_frame = _filter_batches(frame, args.target_batches)
    try:
        run_transfer_task(
            args=args,
            source_frame=source_frame,
            target_frame=target_frame,
            feature_columns=[
                "Q_discharge",
                "Q_charge",
                "CE",
                "T_CC",
                "T_CV",
                "T_seg",
                "IC_peak_pos",
                "IC_peak_amp",
            ],
            output_dir=tmp_path,
        )

        support = np.load(tmp_path / "demo_target_support.npz", allow_pickle=True)
        query = np.load(tmp_path / "demo_target_query.npz", allow_pickle=True)
        support_batteries = set(support["battery_name"].astype(str).tolist())
        query_batteries = set(query["battery_name"].astype(str).tolist())
        support_protocols = set(support["protocol_id"].astype(str).tolist())
        query_protocols = set(query["protocol_id"].astype(str).tolist())
        assert support_batteries
        assert query_batteries == support_batteries
        assert support_protocols == support_batteries
        assert query_protocols == query_batteries
        for battery_name in sorted(support_batteries):
            support_cycles = support["anchor_cycle_idx"][support["battery_name"].astype(str) == battery_name]
            query_cycles = query["anchor_cycle_idx"][query["battery_name"].astype(str) == battery_name]
            assert support_cycles.size > 0
            assert query_cycles.size > 0
            assert int(np.max(support_cycles)) < int(np.min(query_cycles))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def _toy_task_frame() -> pd.DataFrame:
    rows = []
    for batch_name, battery_prefix in [("Batch-1", "B1"), ("Batch-2", "B2"), ("Batch-3", "B3")]:
        for battery_idx in range(2):
            battery_name = f"{battery_prefix}_{battery_idx}"
            for cycle_idx in range(1, 13):
                base = 1.0 - 0.01 * cycle_idx - 0.02 * battery_idx
                rows.append(
                    {
                        "battery_id": battery_name,
                        "batch": batch_name,
                        "cycle_idx": cycle_idx,
                        "SOH": base,
                        "Q_discharge": base,
                        "Q_charge": base + 0.01,
                        "CE": 0.99,
                        "T_CC": 2.0 + 0.1 * cycle_idx,
                        "T_CV": 1.0 + 0.05 * cycle_idx,
                        "T_seg": 3.0 + 0.05 * cycle_idx,
                        "IC_peak_pos": 0.5 + 0.01 * cycle_idx,
                        "IC_peak_amp": 1.0 - 0.02 * cycle_idx,
                    }
                )
    return pd.DataFrame(rows)


def _make_local_tmp_dir(name: str) -> Path:
    path = Path("tests") / ".tmp" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path
