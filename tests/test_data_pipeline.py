"""Tests for dual-track data and evaluation behavior."""

from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import numpy as np
from omegaconf import OmegaConf

from src.data.datamodule import SOHDataModule
from src.data.features import HUST_IC_EXTRA_COLUMNS, HUST_RUNTIME_EXTRA_COLUMNS, XJTU_PLUS_EXTRA_COLUMNS, prepare_feature_frame, resolve_feature_columns
from src.data.splits import subset_to_numpy_indices


def test_xjtu_plus_feature_columns_are_stable_and_causal():
    frame = prepare_feature_frame(
        frame=_toy_feature_frame(),
        feature_set="xjtu_plus",
    )
    assert resolve_feature_columns("base8") == [
        "Q_discharge",
        "Q_charge",
        "CE",
        "T_CC",
        "T_CV",
        "T_seg",
        "IC_peak_pos",
        "IC_peak_amp",
    ]
    assert resolve_feature_columns("xjtu_plus")[-3:] == XJTU_PLUS_EXTRA_COLUMNS

    mutated = _toy_feature_frame()
    mutated.loc[mutated["cycle_idx"] == 5, "Q_discharge"] = 9.9
    mutated_frame = prepare_feature_frame(mutated, feature_set="xjtu_plus")

    prefix = frame[frame["cycle_idx"] < 5]
    mutated_prefix = mutated_frame[mutated_frame["cycle_idx"] < 5]
    np.testing.assert_allclose(prefix["delta_Q"].to_numpy(), mutated_prefix["delta_Q"].to_numpy())
    np.testing.assert_allclose(prefix["local_capacity_slope"].to_numpy(), mutated_prefix["local_capacity_slope"].to_numpy())


def test_transfer_datamodule_keeps_target_query_out_of_validation_and_calibration():
    tmp_path = _make_local_tmp_dir("data_pipeline")
    source_train = _write_payload(tmp_path / "source_train.npz", "s0", [1, 2], feature_dim=8)
    source_val = _write_payload(tmp_path / "source_val.npz", "s1", [3, 4], feature_dim=8)
    target_support = _write_payload(
        tmp_path / "target_support.npz",
        ["t0", "t0", "t1", "t1"],
        [10, 20, 10, 20],
        feature_dim=8,
    )
    target_query = _write_payload(tmp_path / "target_query.npz", "tq", [30, 40], feature_dim=8)

    data_cfg = OmegaConf.create(
        {
            "lookback": 3,
            "horizons": [1, 2],
            "input_dim": 8,
            "soh_feature_index": None,
            "protocol_key": "battery_name",
            "source_train_path": str(source_train),
            "source_val_path": str(source_val),
            "target_support_path": str(target_support),
            "target_query_path": str(target_query),
            "target_adapt_path": None,
            "target_calib_path": None,
            "normalization": {"type": "zscore", "eps": 1.0e-8},
            "split": {"adapt_ratio": 0.5, "calib_ratio": 0.5, "mode": "prefix", "seed": 7},
            "dataloader": {
                "batch_size": 2,
                "num_workers": 0,
                "pin_memory": False,
                "persistent_workers": False,
                "drop_last": False,
            },
        }
    )
    train_cfg = OmegaConf.create({})
    transfer_cfg = OmegaConf.create({"enabled": True, "source_batch_size": None, "target_batch_size": None})

    try:
        datamodule = SOHDataModule(data_cfg, train_cfg, transfer_cfg)
        datamodule.setup("fit")

        val_loader = datamodule.val_dataloader()
        calib_loader = datamodule.calibration_dataloader()
        test_loader = datamodule.test_dataloader()
        assert val_loader is not None and calib_loader is not None and test_loader is not None

        assert val_loader.dataset is datamodule.get_split_dataset("source_val")
        assert test_loader.dataset is datamodule.get_split_dataset("target_query")
        assert datamodule.num_protocols >= 2

        adapt_indices = subset_to_numpy_indices(datamodule.get_split_dataset("target_adapt"))
        calib_indices = subset_to_numpy_indices(datamodule.get_split_dataset("target_calib"))
        assert adapt_indices.size > 0 and calib_indices.size > 0
        assert np.intersect1d(adapt_indices, calib_indices).size == 0
        assert len(calib_loader.dataset) == len(calib_indices)
        assert len(test_loader.dataset) == len(datamodule.get_split_dataset("target_query"))
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def test_hust_feature_sets_have_stable_dims_and_causal_prefix():
    frame = prepare_feature_frame(_toy_feature_frame(), feature_set="hust_full")
    assert resolve_feature_columns("hust_ic") == [
        "Q_discharge",
        "Q_charge",
        "CE",
        "T_CC",
        "T_CV",
        "T_seg",
        "IC_peak_pos",
        "IC_peak_amp",
        *HUST_IC_EXTRA_COLUMNS,
    ]
    assert resolve_feature_columns("hust_runtime")[-4:] == HUST_RUNTIME_EXTRA_COLUMNS
    assert frame.shape[1] >= len(resolve_feature_columns("hust_full"))

    mutated = _toy_feature_frame()
    mutated.loc[mutated["cycle_idx"] == 5, "IC_peak_amp"] = 9.9
    mutated_frame = prepare_feature_frame(mutated, feature_set="hust_full")

    prefix = frame[frame["cycle_idx"] < 5]
    mutated_prefix = mutated_frame[mutated_frame["cycle_idx"] < 5]
    for column in HUST_IC_EXTRA_COLUMNS + HUST_RUNTIME_EXTRA_COLUMNS:
        np.testing.assert_allclose(prefix[column].to_numpy(), mutated_prefix[column].to_numpy())


def _toy_feature_frame():
    rows = []
    for cycle_idx, q_discharge in enumerate([1.00, 0.98, 0.96, 0.94, 0.92], start=1):
        rows.append(
            {
                "battery_id": "B1",
                "cycle_idx": cycle_idx,
                "SOH": q_discharge,
                "Q_discharge": q_discharge,
                "Q_charge": q_discharge + 0.01,
                "CE": 0.99,
                "T_CC": 2.0 + 0.1 * cycle_idx,
                "T_CV": 1.0 + 0.05 * cycle_idx,
                "T_seg": 3.0 + 0.05 * cycle_idx,
                "IC_peak_pos": 0.5 + 0.01 * cycle_idx,
                "IC_peak_amp": 1.0 - 0.02 * cycle_idx,
                "temp_max": 25.0 + 0.2 * cycle_idx,
                "temp_rise": 1.0 + 0.1 * cycle_idx,
                "power_or_energy_end": 5.0 - 0.1 * cycle_idx,
                "dVdt_discharge_early": -0.02 * cycle_idx,
            }
        )
    import pandas as pd

    return pd.DataFrame(rows)


def _write_payload(path: Path, battery_names, cycle_values, feature_dim: int) -> Path:
    if isinstance(battery_names, str):
        battery_names = [battery_names] * len(cycle_values)
    x_hist = np.stack([np.full((3, feature_dim), fill_value=index + 1, dtype=np.float32) for index in range(len(cycle_values))])
    y_future = np.stack([np.array([0.9 - 0.01 * index, 0.88 - 0.01 * index], dtype=np.float32) for index in range(len(cycle_values))])
    np.savez(
        path,
        X=x_hist,
        Y=y_future,
        anchor_soh=np.array([0.95 - 0.01 * index for index in range(len(cycle_values))], dtype=np.float32),
        cell_ids=np.array(battery_names, dtype=object),
        anchor_cycle_idx=np.array(cycle_values, dtype=np.int64),
        battery_name=np.array(battery_names, dtype=object),
        batch_name=np.array(["Batch-1"] * len(cycle_values), dtype=object),
        domain=np.array(["source" if "s" in str(name) else "target" for name in battery_names], dtype=object),
    )
    return path


def _make_local_tmp_dir(name: str) -> Path:
    path = Path("tests") / ".tmp" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path
