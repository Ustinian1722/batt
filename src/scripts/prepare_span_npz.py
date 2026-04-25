"""Build track-aware SOH `.npz` splits from feature tables."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd

from src.data.features import available_feature_sets, prepare_feature_frame, resolve_feature_columns
from src.utils.io import ensure_dir, save_json


TASK_MODES = {
    "source_only",
    "simple_intra_xjtu",
    "advanced_intra_xjtu",
    "external_validation",
}

DEFAULT_TASK_BATCHES = {
    "simple_intra_xjtu": {
        "source_batches": ["Batch-1"],
        "target_batches": ["Batch-2"],
    },
    "advanced_intra_xjtu": {
        "source_batches": ["Batch-1", "Batch-2"],
        "target_batches": ["Batch-3"],
    },
    "external_validation": {
        "source_batches": ["Batch-1", "Batch-2"],
        "target_batches": [],
    },
}


def battery_level_split(battery_names: Sequence[str], train_ratio: float, val_ratio: float, seed: int) -> dict[str, list[str]]:
    unique_names = np.array(sorted(set(map(str, battery_names))), dtype=object)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_names)
    n_total = len(unique_names)
    if n_total < 3:
        raise ValueError("source_only split requires at least 3 batteries")
    n_train = max(1, int(round(n_total * train_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    n_train = min(n_train, n_total - 2)
    n_val = min(n_val, n_total - n_train - 1)
    return {
        "train": unique_names[:n_train].tolist(),
        "val": unique_names[n_train : n_train + n_val].tolist(),
        "test": unique_names[n_train + n_val :].tolist(),
    }


def train_val_split(battery_names: Sequence[str], val_ratio: float, seed: int) -> dict[str, list[str]]:
    unique_names = np.array(sorted(set(map(str, battery_names))), dtype=object)
    if len(unique_names) < 2:
        raise ValueError("train_val split requires at least 2 batteries")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_names)
    n_val = max(1, min(len(unique_names) - 1, int(round(len(unique_names) * val_ratio))))
    return {
        "train": unique_names[:-n_val].tolist(),
        "val": unique_names[-n_val:].tolist(),
    }


def support_query_split(
    battery_names: Sequence[str],
    support_count: int,
    seed: int,
) -> dict[str, list[str]]:
    unique_names = np.array(sorted(set(map(str, battery_names))), dtype=object)
    if support_count <= 0:
        raise ValueError("support_count must be positive")
    if support_count > len(unique_names):
        raise ValueError("support_count cannot exceed the number of target batteries")
    rng = np.random.default_rng(seed)
    shuffled = unique_names.copy()
    rng.shuffle(shuffled)
    return {
        "target_support": shuffled[:support_count].tolist(),
        "target_query": shuffled[:support_count].tolist(),
    }


def prefix_cycle_split(
    frame: pd.DataFrame,
    battery_names: Sequence[str],
    lookback: int,
    horizons: Sequence[int],
    prefix_ratio: float,
) -> dict[str, pd.DataFrame]:
    selected = frame[frame["battery_id"].astype(str).isin([str(name) for name in battery_names])].copy()
    support_parts: list[pd.DataFrame] = []
    query_parts: list[pd.DataFrame] = []
    min_cycles = lookback + max(horizons)
    for _, battery_df in selected.groupby("battery_id", sort=False):
        battery_df = battery_df.sort_values("cycle_idx").reset_index(drop=True)
        if len(battery_df) < 2 * min_cycles:
            continue
        split_idx = int(round(len(battery_df) * float(prefix_ratio)))
        split_idx = max(min_cycles, split_idx)
        split_idx = min(len(battery_df) - min_cycles, split_idx)
        support_parts.append(battery_df.iloc[:split_idx].copy())
        query_parts.append(battery_df.iloc[split_idx:].copy())
    if not support_parts or not query_parts:
        raise RuntimeError("Target prefix split produced no support/query cycles; adjust budget, prefix ratio, or lookback")
    return {
        "target_support": pd.concat(support_parts, ignore_index=True),
        "target_query": pd.concat(query_parts, ignore_index=True),
    }


def create_windows(
    frame: pd.DataFrame,
    lookback: int,
    horizons: Sequence[int],
    feature_columns: Sequence[str],
    domain_label: str,
) -> dict[str, np.ndarray]:
    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    y_last_list: List[float] = []
    cell_ids: List[str] = []
    cycle_idx: List[int] = []
    battery_name: List[str] = []
    protocol_id: List[str] = []
    batch_name: List[str] = []
    domain: List[str] = []

    max_horizon = max(horizons)
    for battery_id, battery_df in frame.groupby("battery_id"):
        battery_df = battery_df.sort_values("cycle_idx").reset_index(drop=True)
        features = battery_df.loc[:, feature_columns].to_numpy(dtype=np.float32)
        soh = battery_df.loc[:, "SOH"].to_numpy(dtype=np.float32)
        cycles = battery_df.loc[:, "cycle_idx"].to_numpy(dtype=np.int64)
        batch = str(battery_df.loc[0, "batch"]) if "batch" in battery_df.columns else ""
        if len(battery_df) < lookback + max_horizon:
            continue
        for t in range(lookback - 1, len(battery_df) - max_horizon):
            x_list.append(features[t - lookback + 1 : t + 1])
            y_list.append(np.array([soh[t + horizon] for horizon in horizons], dtype=np.float32))
            y_last_list.append(float(soh[t]))
            cell_ids.append(str(battery_id))
            cycle_idx.append(int(cycles[t]))
            battery_name.append(str(battery_id))
            protocol_id.append(str(battery_id))
            batch_name.append(batch)
            domain.append(domain_label)

    if not x_list:
        raise RuntimeError("No sliding windows were created; check lookback/horizons and valid cycles")
    return {
        "X": np.stack(x_list).astype(np.float32),
        "Y": np.stack(y_list).astype(np.float32),
        "anchor_soh": np.asarray(y_last_list, dtype=np.float32),
        "cell_ids": np.asarray(cell_ids, dtype=object),
        "anchor_cycle_idx": np.asarray(cycle_idx, dtype=np.int64),
        "battery_name": np.asarray(battery_name, dtype=object),
        "protocol_id": np.asarray(protocol_id, dtype=object),
        "batch_name": np.asarray(batch_name, dtype=object),
        "domain": np.asarray(domain, dtype=object),
    }


def _split_arg(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    return [value for value in values if value]


def _filter_batches(frame: pd.DataFrame, batches: Sequence[str]) -> pd.DataFrame:
    if not batches:
        return frame.copy()
    batch_column = "batch" if "batch" in frame.columns else "batch_name"
    if batch_column not in frame.columns:
        raise KeyError("Batch filtering requires a 'batch' or 'batch_name' column")
    return frame[frame[batch_column].astype(str).isin([str(batch) for batch in batches])].copy()


def _build_transfer_manifest(
    args: argparse.Namespace,
    source_batteries: dict[str, list[str]],
    target_batteries: dict[str, list[str]],
    feature_columns: Sequence[str],
) -> dict[str, object]:
    return {
        "task_mode": args.task_mode,
        "feature_set": args.feature_set,
        "feature_columns": list(feature_columns),
        "source_dataset": args.dataset_name,
        "target_dataset": args.target_dataset_name or args.dataset_name,
        "source_batches": list(args.source_batches),
        "target_batches": list(args.target_batches),
        "source_batteries": source_batteries,
        "target_batteries": target_batteries,
        "lookback": args.lookback,
        "horizons": list(args.horizons),
        "target_battery_budget": int(args.target_battery_budget),
        "target_prefix_ratio": float(args.target_prefix_ratio),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare track-aware npz splits from a feature table")
    parser.add_argument("--feature-table", type=str, required=True)
    parser.add_argument("--target-feature-table", type=str, default=None)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--task-mode", type=str, default="source_only", choices=sorted(TASK_MODES))
    parser.add_argument("--dataset-name", type=str, default="xjtu")
    parser.add_argument("--target-dataset-name", type=str, default=None)
    parser.add_argument("--feature-set", type=str, default="base8", choices=available_feature_sets())
    parser.add_argument("--lookback", type=int, default=15)
    parser.add_argument("--horizons", type=int, nargs="+", default=[5, 10, 15, 20])
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--source-val-ratio", type=float, default=0.2)
    parser.add_argument("--target-battery-budget", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--valid-only", action="store_true")
    parser.add_argument("--source-domain-label", type=str, default="source")
    parser.add_argument("--target-domain-label", type=str, default="target")
    parser.add_argument("--source-batches", type=str, nargs="*", default=None)
    parser.add_argument("--target-batches", type=str, nargs="*", default=None)
    parser.add_argument("--target-prefix-ratio", type=float, default=0.5)
    parser.add_argument("--prefix", type=str, default="span_bridge")
    return parser.parse_args()


def _load_frame(path: str, valid_only: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if valid_only and "is_valid_cycle" in frame.columns:
        frame = frame[frame["is_valid_cycle"] == True].copy()
    return frame


def _ensure_required_columns(frame: pd.DataFrame, feature_columns: Sequence[str]) -> None:
    required = ["battery_id", "cycle_idx", "SOH", *feature_columns]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise KeyError(f"Feature table is missing required columns: {missing_columns}")


def _infer_task_batches(args: argparse.Namespace) -> None:
    defaults = DEFAULT_TASK_BATCHES.get(args.task_mode, {})
    if not args.source_batches:
        args.source_batches = defaults.get("source_batches", [])
    if not args.target_batches:
        args.target_batches = defaults.get("target_batches", [])
    args.source_batches = _split_arg(args.source_batches)
    args.target_batches = _split_arg(args.target_batches)


def _save_payloads(
    output_dir: Path,
    prefix: str,
    payloads: dict[str, dict[str, np.ndarray]],
) -> None:
    for split_name, payload in payloads.items():
        np.savez(output_dir / f"{prefix}_{split_name}.npz", **payload)


def run_source_only(args: argparse.Namespace, frame: pd.DataFrame, feature_columns: Sequence[str], output_dir: Path) -> None:
    split = battery_level_split(frame["battery_id"].astype(str).tolist(), args.train_ratio, args.val_ratio, args.seed)
    payloads = {}
    for split_name, batteries in split.items():
        split_frame = frame[frame["battery_id"].astype(str).isin(batteries)].copy()
        payloads[split_name] = create_windows(
            split_frame,
            lookback=args.lookback,
            horizons=args.horizons,
            feature_columns=feature_columns,
            domain_label=args.source_domain_label,
        )
    _save_payloads(output_dir, args.prefix, payloads)
    save_json(
        {
            "task_mode": args.task_mode,
            "feature_set": args.feature_set,
            "feature_columns": list(feature_columns),
            "dataset_name": args.dataset_name,
            "lookback": args.lookback,
            "horizons": list(args.horizons),
            "battery_split": split,
        },
        output_dir / f"{args.prefix}_splits.json",
    )


def run_transfer_task(
    args: argparse.Namespace,
    source_frame: pd.DataFrame,
    target_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    output_dir: Path,
) -> None:
    source_batteries = train_val_split(
        source_frame["battery_id"].astype(str).tolist(),
        val_ratio=float(args.source_val_ratio),
        seed=int(args.seed),
    )
    target_batteries = support_query_split(
        target_frame["battery_id"].astype(str).tolist(),
        support_count=int(args.target_battery_budget),
        seed=int(args.seed),
    )
    target_prefix_frames = prefix_cycle_split(
        frame=target_frame,
        battery_names=target_batteries["target_support"],
        lookback=int(args.lookback),
        horizons=args.horizons,
        prefix_ratio=float(args.target_prefix_ratio),
    )
    target_batteries["target_query"] = list(target_batteries["target_support"])
    payloads = {
        "source_train": create_windows(
            source_frame[source_frame["battery_id"].astype(str).isin(source_batteries["train"])].copy(),
            lookback=args.lookback,
            horizons=args.horizons,
            feature_columns=feature_columns,
            domain_label=args.source_domain_label,
        ),
        "source_val": create_windows(
            source_frame[source_frame["battery_id"].astype(str).isin(source_batteries["val"])].copy(),
            lookback=args.lookback,
            horizons=args.horizons,
            feature_columns=feature_columns,
            domain_label=args.source_domain_label,
        ),
        "target_support": create_windows(
            target_prefix_frames["target_support"],
            lookback=args.lookback,
            horizons=args.horizons,
            feature_columns=feature_columns,
            domain_label=args.target_domain_label,
        ),
        "target_query": create_windows(
            target_prefix_frames["target_query"],
            lookback=args.lookback,
            horizons=args.horizons,
            feature_columns=feature_columns,
            domain_label=args.target_domain_label,
        ),
    }
    _save_payloads(output_dir, args.prefix, payloads)
    save_json(
        _build_transfer_manifest(args, source_batteries, target_batteries, feature_columns),
        output_dir / f"{args.prefix}_splits.json",
    )


def main() -> None:
    args = parse_args()
    _infer_task_batches(args)
    feature_columns = resolve_feature_columns(args.feature_set)

    source_frame = prepare_feature_frame(_load_frame(args.feature_table, args.valid_only), args.feature_set)
    _ensure_required_columns(source_frame, feature_columns)
    output_dir = ensure_dir(args.output_dir)

    if args.task_mode == "source_only":
        filtered_source = _filter_batches(source_frame, args.source_batches)
        run_source_only(args, filtered_source, feature_columns, output_dir)
        return

    filtered_source = _filter_batches(source_frame, args.source_batches)
    target_table = args.target_feature_table or args.feature_table
    target_dataset = args.target_dataset_name or args.dataset_name
    target_frame = prepare_feature_frame(_load_frame(target_table, args.valid_only), args.feature_set)
    target_frame = _filter_batches(target_frame, args.target_batches)
    _ensure_required_columns(filtered_source, feature_columns)
    _ensure_required_columns(target_frame, feature_columns)
    if filtered_source.empty or target_frame.empty:
        raise RuntimeError("Source or target frame is empty after task-mode filtering")
    args.target_dataset_name = target_dataset
    run_transfer_task(args, filtered_source, target_frame, feature_columns, output_dir)


if __name__ == "__main__":
    main()
