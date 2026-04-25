"""Aggregate multi-run point and UQ summaries into flat tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.utils.io import ensure_dir


MANIFEST_KEYS = [
    "script_name",
    "project_name",
    "case_name",
    "table_name",
    "pair_name",
    "run_role",
    "track",
    "task_mode",
    "feature_set",
    "target_battery_budget",
    "dataset_name",
    "transfer_enabled",
    "transfer_mode",
    "uq_enabled",
    "uq_name",
    "seed",
    "train_stage",
]

DEFAULT_GROUP_KEYS = [
    "table_name",
    "case_name",
    "pair_name",
    "track",
    "task_mode",
    "feature_set",
    "target_battery_budget",
    "transfer_mode",
    "uq_name",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten_metrics(prefix: str, payload: dict[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in payload.items():
        if isinstance(value, list):
            for index, item in enumerate(value):
                flat[f"{prefix}{key}_h{index}"] = float(item)
        else:
            flat[f"{prefix}{key}"] = float(value)
    return flat


def build_result_record(prediction_summary_path: Path) -> dict[str, Any]:
    run_dir = prediction_summary_path.parent
    prediction_summary = _load_json(prediction_summary_path)
    manifest_path = run_dir / "run_manifest.json"
    manifest = _load_json(manifest_path) if manifest_path.exists() else {}
    record: dict[str, Any] = {key: manifest.get(key) for key in MANIFEST_KEYS}
    record["run_dir"] = str(run_dir)
    record["prediction_split"] = prediction_summary.get("split")
    point_metrics = prediction_summary.get("point_metrics", {})
    record.update(_flatten_metrics("", point_metrics))
    interval_metrics = prediction_summary.get("interval_metrics", {})
    record.update(_flatten_metrics("", interval_metrics))
    calibration_path = run_dir / "calibration_summary.json"
    if calibration_path.exists():
        calibration_summary = _load_json(calibration_path)
        record["calibration_fit_split"] = calibration_summary.get("fit_split")
        record["calibration_evaluation_split"] = calibration_summary.get("evaluation_split")
    return record


def collect_result_records(results_root: str | Path) -> list[dict[str, Any]]:
    root = Path(results_root)
    return [build_result_record(path) for path in root.rglob("prediction_summary.json")]


def aggregate_records(records: Iterable[dict[str, Any]], group_keys: list[str] | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(list(records))
    if frame.empty:
        return frame
    group_columns = [column for column in (group_keys or DEFAULT_GROUP_KEYS) if column in frame.columns]
    numeric_columns = [
        column
        for column in frame.columns
        if column not in set(group_columns + ["run_dir", "prediction_split", "calibration_fit_split", "calibration_evaluation_split"])
        and pd.api.types.is_numeric_dtype(frame[column])
    ]
    summary = frame.groupby(group_columns, dropna=False)[numeric_columns].agg(["mean", "std"])
    summary.columns = ["__".join(part for part in column if part).strip("_") for column in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    counts = frame.groupby(group_columns, dropna=False).size().reset_index(name="num_runs")
    return summary.merge(counts, on=group_columns, how="left")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate prediction summaries under a results root")
    parser.add_argument("--results-root", type=str, default="results")
    parser.add_argument("--output-dir", type=str, default="results/summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = collect_result_records(args.results_root)
    output_dir = ensure_dir(args.output_dir)
    per_run = pd.DataFrame(records)
    per_run.to_csv(output_dir / "per_run.csv", index=False)
    aggregate_records(records).to_csv(output_dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
