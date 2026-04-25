"""Tests for benchmark recipes, matrix generation, and result aggregation."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from hydra import compose, initialize_config_dir

from src.scripts.aggregate_results import aggregate_records, collect_result_records
from src.scripts.run_sweep import build_benchmark_cases, build_manifest


def test_recipe_override_composes_expected_simple_mmd_settings():
    config_dir = str((Path.cwd() / "configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=["recipe=simple_mmd"])
    assert cfg.project.case_name == "simple_mmd"
    assert cfg.project.table_name == "simple_main"
    assert cfg.experiment.track == "simple"
    assert cfg.train.stage == "adaptation"
    assert cfg.transfer.mode == "mmd"
    assert cfg.uq.enabled is False


def test_benchmark_manifest_includes_calibrate_only_for_uq_recipes():
    manifest = build_manifest(
        seeds=[42],
        results_root="results",
        split_root=None,
        split_prefix="bridge",
    )
    simple_case = next(item for item in manifest if item["recipe"] == "simple_mmd" and item["pair_name"] == "batch1_to_batch2")
    advanced_uq_case = next(item for item in manifest if item["recipe"] == "advanced_mmd_uq" and item["pair_name"] == "batch12_to_batch3")
    assert len(simple_case["commands"]) == 2
    assert all("src.scripts.calibrate" not in command for command in simple_case["commands"])
    assert len(advanced_uq_case["commands"]) == 3
    assert any("src.scripts.calibrate" in command for command in advanced_uq_case["commands"])


def test_external_recipe_composes_with_hust_full_feature_set():
    config_dir = str((Path.cwd() / "configs").resolve())
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name="config", overrides=["recipe=external_mmd_uq"])
    assert cfg.experiment.track == "external"
    assert cfg.experiment.feature_set == "hust_full"
    assert cfg.data.input_dim == 16


def test_collect_and_aggregate_results_group_by_case_name():
    tmp_path = _make_local_tmp_dir("aggregate")
    try:
        _write_run(
            tmp_path / "run_a",
            case_name="advanced_mmd_uq",
            seed=42,
            mae_mean=0.10,
            joint_coverage=0.90,
        )
        _write_run(
            tmp_path / "run_b",
            case_name="advanced_mmd_uq",
            seed=43,
            mae_mean=0.20,
            joint_coverage=0.80,
        )
        records = collect_result_records(tmp_path)
        summary = aggregate_records(records)
        assert len(records) == 2
        row = summary.iloc[0].to_dict()
        assert row["case_name"] == "advanced_mmd_uq"
        assert round(row["mae_mean__mean"], 6) == 0.15
        assert round(row["joint_coverage__mean"], 6) == 0.85
        assert row["num_runs"] == 2
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)


def _write_run(run_dir: Path, case_name: str, seed: int, mae_mean: float, joint_coverage: float) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "script_name": "predict",
                "case_name": case_name,
                "table_name": "advanced_uq",
                "pair_name": "batch12_to_batch3",
                "run_role": "method",
                "track": "advanced",
                "task_mode": "advanced_intra_xjtu",
                "feature_set": "xjtu_plus",
                "target_battery_budget": 4,
                "dataset_name": "xjtu",
                "transfer_enabled": True,
                "transfer_mode": "mmd",
                "uq_enabled": True,
                "uq_name": "copula_cpts",
                "seed": seed,
                "train_stage": "adaptation",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "prediction_summary.json").write_text(
        json.dumps(
            {
                "split": "target_query",
                "point_metrics": {"mae_mean": mae_mean, "rmse_mean": mae_mean + 0.1},
                "interval_metrics": {"joint_coverage": joint_coverage, "marginal_coverage": [joint_coverage, joint_coverage]},
            }
        ),
        encoding="utf-8",
    )


def _make_local_tmp_dir(name: str) -> Path:
    path = Path("tests") / ".tmp" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path
