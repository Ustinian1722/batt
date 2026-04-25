"""Helpers for persisting lightweight run manifests for later aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from omegaconf import OmegaConf

from src.utils.io import save_json


def _cfg_get(mapping: Mapping[str, Any], key: str, default: Any = None) -> Any:
    return mapping.get(key, default) if isinstance(mapping, Mapping) else default


def build_run_manifest(cfg, script_name: str, output_dir: str | Path) -> dict[str, Any]:
    """Extract aggregation-friendly metadata from the active config."""
    project_cfg = OmegaConf.to_container(cfg.project, resolve=True)
    experiment_cfg = OmegaConf.to_container(cfg.experiment, resolve=True)
    data_cfg = OmegaConf.to_container(cfg.data, resolve=True)
    transfer_cfg = OmegaConf.to_container(cfg.transfer, resolve=True)
    uq_cfg = OmegaConf.to_container(cfg.uq, resolve=True)
    train_cfg = OmegaConf.to_container(cfg.train, resolve=True)
    return {
        "script_name": script_name,
        "output_dir": str(Path(output_dir)),
        "project_name": _cfg_get(project_cfg, "name"),
        "case_name": _cfg_get(project_cfg, "case_name"),
        "table_name": _cfg_get(project_cfg, "table_name"),
        "pair_name": _cfg_get(project_cfg, "pair_name"),
        "run_role": _cfg_get(project_cfg, "run_role"),
        "track": _cfg_get(experiment_cfg, "track"),
        "task_mode": _cfg_get(experiment_cfg, "task_mode"),
        "feature_set": _cfg_get(experiment_cfg, "feature_set"),
        "target_battery_budget": _cfg_get(experiment_cfg, "target_battery_budget"),
        "dataset_name": _cfg_get(data_cfg, "name"),
        "transfer_enabled": _cfg_get(transfer_cfg, "enabled"),
        "transfer_mode": _cfg_get(transfer_cfg, "mode"),
        "uq_enabled": _cfg_get(uq_cfg, "enabled"),
        "uq_name": _cfg_get(uq_cfg, "name"),
        "seed": _cfg_get(train_cfg, "seed"),
        "train_stage": _cfg_get(train_cfg, "stage"),
    }


def save_run_manifest(cfg, script_name: str, output_dir: str | Path) -> Path:
    """Save `run_manifest.json` alongside other run artifacts."""
    path = Path(output_dir) / "run_manifest.json"
    save_json(build_run_manifest(cfg, script_name=script_name, output_dir=output_dir), path)
    return path
