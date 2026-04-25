"""Fit a post-hoc conformal calibrator on a frozen model."""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from src.data.datamodule import SOHDataModule
from src.engine.lit_module import SOHLightningModule
from src.uq.base import BaseConformalCalibrator
from src.uq.conforme import ConForMECalibrator
from src.uq.copula_cpts import CopulaCPTSCalibrator
from src.uq.metrics import interval_summary
from src.uq.split_conformal import SplitConformalCalibrator
from src.utils.io import ensure_dir, save_json
from src.utils.manifests import save_run_manifest
from src.utils.seed import set_global_seed


def build_calibrator(uq_cfg):
    name = str(uq_cfg.name)
    if name == "split_cp":
        return SplitConformalCalibrator()
    if name == "copula_cpts":
        return CopulaCPTSCalibrator(
            num_simulations=int(uq_cfg.num_simulations),
            random_state=int(uq_cfg.random_state),
        )
    if name == "conforme":
        return ConForMECalibrator()
    raise ValueError(f"Unsupported UQ calibrator: {name}")


def gather_predictions(module: SOHLightningModule, loader, device: str) -> tuple[np.ndarray, np.ndarray]:
    module.eval().to(device)
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            for key, value in batch.items():
                if torch.is_tensor(value):
                    batch[key] = value.to(device)
            output = module.model(
                x_hist=batch["x_hist"],
                y_last=batch["y_last"],
                protocol_id=batch["protocol_id"],
            )
            preds.append(output["prediction"].cpu().numpy())
            targets.append(batch["y_future"].cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    if not bool(cfg.uq.enabled):
        raise RuntimeError("UQ is disabled; choose a conformal config before running calibrate.py")
    set_global_seed(int(cfg.train.seed))
    save_run_manifest(cfg, script_name="calibrate", output_dir=cfg.project.output_dir)
    datamodule = SOHDataModule(cfg.data, cfg.train, cfg.transfer)
    datamodule.setup("fit")
    calib_loader = datamodule.calibration_dataloader()
    if calib_loader is None:
        raise RuntimeError("No calibration split is available")

    module = SOHLightningModule(
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        transfer_cfg=cfg.transfer,
        data_cfg=cfg.data,
        num_protocols=datamodule.num_protocols,
    )
    if cfg.train.pretrained_checkpoint:
        checkpoint = torch.load(cfg.train.pretrained_checkpoint, map_location="cpu")
        module.load_state_dict(checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint, strict=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    preds, targets = gather_predictions(module, calib_loader, device=device)
    calibrator = build_calibrator(cfg.uq).fit(preds, targets)
    output_dir = ensure_dir(cfg.project.output_dir)
    save_path = Path(output_dir) / str(cfg.uq.save_path)
    calibrator.save(save_path)
    summary_payload = {
        "alpha": float(cfg.uq.alpha),
        "fit_split": "target_calib",
        "fit_samples": int(targets.shape[0]),
        "calibrator_path": str(save_path),
    }
    query_loader = datamodule.get_split_dataloader("target_query")
    if query_loader is not None:
        query_preds, query_targets = gather_predictions(module, query_loader, device=device)
        intervals = calibrator.predict_interval(query_preds, alpha=float(cfg.uq.alpha))
        query_summary = interval_summary(intervals["lower"], intervals["upper"], query_targets)
        summary_payload["evaluation_split"] = "target_query"
        summary_payload["summary"] = {key: np.asarray(value).tolist() for key, value in query_summary.items()}
    save_json(
        summary_payload,
        Path(output_dir) / "calibration_summary.json",
    )


if __name__ == "__main__":
    main()
