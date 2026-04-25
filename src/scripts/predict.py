"""Generate point forecasts and optional conformal intervals."""

from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig

from src.data.datamodule import SOHDataModule
from src.engine.metrics import point_metrics
from src.engine.lit_module import SOHLightningModule
from src.uq.base import BaseConformalCalibrator
from src.uq.metrics import interval_summary
from src.utils.io import ensure_dir, save_json, save_prediction_npz
from src.utils.manifests import save_run_manifest
from src.utils.seed import set_global_seed


def gather_predictions(module: SOHLightningModule, loader, device: str):
    module.eval().to(device)
    preds, targets, cell_ids, cycle_idx = [], [], [], []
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
            cell_ids.append(batch["cell_id"].cpu().numpy())
            cycle_idx.append(batch["cycle_idx"].cpu().numpy())
    return (
        np.concatenate(preds, axis=0),
        np.concatenate(targets, axis=0),
        np.concatenate(cell_ids, axis=0),
        np.concatenate(cycle_idx, axis=0),
    )


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_global_seed(int(cfg.train.seed))
    save_run_manifest(cfg, script_name="predict", output_dir=cfg.project.output_dir)
    datamodule = SOHDataModule(cfg.data, cfg.train, cfg.transfer)
    datamodule.setup("predict")
    split_name = "target_query" if datamodule.get_split_dataset("target_query") is not None else "predict"
    loader = datamodule.get_split_dataloader("target_query") or datamodule.predict_dataloader()
    if loader is None:
        raise RuntimeError("No prediction loader is available")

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
    preds, targets, cell_ids, cycle_idx = gather_predictions(module, loader, device)

    payload = {
        "preds": preds,
        "targets": targets,
        "cell_ids": cell_ids,
        "cycle_idx": cycle_idx,
    }
    summary = {
        "split": split_name,
        "point_metrics": {key: np.asarray(value).tolist() for key, value in point_metrics(torch.tensor(preds), torch.tensor(targets)).items()},
    }
    calibrator_path = Path(cfg.project.output_dir) / str(cfg.uq.save_path)
    if calibrator_path.exists():
        calibrator = BaseConformalCalibrator.load(calibrator_path)
        intervals = calibrator.predict_interval(preds, alpha=float(cfg.uq.alpha))
        payload["lower"] = intervals["lower"]
        payload["upper"] = intervals["upper"]
        if split_name == "target_query":
            summary["interval_metrics"] = {
                key: np.asarray(value).tolist()
                for key, value in interval_summary(intervals["lower"], intervals["upper"], targets).items()
            }

    output_dir = ensure_dir(cfg.project.output_dir)
    save_prediction_npz(payload, Path(output_dir) / "predictions.npz")
    save_json(summary, Path(output_dir) / "prediction_summary.json")


if __name__ == "__main__":
    main()
