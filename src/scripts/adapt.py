"""Few-shot adaptation entrypoint."""

from __future__ import annotations

import hydra
import torch
from lightning import Trainer
from omegaconf import DictConfig
from omegaconf import OmegaConf

from src.data.datamodule import SOHDataModule
from src.engine.callbacks import build_callbacks
from src.engine.lit_module import SOHLightningModule
from src.utils.logging import build_logger
from src.utils.manifests import save_run_manifest
from src.utils.seed import set_global_seed


def _load_checkpoint_if_available(module: SOHLightningModule, checkpoint_path: str | None) -> None:
    if not checkpoint_path:
        return
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    module.load_state_dict(state_dict, strict=False)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_global_seed(int(cfg.train.seed))
    save_run_manifest(cfg, script_name="adapt", output_dir=cfg.project.output_dir)
    datamodule = SOHDataModule(cfg.data, cfg.train, cfg.transfer)
    datamodule.setup("fit")

    lit_model = SOHLightningModule(
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        transfer_cfg=cfg.transfer,
        data_cfg=cfg.data,
        num_protocols=datamodule.num_protocols,
    )
    _load_checkpoint_if_available(lit_model, cfg.train.pretrained_checkpoint)

    callbacks = build_callbacks(cfg.project.output_dir, patience=int(cfg.train.early_stop_patience))
    logger = build_logger(cfg.train.logging)
    trainer_kwargs = OmegaConf.to_container(cfg.train.trainer, resolve=True)
    trainer = Trainer(logger=logger, callbacks=callbacks, max_epochs=int(cfg.train.max_epochs), **trainer_kwargs)
    trainer.fit(lit_model, datamodule=datamodule, ckpt_path=cfg.train.resume_from_checkpoint)
    trainer.test(lit_model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    main()
