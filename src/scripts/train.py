"""Source-only training entrypoint."""

from __future__ import annotations

from pathlib import Path

import hydra
from lightning import Trainer
from omegaconf import DictConfig
from omegaconf import OmegaConf

from src.data.datamodule import SOHDataModule
from src.engine.callbacks import build_callbacks
from src.engine.lit_module import SOHLightningModule
from src.utils.logging import build_logger
from src.utils.manifests import save_run_manifest
from src.utils.seed import set_global_seed


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    set_global_seed(int(cfg.train.seed))
    save_run_manifest(cfg, script_name="train", output_dir=cfg.project.output_dir)
    datamodule = SOHDataModule(cfg.data, cfg.train, cfg.transfer)
    datamodule.setup("fit")

    lit_model = SOHLightningModule(
        model_cfg=cfg.model,
        train_cfg=cfg.train,
        transfer_cfg=cfg.transfer,
        data_cfg=cfg.data,
        num_protocols=datamodule.num_protocols,
    )
    callbacks = build_callbacks(cfg.project.output_dir, patience=int(cfg.train.early_stop_patience))
    logger = build_logger(cfg.train.logging)
    trainer_kwargs = OmegaConf.to_container(cfg.train.trainer, resolve=True)
    trainer = Trainer(logger=logger, callbacks=callbacks, max_epochs=int(cfg.train.max_epochs), **trainer_kwargs)
    trainer.fit(lit_model, datamodule=datamodule, ckpt_path=cfg.train.resume_from_checkpoint)
    trainer.test(lit_model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    main()
