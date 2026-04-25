"""LightningModule wrapping task-driven SOH training and evaluation."""

from __future__ import annotations

from typing import Dict

import torch
from lightning import LightningModule
from omegaconf import OmegaConf
from torch.func import functional_call

from src.engine.metrics import eol_crossing_error, monotonic_violation_rate, point_metrics
from src.engine.optim import build_optimizer, build_scheduler
from src.models.decomp_mamba_soh import DecompMambaSOH
from src.models.losses import LossConfig, SOHLossComputer
from src.transfer.adaptation import apply_finetune_strategy
from src.transfer.mmd import maximum_mean_discrepancy


class SOHLightningModule(LightningModule):
    """Lightning wrapper for source-only training and few-shot adaptation."""

    def __init__(
        self,
        model_cfg,
        train_cfg,
        transfer_cfg,
        data_cfg,
        num_protocols: int,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(
            {
                "model_cfg": OmegaConf.to_container(model_cfg, resolve=True),
                "train_cfg": OmegaConf.to_container(train_cfg, resolve=True),
                "transfer_cfg": OmegaConf.to_container(transfer_cfg, resolve=True),
                "data_cfg": OmegaConf.to_container(data_cfg, resolve=True),
                "num_protocols": int(num_protocols),
            }
        )
        self.model = DecompMambaSOH(
            model_cfg=model_cfg,
            input_dim=int(data_cfg.input_dim),
            lookback=int(data_cfg.lookback),
            horizons=list(data_cfg.horizons),
            num_protocols=num_protocols,
        )
        if bool(train_cfg.compile) and hasattr(torch, "compile") and str(transfer_cfg.get("regime", "finetune")) != "meta_episode":
            self.model = torch.compile(self.model)

        self.train_cfg = train_cfg
        self.transfer_cfg = transfer_cfg
        self.data_cfg = data_cfg
        self.loss_computer = SOHLossComputer(
            LossConfig(
                huber_delta=float(model_cfg.loss.huber_delta),
                horizon_weights=list(model_cfg.loss.horizon_weights),
                lambda_smooth=float(model_cfg.loss.lambda_smooth),
                lambda_range=float(model_cfg.loss.lambda_range),
            ),
            min_soh=float(model_cfg.decoder.min_soh),
            max_soh=float(model_cfg.decoder.max_soh),
        )

    def _forward_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.model(
            x_hist=batch["x_hist"],
            y_last=batch["y_last"],
            protocol_id=batch["protocol_id"],
        )

    def _supervised_losses(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        losses = self.loss_computer(outputs["prediction"], batch["y_future"])
        metrics = point_metrics(outputs["prediction"].detach(), batch["y_future"])
        metrics["monotonic_violation_rate"] = monotonic_violation_rate(outputs["prediction"].detach())
        metrics["eol_crossing_error"] = eol_crossing_error(
            outputs["prediction"].detach(),
            batch["y_future"],
            threshold=float(self.model.decoder.max_soh) * 0.8,
        )
        return {**losses, **metrics}

    def _merge_episode_batches(self, batch) -> Dict[str, torch.Tensor]:
        if not (isinstance(batch, dict) and "source" in batch and "target" in batch):
            return batch
        merged: Dict[str, torch.Tensor] = {}
        for key, value in batch["source"].items():
            if torch.is_tensor(value):
                merged[key] = torch.cat([batch["source"][key], batch["target"][key]], dim=0)
        return merged

    def _build_protocol_episode(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]] | None:
        protocol_ids = batch["protocol_id"].reshape(-1)
        support_ratio = float(self.transfer_cfg.meta_episode.support_ratio)
        min_support = int(self.transfer_cfg.meta_episode.min_support)
        support_indices = []
        query_indices = []
        for protocol_id in protocol_ids.unique(sorted=True):
            group = torch.nonzero(protocol_ids == protocol_id, as_tuple=False).reshape(-1)
            if group.numel() < 2:
                continue
            permuted = group[torch.randperm(group.numel(), device=group.device)]
            n_support = max(min_support, int(group.numel() * support_ratio))
            n_support = min(n_support, group.numel() - 1)
            support_indices.append(permuted[:n_support])
            query_indices.append(permuted[n_support:])
        if not support_indices or not query_indices:
            return None
        episode = {}
        for name, indices in {"support": torch.cat(support_indices), "query": torch.cat(query_indices)}.items():
            episode[name] = {
                key: value.index_select(0, indices)
                for key, value in batch.items()
                if torch.is_tensor(value) and value.shape[0] == protocol_ids.shape[0]
            }
        return episode

    def _meta_parameter_names(self) -> list[str]:
        names = []
        include_revin = bool(self.transfer_cfg.meta_episode.adapt_revin_affine)
        for name, _ in self.model.named_parameters():
            if name.startswith("adapter.") or name.startswith("decoder.") or name.startswith("surrogate_head."):
                names.append(name)
            elif include_revin and name.startswith("revin."):
                names.append(name)
        return names

    def _functional_model_call(self, state: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return functional_call(
            self.model,
            state,
            (batch["x_hist"], batch["y_last"], batch["protocol_id"]),
        )

    def _meta_episode_training_step(self, batch) -> torch.Tensor:
        merged_batch = self._merge_episode_batches(batch)
        episode = self._build_protocol_episode(merged_batch)
        if episode is None:
            outputs = self._forward_batch(merged_batch)
            return self._supervised_losses(outputs, merged_batch)["loss"]

        state = {**dict(self.model.named_parameters()), **dict(self.model.named_buffers())}
        meta_names = self._meta_parameter_names()
        support_outputs = self._functional_model_call(state, episode["support"])
        support_losses = self._supervised_losses(support_outputs, episode["support"])
        grads = torch.autograd.grad(
            support_losses["loss"],
            [state[name] for name in meta_names],
            create_graph=False,
            allow_unused=True,
        )
        fast_state = dict(state)
        inner_lr = float(self.transfer_cfg.meta_episode.inner_lr)
        for name, grad in zip(meta_names, grads):
            if grad is not None:
                fast_state[name] = state[name] - inner_lr * grad
        query_outputs = self._functional_model_call(fast_state, episode["query"])
        query_losses = self._supervised_losses(query_outputs, episode["query"])
        total = query_losses["loss"] + float(self.transfer_cfg.meta_episode.support_loss_weight) * support_losses["loss"]
        self.log("train/loss", total, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/loss_support", support_losses["loss"], on_step=False, on_epoch=True)
        self.log("train/loss_query", query_losses["loss"], on_step=False, on_epoch=True)
        return total

    def training_step(self, batch, batch_idx: int):
        if str(self.transfer_cfg.get("regime", "finetune")) == "meta_episode":
            return self._meta_episode_training_step(batch)

        if isinstance(batch, dict) and "source" in batch and "target" in batch:
            source_outputs = self._forward_batch(batch["source"])
            target_outputs = self._forward_batch(batch["target"])
            source_losses = self._supervised_losses(source_outputs, batch["source"])
            target_losses = self._supervised_losses(target_outputs, batch["target"])
            total = source_losses["loss"]
            supervised_target_weight = float(self.hparams["model_cfg"]["loss"]["supervised_target_weight"])
            total = total + supervised_target_weight * target_losses["loss"]
            if str(self.transfer_cfg.mode) in {"mmd", "shifts_style"}:
                mmd_loss = maximum_mean_discrepancy(
                    source_outputs["backbone_latent"],
                    target_outputs["backbone_latent"],
                    kernel_multipliers=list(self.transfer_cfg.mmd.kernel_multipliers),
                    bandwidth=self.transfer_cfg.mmd.bandwidth,
                )
                total = total + float(self.transfer_cfg.lambda_mmd) * mmd_loss
            else:
                mmd_loss = total.new_tensor(0.0)
            self.log("train/loss", total, prog_bar=True, on_step=False, on_epoch=True)
            self.log("train/loss_source", source_losses["loss"], on_step=False, on_epoch=True)
            self.log("train/loss_target", target_losses["loss"], on_step=False, on_epoch=True)
            self.log("train/loss_mmd", mmd_loss, on_step=False, on_epoch=True)
            return total

        outputs = self._forward_batch(batch)
        losses = self._supervised_losses(outputs, batch)
        for key, value in losses.items():
            if value.ndim == 0:
                self.log(f"train/{key}", value, prog_bar=key == "loss", on_step=False, on_epoch=True)
        return losses["loss"]

    def _shared_eval_step(self, batch, stage: str) -> torch.Tensor:
        outputs = self._forward_batch(batch)
        losses = self._supervised_losses(outputs, batch)
        for key, value in losses.items():
            if value.ndim == 0:
                self.log(f"{stage}/{key}", value, prog_bar=key == "loss", on_step=False, on_epoch=True)
        return losses["loss"]

    def validation_step(self, batch, batch_idx: int):
        return self._shared_eval_step(batch, "val")

    def test_step(self, batch, batch_idx: int):
        return self._shared_eval_step(batch, "test")

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        outputs = self._forward_batch(batch)
        return {
            "prediction": outputs["prediction"].detach().cpu(),
            "target": batch["y_future"].detach().cpu(),
            "y_last": batch["y_last"].detach().cpu(),
            "protocol_id": batch["protocol_id"].detach().cpu(),
            "cell_id": batch["cell_id"].detach().cpu(),
            "cycle_idx": batch["cycle_idx"].detach().cpu(),
        }

    def on_train_epoch_start(self) -> None:
        if bool(self.transfer_cfg.enabled) and str(self.transfer_cfg.get("regime", "finetune")) == "finetune":
            apply_finetune_strategy(self.model, self.current_epoch, self.transfer_cfg)

    def configure_optimizers(self):
        optimizer = build_optimizer(self.parameters(), self.train_cfg.optimizer)
        scheduler = build_scheduler(optimizer, self.train_cfg.scheduler, max_epochs=int(self.train_cfg.max_epochs))
        if scheduler is None:
            return optimizer
        if str(self.train_cfg.scheduler.name).lower() == "plateau":
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                },
            }
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }
