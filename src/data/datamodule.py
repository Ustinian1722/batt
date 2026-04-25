"""Lightning DataModule for source-only and few-shot transfer settings."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import DataLoader

from src.data.dataset import DatasetBuildConfig, SOHWindowDataset, load_npz_payload
from src.data.splits import split_support_for_adapt_calib


class SOHDataModule(LightningDataModule):
    """DataModule supporting source-only training and few-shot adaptation."""

    def __init__(self, data_cfg, train_cfg, transfer_cfg) -> None:
        super().__init__()
        self.data_cfg = data_cfg
        self.train_cfg = train_cfg
        self.transfer_cfg = transfer_cfg

        self.datasets: Dict[str, object] = {}
        self.domain_map: Dict[str, int] = {"<unk>": 0}
        self.protocol_map: Dict[str, int] = {"<unk>": 0}
        self.feature_mean: Optional[torch.Tensor] = None
        self.feature_std: Optional[torch.Tensor] = None
        self.protocol_vocab_size: int = 1
        self._is_setup = False

    def prepare_data(self) -> None:
        """No-op because data is assumed to be precomputed."""

    @property
    def input_dim(self) -> int:
        for split in self.datasets.values():
            if hasattr(split, "dataset"):
                return int(split.dataset.input_dim)
            return int(split.input_dim)
        return int(self.data_cfg.input_dim)

    @property
    def num_horizons(self) -> int:
        return len(self.data_cfg.horizons)

    @property
    def num_protocols(self) -> int:
        return int(self.protocol_vocab_size)

    def _candidate_paths(self) -> Dict[str, Optional[str]]:
        return {
            "train": self.data_cfg.get("train_path"),
            "val": self.data_cfg.get("val_path"),
            "test": self.data_cfg.get("test_path"),
            "source_train": self.data_cfg.get("source_train_path"),
            "source_val": self.data_cfg.get("source_val_path"),
            "target_adapt": self.data_cfg.get("target_adapt_path"),
            "target_support": self.data_cfg.get("target_support_path"),
            "target_calib": self.data_cfg.get("target_calib_path"),
            "target_query": self.data_cfg.get("target_query_path"),
        }

    def _existing_payloads(self) -> Dict[str, Dict[str, np.ndarray]]:
        payloads: Dict[str, Dict[str, np.ndarray]] = {}
        for split_name, path in self._candidate_paths().items():
            if path:
                payloads[split_name] = load_npz_payload(path)
        return payloads

    def _fit_normalizer(self, dataset: SOHWindowDataset) -> None:
        x = dataset.x_hist
        self.feature_mean = x.mean(dim=(0, 1))
        self.feature_std = x.std(dim=(0, 1)).clamp_min(float(self.data_cfg.normalization.eps))

    def _apply_normalization(self, dataset: SOHWindowDataset) -> None:
        if self.feature_mean is None or self.feature_std is None:
            raise RuntimeError("Normalizer has not been fitted")
        dataset.x_hist = (dataset.x_hist - self.feature_mean) / self.feature_std

    def setup(self, stage: Optional[str] = None) -> None:
        if self._is_setup:
            return

        payloads = self._existing_payloads()
        if not payloads:
            raise RuntimeError("No dataset paths were configured")

        build_kwargs = {
            split_name: DatasetBuildConfig(
                soh_feature_index=self.data_cfg.get("soh_feature_index"),
                split_name=split_name,
                protocol_key=self.data_cfg.get("protocol_key"),
                protocol_map=self.protocol_map,
            )
            for split_name in payloads
        }

        for split_name, payload in payloads.items():
            domain_values = payload.get("domain")
            if domain_values is not None:
                for token in np.asarray(domain_values).reshape(-1):
                    token_str = str(token)
                    if token_str not in self.domain_map:
                        self.domain_map[token_str] = len(self.domain_map)
            protocol_key = None
            for candidate in [self.data_cfg.get("protocol_key"), "protocol_id", "protocol_name", "battery_name", "cell_ids", "cell_id"]:
                if candidate and candidate in payload:
                    protocol_key = candidate
                    break
            if protocol_key is not None:
                for token in np.asarray(payload[protocol_key]).reshape(-1):
                    token_str = str(token)
                    if token_str not in self.protocol_map:
                        self.protocol_map[token_str] = len(self.protocol_map)

        for split_name, payload in payloads.items():
            dataset = SOHWindowDataset.from_payload(
                payload=payload,
                build_cfg=build_kwargs[split_name],
                domain_map=self.domain_map,
            )
            self.datasets[split_name] = dataset
            if len(dataset) > 0:
                self.protocol_vocab_size = max(self.protocol_vocab_size, int(dataset.protocol_id.max().item()) + 1)
        self.protocol_vocab_size = max(self.protocol_vocab_size, len(self.protocol_map))

        train_dataset = self.datasets.get("source_train") or self.datasets.get("train")
        if train_dataset is None:
            raise RuntimeError("A train or source_train split is required")
        if self.data_cfg.normalization.type == "zscore":
            self._fit_normalizer(train_dataset)
            for dataset in self.datasets.values():
                if isinstance(dataset, SOHWindowDataset):
                    self._apply_normalization(dataset)

        if "target_support" in self.datasets and "target_adapt" not in self.datasets and "target_calib" not in self.datasets:
            adapt_ratio = float(self.data_cfg.split.adapt_ratio)
            calib_ratio = float(self.data_cfg.split.calib_ratio)
            adapt_subset, calib_subset = split_support_for_adapt_calib(
                self.datasets["target_support"],
                adapt_ratio=adapt_ratio,
                calib_ratio=calib_ratio,
                mode=str(self.data_cfg.split.mode),
                seed=int(self.data_cfg.split.seed),
            )
            self.datasets["target_adapt"] = adapt_subset
            self.datasets["target_calib"] = calib_subset
        elif "target_support" in self.datasets and "target_adapt" not in self.datasets:
            self.datasets["target_adapt"] = self.datasets["target_support"]

        self._is_setup = True

    def _loader(self, dataset_name: str, shuffle: bool = False) -> DataLoader:
        dataset = self.datasets.get(dataset_name)
        if dataset is None:
            raise RuntimeError(f"Dataset split '{dataset_name}' is not available")
        batch_size = int(self.data_cfg.dataloader.batch_size)
        if dataset_name == "source_train" and self.transfer_cfg.get("source_batch_size"):
            batch_size = int(self.transfer_cfg.source_batch_size)
        if dataset_name == "target_adapt" and self.transfer_cfg.get("target_batch_size"):
            batch_size = int(self.transfer_cfg.target_batch_size)
        num_workers = int(self.data_cfg.dataloader.num_workers)
        persistent_workers = bool(self.data_cfg.dataloader.persistent_workers) and num_workers > 0
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=bool(self.data_cfg.dataloader.pin_memory),
            persistent_workers=persistent_workers,
            drop_last=bool(self.data_cfg.dataloader.drop_last) and shuffle,
        )

    def train_dataloader(self):
        if bool(self.transfer_cfg.enabled) and "source_train" in self.datasets and "target_adapt" in self.datasets:
            return CombinedLoader(
                {
                    "source": self._loader("source_train", shuffle=True),
                    "target": self._loader("target_adapt", shuffle=True),
                },
                mode="max_size_cycle",
            )
        if "source_train" in self.datasets:
            return self._loader("source_train", shuffle=True)
        return self._loader("train", shuffle=True)

    def val_dataloader(self):
        for split_name in ["source_val", "val", "target_calib", "target_adapt"]:
            if split_name in self.datasets:
                return self._loader(split_name, shuffle=False)
        return None

    def test_dataloader(self):
        if "target_query" in self.datasets:
            return self._loader("target_query", shuffle=False)
        if "test" in self.datasets:
            return self._loader("test", shuffle=False)
        if "source_val" in self.datasets:
            return self._loader("source_val", shuffle=False)
        return None

    def predict_dataloader(self):
        return self.test_dataloader()

    def calibration_dataloader(self) -> Optional[DataLoader]:
        if "target_calib" not in self.datasets:
            return None
        return self._loader("target_calib", shuffle=False)

    def get_split_dataloader(self, split_name: str) -> Optional[DataLoader]:
        if split_name not in self.datasets:
            return None
        return self._loader(split_name, shuffle=False)

    def get_split_dataset(self, split_name: str):
        return self.datasets.get(split_name)
