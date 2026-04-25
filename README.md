# DecompMamba-SOH

Mechanism-constrained multi-step battery SOH forecasting with few-shot cross-protocol adaptation and post-hoc conformal uncertainty.

The repo now supports a shared dual-track setup:

- `experiment=simple`: `simple_intra_xjtu` with `base8` features and tracked outputs under `results/simple/...`
- `experiment=advanced`: `advanced_intra_xjtu` with `xjtu_plus` features and tracked outputs under `results/advanced/...`
- `experiment=external`: `external_validation` for XJTU-to-external transfer under `results/external/...`

## What Is Implemented

- `DecompMamba-SOH` with causal trend/residual decomposition.
- Configurable trend backbone: lightweight Mamba-style encoder, PatchTST-style encoder, or iTransformer-style encoder.
- Residual branch with patch extraction, local depthwise conv, and shallow SSM blocks.
- Metadata encoder for protocol/domain features.
- Monotonic horizon decoder via positive damage increments and cumulative sums.
- Few-shot adaptation with source/target combined training and trend-latent MMD alignment.
- Post-hoc conformal package with split conformal, copula-style multi-horizon conformal, and a lightweight conditional baseline.
- Track-aware data preparation for `simple_intra_xjtu`, `advanced_intra_xjtu`, and `external_validation`.
- Shared `base8` and `xjtu_plus` feature variants with stable column ordering.
- Lightning + Hydra training pipeline, tests, and CLI entrypoints.

## Project Layout

```text
configs/
  config.yaml
  data/{xjtu,hust,calce}.yaml
  experiment/{simple,advanced,external}.yaml
  recipe/{simple_*,advanced_*,external_*}.yaml
  model/{decomp_mamba,patchtst,itransformer}.yaml
  train/{base,finetune,ddp}.yaml
  transfer/{none,head_only,full_ft,mmd,shifts_style}.yaml
  uq/{none,split_cp,copula_cpts,conforme}.yaml
src/
  data/
  models/
  transfer/
  uq/
  engine/
  scripts/
  utils/
tests/
requirements.txt
README.md
```

## Data Convention

The loader accepts precomputed `.npz` tensors. It is intentionally compatible with the `span` pipeline style.

Required keys:

- `X` or `x_hist`: shape `[N, L, D]`
- `Y` or `y_future`: shape `[N, K]`

Recommended keys:

- `y_last` or `anchor_soh`: shape `[N]` or `[N, 1]`
- `cell_ids`
- `cycle_idx` or `anchor_cycle_idx`
- metadata arrays such as `battery_name`, `batch_name`, `domain`

If `y_last` is missing, set `data.soh_feature_index=<idx>` so the loader can use `x_hist[:, -1, idx]` as the anchor SOH.

Named feature variants used by the builder:

- `base8`: `Q_discharge, Q_charge, CE, T_CC, T_CV, T_seg, IC_peak_pos, IC_peak_amp`
- `xjtu_plus`: `base8 + delta_Q + CC_ratio + local_capacity_slope`

## Example Commands

Simple-track source-only or pretraining:

```bash
python -m src.scripts.train \
  experiment=simple \
  data=xjtu \
  data.train_path=D:/Ahistdisk/span/data/processed/xjtu_Batch-2_train.npz \
  data.val_path=D:/Ahistdisk/span/data/processed/xjtu_Batch-2_val.npz \
  data.test_path=D:/Ahistdisk/span/data/processed/xjtu_Batch-2_test.npz
```

Paper-ready recipe configs are available for the main baselines and ablations:

- `recipe=simple_source_only`
- `recipe=simple_head_only`
- `recipe=simple_full_ft`
- `recipe=simple_mmd`
- `recipe=advanced_full_ft`
- `recipe=advanced_mmd`
- `recipe=advanced_mmd_base8`
- `recipe=advanced_mmd_uq`
- `recipe=advanced_mmd_uq_splitcp`
- `recipe=external_mmd_uq`

Example:

```bash
python -m src.scripts.adapt \
  recipe=simple_mmd \
  data.source_train_path=/path/to/source_train.npz \
  data.source_val_path=/path/to/source_val.npz \
  data.target_support_path=/path/to/target_support.npz \
  data.target_query_path=/path/to/target_query.npz
```

If you want to reuse feature tables directly and build track-aware `.npz` files for this repo:

```bash
python -m src.scripts.prepare_span_npz \
  --feature-table D:/Ahistdisk/span/data/processed/xjtu_Batch-2_features.csv \
  --output-dir D:/Ahistdisk/AExpermient/DecompMamba-SOH/data/xjtu_batch2 \
  --task-mode simple_intra_xjtu \
  --feature-set base8 \
  --source-batches Batch-1 \
  --target-batches Batch-2 \
  --target-battery-budget 1 \
  --lookback 15 \
  --horizons 5 10 15 20 \
  --valid-only \
  --prefix xjtu_batch2_bridge
```

Few-shot adaptation:

```bash
python -m src.scripts.adapt \
  experiment=simple \
  train=finetune \
  transfer=mmd \
  data.source_train_path=/path/to/source_train.npz \
  data.source_val_path=/path/to/source_val.npz \
  data.target_support_path=/path/to/target_support.npz \
  data.target_query_path=/path/to/target_query.npz \
  train.pretrained_checkpoint=/path/to/source_pretrain.ckpt
```

Conformal calibration:

```bash
python -m src.scripts.calibrate \
  experiment=advanced \
  train=finetune \
  transfer=mmd \
  uq=copula_cpts \
  data.source_train_path=/path/to/source_train.npz \
  data.source_val_path=/path/to/source_val.npz \
  data.target_support_path=/path/to/target_support.npz \
  data.target_query_path=/path/to/target_query.npz \
  train.pretrained_checkpoint=/path/to/adapted_model.ckpt
```

Prediction with intervals:

```bash
python -m src.scripts.predict \
  experiment=advanced \
  train=finetune \
  transfer=mmd \
  uq=copula_cpts \
  data.source_train_path=/path/to/source_train.npz \
  data.source_val_path=/path/to/source_val.npz \
  data.target_support_path=/path/to/target_support.npz \
  data.target_query_path=/path/to/target_query.npz \
  train.pretrained_checkpoint=/path/to/adapted_model.ckpt
```

Benchmark matrix command generation:

```bash
python -m src.scripts.run_sweep \
  --split-root D:/Ahistdisk/AExpermient/DecompMamba-SOH/data/benchmarks \
  --split-prefix span_bridge \
  --save-manifest results/benchmark_matrix.json
```

The matrix script emits fixed commands for:

- simple main table: `Batch-1 -> Batch-2` and `Batch-2 -> Batch-1`, budgets `1/2/4`
- advanced main/ablation/UQ tables: `Batch-1/2 -> Batch-3`, budgets `1/2/4/8`
- external table: `XJTU -> HUST`, budgets `1/2/4`

Result aggregation:

```bash
python -m src.scripts.aggregate_results \
  --results-root results \
  --output-dir results/summary
```

This scans `prediction_summary.json` plus `run_manifest.json` and writes:

- `results/summary/per_run.csv`
- `results/summary/summary.csv`

## Notes For `span` Reuse

- The loader already understands `X`, `Y`, `cell_ids`, `anchor_soh`, and `domain` fields used by SPAN-style builders.
- For transfer tasks, the project splits `target_support_path` into `target_adapt` and `target_calib` by cycle prefix when `target_calib_path` is not provided.
- `target_query` is reserved for final evaluation only. Early stopping prefers `source_val` and conformal fitting uses `target_calib`.
- `train.py`, `adapt.py`, `calibrate.py`, and `predict.py` now save a `run_manifest.json` beside their outputs so multi-seed aggregation can group runs reliably.
- Normalization is fit on `source_train` if present, otherwise on `train`.

## Tests

```bash
pytest tests
```
