# Repository Guidelines

## Project Structure & Module Organization
`src/` contains the runtime code. Use `src/data/` for dataset loading and split logic, `src/models/` for backbones, decomposition, fusion, and losses, `src/transfer/` for adaptation methods, `src/uq/` for uncertainty calibration, `src/engine/` for Lightning training utilities, and `src/scripts/` for CLI entrypoints such as `train.py`, `adapt.py`, and `predict.py`. Hydra configs live under `configs/` and are grouped by concern (`data/`, `model/`, `train/`, `transfer/`, `uq/`, `recipe/`, `experiment/`). Tests live in `tests/` and mirror the module areas they cover.

## Build, Test, and Development Commands
Install dependencies with:

```bash
pip install -r requirements.txt
```

Run the full test suite with:

```bash
pytest tests
```

Typical local workflows use Hydra overrides:

```bash
python -m src.scripts.train experiment=simple data=xjtu
python -m src.scripts.adapt recipe=simple_mmd
python -m src.scripts.calibrate experiment=advanced uq=copula_cpts
python -m src.scripts.aggregate_results --results-root results --output-dir results/summary
```

## Coding Style & Naming Conventions
Follow existing Python style: 4-space indentation, type hints on public functions, and short module docstrings for entry scripts. Use `snake_case` for files, functions, variables, and config names; use `PascalCase` for classes such as Lightning modules. Keep new code inside the relevant package instead of growing script files. No formatter or linter config is checked in here, so match the surrounding style closely and keep imports explicit.

## Testing Guidelines
Write tests with `pytest`. Place new tests in `tests/test_<feature>.py`, and keep fixtures in `tests/conftest.py` when shared. Add focused unit coverage for new data transforms, losses, decoders, and calibration logic; prefer small synthetic tensors over large external files. Run `pytest tests` before submitting changes.

## Commit & Pull Request Guidelines
This workspace does not include `.git`, so local history is unavailable. Use concise, imperative commit subjects such as `Add copula calibration regression test`. In pull requests, include the problem, the exact config or command used to validate the change, and any result artifacts affected under `results/` or `configs/`. Screenshots are unnecessary unless a report or visualization output changes.

## Configuration & Data Notes
Prefer config overrides over hard-coded paths. Keep dataset paths external and pass them via Hydra, for example `data.train_path=...`. Do not commit large `.npz` datasets, checkpoints, or generated result folders unless the change explicitly requires tracked small fixtures.
