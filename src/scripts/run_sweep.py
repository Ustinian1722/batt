"""Generate fixed benchmark manifests and stage commands for the paper matrix."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


SPLIT_FILES = ("source_train", "source_val", "target_support", "target_query")


@dataclass(frozen=True)
class RecipeSpec:
    recipe: str
    script: str
    stage_sequence: tuple[str, ...]
    requires_uq: bool
    track: str
    table_name: str


@dataclass(frozen=True)
class BenchmarkCase:
    recipe: str
    track: str
    table_name: str
    pair_name: str
    budget: int
    seed: int
    script: str
    stages: tuple[str, ...]
    requires_uq: bool

    @property
    def case_name(self) -> str:
        return f"{self.recipe}__{self.pair_name}__b{self.budget}__s{self.seed}"


def default_recipe_specs() -> list[RecipeSpec]:
    return [
        RecipeSpec("simple_source_only", "adapt", ("adapt", "predict"), False, "simple", "simple_main"),
        RecipeSpec("simple_head_only", "adapt", ("adapt", "predict"), False, "simple", "simple_main"),
        RecipeSpec("simple_full_ft", "adapt", ("adapt", "predict"), False, "simple", "simple_main"),
        RecipeSpec("simple_mmd", "adapt", ("adapt", "predict"), False, "simple", "simple_main"),
        RecipeSpec("advanced_full_ft", "adapt", ("adapt", "predict"), False, "advanced", "advanced_main"),
        RecipeSpec("advanced_mmd", "adapt", ("adapt", "predict"), False, "advanced", "advanced_main"),
        RecipeSpec("advanced_mmd_base8", "adapt", ("adapt", "predict"), False, "advanced", "advanced_ablation"),
        RecipeSpec("advanced_mmd_uq", "adapt", ("adapt", "calibrate", "predict"), True, "advanced", "advanced_uq"),
        RecipeSpec("advanced_mmd_uq_splitcp", "adapt", ("adapt", "calibrate", "predict"), True, "advanced", "advanced_uq"),
        RecipeSpec("external_mmd_uq", "adapt", ("adapt", "calibrate", "predict"), True, "external", "external_main"),
    ]


def default_pair_budgets() -> dict[str, list[tuple[str, list[int]]]]:
    return {
        "simple": [("batch1_to_batch2", [1, 2, 4]), ("batch2_to_batch1", [1, 2, 4])],
        "advanced": [("batch12_to_batch3", [1, 2, 4, 8])],
        "external": [("xjtu_to_hust", [1, 2, 4])],
    }


def build_benchmark_cases(seeds: Sequence[int], recipes: Iterable[RecipeSpec] | None = None) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    recipe_specs = list(recipes or default_recipe_specs())
    pair_budgets = default_pair_budgets()
    for spec in recipe_specs:
        for pair_name, budgets in pair_budgets[spec.track]:
            for budget in budgets:
                for seed in seeds:
                    cases.append(
                        BenchmarkCase(
                            recipe=spec.recipe,
                            track=spec.track,
                            table_name=spec.table_name,
                            pair_name=pair_name,
                            budget=budget,
                            seed=int(seed),
                            script=spec.script,
                            stages=spec.stage_sequence,
                            requires_uq=spec.requires_uq,
                        )
                    )
    return cases


def build_split_overrides(split_root: str, pair_name: str, budget: int, split_prefix: str) -> list[str]:
    split_dir = Path(split_root) / pair_name / f"budget_{budget}"
    return [f"data.{name}_path={split_dir / f'{split_prefix}_{name}.npz'}" for name in SPLIT_FILES]


def _quote_override(value: object) -> str:
    text = str(value)
    return f'"{text}"' if " " in text else text


def stage_output_dir(results_root: str, case: BenchmarkCase, stage: str) -> str:
    return str(Path(results_root) / case.track / case.recipe / case.pair_name / f"budget_{case.budget}" / f"seed_{case.seed}" / stage)


def build_stage_command(
    case: BenchmarkCase,
    stage: str,
    results_root: str,
    split_root: str | None,
    split_prefix: str,
) -> str:
    command_parts = [
        "python",
        "-m",
        f"src.scripts.{'calibrate' if stage == 'calibrate' else 'predict' if stage == 'predict' else case.script}",
        f"recipe={case.recipe}",
        f"train.seed={case.seed}",
        f"experiment.target_battery_budget={case.budget}",
        f"project.case_name={case.recipe}",
        f"project.table_name={case.table_name}",
        f"project.pair_name={case.pair_name}",
        f"project.run_role={'method' if 'mmd' in case.recipe or 'uq' in case.recipe else 'baseline'}",
        f"project.output_dir={stage_output_dir(results_root, case, stage)}",
    ]
    if split_root:
        command_parts.extend(build_split_overrides(split_root, case.pair_name, case.budget, split_prefix))
    else:
        command_parts.extend(
            [
                f"data.source_train_path=__SPLIT_ROOT__/{case.pair_name}/budget_{case.budget}/{split_prefix}_source_train.npz",
                f"data.source_val_path=__SPLIT_ROOT__/{case.pair_name}/budget_{case.budget}/{split_prefix}_source_val.npz",
                f"data.target_support_path=__SPLIT_ROOT__/{case.pair_name}/budget_{case.budget}/{split_prefix}_target_support.npz",
                f"data.target_query_path=__SPLIT_ROOT__/{case.pair_name}/budget_{case.budget}/{split_prefix}_target_query.npz",
            ]
        )
    adapt_ckpt = Path(stage_output_dir(results_root, case, "adapt")) / "checkpoints" / "best.ckpt"
    if stage in {"calibrate", "predict"}:
        command_parts.append(f"train.pretrained_checkpoint={adapt_ckpt}")
    return " ".join(_quote_override(part) for part in command_parts)


def build_manifest(
    seeds: Sequence[int],
    results_root: str,
    split_root: str | None,
    split_prefix: str,
) -> list[dict[str, object]]:
    manifest: list[dict[str, object]] = []
    for case in build_benchmark_cases(seeds):
        item = asdict(case)
        item["commands"] = [
            build_stage_command(case, stage=stage, results_root=results_root, split_root=split_root, split_prefix=split_prefix)
            for stage in case.stages
        ]
        manifest.append(item)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Emit the fixed dual-track benchmark matrix")
    parser.add_argument("--results-root", type=str, default="results")
    parser.add_argument("--split-root", type=str, default=None, help="Root directory that stores per-pair budgeted npz splits")
    parser.add_argument("--split-prefix", type=str, default="span_bridge")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--save-manifest", type=str, default=None, help="Optional path to save JSON manifest")
    parser.add_argument("--print-json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_manifest(
        seeds=args.seeds,
        results_root=args.results_root,
        split_root=args.split_root,
        split_prefix=args.split_prefix,
    )
    if args.save_manifest:
        save_path = Path(args.save_manifest)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.print_json:
        print(json.dumps(manifest, indent=2))
        return
    for item in manifest:
        print(f"# {item['recipe']} | {item['pair_name']} | budget={item['budget']} | seed={item['seed']}")
        for command in item["commands"]:
            print(command)


if __name__ == "__main__":
    main()
