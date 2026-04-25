"""Build a canonical HUST feature table from raw per-battery files."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.hust import build_hust_canonical_table, summarize_hust_table
from src.utils.io import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build canonical HUST cycle-level feature table")
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--dataset-name", type=str, default="hust")
    parser.add_argument("--summary-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = build_hust_canonical_table(raw_root=args.raw_root, dataset=args.dataset_name)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)

    summary_path = Path(args.summary_path) if args.summary_path else output_path.with_suffix(".summary.json")
    save_json(summarize_hust_table(frame), summary_path)


if __name__ == "__main__":
    main()
