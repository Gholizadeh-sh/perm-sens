#!/usr/bin/env python3
"""Generate publication-ready CSV, LaTeX tables, and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

from present_perm.evaluation.reporting import build_paper_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aggregate-dir",
        default="outputs/aggregate/present_r5_final",
        help="Directory containing aggregate.json or aggregate.csv",
    )
    parser.add_argument("--run-root", default="outputs/runs")
    parser.add_argument(
        "--output-dir", default="outputs/paper_artifacts/present_r5_final"
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    aggregate_dir = Path(args.aggregate_dir)
    run_root = Path(args.run_root)
    output_dir = Path(args.output_dir)
    if not aggregate_dir.is_absolute():
        aggregate_dir = project_root / aggregate_dir
    if not run_root.is_absolute():
        run_root = project_root / run_root
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    summary = build_paper_artifacts(
        aggregate_dir=aggregate_dir,
        run_root=run_root,
        output_dir=output_dir,
    )
    print(f"Generated {len(summary['generated_files'])} files in {output_dir}")
    for filename in summary["generated_files"]:
        print(f"- {filename}")


if __name__ == "__main__":
    main()
