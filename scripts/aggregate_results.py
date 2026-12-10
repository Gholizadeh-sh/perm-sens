#!/usr/bin/env python3
"""Aggregate completed seed runs into per-run and mean/std CSV tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from present_perm.evaluation import aggregate_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", default="outputs/runs")
    parser.add_argument("--output-dir", default="outputs/aggregate/present_r5_da_k4")
    parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment name to include; repeat this option for multiple methods",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    run_root = Path(args.run_root)
    output_dir = Path(args.output_dir)
    if not run_root.is_absolute():
        run_root = project_root / run_root
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    payload = aggregate_results(
        run_root=run_root,
        output_dir=output_dir,
        experiments=args.experiments,
    )
    print(f"Collected {len(payload['runs'])} completed runs.")
    print(f"Produced {len(payload['aggregate'])} aggregate rows.")
    print(f"Output: {output_dir}")
    for row in payload["aggregate"]:
        print(
            f"- {row['experiment_name']} / {row['model_type']} / "
            f"{row['input_order_mode']} / {row.get('row_context_mode', 'none')}: n={row['n_seeds']} "
            f"canonical_auc={row.get('canonical_auc_mean', float('nan')):.6f} "
            f"mean_auc={row.get('mean_auc_mean', float('nan')):.6f} "
            f"worst_auc={row.get('worst_auc_mean', float('nan')):.6f}"
        )


if __name__ == "__main__":
    main()
