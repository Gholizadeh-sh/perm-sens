import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Aggregate training results")

    parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="Reports/aggregated",
    )

    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    # Normalize useful columns that may be object/string due to np metadata.
    numeric_cols = [
        "rounds",
        "k",
        "requested_budget",
        "used_budget",
        "encryptions_per_sample",
        "n_total",
        "n_real",
        "n_random",
        "best_test_acc",
        "best_test_adv",
        "final_test_acc",
        "final_test_adv",
        "max_overfit_gap_train_minus_test_acc",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    group_cols = [
        "cipher",
        "rounds",
        "representation",
        "k",
        "requested_budget",
        "model",
    ]

    metric_cols = [
        "best_test_acc",
        "best_test_adv",
        "final_test_acc",
        "final_test_adv",
        "max_overfit_gap_train_minus_test_acc",
    ]

    existing_group_cols = [c for c in group_cols if c in df.columns]
    existing_metric_cols = [c for c in metric_cols if c in df.columns]

    agg = (
        df.groupby(existing_group_cols)[existing_metric_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # Flatten MultiIndex columns.
    agg.columns = [
        "_".join([x for x in col if x]).rstrip("_") if isinstance(col, tuple) else col
        for col in agg.columns
    ]

    raw_out = out_dir / "raw_results_copy.csv"
    agg_out = out_dir / "summary_mean_std.csv"

    df.to_csv(raw_out, index=False)
    agg.to_csv(agg_out, index=False)

    print("Raw copy:", raw_out)
    print("Aggregated summary:", agg_out)

    # Also create a compact table for accuracy.
    compact_cols = existing_group_cols + [
        "best_test_acc_mean",
        "best_test_acc_std",
        "best_test_acc_count",
        "final_test_acc_mean",
        "final_test_acc_std",
    ]

    compact_cols = [c for c in compact_cols if c in agg.columns]
    compact = agg[compact_cols].copy()

    compact_out = out_dir / "compact_accuracy_table.csv"
    compact.to_csv(compact_out, index=False)

    print("Compact table:", compact_out)


if __name__ == "__main__":
    main()


# python3 Reports/aggregate_results.py \
#   --input_csv Reports/pilot_results.csv \
#   --out_dir Reports/pilot_aggregated
