"""Aggregate training and permutation summaries across seeds and methods."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from present_perm.data import load_json, write_json


RUN_METRICS = (
    "canonical_accuracy",
    "canonical_auc",
    "reference_accuracy",
    "reference_auc",
    "mean_accuracy",
    "worst_accuracy",
    "mean_auc",
    "worst_auc",
    "best_auc",
    "auc_range",
    "permutation_averaged_accuracy",
    "permutation_averaged_auc",
    "permutation_averaged_advantage",
    "canonical_minus_worst_auc",
    "reference_minus_worst_auc",
    "mean_flip_rate_vs_canonical",
    "max_flip_rate_vs_canonical",
    "mean_flip_rate_vs_reference",
    "max_flip_rate_vs_reference",
    "mean_per_sample_probability_range",
    "median_per_sample_probability_range",
    "p95_per_sample_probability_range",
    "max_per_sample_probability_range",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("cannot write an empty result table")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_run_summaries(
    *,
    run_root: str | Path,
    experiments: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    run_root = Path(run_root).resolve()
    requested = set(experiments or [])
    rows: list[dict[str, Any]] = []
    for training_summary_path in sorted(run_root.glob("*/*/summary.json")):
        experiment_name = training_summary_path.parents[1].name
        if requested and experiment_name not in requested:
            continue
        permutation_summary_path = (
            training_summary_path.parent / "permutation_evaluation" / "summary.json"
        )
        if not permutation_summary_path.exists():
            continue
        training = load_json(training_summary_path)
        permutation = load_json(permutation_summary_path)
        resolved_config_path = training_summary_path.parent / "resolved_config.json"
        resolved_config = load_json(resolved_config_path) if resolved_config_path.exists() else {}
        dataset_metadata = {}
        data_dir_value = training.get("data_dir")
        if data_dir_value:
            data_dir = Path(str(data_dir_value))
            if not data_dir.exists():
                fallback = run_root.parents[1] / "data" / "generated" / data_dir.name
                if fallback.exists():
                    data_dir = fallback
            metadata_path = data_dir / "metadata.json"
            if metadata_path.exists():
                dataset_metadata = load_json(metadata_path)

        row: dict[str, Any] = {
            "experiment_name": experiment_name,
            "run_name": training.get("run_name", training_summary_path.parent.name),
            "seed": int(training["seed"]),
            "model_type": training["model_type"],
            "input_order_mode": training.get("input_order_mode", "canonical"),
            "row_context_mode": training.get("row_context_mode", "none"),
            "trainable_parameters": int(training["trainable_parameters"]),
            "best_epoch": int(training["best_epoch"]),
            "training_seconds": float(training["total_training_seconds"]),
            "epochs_completed": int(training.get("epochs_completed", training.get("best_epoch", 0))),
            "steps_per_epoch": int(training.get("steps_per_epoch", 0)),
            "optimizer_steps_completed": int(training.get("optimizer_steps_completed", 0)),
            "best_optimizer_step": int(training.get("best_optimizer_step", 0)),
            "cipher": str(dataset_metadata.get("cipher", resolved_config.get("cipher", "present64_80"))),
            "cipher_family": str(dataset_metadata.get("cipher_family", "")),
            "rounds": int(dataset_metadata.get("rounds", resolved_config.get("rounds", 0))),
            "difference_set_name": str(resolved_config.get("difference_set_name", dataset_metadata.get("difference_set_name", ""))),
            "k": int(dataset_metadata.get("k", resolved_config.get("k", 0))),
        }
        for metric in RUN_METRICS:
            if metric in permutation:
                row[metric] = float(permutation[metric])
        row["worst_auc_order"] = permutation.get("worst_auc_order")
        row["best_auc_order"] = permutation.get("best_auc_order")
        rows.append(row)
    if not rows:
        raise FileNotFoundError(
            f"no completed training + permutation runs found under {run_root}"
        )
    return rows


def aggregate_run_summaries(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["experiment_name"]),
            str(row["model_type"]),
            str(row["input_order_mode"]),
            str(row.get("row_context_mode", "none")),
        )
        grouped[key].append(row)

    aggregate_rows: list[dict[str, Any]] = []
    for (experiment_name, model_type, input_order_mode, row_context_mode), group in sorted(grouped.items()):
        aggregate: dict[str, Any] = {
            "experiment_name": experiment_name,
            "model_type": model_type,
            "input_order_mode": input_order_mode,
            "row_context_mode": row_context_mode,
            "cipher": group[0].get("cipher", ""),
            "cipher_family": group[0].get("cipher_family", ""),
            "rounds": group[0].get("rounds", 0),
            "difference_set_name": group[0].get("difference_set_name", ""),
            "k": group[0].get("k", 0),
            "n_seeds": len(group),
            "seeds": ",".join(str(row["seed"]) for row in sorted(group, key=lambda r: r["seed"])),
        }
        numeric_metrics = [
            "trainable_parameters",
            "best_epoch",
            "training_seconds",
            "epochs_completed",
            "steps_per_epoch",
            "optimizer_steps_completed",
            "best_optimizer_step",
            *RUN_METRICS,
        ]
        for metric in numeric_metrics:
            values = [float(row[metric]) for row in group if metric in row]
            if not values:
                continue
            array = np.asarray(values, dtype=np.float64)
            aggregate[f"{metric}_mean"] = float(np.mean(array))
            aggregate[f"{metric}_std"] = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
            aggregate[f"{metric}_min"] = float(np.min(array))
            aggregate[f"{metric}_max"] = float(np.max(array))
        aggregate_rows.append(aggregate)
    return aggregate_rows


def aggregate_results(
    *,
    run_root: str | Path,
    output_dir: str | Path,
    experiments: Iterable[str] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_rows = collect_run_summaries(run_root=run_root, experiments=experiments)
    aggregate_rows = aggregate_run_summaries(run_rows)
    _write_csv(output_dir / "runs.csv", run_rows)
    _write_csv(output_dir / "aggregate.csv", aggregate_rows)
    payload = {"runs": run_rows, "aggregate": aggregate_rows}
    write_json(output_dir / "aggregate.json", payload)
    return payload
