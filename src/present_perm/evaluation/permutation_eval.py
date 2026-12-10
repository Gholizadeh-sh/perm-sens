"""Evaluate a trained checkpoint on every global row permutation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from present_perm.data import (
    all_row_permutations,
    attach_row_context,
    load_split,
    permute_rows,
    write_json,
)
from present_perm.models import build_model
from present_perm.training.metrics import metrics_from_probabilities, predict_loader
from present_perm.training.reproducibility import configure_torch_threads, resolve_device


def _make_eval_loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X.astype(np.float32, copy=False)),
        torch.from_numpy(y.astype(np.float32, copy=False)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _order_string(order: tuple[int, ...]) -> str:
    return "-".join(str(i) for i in order)


def summarize_probability_ranges(probability_matrix: np.ndarray) -> dict[str, float]:
    """Summarize per-example prediction variation across row permutations."""
    matrix = np.asarray(probability_matrix, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(
            "probability_matrix must have shape (permutations, examples)"
        )
    if matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("probability_matrix cannot be empty")
    per_sample_range = np.ptp(matrix, axis=0)
    return {
        "mean_per_sample_probability_range": float(np.mean(per_sample_range)),
        "median_per_sample_probability_range": float(np.median(per_sample_range)),
        "p95_per_sample_probability_range": float(
            np.percentile(per_sample_range, 95)
        ),
        "max_per_sample_probability_range": float(np.max(per_sample_range)),
    }


def evaluate_all_global_permutations(
    *,
    checkpoint_path: str | Path,
    output_dir: str | Path | None = None,
    device_name: str = "auto",
    batch_size: int = 2048,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path).resolve()
    preview = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    training_spec = preview.get("training_spec", {})
    configure_torch_threads(
        int(training_spec.get("torch_num_threads", 4)),
        interop_threads=int(training_spec.get("torch_num_interop_threads", 1)),
    )
    device = resolve_device(device_name)
    checkpoint = preview if device.type == "cpu" else torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )

    model = build_model(checkpoint["model_type"], **checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data_dir = Path(checkpoint["data_dir"])
    if not data_dir.exists():
        project_root = Path(__file__).resolve().parents[3]
        dataset_dir_name = Path(str(checkpoint["data_dir"])).name
        fallback = project_root / "data" / "generated" / dataset_dir_name
        if fallback.exists():
            data_dir = fallback
        else:
            raise FileNotFoundError(
                f"checkpoint data directory does not exist: {checkpoint['data_dir']}"
            )
    X_test, y_test = load_split(data_dir / "test.npz")
    row_context_mode = str(checkpoint.get("row_context_mode", "none")).lower()
    row_differences = checkpoint.get("dataset_metadata", {}).get("row_differences", [])
    X_test = attach_row_context(X_test, row_differences, mode=row_context_mode)
    k = int(X_test.shape[1])
    canonical_order = tuple(int(i) for i in checkpoint.get("canonical_order", range(k)))
    reference_order = tuple(int(i) for i in checkpoint.get("reference_order", canonical_order))

    if output_dir is None:
        output_dir = checkpoint_path.parent / "permutation_evaluation"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()
    raw_rows: list[dict[str, Any]] = []
    probability_by_order: dict[tuple[int, ...], np.ndarray] = {}
    prediction_by_order: dict[tuple[int, ...], np.ndarray] = {}

    permutations = all_row_permutations(k)
    print("=" * 76)
    print("All-global-permutation evaluation")
    print(f"checkpoint:  {checkpoint_path}")
    print(f"model:       {checkpoint['model_type']}")
    print(f"order mode:  {checkpoint.get('input_order_mode', 'canonical')}")
    print(f"row context: {row_context_mode}")
    print(f"reference:   {_order_string(reference_order)}")
    print(f"test data:   {data_dir / 'test.npz'}")
    print(f"k:           {k} ({math.factorial(k)} permutations)")
    print(f"device:      {device}")
    print(f"output:      {output_dir}")
    print("=" * 76, flush=True)

    for index, order in enumerate(permutations):
        permuted = permute_rows(X_test, order, copy=False)
        loader = _make_eval_loader(permuted, y_test, batch_size)
        metrics, probabilities, _ = predict_loader(
            model, loader, device=device, criterion=criterion
        )
        predictions = (probabilities >= 0.5).astype(np.uint8)
        probability_by_order[order] = probabilities
        prediction_by_order[order] = predictions
        raw_rows.append(
            {
                "permutation_index": index,
                "order": _order_string(order),
                "is_canonical": int(order == canonical_order),
                "is_reference": int(order == reference_order),
                "loss": float(metrics["loss"]),
                "accuracy": float(metrics["accuracy"]),
                "auc": float(metrics["auc"]),
                "advantage": float(metrics["advantage"]),
                "tp": int(metrics["tp"]),
                "tn": int(metrics["tn"]),
                "fp": int(metrics["fp"]),
                "fn": int(metrics["fn"]),
            }
        )

    canonical_predictions = prediction_by_order[canonical_order]
    canonical_probabilities = probability_by_order[canonical_order]
    reference_predictions = prediction_by_order[reference_order]
    reference_probabilities = probability_by_order[reference_order]

    rows: list[dict[str, Any]] = []
    for order, row in zip(permutations, raw_rows, strict=True):
        predictions = prediction_by_order[order]
        probabilities = probability_by_order[order]
        enriched = {
            **row,
            "prediction_flip_rate_vs_canonical": float(
                np.mean(predictions != canonical_predictions)
            ),
            "mean_abs_probability_shift_vs_canonical": float(
                np.mean(np.abs(probabilities - canonical_probabilities))
            ),
            "prediction_flip_rate_vs_reference": float(
                np.mean(predictions != reference_predictions)
            ),
            "mean_abs_probability_shift_vs_reference": float(
                np.mean(np.abs(probabilities - reference_probabilities))
            ),
        }
        rows.append(enriched)
        print(
            f"[{row['permutation_index'] + 1:02d}/{math.factorial(k)}] "
            f"order={row['order']} acc={row['accuracy']:.4f} auc={row['auc']:.4f} "
            f"flip_ref={enriched['prediction_flip_rate_vs_reference']:.4f}",
            flush=True,
        )

    auc_values = np.asarray([row["auc"] for row in rows], dtype=np.float64)
    accuracy_values = np.asarray([row["accuracy"] for row in rows], dtype=np.float64)
    probability_matrix = np.stack(
        [probability_by_order[order] for order in permutations], axis=0
    )
    probability_range_summary = summarize_probability_ranges(probability_matrix)
    permutation_averaged_probabilities = np.mean(probability_matrix, axis=0)
    permutation_averaged_metrics = metrics_from_probabilities(
        y_test, permutation_averaged_probabilities
    )

    canonical_row = next(row for row in rows if row["is_canonical"] == 1)
    reference_row = next(row for row in rows if row["is_reference"] == 1)
    worst_auc_row = min(rows, key=lambda row: row["auc"])
    best_auc_row = max(rows, key=lambda row: row["auc"])
    worst_accuracy_row = min(rows, key=lambda row: row["accuracy"])
    best_accuracy_row = max(rows, key=lambda row: row["accuracy"])

    summary = {
        "format_version": 3,
        "checkpoint": str(checkpoint_path),
        "experiment_name": checkpoint["experiment_name"],
        "seed": int(checkpoint["seed"]),
        "model_type": checkpoint["model_type"],
        "input_order_mode": checkpoint.get("input_order_mode", "canonical"),
        "row_context_mode": row_context_mode,
        "k": k,
        "number_of_permutations": len(rows),
        "canonical_order": _order_string(canonical_order),
        "reference_order": _order_string(reference_order),
        "canonical_accuracy": canonical_row["accuracy"],
        "canonical_auc": canonical_row["auc"],
        "reference_accuracy": reference_row["accuracy"],
        "reference_auc": reference_row["auc"],
        "mean_accuracy": float(np.mean(accuracy_values)),
        "std_accuracy": float(np.std(accuracy_values, ddof=0)),
        "worst_accuracy": worst_accuracy_row["accuracy"],
        "worst_accuracy_order": worst_accuracy_row["order"],
        "best_accuracy": best_accuracy_row["accuracy"],
        "best_accuracy_order": best_accuracy_row["order"],
        "mean_auc": float(np.mean(auc_values)),
        "std_auc": float(np.std(auc_values, ddof=0)),
        "worst_auc": worst_auc_row["auc"],
        "worst_auc_order": worst_auc_row["order"],
        "best_auc": best_auc_row["auc"],
        "best_auc_order": best_auc_row["order"],
        "canonical_minus_worst_auc": float(canonical_row["auc"] - worst_auc_row["auc"]),
        "reference_minus_worst_auc": float(reference_row["auc"] - worst_auc_row["auc"]),
        "auc_range": float(best_auc_row["auc"] - worst_auc_row["auc"]),
        "permutation_averaged_accuracy": float(permutation_averaged_metrics["accuracy"]),
        "permutation_averaged_auc": float(permutation_averaged_metrics["auc"]),
        "permutation_averaged_advantage": float(permutation_averaged_metrics["advantage"]),
        "mean_flip_rate_vs_canonical": float(
            np.mean([row["prediction_flip_rate_vs_canonical"] for row in rows])
        ),
        "max_flip_rate_vs_canonical": float(
            np.max([row["prediction_flip_rate_vs_canonical"] for row in rows])
        ),
        "mean_flip_rate_vs_reference": float(
            np.mean([row["prediction_flip_rate_vs_reference"] for row in rows])
        ),
        "max_flip_rate_vs_reference": float(
            np.max([row["prediction_flip_rate_vs_reference"] for row in rows])
        ),
        **probability_range_summary,
    }

    _write_csv(output_dir / "permutation_metrics.csv", rows)
    np.savez_compressed(
        output_dir / "permutation_probabilities.npz",
        labels=np.asarray(y_test, dtype=np.uint8),
        orders=np.asarray([_order_string(order) for order in permutations]),
        probabilities=probability_matrix.astype(np.float32),
        permutation_averaged_probabilities=permutation_averaged_probabilities.astype(np.float32),
    )
    write_json(output_dir / "permutation_metrics.json", {"rows": rows})
    write_json(output_dir / "summary.json", summary)

    print("-" * 76)
    print(f"canonical AUC:       {summary['canonical_auc']:.6f}")
    print(f"reference AUC:       {summary['reference_auc']:.6f}")
    print(f"mean AUC:            {summary['mean_auc']:.6f}")
    print(f"worst AUC:           {summary['worst_auc']:.6f} ({summary['worst_auc_order']})")
    print(f"best AUC:            {summary['best_auc']:.6f} ({summary['best_auc_order']})")
    print(f"AUC range:           {summary['auc_range']:.6f}")
    print(f"perm-average AUC:    {summary['permutation_averaged_auc']:.6f}")
    print(
        f"mean prob range:     "
        f"{summary['mean_per_sample_probability_range']:.8f}"
    )
    print(
        f"p95 prob range:      "
        f"{summary['p95_per_sample_probability_range']:.8f}"
    )
    print(f"max prob range:      {summary['max_per_sample_probability_range']:.8f}")
    print("-" * 76, flush=True)
    return summary
