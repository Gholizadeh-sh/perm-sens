#!/usr/bin/env python3
"""Paired stratified bootstrap for AUC differences between two model families.

The script consumes ``permutation_probabilities.npz`` files produced by
``evaluate_permutations.py``.  When multiple matched seeds are supplied, the
bootstrap resamples both seeds and positive/negative test examples, providing a
simple hierarchical uncertainty estimate that reflects model-seed variability
and finite-test-set variability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _prediction_vector(path: Path, mode: str, canonical_order: str) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    labels = np.asarray(payload["labels"], dtype=np.uint8)
    if mode == "permutation_average":
        probs = np.asarray(payload["permutation_averaged_probabilities"], dtype=np.float64)
        return labels, probs

    orders = [str(value) for value in payload["orders"].tolist()]
    try:
        index = orders.index(canonical_order)
    except ValueError as exc:
        raise ValueError(
            f"canonical order {canonical_order!r} not found in {path}: {orders}"
        ) from exc
    matrix = np.asarray(payload["probabilities"], dtype=np.float64)
    return labels, matrix[index]


def _stratified_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if positive.size == 0 or negative.size == 0:
        raise ValueError("both classes are required for AUC bootstrap")
    pos_draw = rng.choice(positive, size=positive.size, replace=True)
    neg_draw = rng.choice(negative, size=negative.size, replace=True)
    return np.concatenate((pos_draw, neg_draw))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", action="append", required=True, help="Left model probability NPZ; repeat once per seed")
    parser.add_argument("--right", action="append", required=True, help="Right model probability NPZ; repeat once per matched seed")
    parser.add_argument("--left-name", default="left")
    parser.add_argument("--right-name", default="right")
    parser.add_argument("--mode", choices=("canonical", "permutation_average"), default="canonical")
    parser.add_argument("--canonical-order", default="0-1-2-3")
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260927)
    parser.add_argument("--output", help="Optional JSON output path")
    args = parser.parse_args()

    left_paths = [Path(value).resolve() for value in args.left]
    right_paths = [Path(value).resolve() for value in args.right]
    if len(left_paths) != len(right_paths):
        raise ValueError("--left and --right must be supplied the same number of times")
    if args.replicates < 100:
        raise ValueError("use at least 100 bootstrap replicates")

    pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    observed_rows: list[dict[str, float | int | str]] = []
    for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths, strict=True)):
        y_left, p_left = _prediction_vector(left_path, args.mode, args.canonical_order)
        y_right, p_right = _prediction_vector(right_path, args.mode, args.canonical_order)
        if not np.array_equal(y_left, y_right):
            raise ValueError(f"labels differ for matched pair {index}")
        left_auc = float(roc_auc_score(y_left, p_left))
        right_auc = float(roc_auc_score(y_left, p_right))
        pairs.append((y_left, p_left, p_right))
        observed_rows.append(
            {
                "pair_index": index,
                "left_auc": left_auc,
                "right_auc": right_auc,
                "right_minus_left_auc": right_auc - left_auc,
                "left_file": str(left_path),
                "right_file": str(right_path),
            }
        )

    observed_left = float(np.mean([float(row["left_auc"]) for row in observed_rows]))
    observed_right = float(np.mean([float(row["right_auc"]) for row in observed_rows]))
    observed_diff = observed_right - observed_left

    rng = np.random.default_rng(args.seed)
    bootstrap_left = np.empty(args.replicates, dtype=np.float64)
    bootstrap_right = np.empty(args.replicates, dtype=np.float64)
    bootstrap_diff = np.empty(args.replicates, dtype=np.float64)
    n_pairs = len(pairs)

    for b in range(args.replicates):
        selected_pairs = rng.integers(0, n_pairs, size=n_pairs)
        left_aucs: list[float] = []
        right_aucs: list[float] = []
        for pair_index in selected_pairs:
            labels, left_probs, right_probs = pairs[int(pair_index)]
            sample = _stratified_indices(labels, rng)
            y = labels[sample]
            left_aucs.append(float(roc_auc_score(y, left_probs[sample])))
            right_aucs.append(float(roc_auc_score(y, right_probs[sample])))
        bootstrap_left[b] = float(np.mean(left_aucs))
        bootstrap_right[b] = float(np.mean(right_aucs))
        bootstrap_diff[b] = bootstrap_right[b] - bootstrap_left[b]

    ci_low, ci_high = np.percentile(bootstrap_diff, [2.5, 97.5])
    # Bootstrap sign probability, reported descriptively rather than as an exact
    # parametric p-value.
    p_two_sided = min(
        1.0,
        2.0
        * min(
            float(np.mean(bootstrap_diff <= 0.0)),
            float(np.mean(bootstrap_diff >= 0.0)),
        ),
    )

    result = {
        "format_version": 1,
        "mode": args.mode,
        "canonical_order": args.canonical_order if args.mode == "canonical" else None,
        "left_name": args.left_name,
        "right_name": args.right_name,
        "matched_seed_pairs": n_pairs,
        "bootstrap_replicates": args.replicates,
        "bootstrap_seed": args.seed,
        "observed_left_mean_auc": observed_left,
        "observed_right_mean_auc": observed_right,
        "observed_right_minus_left_auc": observed_diff,
        "difference_95pct_ci": [float(ci_low), float(ci_high)],
        "bootstrap_two_sided_sign_probability": p_two_sided,
        "pairs": observed_rows,
    }

    print(json.dumps(result, indent=2))
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
