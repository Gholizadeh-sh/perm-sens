#!/usr/bin/env python3
"""Validate generated split files and print a compact dataset report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from present_perm.data import load_json, load_split
from present_perm.data.io import sha256_file


def check_split(path: Path, expected_k: int, expected_examples: int | None) -> dict:
    X, y = load_split(path)
    errors: list[str] = []

    if X.ndim != 3:
        errors.append(f"X.ndim={X.ndim}, expected 3")
    elif X.shape[1:] != (expected_k, 64):
        errors.append(f"X.shape[1:]={X.shape[1:]}, expected {(expected_k, 64)}")
    if y.ndim != 1:
        errors.append(f"y.ndim={y.ndim}, expected 1")
    if len(X) != len(y):
        errors.append(f"len(X)={len(X)} differs from len(y)={len(y)}")
    if expected_examples is not None and len(y) != expected_examples:
        errors.append(f"examples={len(y)}, expected {expected_examples}")
    if X.dtype != np.uint8:
        errors.append(f"X.dtype={X.dtype}, expected uint8")
    if y.dtype != np.uint8:
        errors.append(f"y.dtype={y.dtype}, expected uint8")
    if X.size and not np.all((X == 0) | (X == 1)):
        errors.append("X contains values other than 0 and 1")
    unique_labels = set(np.unique(y).tolist())
    if not unique_labels.issubset({0, 1}) or unique_labels != {0, 1}:
        errors.append(f"unexpected labels: {sorted(unique_labels)}")

    positives = int(y.sum())
    report = {
        "file": str(path),
        "shape": list(X.shape),
        "X_dtype": str(X.dtype),
        "y_dtype": str(y.dtype),
        "positives": positives,
        "negatives": int(len(y) - positives),
        "positive_rate": positives / len(y) if len(y) else 0.0,
        "memory_mib_uncompressed": (X.nbytes + y.nbytes) / (1024**2),
        "sha256": sha256_file(path),
        "errors": errors,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir

    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"missing metadata file: {metadata_path}")
    metadata = load_json(metadata_path)
    expected_k = int(metadata["k"])

    reports = []
    for split_name in ("train", "validation", "test"):
        split_meta = metadata["splits"][split_name]
        path = data_dir / split_meta["path"]
        report = check_split(path, expected_k, int(split_meta["examples"]))
        if report["sha256"] != split_meta["sha256"]:
            report["errors"].append("SHA-256 differs from metadata")
        reports.append(report)

    print(json.dumps({"metadata": metadata, "checks": reports}, indent=2))
    all_errors = [error for report in reports for error in report["errors"]]
    if all_errors:
        raise SystemExit(1)
    print("Dataset check: OK")


if __name__ == "__main__":
    main()
