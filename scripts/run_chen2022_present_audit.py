#!/usr/bin/env python3
"""Audit a representative published multi-pair ND for row-order sensitivity.

Representative target:
  Chen et al., The Computer Journal 66(6), 2023, PRESENT-64/80,
  r=6, k=4, alpha=(0,0,0,0x9).

The default budget is intentionally smaller than the paper's N=1e7/M=1e6
ciphertext-pair budget so the revision audit is practical.  Use --paper-scale
to request the paper-scale group counts (N/k training groups, M/k validation
and test groups).  The output metadata records the exact budget used.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from present_perm.models import InvariantMLP, count_trainable_parameters
from present_perm.published_nd import (
    Chen2022MultiPairCNN,
    PublishedAuditTrainSpec,
    evaluate_all_row_permutations,
    generate_chen2022_present_split,
    train_binary_model,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("outputs/revision/published_nd/chen2022_present_r6_k4"))
    p.add_argument("--train-groups", type=int, default=131072)
    p.add_argument("--validation-groups", type=int, default=32768)
    p.add_argument("--test-groups", type=int, default=32768)
    p.add_argument("--paper-scale", action="store_true", help="Use 2.5M train and 250k validation/test groups (k=4).")
    p.add_argument("--seeds", type=int, nargs="+", default=[9001, 9002, 9003])
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--progress-every", type=int, default=8192)
    p.add_argument("--skip-invariant", action="store_true")
    p.add_argument("--reuse-data", action="store_true")
    return p.parse_args()


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def save_npz(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y)


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        return d["X"], d["y"]


def clean_for_json(obj):
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def main() -> int:
    args = parse_args()
    out = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    k = 4
    if args.paper_scale:
        args.train_groups = 10_000_000 // k
        args.validation_groups = 1_000_000 // k
        args.test_groups = 1_000_000 // k
    device = resolve_device(args.device)
    print(f"device: {device}")
    print(f"output: {out}")
    print(
        f"groups: train={args.train_groups:,} val={args.validation_groups:,} test={args.test_groups:,}"
    )

    data_dir = out / "data"
    split_specs = {
        "train": (args.train_groups, 20261011),
        "validation": (args.validation_groups, 20261012),
        "test": (args.test_groups, 20261013),
    }
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (n, seed) in split_specs.items():
        path = data_dir / f"{name}.npz"
        if args.reuse_data and path.exists():
            print(f"[data:reuse] {path}")
            splits[name] = load_npz(path)
        else:
            print(f"[data:generate] {name}: {n:,} groups")
            X, y = generate_chen2022_present_split(
                n_groups=n, rounds=6, k=k, seed=seed, progress_every=args.progress_every
            )
            save_npz(path, X, y)
            splits[name] = (X, y)

    metadata = {
        "representative_publication": "Chen, Shen, Yu, Yuan, The Computer Journal 66(6), 2023",
        "doi": "10.1093/comjnl/bxac019",
        "status": "controlled paper-level reimplementation, not a bit-identical historical Keras reproduction",
        "cipher": "PRESENT-64/80",
        "rounds": 6,
        "k": 4,
        "difference": "0x0000000000000009",
        "paper_reported_accuracy_k4_r6": 0.7953,
        "paper_training_pair_budget_N": 10_000_000,
        "paper_test_pair_budget_M": 1_000_000,
        "used_group_counts": {name: n for name, (n, _) in split_specs.items()},
        "model_seeds": args.seeds,
        "epochs": args.epochs,
        "device": str(device),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    train_spec = PublishedAuditTrainSpec(epochs=args.epochs)
    summary_rows: list[dict[str, object]] = []
    Xtr, ytr = splits["train"]
    Xv, yv = splits["validation"]
    Xt, yt = splits["test"]

    for seed in args.seeds:
        for model_name in (["chen2022", "invariant"] if not args.skip_invariant else ["chen2022"]):
            print("=" * 80)
            print(f"model={model_name} seed={seed}")
            if model_name == "chen2022":
                torch.manual_seed(seed)
                model = Chen2022MultiPairCNN(k=k)
            else:
                torch.manual_seed(seed)
                model = InvariantMLP(
                    k=k,
                    block_bits=128,
                    row_hidden_dims=(128,),
                    row_embedding_dim=64,
                    classifier_hidden_dims=(128,),
                    dropout=0.0,
                    pooling="mean",
                )
            params = count_trainable_parameters(model)
            print(f"trainable parameters: {params:,}")
            model, history = train_binary_model(
                model, Xtr, ytr, Xv, yv, seed=seed, spec=train_spec, device=device
            )
            run_dir = out / f"{model_name}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "model_name": model_name, "seed": seed}, run_dir / "checkpoint.pt")
            (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
            audit = evaluate_all_row_permutations(
                model, Xt, yt, device=device, batch_size=train_spec.evaluation_batch_size
            )
            (run_dir / "permutation_audit.json").write_text(
                json.dumps(clean_for_json(audit), indent=2) + "\n", encoding="utf-8"
            )
            row = {
                "model": model_name,
                "seed": seed,
                "trainable_parameters": params,
                "canonical_auc": audit["canonical_auc"],
                "worst_auc": audit["worst_auc"],
                "canonical_minus_worst_auc": audit["canonical_minus_worst_auc"],
                "auc_range": audit["auc_range"],
                "permutation_averaged_auc": audit["permutation_averaged_auc"],
                "max_flip_rate_vs_canonical": audit["max_flip_rate_vs_canonical"],
                "mean_flip_rate_vs_canonical": audit["mean_flip_rate_vs_canonical"],
                "mean_per_sample_probability_range": audit["mean_per_sample_probability_range"],
                "p95_per_sample_probability_range": audit["p95_per_sample_probability_range"],
                "max_per_sample_probability_range": audit["max_per_sample_probability_range"],
            }
            summary_rows.append(row)
            print(json.dumps(row, indent=2))

    csv_path = out / "runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    aggregate: dict[str, dict[str, float]] = {}
    for model_name in sorted({str(r["model"]) for r in summary_rows}):
        rows = [r for r in summary_rows if r["model"] == model_name]
        aggregate[model_name] = {}
        for metric in (
            "canonical_auc", "worst_auc", "canonical_minus_worst_auc", "auc_range",
            "permutation_averaged_auc", "max_flip_rate_vs_canonical",
            "mean_flip_rate_vs_canonical", "mean_per_sample_probability_range",
            "p95_per_sample_probability_range", "max_per_sample_probability_range",
        ):
            values = np.array([float(r[metric]) for r in rows], dtype=float)
            aggregate[model_name][f"{metric}_mean"] = float(values.mean())
            aggregate[model_name][f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")
    print(f"[done] {len(summary_rows)} runs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
