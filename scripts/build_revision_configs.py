#!/usr/bin/env python3
"""Generate the pre-specified configuration set for the major revision.

Design principles:
- preserve the original DA/DB difference sets exactly;
- use identical dataset sizes and split seeds across the cross-round/cipher DA audit;
- use a strict 60-epoch budget for the original matched-budget controls and
  30 matched epochs for each cross-cipher pair, with early stopping disabled;
- use explicit difference context in both flattened and invariant models for the
  cross-cipher generalization audit, avoiding the original context confound.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "configs" / "revision"

DA = [
    "0x0000000000000001",
    "0x0000000000000002",
    "0x0000000000000010",
    "0x0000000100000001",
]
DB = [
    "0x000000000000000F",
    "0x0000000000000080",
    "0x0000000000008000",
    "0x0000000080000000",
]

SPLITS_DA = {
    "train": {"examples": 65536, "seed": 20260701},
    "validation": {"examples": 16384, "seed": 20260702},
    "test": {"examples": 16384, "seed": 20260703},
}
SPLITS_DB = {
    "train": {"examples": 65536, "seed": 20260711},
    "validation": {"examples": 16384, "seed": 20260712},
    "test": {"examples": 16384, "seed": 20260713},
}

TRAINING_BASE = {
    "batch_size": 512,
    "evaluation_batch_size": 2048,
    "epochs": 30,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "early_stopping_patience": 7,
    "early_stopping_enabled": False,
    "min_delta": 0.0001,
    "selection_metric": "auc",
    "num_workers": 0,
    "deterministic": True,
    "torch_num_threads": 4,
    "torch_num_interop_threads": 1,
    "input_order_mode": "canonical",
}

SEEDS = [9001, 9002, 9003]


def model_payload(kind: str) -> dict:
    if kind == "canonical":
        return {
            "type": "flattened_mlp",
            "hidden_dims": [256, 128],
            "dropout": 0.0,
            "row_context_mode": "none",
        }
    if kind == "context":
        return {
            "type": "flattened_mlp",
            "hidden_dims": [256, 128],
            "dropout": 0.0,
            "row_context_mode": "input_difference_bits",
        }
    if kind == "augmented":
        return {
            "type": "flattened_mlp",
            "hidden_dims": [256, 128],
            "dropout": 0.0,
            "row_context_mode": "input_difference_bits",
        }
    if kind == "invariant":
        return {
            "type": "invariant_mlp",
            "row_hidden_dims": [128],
            "row_embedding_dim": 64,
            "classifier_hidden_dims": [128],
            "dropout": 0.0,
            "pooling": "mean",
            "row_context_mode": "input_difference_bits",
        }
    if kind == "invariant_no_context":
        return {
            "type": "invariant_mlp",
            "row_hidden_dims": [128],
            "row_embedding_dim": 64,
            "classifier_hidden_dims": [128],
            "dropout": 0.0,
            "pooling": "mean",
            "row_context_mode": "none",
        }
    raise ValueError(kind)


def write_config(
    *,
    experiment_name: str,
    cipher: str,
    rounds: int,
    difference_name: str,
    differences: list[str],
    splits: dict,
    data_experiment_name: str,
    kind: str,
    epochs: int,
) -> None:
    training = dict(TRAINING_BASE)
    training["epochs"] = int(epochs)
    if kind == "augmented":
        training["input_order_mode"] = "random_samplewise"
    config = {
        "experiment_name": experiment_name,
        "cipher": cipher,
        "rounds": rounds,
        "difference_set_name": difference_name,
        "k": 4,
        "row_differences": differences,
        "positive_fraction": 0.5,
        "data": splits,
        "progress_every": 4096,
        "output_dir": f"data/generated/{data_experiment_name}",
        "model": model_payload(kind),
        "training": training,
        "model_seeds": SEEDS,
        "output_root": "outputs/runs",
    }
    path = OUTPUT / f"{experiment_name}.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # Full matched-budget control set for the original 5-round PRESENT study.
    for diff_name, differences, splits, data_name in (
        ("DA-k4", DA, SPLITS_DA, "present_r5_da_k4_pilot"),
        ("DB-k4", DB, SPLITS_DB, "present_r5_db_k4_pilot"),
    ):
        slug = diff_name[:2].lower()
        for kind in (
            "canonical",
            "context",
            "augmented",
            "invariant",
            "invariant_no_context",
        ):
            write_config(
                experiment_name=f"rev_present_r5_{slug}_{kind}_matched",
                cipher="present64_80",
                rounds=5,
                difference_name=diff_name,
                differences=differences,
                splits=splits,
                data_experiment_name=data_name,
                kind=kind,
                epochs=60,
            )

    # Cross-round/cross-cipher generalization audit.  DA is kept fixed before
    # the audit and the same split seeds/sizes are reused.  Both compared model
    # families receive explicit row-difference context.
    for cipher_slug, cipher_name in (
        ("present", "present64_80"),
        ("rectangle", "rectangle64_80"),
        ("speck", "speck64_128"),
    ):
        for rounds in (4, 5, 6):
            # Keep the generalization grid on one strict 30-epoch budget,
            # including PRESENT-r5.  The separate core suite retains the
            # 60-epoch matched-budget controls used to answer Reviewer A.
            data_name = f"rev_{cipher_slug}_r{rounds}_da_k4_data"
            for kind in ("context", "invariant"):
                write_config(
                    experiment_name=f"rev_{cipher_slug}_r{rounds}_da_{kind}",
                    cipher=cipher_name,
                    rounds=rounds,
                    difference_name="DA-k4",
                    differences=DA,
                    splits=SPLITS_DA,
                    data_experiment_name=data_name,
                    kind=kind,
                    epochs=30,
                )

    print(f"wrote revision configs to {OUTPUT}")


if __name__ == "__main__":
    main()
