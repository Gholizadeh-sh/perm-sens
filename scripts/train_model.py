#!/usr/bin/env python3
"""Train a configured canonical, augmented, fixed-order, or invariant model."""

from __future__ import annotations

import argparse
from pathlib import Path

from present_perm.training import train_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Experiment JSON configuration")
    parser.add_argument("--seed", required=True, type=int, help="Model/training seed")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None, help="Optional smoke-test override")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    train_baseline(
        config_path=args.config,
        seed=args.seed,
        project_root=project_root,
        device_name=args.device,
        overwrite=args.overwrite,
        epochs_override=args.epochs,
    )


if __name__ == "__main__":
    main()
