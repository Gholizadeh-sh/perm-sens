#!/usr/bin/env python3
"""Evaluate a trained checkpoint on all global row permutations."""

from __future__ import annotations

import argparse

from present_perm.evaluation import evaluate_all_global_permutations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()

    evaluate_all_global_permutations(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device_name=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
