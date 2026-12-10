#!/usr/bin/env python3
"""Report completion status of every pre-registered major-revision run."""

from __future__ import annotations

import argparse
from pathlib import Path

from present_perm.data import load_json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs" / "revision"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("core", "generalization", "all"), default="all")
    args = parser.parse_args()

    paths = sorted(CONFIG_ROOT.glob("rev_*.json"))
    if args.group == "core":
        paths = [p for p in paths if p.name.endswith("_matched.json")]
    elif args.group == "generalization":
        paths = [p for p in paths if not p.name.endswith("_matched.json")]

    total = trained = evaluated = 0
    for path in paths:
        cfg = load_json(path)
        root = Path(cfg.get("output_root", "outputs/runs"))
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        model_type = cfg["model"]["type"]
        seed_states = []
        for seed in cfg.get("model_seeds", [9001, 9002, 9003]):
            total += 1
            run_dir = root / cfg["experiment_name"] / f"{model_type}_seed{int(seed)}"
            has_train = (run_dir / "summary.json").exists() and (run_dir / "best_checkpoint.pt").exists()
            has_eval = (run_dir / "permutation_evaluation" / "summary.json").exists()
            trained += int(has_train)
            evaluated += int(has_eval)
            seed_states.append(f"{seed}:{'E' if has_eval else 'T' if has_train else '-'}")
        print(f"{cfg['experiment_name']:<48} {' '.join(seed_states)}")

    print(f"\ntrained:   {trained}/{total}")
    print(f"evaluated: {evaluated}/{total}")
    print("legend: -=missing, T=trained, E=trained+permutation-evaluated")


if __name__ == "__main__":
    main()
