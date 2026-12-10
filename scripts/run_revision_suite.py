#!/usr/bin/env python3
"""Run the pre-registered major-revision experiment suite reproducibly.

The runner is intentionally conservative: existing datasets and completed runs
are reused by default, and their metadata are checked against the selected
configuration before reuse.  Nothing is overwritten unless explicitly asked.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from present_perm.data import generate_dataset_directory, load_json, spec_from_config
from present_perm.evaluation import aggregate_results, evaluate_all_global_permutations
from present_perm.training import train_baseline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs" / "revision"


def _selected_configs(group: str) -> list[Path]:
    configs = sorted(CONFIG_ROOT.glob("rev_*.json"))
    if group == "core":
        configs = [p for p in configs if p.name.startswith("rev_present_r5_") and p.name.endswith("_matched.json")]
    elif group == "generalization":
        configs = [p for p in configs if not p.name.endswith("_matched.json")]
    elif group != "all":
        raise ValueError(group)
    if not configs:
        raise FileNotFoundError(f"no revision configs found for group={group!r} under {CONFIG_ROOT}")
    return configs


def _dataset_dir(config: dict[str, Any]) -> Path:
    path = Path(config["output_dir"])
    return path if path.is_absolute() else PROJECT_ROOT / path


def _run_dir(config: dict[str, Any], seed: int) -> Path:
    output_root = Path(config.get("output_root", "outputs/runs"))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    model_type = str(config["model"]["type"])
    return output_root / str(config["experiment_name"]) / f"{model_type}_seed{int(seed)}"


def _normalized_hex(values: list[str]) -> list[str]:
    return [f"0x{int(v, 0):016X}" for v in values]


def _validate_existing_dataset(config: dict[str, Any], data_dir: Path) -> None:
    required = [data_dir / "metadata.json", data_dir / "train.npz", data_dir / "validation.npz", data_dir / "test.npz"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"dataset directory exists but is incomplete: {data_dir}; missing={missing}. "
            "Regenerate explicitly with --regenerate-data."
        )
    metadata = load_json(data_dir / "metadata.json")
    expected_cipher = str(config.get("cipher", "present64_80"))
    expected_rounds = int(config["rounds"])
    expected_differences = _normalized_hex(list(config["row_differences"]))
    actual_differences = _normalized_hex(list(metadata["row_differences"]))
    checks = {
        "cipher": (str(metadata.get("cipher", "present64_80")), expected_cipher),
        "rounds": (int(metadata["rounds"]), expected_rounds),
        "k": (int(metadata["k"]), int(config["k"])),
        "row_differences": (actual_differences, expected_differences),
    }
    for split_name, split_cfg in config["data"].items():
        split_meta = metadata["splits"][split_name]
        checks[f"{split_name}.examples"] = (int(split_meta["examples"]), int(split_cfg["examples"]))
        checks[f"{split_name}.seed"] = (int(split_meta["seed"]), int(split_cfg["seed"]))
    mismatches = [f"{name}: actual={actual!r}, expected={expected!r}" for name, (actual, expected) in checks.items() if actual != expected]
    if mismatches:
        raise ValueError(
            f"existing dataset {data_dir} does not match selected revision config:\n  "
            + "\n  ".join(mismatches)
        )


def _ensure_dataset(config_path: Path, config: dict[str, Any], *, regenerate: bool, dry_run: bool) -> None:
    data_dir = _dataset_dir(config)
    exists = data_dir.exists()
    if exists and not regenerate:
        _validate_existing_dataset(config, data_dir)
        print(f"[data:reuse] {data_dir}")
        return
    action = "regenerate" if exists else "generate"
    print(f"[data:{action}] {data_dir} <- {config_path.name}")
    if dry_run:
        return
    spec = spec_from_config(config, project_root=PROJECT_ROOT)
    generate_dataset_directory(spec, overwrite=regenerate)
    _validate_existing_dataset(config, data_dir)


def _run_one(
    config_path: Path,
    *,
    device: str,
    overwrite_runs: bool,
    skip_train: bool,
    skip_eval: bool,
    dry_run: bool,
) -> None:
    config = load_json(config_path)
    seeds = [int(v) for v in config.get("model_seeds", [9001, 9002, 9003])]
    print("\n" + "=" * 88)
    print(f"experiment: {config['experiment_name']}")
    print(f"config:     {config_path.relative_to(PROJECT_ROOT)}")
    print(f"cipher:     {config.get('cipher', 'present64_80')} / rounds={config['rounds']}")
    print(f"model:      {config['model']['type']} / context={config['model'].get('row_context_mode', 'none')}")
    print(f"seeds:      {seeds}")
    print("=" * 88)

    for seed in seeds:
        run_dir = _run_dir(config, seed)
        summary_path = run_dir / "summary.json"
        checkpoint_path = run_dir / "best_checkpoint.pt"
        eval_summary = run_dir / "permutation_evaluation" / "summary.json"

        if skip_train:
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"--skip-train requested but checkpoint is missing: {checkpoint_path}")
            print(f"[train:skip] seed={seed} {run_dir}")
        elif summary_path.exists() and checkpoint_path.exists() and not overwrite_runs:
            print(f"[train:reuse] seed={seed} {run_dir}")
        else:
            print(f"[train:run] seed={seed} {config['experiment_name']}")
            if not dry_run:
                train_baseline(
                    config_path=config_path,
                    seed=seed,
                    project_root=PROJECT_ROOT,
                    device_name=device,
                    overwrite=overwrite_runs,
                )

        if skip_eval:
            print(f"[eval:skip] seed={seed}")
        elif eval_summary.exists() and not overwrite_runs:
            print(f"[eval:reuse] seed={seed} {eval_summary}")
        else:
            print(f"[eval:run] seed={seed} {checkpoint_path}")
            if not dry_run:
                if not checkpoint_path.exists():
                    raise FileNotFoundError(f"checkpoint missing before evaluation: {checkpoint_path}")
                evaluate_all_global_permutations(
                    checkpoint_path=checkpoint_path,
                    device_name=device,
                    batch_size=int(config["training"].get("evaluation_batch_size", 2048)),
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("core", "generalization", "all"), default="all")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--regenerate-data", action="store_true", help="Explicitly overwrite selected datasets")
    parser.add_argument("--overwrite-runs", action="store_true", help="Explicitly retrain and reevaluate existing runs")
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned work without generating/training/evaluating")
    args = parser.parse_args()

    configs = _selected_configs(args.group)
    loaded = [(path, load_json(path)) for path in configs]

    # Several model configs intentionally share one dataset. Generate/validate
    # each unique dataset only once.
    seen_data_dirs: set[Path] = set()
    if not args.skip_data:
        for config_path, config in loaded:
            data_dir = _dataset_dir(config).resolve()
            if data_dir in seen_data_dirs:
                continue
            _ensure_dataset(
                config_path,
                config,
                regenerate=args.regenerate_data,
                dry_run=args.dry_run,
            )
            seen_data_dirs.add(data_dir)

    for config_path, _ in loaded:
        _run_one(
            config_path,
            device=args.device,
            overwrite_runs=args.overwrite_runs,
            skip_train=args.skip_train,
            skip_eval=args.skip_eval,
            dry_run=args.dry_run,
        )

    if not args.skip_aggregate and not args.dry_run and not args.skip_eval:
        experiments = [str(config["experiment_name"]) for _, config in loaded]
        output_dir = PROJECT_ROOT / "outputs" / "revision" / "aggregate" / args.group
        payload = aggregate_results(
            run_root=PROJECT_ROOT / "outputs" / "runs",
            output_dir=output_dir,
            experiments=experiments,
        )
        print(f"\n[aggregate] {len(payload['runs'])} runs -> {output_dir}")


if __name__ == "__main__":
    main()
