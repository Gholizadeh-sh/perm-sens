#!/usr/bin/env python3
"""Generate deterministic train/validation/test datasets from a JSON config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from present_perm.data import generate_dataset_directory, load_json, spec_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to experiment JSON config")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing split files in the configured output directory",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    config = load_json(config_path)
    spec = spec_from_config(config, project_root=project_root)

    print("=" * 72)
    print("Shared-base multi-difference dataset generation")
    print(f"config:       {config_path}")
    print(f"experiment:   {spec.experiment_name}")
    print(f"cipher:       {spec.cipher_spec.display_name}")
    print(f"rounds:       {spec.rounds}")
    print(f"k:            {spec.k}")
    print("differences:  " + ", ".join(f"0x{x:016X}" for x in spec.row_differences))
    print(f"output:       {spec.output_dir}")
    print("=" * 72)

    metadata = generate_dataset_directory(spec, overwrite=args.overwrite)
    print("Generation complete.")
    print(json.dumps({"splits": metadata["splits"]}, indent=2))


if __name__ == "__main__":
    main()
