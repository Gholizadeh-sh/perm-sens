import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

TRAIN_ONE = str(BASE_DIR / "train_one.py")


def run_command(cmd):
    print("\n" + "=" * 100)
    print(" ".join(str(x) for x in cmd))
    print("=" * 100)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(
        description="Train models on all datasets in a folder"
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(PROJECT_DIR / "datasets_pilot"),
    )

    parser.add_argument(
        "--report_dir",
        type=str,
        default=str(PROJECT_DIR / "Reports" / "pilot"),
    )

    parser.add_argument(
        "--results_csv",
        type=str,
        default=str(PROJECT_DIR / "Reports" / "pilot_results.csv"),
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=["logreg", "mlp"],
        choices=["logreg", "mlp", "conv", "resnet"],
    )

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_split", type=float, default=0.8)

    parser.add_argument("--split_seed", type=int, default=1234)
    parser.add_argument("--train_seed_base", type=int, default=900000)

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for quick debugging",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.npz",
        help="Glob pattern, e.g. '*rectangle64*shared_base*.npz'",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")

    datasets = sorted(data_dir.glob(args.pattern))

    if args.limit is not None:
        datasets = datasets[: args.limit]

    print("Data dir:", data_dir)
    print("Found datasets:", len(datasets))
    print("Models:", args.models)

    Path(args.report_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_csv).parent.mkdir(parents=True, exist_ok=True)

    job_id = 0

    for data_path in datasets:
        for model in args.models:
            train_seed = args.train_seed_base + job_id

            cmd = [
                sys.executable,
                TRAIN_ONE,
                "--data_path",
                str(data_path),
                "--model",
                model,
                "--epochs",
                str(args.epochs),
                "--batch_size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--train_split",
                str(args.train_split),
                "--split_seed",
                str(args.split_seed),
                "--train_seed",
                str(train_seed),
                "--report_dir",
                str(args.report_dir),
                "--results_csv",
                str(args.results_csv),
            ]

            run_command(cmd)
            job_id += 1

    print("Done.")
    print("Results CSV:", args.results_csv)


if __name__ == "__main__":
    main()


# python3 Models/train_all.py \
#   --data_dir datasets_pilot \
#   --report_dir Reports/pilot \
#   --results_csv Reports/pilot_results.csv \
#   --models logreg mlp \
#   --epochs 20
