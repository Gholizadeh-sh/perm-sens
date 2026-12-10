import argparse
import csv
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

# Make project root importable when running from Models/
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(BASE_DIR))

from models import MLP, Conv1D, ResNet1D, LogReg

DEFAULT_BATCH_SIZE = 128
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 20
DEFAULT_TRAIN_SPLIT = 0.8
DEFAULT_SPLIT_SEED = 1234
DEFAULT_TRAIN_SEED = 5678
DEFAULT_REPORT_DIR = str(PROJECT_DIR / "Reports")


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_type: str, num_rows: int) -> nn.Module:
    model_type = model_type.lower()

    if model_type == "mlp":
        return MLP(num_rows=num_rows)
    if model_type == "conv":
        return Conv1D(num_rows=num_rows)
    if model_type == "resnet":
        return ResNet1D(num_rows=num_rows)
    if model_type == "logreg":
        return LogReg(num_rows=num_rows)

    raise ValueError(f"Unknown model type: {model_type}")


def scalarize(value):
    """
    Convert numpy metadata values to JSON/CSV-friendly Python values.
    """
    try:
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return value.item()
            if value.size == 1:
                return value.reshape(-1)[0].item()
            return [scalarize(x) for x in value.tolist()]
        if isinstance(value, np.generic):
            return value.item()
        return value
    except Exception:
        return str(value)


def load_dataset(data_path: str):
    data = np.load(data_path, allow_pickle=True)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.float32)

    metadata = {}
    for key in data.files:
        if key not in ["X", "y"]:
            metadata[key] = scalarize(data[key])

    return X, y, metadata


def compute_class_counts(y: np.ndarray):
    y_int = y.astype(np.uint8)
    n_total = len(y_int)
    n_pos = int((y_int == 1).sum())
    n_neg = int((y_int == 0).sum())
    return n_total, n_pos, n_neg


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_model(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    tp = tn = fp = fn = 0

    with torch.no_grad():
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            total_loss += loss.item() * batch_X.size(0)
            correct += (preds == batch_y).sum().item()
            total += batch_X.size(0)

            tp += ((preds == 1) & (batch_y == 1)).sum().item()
            tn += ((preds == 0) & (batch_y == 0)).sum().item()
            fp += ((preds == 1) & (batch_y == 0)).sum().item()
            fn += ((preds == 0) & (batch_y == 1)).sum().item()

    avg_loss = total_loss / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0

    # Cryptanalytic-style distinguishing advantage from accuracy.
    # If accuracy = 0.5, adv = 0.0; if accuracy = 1.0, adv = 1.0.
    adv = 2.0 * acc - 1.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "loss": avg_loss,
        "acc": acc,
        "adv": adv,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
    }


def make_loaders(X, y, train_split, split_seed, batch_size):
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y)

    dataset = TensorDataset(X_tensor, y_tensor)

    n_total = len(dataset)
    n_train = int(train_split * n_total)
    n_test = n_total - n_train

    split_generator = torch.Generator().manual_seed(split_seed)
    train_set, test_set = random_split(
        dataset, [n_train, n_test], generator=split_generator
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader, n_train, n_test


def write_text_report(report_path, config, metadata, summary, history):
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== TRAINING REPORT ===\n\n")

        f.write("[CONFIG]\n")
        for k, v in config.items():
            f.write(f"{k}: {v}\n")

        f.write("\n[DATASET METADATA]\n")
        for k, v in metadata.items():
            f.write(f"{k}: {v}\n")

        f.write("\n[SUMMARY]\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

        f.write("\n[EPOCH-BY-EPOCH]\n")
        headers = [
            "epoch",
            "train_loss",
            "train_acc",
            "train_adv",
            "test_loss",
            "test_acc",
            "test_adv",
            "test_precision",
            "test_recall",
            "test_specificity",
        ]
        f.write("\t".join(headers) + "\n")

        for row in history:
            f.write(
                "\t".join(
                    str(row[h]) if h == "epoch" else f"{row[h]:.6f}" for h in headers
                )
                + "\n"
            )


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_csv_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = path.exists()

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Train one model on one cipher dataset"
    )

    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["logreg", "mlp", "conv", "resnet"],
    )

    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--train_split", type=float, default=DEFAULT_TRAIN_SPLIT)

    parser.add_argument("--split_seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--train_seed", type=int, default=DEFAULT_TRAIN_SEED)

    parser.add_argument("--report_dir", type=str, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--results_csv", type=str, default=str(PROJECT_DIR / "Reports" / "results.csv")
    )

    args = parser.parse_args()

    set_all_seeds(args.train_seed)

    X, y, metadata = load_dataset(args.data_path)

    print("Loaded:", args.data_path)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    N, num_rows, n_bits = X.shape
    if n_bits != 64:
        raise ValueError(f"Expected block size 64, got {n_bits}")

    n_total, n_pos, n_neg = compute_class_counts(y)

    train_loader, test_loader, n_train, n_test = make_loaders(
        X=X,
        y=y,
        train_split=args.train_split,
        split_seed=args.split_seed,
        batch_size=args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(args.model, num_rows=num_rows).to(device)
    n_params = count_parameters(model)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print("Device:", device)
    print("Model:", args.model)
    print("Rows:", num_rows)
    print("Trainable parameters:", n_params)
    print(f"Dataset size: {n_total} | positives: {n_pos} | negatives: {n_neg}")

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_X.size(0)

            with torch.no_grad():
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                correct += (preds == batch_y).sum().item()
                total += batch_X.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        train_adv = 2.0 * train_acc - 1.0

        test_metrics = evaluate_model(model, test_loader, criterion, device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_adv": train_adv,
            "test_loss": test_metrics["loss"],
            "test_acc": test_metrics["acc"],
            "test_adv": test_metrics["adv"],
            "test_tp": test_metrics["tp"],
            "test_tn": test_metrics["tn"],
            "test_fp": test_metrics["fp"],
            "test_fn": test_metrics["fn"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_specificity": test_metrics["specificity"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"test_loss={test_metrics['loss']:.4f} | "
            f"test_acc={test_metrics['acc']:.4f} | "
            f"test_adv={test_metrics['adv']:.4f}"
        )

    best_by_acc = max(history, key=lambda x: x["test_acc"])
    best_by_loss = min(history, key=lambda x: x["test_loss"])
    final = history[-1]

    max_overfit_gap = max(x["train_acc"] - x["test_acc"] for x in history)

    dataset_stem = Path(args.data_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    report_stem = f"{dataset_stem}_{args.model}_trseed{args.train_seed}_{timestamp}"

    txt_path = report_dir / f"{report_stem}.txt"
    json_path = report_dir / f"{report_stem}.json"

    config = {
        "data_path": str(args.data_path),
        "dataset_stem": dataset_stem,
        "model": args.model,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "epochs": args.epochs,
        "train_split": args.train_split,
        "split_seed": args.split_seed,
        "train_seed": args.train_seed,
        "device": str(device),
    }

    summary = {
        "dataset_stem": dataset_stem,
        "model": args.model,
        "num_rows": int(num_rows),
        "n_bits": int(n_bits),
        "n_total_loaded": int(n_total),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "train_size": int(n_train),
        "test_size": int(n_test),
        "trainable_parameters": int(n_params),
        "best_epoch_by_test_acc": int(best_by_acc["epoch"]),
        "best_test_acc": float(best_by_acc["test_acc"]),
        "best_test_adv": float(best_by_acc["test_adv"]),
        "best_test_loss_at_best_acc": float(best_by_acc["test_loss"]),
        "train_acc_at_best_test_acc": float(best_by_acc["train_acc"]),
        "best_epoch_by_test_loss": int(best_by_loss["epoch"]),
        "min_test_loss": float(best_by_loss["test_loss"]),
        "test_acc_at_min_test_loss": float(best_by_loss["test_acc"]),
        "final_train_loss": float(final["train_loss"]),
        "final_train_acc": float(final["train_acc"]),
        "final_train_adv": float(final["train_adv"]),
        "final_test_loss": float(final["test_loss"]),
        "final_test_acc": float(final["test_acc"]),
        "final_test_adv": float(final["test_adv"]),
        "max_overfit_gap_train_minus_test_acc": float(max_overfit_gap),
        "final_test_tp": int(final["test_tp"]),
        "final_test_tn": int(final["test_tn"]),
        "final_test_fp": int(final["test_fp"]),
        "final_test_fn": int(final["test_fn"]),
        "final_test_precision": float(final["test_precision"]),
        "final_test_recall": float(final["test_recall"]),
        "final_test_specificity": float(final["test_specificity"]),
    }

    # Include dataset metadata in flat summary row.
    flat_row = {}
    flat_row.update(config)
    flat_row.update(metadata)
    flat_row.update(summary)

    write_text_report(txt_path, config, metadata, summary, history)

    write_json(
        json_path,
        {
            "config": config,
            "metadata": metadata,
            "summary": summary,
            "history": history,
        },
    )

    write_csv_row(args.results_csv, flat_row)

    print("Text report:", txt_path)
    print("JSON report:", json_path)
    print("CSV appended:", args.results_csv)


if __name__ == "__main__":
    main()
