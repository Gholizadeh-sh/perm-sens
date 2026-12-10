"""Training loop for canonical, augmented, and invariant experiments."""

from __future__ import annotations

import csv
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from present_perm.data import (
    attach_row_context,
    load_json,
    load_split,
    permute_rows,
    validate_permutation,
    write_json,
)
from present_perm.models import build_model, count_trainable_parameters
from present_perm.training.metrics import predict_loader
from present_perm.training.reproducibility import (
    configure_torch_threads,
    resolve_device,
    set_global_seed,
)


@dataclass(frozen=True)
class TrainingSpec:
    batch_size: int = 512
    evaluation_batch_size: int = 1024
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    early_stopping_patience: int = 7
    early_stopping_enabled: bool = True
    min_delta: float = 1e-4
    selection_metric: str = "auc"
    num_workers: int = 0
    deterministic: bool = True
    torch_num_threads: int = 4
    torch_num_interop_threads: int = 1
    input_order_mode: str = "canonical"
    fixed_order: tuple[int, ...] | None = None

    @classmethod
    def from_config(cls, payload: dict[str, Any]) -> "TrainingSpec":
        fixed_order_payload = payload.get("fixed_order")
        fixed_order = (
            tuple(int(value) for value in fixed_order_payload)
            if fixed_order_payload is not None
            else None
        )
        spec = cls(
            batch_size=int(payload.get("batch_size", 512)),
            evaluation_batch_size=int(payload.get("evaluation_batch_size", 1024)),
            epochs=int(payload.get("epochs", 30)),
            learning_rate=float(payload.get("learning_rate", 1e-3)),
            weight_decay=float(payload.get("weight_decay", 0.0)),
            early_stopping_patience=int(payload.get("early_stopping_patience", 7)),
            early_stopping_enabled=bool(payload.get("early_stopping_enabled", True)),
            min_delta=float(payload.get("min_delta", 1e-4)),
            selection_metric=str(payload.get("selection_metric", "auc")).lower(),
            num_workers=int(payload.get("num_workers", 0)),
            deterministic=bool(payload.get("deterministic", True)),
            torch_num_threads=int(payload.get("torch_num_threads", 4)),
            torch_num_interop_threads=int(payload.get("torch_num_interop_threads", 1)),
            input_order_mode=str(payload.get("input_order_mode", "canonical")).lower(),
            fixed_order=fixed_order,
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if self.batch_size < 1 or self.evaluation_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay cannot be negative")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if self.min_delta < 0.0:
            raise ValueError("min_delta cannot be negative")
        if self.selection_metric not in {"auc", "accuracy"}:
            raise ValueError("selection_metric must be 'auc' or 'accuracy'")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.torch_num_threads < 1 or self.torch_num_interop_threads < 1:
            raise ValueError("PyTorch thread counts must be positive")
        if self.input_order_mode not in {"canonical", "random_samplewise", "fixed"}:
            raise ValueError(
                "input_order_mode must be 'canonical', 'random_samplewise', or 'fixed'"
            )
        if self.input_order_mode == "fixed" and self.fixed_order is None:
            raise ValueError("fixed_order is required when input_order_mode='fixed'")
        if self.input_order_mode != "fixed" and self.fixed_order is not None:
            raise ValueError("fixed_order is only valid when input_order_mode='fixed'")

    def validate_for_k(self, k: int) -> None:
        if self.fixed_order is not None:
            validate_permutation(self.fixed_order, k)


def _resolve_model_kwargs(
    model_type: str,
    model_config: dict[str, Any],
    *,
    k: int,
    block_bits: int,
) -> dict[str, Any]:
    normalized = model_type.strip().lower()
    common = {"k": int(k), "block_bits": int(block_bits)}
    if normalized in {"flattened_mlp", "mlp"}:
        return {
            **common,
            "hidden_dims": tuple(int(v) for v in model_config.get("hidden_dims", [256, 128])),
            "dropout": float(model_config.get("dropout", 0.0)),
        }
    if normalized in {"invariant_mlp", "deep_sets_mlp", "deepsets_mlp"}:
        return {
            **common,
            "row_hidden_dims": tuple(
                int(v) for v in model_config.get("row_hidden_dims", [128])
            ),
            "row_embedding_dim": int(model_config.get("row_embedding_dim", 64)),
            "classifier_hidden_dims": tuple(
                int(v) for v in model_config.get("classifier_hidden_dims", [128])
            ),
            "dropout": float(model_config.get("dropout", 0.0)),
            "pooling": str(model_config.get("pooling", "mean")),
        }
    raise ValueError(f"unsupported model type: {model_type!r}")


def _make_loader(
    X: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    features = torch.from_numpy(X.astype(np.float32, copy=False))
    labels = torch.from_numpy(y.astype(np.float32, copy=False))
    dataset = TensorDataset(features, labels)
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


def samplewise_random_permute_batch(batch_x: torch.Tensor) -> torch.Tensor:
    """Independently permute complete rows in every sample of one batch."""
    if batch_x.ndim != 3:
        raise ValueError(
            f"expected batch with shape (batch, k, bits), got {tuple(batch_x.shape)}"
        )
    batch_size, k, block_bits = batch_x.shape
    random_scores = torch.rand((batch_size, k), device=batch_x.device)
    orders = torch.argsort(random_scores, dim=1)
    gather_index = orders.unsqueeze(-1).expand(-1, -1, block_bits)
    return torch.gather(batch_x, dim=1, index=gather_index)


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _load_checkpoint(path: Path, *, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def train_baseline(
    *,
    config_path: str | Path,
    seed: int,
    project_root: str | Path,
    device_name: str = "auto",
    overwrite: bool = False,
    epochs_override: int | None = None,
) -> dict[str, Any]:
    """Train one configured model.

    The historical function name is preserved so phase-2 commands remain valid.
    The configuration now controls both model type and input-order policy.
    """
    project_root = Path(project_root).resolve()
    config_path = Path(config_path).resolve()
    config = load_json(config_path)

    data_dir = Path(config.get("output_dir", f"data/generated/{config['experiment_name']}"))
    if not data_dir.is_absolute():
        data_dir = project_root / data_dir
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"dataset metadata not found: {metadata_path}")
    metadata = load_json(metadata_path)

    model_config = config.get("model")
    if not isinstance(model_config, dict):
        raise ValueError("configuration must contain a 'model' object")
    model_type = str(model_config.get("type", "flattened_mlp"))
    row_context_mode = str(model_config.get("row_context_mode", "none")).lower()

    training = TrainingSpec.from_config(config.get("training", {}))
    if epochs_override is not None:
        training = TrainingSpec(**{**asdict(training), "epochs": int(epochs_override)})
        training.validate()
    training.validate_for_k(int(metadata["k"]))

    output_root = Path(config.get("output_root", "outputs/runs"))
    if not output_root.is_absolute():
        output_root = project_root / output_root
    run_name = f"{model_type}_seed{int(seed)}"
    run_dir = output_root / str(config["experiment_name"]) / run_name
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory already exists: {run_dir}; pass --overwrite")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    configure_torch_threads(
        training.torch_num_threads,
        interop_threads=training.torch_num_interop_threads,
    )
    set_global_seed(seed, deterministic=training.deterministic)
    device = resolve_device(device_name)
    pin_memory = device.type == "cuda"

    X_train, y_train = load_split(data_dir / "train.npz")
    X_validation, y_validation = load_split(data_dir / "validation.npz")
    X_test, y_test = load_split(data_dir / "test.npz")

    expected_shape = (int(metadata["k"]), int(metadata["block_bits"]))
    for split_name, X, y in (
        ("train", X_train, y_train),
        ("validation", X_validation, y_validation),
        ("test", X_test, y_test),
    ):
        if X.ndim != 3 or tuple(X.shape[1:]) != expected_shape:
            raise ValueError(f"{split_name} has unexpected shape {X.shape}")
        if y.shape != (X.shape[0],):
            raise ValueError(f"{split_name} labels have unexpected shape {y.shape}")

    row_differences = metadata["row_differences"]
    X_train = attach_row_context(X_train, row_differences, mode=row_context_mode)
    X_validation = attach_row_context(X_validation, row_differences, mode=row_context_mode)
    X_test = attach_row_context(X_test, row_differences, mode=row_context_mode)
    model_kwargs = _resolve_model_kwargs(
        model_type,
        model_config,
        k=int(metadata["k"]),
        block_bits=int(X_train.shape[2]),
    )

    canonical_order = tuple(int(value) for value in metadata["canonical_order"])
    if training.input_order_mode == "fixed":
        assert training.fixed_order is not None
        X_train = permute_rows(X_train, training.fixed_order, copy=False)
        X_validation = permute_rows(X_validation, training.fixed_order, copy=False)
        X_test = permute_rows(X_test, training.fixed_order, copy=False)
        reference_order = training.fixed_order
    else:
        reference_order = canonical_order

    train_loader = _make_loader(
        X_train,
        y_train,
        batch_size=training.batch_size,
        shuffle=True,
        seed=seed,
        num_workers=training.num_workers,
        pin_memory=pin_memory,
    )
    validation_loader = _make_loader(
        X_validation,
        y_validation,
        batch_size=training.evaluation_batch_size,
        shuffle=False,
        seed=seed,
        num_workers=training.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = _make_loader(
        X_test,
        y_test,
        batch_size=training.evaluation_batch_size,
        shuffle=False,
        seed=seed,
        num_workers=training.num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(model_type, **model_kwargs).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )

    checkpoint_path = run_dir / "best_checkpoint.pt"
    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    training_started = time.perf_counter()
    optimizer_steps_completed = 0
    steps_per_epoch = len(train_loader)

    print("=" * 76)
    print("Permutation-study model training")
    print(f"experiment:   {config['experiment_name']}")
    print(f"data:         {data_dir}")
    print(f"model:        {model_type} {model_kwargs}")
    print(f"input order:  {training.input_order_mode}")
    print(f"row context:  {row_context_mode}")
    if training.fixed_order is not None:
        print(f"fixed order:  {'-'.join(str(i) for i in training.fixed_order)}")
    print(f"parameters:   {count_trainable_parameters(model):,}")
    print(f"seed:         {seed}")
    print(f"device:       {device}")
    print(
        f"torch threads:{training.torch_num_threads} intra-op / "
        f"{training.torch_num_interop_threads} inter-op"
    )
    print(f"early stop:   {training.early_stopping_enabled}")
    print(f"run_dir:      {run_dir}")
    print("=" * 76, flush=True)

    for epoch in range(1, training.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        total_train_loss = 0.0
        total_train_examples = 0
        train_correct = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            if training.input_order_mode == "random_samplewise":
                batch_x = samplewise_random_permute_batch(batch_x)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            optimizer_steps_completed += 1

            current_batch_size = int(batch_y.shape[0])
            total_train_loss += float(loss.item()) * current_batch_size
            total_train_examples += current_batch_size
            train_correct += int(
                ((torch.sigmoid(logits) >= 0.5) == batch_y.bool()).sum().item()
            )

        train_loss = total_train_loss / total_train_examples
        train_accuracy = train_correct / total_train_examples
        validation_metrics, _, _ = predict_loader(
            model, validation_loader, device=device, criterion=criterion
        )
        score = float(validation_metrics[training.selection_metric])
        improved = score > best_score + training.min_delta

        if improved:
            best_score = score
            best_epoch = epoch
            stale_epochs = 0
            checkpoint = {
                "format_version": 2,
                "experiment_name": str(config["experiment_name"]),
                "seed": int(seed),
                "epoch": int(epoch),
                "optimizer_step": int(optimizer_steps_completed),
                "model_type": model_type,
                "model_kwargs": model_kwargs,
                "model_state_dict": model.state_dict(),
                "training_spec": asdict(training),
                "input_order_mode": training.input_order_mode,
                "row_context_mode": row_context_mode,
                "reference_order": list(reference_order),
                "selection_metric": training.selection_metric,
                "validation_metrics": validation_metrics,
                "data_dir": str(data_dir),
                "dataset_metadata": metadata,
                "canonical_order": list(canonical_order),
                "config_path": str(config_path),
                "torch_version": torch.__version__,
            }
            torch.save(checkpoint, checkpoint_path)
        else:
            stale_epochs += 1

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": float(validation_metrics["loss"]),
            "validation_accuracy": float(validation_metrics["accuracy"]),
            "validation_auc": float(validation_metrics["auc"]),
            "selection_score": score,
            "best_epoch_so_far": best_epoch,
            "improved": int(improved),
            "epoch_seconds": time.perf_counter() - epoch_started,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}/{training.epochs} "
            f"train_loss={train_loss:.5f} train_acc={train_accuracy:.4f} "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"val_acc={validation_metrics['accuracy']:.4f} "
            f"val_auc={validation_metrics['auc']:.4f} "
            f"{'*' if improved else ''}",
            flush=True,
        )

        if training.early_stopping_enabled and stale_epochs >= training.early_stopping_patience:
            print(
                f"early stopping after {stale_epochs} epochs without improvement; "
                f"best epoch={best_epoch}",
                flush=True,
            )
            break

    total_training_seconds = time.perf_counter() - training_started
    best_checkpoint = _load_checkpoint(checkpoint_path, device=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    validation_metrics, _, _ = predict_loader(
        model, validation_loader, device=device, criterion=criterion
    )
    test_metrics, _, _ = predict_loader(model, test_loader, device=device, criterion=criterion)

    summary = {
        "format_version": 2,
        "experiment_name": str(config["experiment_name"]),
        "run_name": run_name,
        "seed": int(seed),
        "device": str(device),
        "model_type": model_type,
        "model_kwargs": model_kwargs,
        "input_order_mode": training.input_order_mode,
        "row_context_mode": row_context_mode,
        "reference_order": list(reference_order),
        "trainable_parameters": count_trainable_parameters(model),
        "training_spec": asdict(training),
        "best_epoch": int(best_checkpoint["epoch"]),
        "epochs_completed": len(history),
        "steps_per_epoch": int(steps_per_epoch),
        "optimizer_steps_completed": int(optimizer_steps_completed),
        "best_optimizer_step": int(best_checkpoint.get("optimizer_step", best_checkpoint["epoch"] * steps_per_epoch)),
        "total_training_seconds": total_training_seconds,
        "validation_metrics": validation_metrics,
        "reference_test_metrics": test_metrics,
        "canonical_test_metrics": test_metrics if reference_order == canonical_order else None,
        "checkpoint": str(checkpoint_path),
        "data_dir": str(data_dir),
        "canonical_order": list(canonical_order),
        "cipher": str(metadata.get("cipher", config.get("cipher", "present64_80"))),
        "cipher_family": str(metadata.get("cipher_family", "")),
        "rounds": int(metadata.get("rounds", config.get("rounds", 0))),
        "difference_set_name": str(config.get("difference_set_name", "")),
        "k": int(metadata.get("k", config.get("k", 0))),
    }
    _write_history_csv(run_dir / "history.csv", history)
    write_json(run_dir / "history.json", {"history": history})
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "resolved_config.json", config)

    print("-" * 76)
    print(f"best epoch:          {summary['best_epoch']}")
    print(f"validation accuracy: {validation_metrics['accuracy']:.6f}")
    print(f"validation AUC:      {validation_metrics['auc']:.6f}")
    print(f"reference accuracy:  {test_metrics['accuracy']:.6f}")
    print(f"reference AUC:       {test_metrics['auc']:.6f}")
    print(f"checkpoint:          {checkpoint_path}")
    print("-" * 76, flush=True)
    return summary
