"""Binary-classification metrics used by training and permutation evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


def metrics_from_probabilities(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    loss: float | None = None,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if y.shape != probs.shape:
        raise ValueError(f"labels/probabilities shape mismatch: {y.shape} vs {probs.shape}")
    if y.size == 0:
        raise ValueError("cannot score an empty dataset")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("labels must be binary")
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities contain non-finite values")

    predictions = (probs >= threshold).astype(np.uint8)
    tp = int(np.sum((predictions == 1) & (y == 1)))
    tn = int(np.sum((predictions == 0) & (y == 0)))
    fp = int(np.sum((predictions == 1) & (y == 0)))
    fn = int(np.sum((predictions == 0) & (y == 1)))
    accuracy = float(np.mean(predictions == y))

    unique_labels = np.unique(y)
    auc = float(roc_auc_score(y, probs)) if unique_labels.size == 2 else math.nan

    return {
        "loss": float(loss) if loss is not None else math.nan,
        "accuracy": accuracy,
        "auc": auc,
        "advantage": 2.0 * accuracy - 1.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "positive_prediction_rate": float(np.mean(predictions)),
    }


def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> tuple[dict[str, float | int], np.ndarray, np.ndarray]:
    model.eval()
    labels_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    total_loss = 0.0
    total_examples = 0

    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            logits = model(batch_x)

            if criterion is not None:
                batch_loss = criterion(logits, batch_y)
                total_loss += float(batch_loss.item()) * int(batch_y.shape[0])
            total_examples += int(batch_y.shape[0])

            probability_parts.append(torch.sigmoid(logits).cpu().numpy())
            labels_parts.append(batch_y.cpu().numpy())

    labels = np.concatenate(labels_parts).astype(np.uint8, copy=False)
    probabilities = np.concatenate(probability_parts).astype(np.float64, copy=False)
    average_loss = total_loss / total_examples if criterion is not None else None
    metrics = metrics_from_probabilities(labels, probabilities, loss=average_loss)
    return metrics, probabilities, labels
