"""Controlled reimplementation of Chen et al. (Computer Journal, 2023).

Reference:
    Y. Chen, Y. Shen, H. Yu, S. Yuan,
    "A New Neural Distinguisher Considering Features Derived From Multiple
    Ciphertext Pairs", The Computer Journal 66(6), 1419--1433.

The paper groups k independently keyed ciphertext pairs into one sample and
uses a 1x1 feature-extraction convolution followed by one residual block with
2D 3x3 convolutions.  For PRESENT-64/80, the paper reports the difference
(0,0,0,0x9) and 6/7-round experiments; this module targets the 6-round, k=4
case used in our published-ND permutation audit.

This is deliberately labelled a *controlled reimplementation*: it follows the
published architecture/data protocol and hyperparameters, but does not claim
bit-for-bit identity with the authors' historical Keras environment.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from present_perm.ciphers.present import (
    MASK64,
    MASK80,
    encrypt_with_round_keys,
    generate_round_keys_80,
)
from present_perm.training.metrics import metrics_from_probabilities


PRESENT_BLOCK_BITS = 64
PRESENT_WORD_BITS = 4
PRESENT_PAIR_BITS = 2 * PRESENT_BLOCK_BITS
PRESENT_WORDS_PER_PAIR = 2 * PRESENT_BLOCK_BITS // PRESENT_WORD_BITS
DEFAULT_PRESENT_DIFFERENCE = 0x0000000000000009


def _int_to_lsb_bits(value: int, width: int) -> np.ndarray:
    return ((int(value) >> np.arange(width, dtype=np.uint64)) & 1).astype(np.uint8)


def _pair_to_bits(c0: int, c1: int) -> np.ndarray:
    return np.concatenate(
        (_int_to_lsb_bits(c0, PRESENT_BLOCK_BITS), _int_to_lsb_bits(c1, PRESENT_BLOCK_BITS))
    )


def generate_chen2022_present_split(
    *,
    n_groups: int,
    rounds: int = 6,
    k: int = 4,
    seed: int,
    difference: int = DEFAULT_PRESENT_DIFFERENCE,
    positive_fraction: float = 0.5,
    progress_every: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate grouped PRESENT ciphertext pairs following Chen et al.'s protocol.

    Each group contains ``k`` ciphertext pairs.  Every pair is encrypted under
    an independently sampled PRESENT-80 key, matching the paper's requirement
    that members of a group share no key-specific property.

    Positive group:
        for every row j, p1_j = p0_j xor difference.
    Negative group:
        both plaintexts are independently random, hence their difference is
        random (up to the negligible chance of equaling the target difference).

    Output shape is ``(n_groups, k, 128)``; a row concatenates both 64-bit
    ciphertexts.  The model itself performs the paper's bit-slice reshape.
    """
    if n_groups < 2:
        raise ValueError("n_groups must be at least 2")
    if rounds < 1 or rounds > 31:
        raise ValueError("PRESENT rounds must be in [1, 31]")
    if k < 2:
        raise ValueError("published multi-pair audit requires k >= 2")
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError("positive_fraction must lie strictly between 0 and 1")

    rng = random.Random(int(seed))
    n_pos = round(n_groups * positive_fraction)
    labels = np.concatenate(
        (np.ones(n_pos, dtype=np.uint8), np.zeros(n_groups - n_pos, dtype=np.uint8))
    )
    rng.shuffle(labels)
    X = np.empty((n_groups, k, PRESENT_PAIR_BITS), dtype=np.uint8)
    diff = int(difference) & MASK64

    for group_idx, label in enumerate(labels):
        for row_idx in range(k):
            key = rng.getrandbits(80) & MASK80
            round_keys = generate_round_keys_80(key, rounds)
            p0 = rng.getrandbits(64) & MASK64
            if int(label) == 1:
                p1 = (p0 ^ diff) & MASK64
            else:
                p1 = rng.getrandbits(64) & MASK64
            c0 = encrypt_with_round_keys(p0, round_keys)
            c1 = encrypt_with_round_keys(p1, round_keys)
            X[group_idx, row_idx] = _pair_to_bits(c0, c1)

        done = group_idx + 1
        if progress_every and (done % progress_every == 0 or done == n_groups):
            print(f"  generated {done:>8}/{n_groups} groups", flush=True)

    return X, labels


class Chen2022MultiPairCNN(nn.Module):
    """Paper-level reimplementation of Chen et al.'s multi-pair residual CNN.

    For PRESENT, each 128-bit ciphertext-pair row is interpreted as 32 four-bit
    words.  The Gohr-style bit-slice transform turns this into a 4 x 32 map per
    pair.  Stacking k pairs yields spatial dimensions (k, 4), while the 32
    ciphertext-word positions act as channels.  A 1x1 convolution extracts
    per-pair features, then a single 3x3 residual block can mix information
    across the pair axis.  This mixing is intentionally *not* permutation
    invariant and is the object of the audit.
    """

    def __init__(
        self,
        *,
        k: int = 4,
        num_filters: int = 32,
        d1: int = 64,
        d2: int = 64,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if k < 2:
            raise ValueError("k must be at least 2")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd for same padding")
        self.k = int(k)
        self.num_filters = int(num_filters)
        self.d1 = int(d1)
        self.d2 = int(d2)
        self.kernel_size = int(kernel_size)

        channels = PRESENT_WORDS_PER_PAIR  # 32 for a pair of 64-bit blocks at w=4
        pad = kernel_size // 2
        self.conv0 = nn.Conv2d(channels, num_filters, kernel_size=1, padding=0)
        self.bn0 = nn.BatchNorm2d(num_filters)
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm2d(num_filters)
        flat_dim = num_filters * self.k * PRESENT_WORD_BITS
        self.fc1 = nn.Linear(flat_dim, d1)
        self.bn3 = nn.BatchNorm1d(d1)
        self.fc2 = nn.Linear(d1, d2)
        self.bn4 = nn.BatchNorm1d(d2)
        self.out = nn.Linear(d2, 1)
        self.relu = nn.ReLU()

    def _bit_slice(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.k or x.shape[2] != PRESENT_PAIR_BITS:
            raise ValueError(
                f"expected (batch,{self.k},{PRESENT_PAIR_BITS}), got {tuple(x.shape)}"
            )
        # Raw row layout is [C0 bits 0..63, C1 bits 0..63].  Group into 32
        # four-bit words and transpose to the Gohr-style bit-slice layout.
        b = x.shape[0]
        z = x.reshape(b, self.k, PRESENT_WORDS_PER_PAIR, PRESENT_WORD_BITS)
        # Conv2d expects N,C,H,W: channels=32 words, H=k pair index, W=4 bit index.
        return z.permute(0, 2, 1, 3).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._bit_slice(x.float())
        z = self.relu(self.bn0(self.conv0(z)))
        shortcut = z
        z = self.relu(self.bn1(self.conv1(z)))
        z = self.relu(self.bn2(self.conv2(z)))
        z = z + shortcut
        z = z.reshape(z.shape[0], -1)
        z = self.relu(self.bn3(self.fc1(z)))
        z = self.relu(self.bn4(self.fc2(z)))
        return self.out(z).squeeze(-1)


@dataclass(frozen=True)
class PublishedAuditTrainSpec:
    epochs: int = 10
    batch_size: int = 1000
    evaluation_batch_size: int = 4096
    high_lr: float = 2e-3
    low_lr: float = 1e-4
    lr_cycle_epochs: int = 10
    weight_decay: float = 1e-4  # PRESENT-specific penalty reported by Chen et al.
    num_workers: int = 0


def cyclic_lr(epoch: int, *, cycle: int, high: float, low: float) -> float:
    if cycle < 2:
        return float(low)
    return float(low + ((cycle - 1) - (epoch % cycle)) / (cycle - 1) * (high - low))


def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, *, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(np.asarray(X, dtype=np.uint8)).float(),
        torch.from_numpy(np.asarray(y, dtype=np.float32)),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _predict(model: nn.Module, X: np.ndarray, y: np.ndarray, *, batch_size: int, device: torch.device):
    model.eval()
    probs: list[np.ndarray] = []
    with torch.inference_mode():
        for xb, _ in _loader(X, y, batch_size, shuffle=False):
            logits = model(xb.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
    p = np.concatenate(probs).astype(np.float64, copy=False)
    return metrics_from_probabilities(y, p), p


def train_binary_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    spec: PublishedAuditTrainSpec,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train with the published 10-epoch cyclic LR and MSE-on-probabilities loss.

    The best validation-loss state is restored after training.  No permutation
    metric is consulted for checkpoint selection.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=spec.high_lr, weight_decay=spec.weight_decay
    )
    train_loader = _loader(X_train, y_train, spec.batch_size, shuffle=True)
    val_loader = _loader(X_val, y_val, spec.evaluation_batch_size, shuffle=False)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(spec.epochs):
        lr = cyclic_lr(
            epoch, cycle=spec.lr_cycle_epochs, high=spec.high_lr, low=spec.low_lr
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        loss_sum = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            probs = torch.sigmoid(model(xb))
            loss = torch.mean((probs - yb) ** 2)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * int(yb.shape[0])
            seen += int(yb.shape[0])

        model.eval()
        val_loss_sum = 0.0
        val_probs: list[np.ndarray] = []
        val_labels: list[np.ndarray] = []
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                probs = torch.sigmoid(model(xb))
                loss = torch.mean((probs - yb) ** 2)
                val_loss_sum += float(loss.item()) * int(yb.shape[0])
                val_probs.append(probs.cpu().numpy())
                val_labels.append(yb.cpu().numpy())
        val_p = np.concatenate(val_probs)
        val_y = np.concatenate(val_labels).astype(np.uint8)
        val_loss = val_loss_sum / len(val_y)
        val_auc = float(roc_auc_score(val_y, val_p))
        row = {
            "epoch": float(epoch + 1),
            "lr": float(lr),
            "train_mse": float(loss_sum / seen),
            "val_mse": float(val_loss),
            "val_auc": val_auc,
        }
        history.append(row)
        print(
            f"epoch {epoch+1:02d}/{spec.epochs} lr={lr:.6g} "
            f"train_mse={row['train_mse']:.6f} val_mse={val_loss:.6f} "
            f"val_auc={val_auc:.6f}",
            flush=True,
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history



@dataclass(frozen=True)
class MatchedAuditTrainSpec:
    """Matched architecture-comparison training protocol used in the revision.

    Both Chen2022MultiPairCNN and InvariantMLP receive the same data, optimizer,
    loss, epoch count, and checkpoint rule.  This is separate from the
    published-protocol reproduction above.
    """

    epochs: int = 30
    batch_size: int = 512
    evaluation_batch_size: int = 4096
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    num_workers: int = 0


def train_binary_model_bce(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int,
    spec: MatchedAuditTrainSpec,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, list[dict[str, float]]]:
    """Train either architecture under one matched BCE/Adam protocol.

    All epochs are completed.  The checkpoint with highest validation AUC is
    restored; permutation metrics are never used for model selection.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()
    train_loader = _loader(X_train, y_train, spec.batch_size, shuffle=True)
    val_loader = _loader(X_val, y_val, spec.evaluation_batch_size, shuffle=False)
    best_auc = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(spec.epochs):
        model.train()
        loss_sum = 0.0
        seen = 0
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * int(yb.shape[0])
            seen += int(yb.shape[0])

        model.eval()
        val_loss_sum = 0.0
        val_probs: list[np.ndarray] = []
        val_labels: list[np.ndarray] = []
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * int(yb.shape[0])
                val_probs.append(torch.sigmoid(logits).cpu().numpy())
                val_labels.append(yb.cpu().numpy())
        val_p = np.concatenate(val_probs)
        val_y = np.concatenate(val_labels).astype(np.uint8)
        val_loss = val_loss_sum / len(val_y)
        val_auc = float(roc_auc_score(val_y, val_p))
        row = {
            "epoch": float(epoch + 1),
            "lr": float(spec.learning_rate),
            "train_bce": float(loss_sum / seen),
            "val_bce": float(val_loss),
            "val_auc": val_auc,
        }
        history.append(row)
        print(
            f"epoch {epoch+1:02d}/{spec.epochs} lr={spec.learning_rate:.6g} "
            f"train_bce={row['train_bce']:.6f} val_bce={val_loss:.6f} "
            f"val_auc={val_auc:.6f}",
            flush=True,
        )
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def evaluate_all_row_permutations(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 4096,
) -> dict[str, object]:
    """Evaluate every global row permutation and sample-level sensitivity."""
    if X.ndim != 3:
        raise ValueError("X must have shape (n,k,bits)")
    k = int(X.shape[1])
    permutations = list(itertools.permutations(range(k)))
    dev = torch.device(device)
    model = model.to(dev)
    canonical = tuple(range(k))
    canonical_probs: np.ndarray | None = None
    all_probs: list[np.ndarray] = []
    rows: list[dict[str, object]] = []

    for perm in permutations:
        Xp = X[:, perm, :]
        metrics, probs = _predict(model, Xp, y, batch_size=batch_size, device=dev)
        if perm == canonical:
            canonical_probs = probs
        all_probs.append(probs)
        rows.append(
            {
                "order": "-".join(map(str, perm)),
                "auc": float(metrics["auc"]),
                "accuracy": float(metrics["accuracy"]),
                "probabilities": probs,
            }
        )

    assert canonical_probs is not None
    canonical_pred = canonical_probs >= 0.5
    for row in rows:
        probs = row.pop("probabilities")
        assert isinstance(probs, np.ndarray)
        row["flip_rate_vs_canonical"] = float(np.mean((probs >= 0.5) != canonical_pred))

    probability_matrix = np.stack(all_probs, axis=0)
    aucs = np.array([float(row["auc"]) for row in rows], dtype=np.float64)
    perm_avg = probability_matrix.mean(axis=0)
    perm_avg_metrics = metrics_from_probabilities(y, perm_avg)
    ranges = probability_matrix.max(axis=0) - probability_matrix.min(axis=0)
    canonical_auc = float(rows[0]["auc"])
    worst_auc = float(np.min(aucs))
    accuracies = np.array([float(row["accuracy"]) for row in rows], dtype=np.float64)
    canonical_accuracy = float(rows[0]["accuracy"])
    worst_accuracy = float(np.min(accuracies))
    return {
        "k": k,
        "num_permutations": len(permutations),
        "canonical_auc": canonical_auc,
        "worst_auc": worst_auc,
        "best_auc": float(np.max(aucs)),
        "mean_auc": float(np.mean(aucs)),
        "auc_range": float(np.max(aucs) - np.min(aucs)),
        "canonical_minus_worst_auc": canonical_auc - worst_auc,
        "canonical_accuracy": canonical_accuracy,
        "worst_accuracy": worst_accuracy,
        "best_accuracy": float(np.max(accuracies)),
        "mean_accuracy": float(np.mean(accuracies)),
        "accuracy_range": float(np.max(accuracies) - np.min(accuracies)),
        "canonical_minus_worst_accuracy": canonical_accuracy - worst_accuracy,
        "permutation_averaged_auc": float(perm_avg_metrics["auc"]),
        "permutation_averaged_accuracy": float(perm_avg_metrics["accuracy"]),
        "max_flip_rate_vs_canonical": float(max(row["flip_rate_vs_canonical"] for row in rows)),
        "mean_flip_rate_vs_canonical": float(np.mean([row["flip_rate_vs_canonical"] for row in rows])),
        "mean_per_sample_probability_range": float(np.mean(ranges)),
        "p95_per_sample_probability_range": float(np.quantile(ranges, 0.95)),
        "max_per_sample_probability_range": float(np.max(ranges)),
        "permutations": rows,
    }
