"""MLP models for order-sensitive and permutation-invariant experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _validate_hidden_dims(hidden_dims: Sequence[int], *, name: str) -> tuple[int, ...]:
    normalized = tuple(int(width) for width in hidden_dims)
    if any(width < 1 for width in normalized):
        raise ValueError(f"{name} must contain only positive integers")
    return normalized


def _mlp_layers(
    in_features: int,
    hidden_dims: Sequence[int],
    out_features: int,
    *,
    dropout: float,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = int(in_features)
    for width in hidden_dims:
        layers.append(nn.Linear(current, int(width)))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        current = int(width)
    layers.append(nn.Linear(current, int(out_features)))
    return nn.Sequential(*layers)


class FlattenedMLP(nn.Module):
    """A position-sensitive MLP over a ``(k, block_bits)`` matrix."""

    def __init__(
        self,
        *,
        k: int,
        block_bits: int = 64,
        hidden_dims: Sequence[int] = (256, 128),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if k < 1:
            raise ValueError("k must be at least 1")
        if block_bits < 1:
            raise ValueError("block_bits must be at least 1")
        normalized_hidden = _validate_hidden_dims(hidden_dims, name="hidden_dims")
        if not normalized_hidden:
            raise ValueError("hidden_dims must not be empty")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.k = int(k)
        self.block_bits = int(block_bits)
        self.hidden_dims = normalized_hidden
        self.dropout = float(dropout)
        self.network = _mlp_layers(
            self.k * self.block_bits,
            self.hidden_dims,
            1,
            dropout=self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        return self.network(x.reshape(x.shape[0], -1)).squeeze(-1)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 3:
            raise ValueError(f"expected x with shape (batch, k, bits), got {tuple(x.shape)}")
        if x.shape[1] != self.k or x.shape[2] != self.block_bits:
            raise ValueError(
                "input shape mismatch: expected "
                f"(*, {self.k}, {self.block_bits}), got {tuple(x.shape)}"
            )

    def export_config(self) -> dict[str, object]:
        return {
            "k": self.k,
            "block_bits": self.block_bits,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
        }


class InvariantMLP(nn.Module):
    """Deep-Sets-style MLP with a shared row encoder and symmetric pooling.

    Each row is processed by exactly the same encoder. The resulting row
    embeddings are aggregated using mean or sum pooling, so the model's output
    does not depend on row order (up to floating-point reduction noise).
    """

    def __init__(
        self,
        *,
        k: int,
        block_bits: int = 64,
        row_hidden_dims: Sequence[int] = (128,),
        row_embedding_dim: int = 64,
        classifier_hidden_dims: Sequence[int] = (128,),
        dropout: float = 0.0,
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        if k < 1:
            raise ValueError("k must be at least 1")
        if block_bits < 1:
            raise ValueError("block_bits must be at least 1")
        if row_embedding_dim < 1:
            raise ValueError("row_embedding_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        normalized_pooling = pooling.strip().lower()
        if normalized_pooling not in {"mean", "sum"}:
            raise ValueError("pooling must be 'mean' or 'sum'")

        self.k = int(k)
        self.block_bits = int(block_bits)
        self.row_hidden_dims = _validate_hidden_dims(
            row_hidden_dims, name="row_hidden_dims"
        )
        self.row_embedding_dim = int(row_embedding_dim)
        self.classifier_hidden_dims = _validate_hidden_dims(
            classifier_hidden_dims, name="classifier_hidden_dims"
        )
        self.dropout = float(dropout)
        self.pooling = normalized_pooling

        self.row_encoder = _mlp_layers(
            self.block_bits,
            self.row_hidden_dims,
            self.row_embedding_dim,
            dropout=self.dropout,
        )
        self.classifier = _mlp_layers(
            self.row_embedding_dim,
            self.classifier_hidden_dims,
            1,
            dropout=self.dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"expected x with shape (batch, k, bits), got {tuple(x.shape)}")
        if x.shape[1] != self.k or x.shape[2] != self.block_bits:
            raise ValueError(
                "input shape mismatch: expected "
                f"(*, {self.k}, {self.block_bits}), got {tuple(x.shape)}"
            )

        batch_size = x.shape[0]
        row_embeddings = self.row_encoder(x.reshape(batch_size * self.k, self.block_bits))
        row_embeddings = row_embeddings.reshape(batch_size, self.k, self.row_embedding_dim)
        if self.pooling == "mean":
            pooled = row_embeddings.mean(dim=1)
        else:
            pooled = row_embeddings.sum(dim=1)
        return self.classifier(pooled).squeeze(-1)

    def export_config(self) -> dict[str, object]:
        return {
            "k": self.k,
            "block_bits": self.block_bits,
            "row_hidden_dims": list(self.row_hidden_dims),
            "row_embedding_dim": self.row_embedding_dim,
            "classifier_hidden_dims": list(self.classifier_hidden_dims),
            "dropout": self.dropout,
            "pooling": self.pooling,
        }


def build_model(model_type: str, **kwargs: object) -> nn.Module:
    normalized = model_type.strip().lower()
    if normalized in {"flattened_mlp", "mlp"}:
        return FlattenedMLP(**kwargs)
    if normalized in {"invariant_mlp", "deep_sets_mlp", "deepsets_mlp"}:
        return InvariantMLP(**kwargs)
    raise ValueError(f"unsupported model type: {model_type!r}")


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
