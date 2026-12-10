"""Row-permutation utilities.

A permutation always moves complete 64-bit rows.  It never changes labels,
regenerates samples, or permutes individual bits inside a row.
"""

from __future__ import annotations

from itertools import permutations
from typing import Iterable, Sequence

import numpy as np


def validate_permutation(order: Sequence[int], k: int) -> tuple[int, ...]:
    normalized = tuple(int(i) for i in order)
    if len(normalized) != k:
        raise ValueError(f"permutation must contain {k} indices, got {len(normalized)}")
    if set(normalized) != set(range(k)):
        raise ValueError(f"invalid permutation for k={k}: {normalized}")
    return normalized


def all_row_permutations(k: int) -> tuple[tuple[int, ...], ...]:
    if k < 1:
        raise ValueError("k must be at least 1")
    return tuple(permutations(range(k)))


def permute_rows(X: np.ndarray, order: Sequence[int], *, copy: bool = True) -> np.ndarray:
    """Apply one global row order to an ``(N, k, bits)`` tensor."""
    if X.ndim != 3:
        raise ValueError(f"X must have shape (N, k, bits), got {X.shape}")
    normalized = validate_permutation(order, X.shape[1])
    result = X[:, normalized, :]
    return result.copy() if copy else result


def permute_row_ids(row_ids: Sequence[int], order: Sequence[int]) -> tuple[int, ...]:
    normalized = validate_permutation(order, len(row_ids))
    return tuple(int(row_ids[i]) for i in normalized)


def samplewise_permute_rows(
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    return_orders: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Independently permute the rows of every sample.

    This utility is intended for later permutation augmentation.  It returns a
    new array and does not mutate the source tensor.
    """
    if X.ndim != 3:
        raise ValueError(f"X must have shape (N, k, bits), got {X.shape}")

    n, k, _ = X.shape
    orders = np.empty((n, k), dtype=np.int16)
    output = np.empty_like(X)

    for i in range(n):
        order = rng.permutation(k)
        orders[i] = order
        output[i] = X[i, order, :]

    if return_orders:
        return output, orders
    return output
