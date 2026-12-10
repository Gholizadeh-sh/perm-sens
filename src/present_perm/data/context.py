"""Attach explicit row identity to matrix elements for set-structured models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .generator import int_to_lsb_bits


def attach_row_context(
    X: np.ndarray,
    row_differences: Sequence[int | str],
    *,
    mode: str = "none",
) -> np.ndarray:
    """Return rows augmented with their input-difference identity.

    ``mode='input_difference_bits'`` concatenates an LSB-first input-difference
    bit vector with the same width as the ciphertext-difference row. The identity moves with
    the row under every later permutation, preserving the semantic pair
    ``(input difference, observed ciphertext difference)``.
    """
    if X.ndim != 3:
        raise ValueError(f"X must have shape (N, k, bits), got {X.shape}")
    normalized_mode = mode.strip().lower()
    if normalized_mode in {"none", ""}:
        return X
    if normalized_mode != "input_difference_bits":
        raise ValueError(
            "row context mode must be 'none' or 'input_difference_bits'"
        )
    parsed = tuple(
        int(value, 0) if isinstance(value, str) else int(value)
        for value in row_differences
    )
    if len(parsed) != X.shape[1]:
        raise ValueError(
            f"received {len(parsed)} row differences for tensor with k={X.shape[1]}"
        )
    width = int(X.shape[2])
    max_value = (1 << width) - 1
    if any(value < 0 or value > max_value for value in parsed):
        raise ValueError(f"row difference does not fit in {width} bits")
    context = np.stack([int_to_lsb_bits(value, width=width) for value in parsed], axis=0)
    broadcast = np.broadcast_to(context[None, :, :], (X.shape[0], X.shape[1], width))
    return np.concatenate((X, broadcast), axis=2)
