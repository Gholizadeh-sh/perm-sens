"""SPECK64/128 block cipher.

The 64-bit block is represented as two 32-bit words.  The least-significant
word corresponds to ``Pt[0]`` in the NSA implementation guide and the
most-significant word to ``Pt[1]``.  This convention makes integer test vectors
match the guide's little-endian byte conversion directly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
MASK128 = (1 << 128) - 1


def _rotl32(value: int, amount: int) -> int:
    amount %= 32
    value &= MASK32
    return ((value << amount) & MASK32) | (value >> (32 - amount))


def _rotr32(value: int, amount: int) -> int:
    amount %= 32
    value &= MASK32
    return (value >> amount) | ((value << (32 - amount)) & MASK32)


def _er32(x: int, y: int, k: int) -> tuple[int, int]:
    x = (_rotr32(x, 8) + y) & MASK32
    x ^= k & MASK32
    y = _rotl32(y, 3) ^ x
    return x & MASK32, y & MASK32


def generate_round_keys_128(master_key: int, rounds: int) -> tuple[int, ...]:
    """Generate the first ``rounds`` round keys of SPECK64/128."""
    if rounds < 1 or rounds > 27:
        raise ValueError(f"rounds must be in [1, 27], got {rounds}")

    key = master_key & MASK128
    a = key & MASK32
    b = (key >> 32) & MASK32
    c = (key >> 64) & MASK32
    d = (key >> 96) & MASK32
    l_words = [b, c, d]
    round_keys: list[int] = []

    for i in range(rounds):
        round_keys.append(a)
        if i == rounds - 1:
            break
        slot = i % 3
        l_words[slot], a = _er32(l_words[slot], a, i)

    return tuple(round_keys)


def encrypt_with_round_keys(plaintext: int, round_keys: Sequence[int]) -> int:
    if not round_keys:
        raise ValueError("round_keys must contain at least one key")
    value = plaintext & MASK64
    y = value & MASK32
    x = (value >> 32) & MASK32
    for round_key in round_keys:
        x, y = _er32(x, y, int(round_key))
    return ((x << 32) | y) & MASK64


def encrypt_many_with_round_keys(
    plaintexts: Iterable[int], round_keys: Sequence[int]
) -> tuple[int, ...]:
    return tuple(encrypt_with_round_keys(pt, round_keys) for pt in plaintexts)


def encrypt_speck64_128(plaintext: int, master_key: int, rounds: int = 27) -> int:
    return encrypt_with_round_keys(
        plaintext,
        generate_round_keys_128(master_key, rounds),
    )
