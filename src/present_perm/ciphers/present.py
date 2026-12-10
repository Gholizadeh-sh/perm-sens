"""PRESENT-64/80 encryption primitives.

The project uses reduced-round PRESENT.  A sample can contain several related
plaintexts encrypted under the same key, so the module exposes an API that
accepts precomputed round keys in addition to the convenient single-block API.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

MASK64 = (1 << 64) - 1
MASK80 = (1 << 80) - 1

SBOX: tuple[int, ...] = (
    0xC,
    0x5,
    0x6,
    0xB,
    0x9,
    0x0,
    0xA,
    0xD,
    0x3,
    0xE,
    0xF,
    0x8,
    0x4,
    0x7,
    0x1,
    0x2,
)

PBOX = [0] * 64
for _i in range(63):
    PBOX[_i] = (16 * _i) % 63
PBOX[63] = 63
PBOX = tuple(PBOX)


def sbox_layer(state: int) -> int:
    """Apply the 16 parallel PRESENT S-boxes."""
    out = 0
    for i in range(16):
        out |= SBOX[(state >> (4 * i)) & 0xF] << (4 * i)
    return out


def p_layer(state: int) -> int:
    """Apply the PRESENT bit permutation."""
    out = 0
    for i in range(64):
        out |= ((state >> i) & 1) << PBOX[i]
    return out


# Combine S-box and permutation contributions.  This is equivalent to
# p_layer(sbox_layer(state)) but is materially faster during dataset generation.
_SP_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(p_layer(SBOX[value] << (4 * position)) for value in range(16))
    for position in range(16)
)


def sp_layer(state: int) -> int:
    """Apply S-box and permutation layers using a precomputed lookup table."""
    out = 0
    for position in range(16):
        out |= _SP_TABLE[position][(state >> (4 * position)) & 0xF]
    return out


def generate_round_keys_80(master_key: int, rounds: int) -> tuple[int, ...]:
    """Generate ``rounds + 1`` 64-bit round keys for PRESENT-80."""
    if rounds < 1 or rounds > 31:
        raise ValueError(f"rounds must be in [1, 31], got {rounds}")

    key = master_key & MASK80
    round_keys: list[int] = []

    for r in range(1, rounds + 1):
        round_keys.append((key >> 16) & MASK64)

        # Rotate the 80-bit key register left by 61 positions.
        key = ((key << 61) & MASK80) | (key >> 19)

        # S-box on the most significant nibble.
        ms_nibble = (key >> 76) & 0xF
        key = (key & ~(0xF << 76)) | (SBOX[ms_nibble] << 76)

        # Round-counter injection into key bits 19..15.
        key ^= r << 15

    round_keys.append((key >> 16) & MASK64)
    return tuple(round_keys)


def encrypt_with_round_keys(plaintext: int, round_keys: Sequence[int]) -> int:
    """Encrypt one block with precomputed reduced-round keys."""
    if len(round_keys) < 2:
        raise ValueError("round_keys must contain at least one round key and whitening key")

    state = plaintext & MASK64
    rounds = len(round_keys) - 1

    for r in range(rounds):
        state ^= round_keys[r]
        state = sp_layer(state)

    return (state ^ round_keys[-1]) & MASK64


def encrypt_many_with_round_keys(
    plaintexts: Iterable[int], round_keys: Sequence[int]
) -> tuple[int, ...]:
    """Encrypt several blocks under one already-expanded key."""
    return tuple(encrypt_with_round_keys(pt, round_keys) for pt in plaintexts)


def encrypt_present64_80(plaintext: int, master_key: int, rounds: int = 31) -> int:
    """Encrypt one block with PRESENT-64/80 for ``rounds`` rounds."""
    return encrypt_with_round_keys(
        plaintext,
        generate_round_keys_80(master_key, rounds),
    )
