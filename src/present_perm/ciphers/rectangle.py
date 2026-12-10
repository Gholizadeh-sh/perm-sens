"""RECTANGLE-64/80 block cipher.

The implementation follows the original RECTANGLE specification.  The 64-bit
state is represented as four 16-bit rows packed into one integer, with Row 0 in
the least-significant 16 bits.  Reduced-round encryption performs the first
``rounds`` round transformations followed by the corresponding final subkey
XOR.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

MASK16 = (1 << 16) - 1
MASK64 = (1 << 64) - 1
MASK80 = (1 << 80) - 1

SBOX: tuple[int, ...] = (
    0x6, 0x5, 0xC, 0xA,
    0x1, 0xE, 0x7, 0x9,
    0xB, 0x0, 0x3, 0xD,
    0x8, 0xF, 0x4, 0x2,
)

ROUND_CONSTANTS: tuple[int, ...] = (
    0x01, 0x02, 0x04, 0x09, 0x12,
    0x05, 0x0B, 0x16, 0x0C, 0x19,
    0x13, 0x07, 0x0F, 0x1F, 0x1E,
    0x1C, 0x18, 0x11, 0x03, 0x06,
    0x0D, 0x1B, 0x17, 0x0E, 0x1D,
)


def _rotl16(value: int, amount: int) -> int:
    amount %= 16
    value &= MASK16
    return ((value << amount) & MASK16) | (value >> (16 - amount))


def _unpack_rows(state: int) -> tuple[int, int, int, int]:
    value = state & MASK64
    return tuple((value >> (16 * i)) & MASK16 for i in range(4))  # type: ignore[return-value]


def _pack_rows(rows: Sequence[int]) -> int:
    if len(rows) != 4:
        raise ValueError("RECTANGLE state must contain exactly four 16-bit rows")
    out = 0
    for i, row in enumerate(rows):
        out |= (int(row) & MASK16) << (16 * i)
    return out & MASK64


def subcolumn_rows(rows: Sequence[int]) -> tuple[int, int, int, int]:
    """Apply RECTANGLE's bitsliced 4x4 S-box to all 16 columns."""
    if len(rows) != 4:
        raise ValueError("RECTANGLE SubColumn expects four rows")
    a0, a1, a2, a3 = (int(x) & MASK16 for x in rows)

    # Bitsliced formula from Appendix D.1 of the RECTANGLE specification.
    t1 = (~a1) & MASK16
    t2 = a0 & t1
    t3 = a2 ^ a3
    b0 = t2 ^ t3
    t5 = a3 | t1
    t6 = a0 ^ t5
    b1 = a2 ^ t6
    t8 = a1 ^ a2
    t9 = t3 & t6
    b3 = t8 ^ t9
    t11 = b0 | t8
    b2 = t6 ^ t11
    return tuple(x & MASK16 for x in (b0, b1, b2, b3))  # type: ignore[return-value]


def shiftrow_rows(rows: Sequence[int]) -> tuple[int, int, int, int]:
    if len(rows) != 4:
        raise ValueError("RECTANGLE ShiftRow expects four rows")
    r0, r1, r2, r3 = (int(x) & MASK16 for x in rows)
    return r0, _rotl16(r1, 1), _rotl16(r2, 12), _rotl16(r3, 13)


def round_function(state: int, round_key: int) -> int:
    rows = _unpack_rows((state ^ round_key) & MASK64)
    return _pack_rows(shiftrow_rows(subcolumn_rows(rows)))


def _apply_key_sbox_low4(rows: list[int]) -> None:
    """Apply the RECTANGLE S-box to columns j=0..3 of key rows 0..3."""
    for j in range(4):
        column = 0
        for row_index in range(4):
            column |= ((rows[row_index] >> j) & 1) << row_index
        substituted = SBOX[column]
        bit_mask = 1 << j
        for row_index in range(4):
            if (substituted >> row_index) & 1:
                rows[row_index] |= bit_mask
            else:
                rows[row_index] &= ~bit_mask
            rows[row_index] &= MASK16


def generate_round_keys_80(master_key: int, rounds: int) -> tuple[int, ...]:
    """Generate ``rounds + 1`` round keys for RECTANGLE-80."""
    if rounds < 1 or rounds > 25:
        raise ValueError(f"rounds must be in [1, 25], got {rounds}")

    key = master_key & MASK80
    rows = [(key >> (16 * i)) & MASK16 for i in range(5)]
    round_keys: list[int] = []

    for i in range(rounds):
        round_keys.append(_pack_rows(rows[:4]))

        _apply_key_sbox_low4(rows)
        old0, old1, old2, old3, old4 = rows
        rows = [
            (_rotl16(old0, 8) ^ old1) & MASK16,
            old2 & MASK16,
            old3 & MASK16,
            (_rotl16(old3, 12) ^ old4) & MASK16,
            old0 & MASK16,
        ]
        rows[0] ^= ROUND_CONSTANTS[i]
        rows[0] &= MASK16

    round_keys.append(_pack_rows(rows[:4]))
    return tuple(round_keys)


def encrypt_with_round_keys(plaintext: int, round_keys: Sequence[int]) -> int:
    if len(round_keys) < 2:
        raise ValueError("round_keys must contain at least one round key and a final subkey")
    state = plaintext & MASK64
    for round_key in round_keys[:-1]:
        state = round_function(state, int(round_key))
    return (state ^ int(round_keys[-1])) & MASK64


def encrypt_many_with_round_keys(
    plaintexts: Iterable[int], round_keys: Sequence[int]
) -> tuple[int, ...]:
    return tuple(encrypt_with_round_keys(pt, round_keys) for pt in plaintexts)


def encrypt_rectangle64_80(plaintext: int, master_key: int, rounds: int = 25) -> int:
    return encrypt_with_round_keys(
        plaintext,
        generate_round_keys_80(master_key, rounds),
    )
