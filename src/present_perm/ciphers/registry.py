"""Cipher registry for the multi-cipher permutation-sensitivity study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from . import present, rectangle, speck

RoundKeyGenerator = Callable[[int, int], tuple[int, ...]]
EncryptMany = Callable[[Sequence[int], Sequence[int]], tuple[int, ...]]


@dataclass(frozen=True)
class CipherSpec:
    name: str
    display_name: str
    family: str
    block_bits: int
    key_bits: int
    max_rounds: int
    round_key_generator: RoundKeyGenerator
    encrypt_many: EncryptMany

    @property
    def block_mask(self) -> int:
        return (1 << self.block_bits) - 1

    @property
    def key_mask(self) -> int:
        return (1 << self.key_bits) - 1


_CIPHERS: dict[str, CipherSpec] = {
    "present64_80": CipherSpec(
        name="present64_80",
        display_name="PRESENT-64/80",
        family="SPN",
        block_bits=64,
        key_bits=80,
        max_rounds=31,
        round_key_generator=present.generate_round_keys_80,
        encrypt_many=present.encrypt_many_with_round_keys,
    ),
    "rectangle64_80": CipherSpec(
        name="rectangle64_80",
        display_name="RECTANGLE-64/80",
        family="SPN",
        block_bits=64,
        key_bits=80,
        max_rounds=25,
        round_key_generator=rectangle.generate_round_keys_80,
        encrypt_many=rectangle.encrypt_many_with_round_keys,
    ),
    "speck64_128": CipherSpec(
        name="speck64_128",
        display_name="SPECK64/128",
        family="ARX",
        block_bits=64,
        key_bits=128,
        max_rounds=27,
        round_key_generator=speck.generate_round_keys_128,
        encrypt_many=speck.encrypt_many_with_round_keys,
    ),
}

_ALIASES = {
    "present": "present64_80",
    "rectangle": "rectangle64_80",
    "speck": "speck64_128",
}


def get_cipher_spec(name: str) -> CipherSpec:
    normalized = str(name).strip().lower()
    normalized = _ALIASES.get(normalized, normalized)
    try:
        return _CIPHERS[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(_CIPHERS))
        raise ValueError(f"unsupported cipher {name!r}; supported: {supported}") from exc


def supported_ciphers() -> tuple[str, ...]:
    return tuple(sorted(_CIPHERS))
