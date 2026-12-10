"""Cipher implementations used by the study."""

from .present import encrypt_present64_80
from .rectangle import encrypt_rectangle64_80
from .registry import CipherSpec, get_cipher_spec, supported_ciphers
from .speck import encrypt_speck64_128

# Backward-compatible PRESENT exports used by older code/tests.
from .present import (
    MASK64,
    MASK80,
    encrypt_many_with_round_keys,
    encrypt_with_round_keys,
    generate_round_keys_80,
)

__all__ = [
    "CipherSpec",
    "get_cipher_spec",
    "supported_ciphers",
    "MASK64",
    "MASK80",
    "encrypt_present64_80",
    "encrypt_rectangle64_80",
    "encrypt_speck64_128",
    "generate_round_keys_80",
    "encrypt_with_round_keys",
    "encrypt_many_with_round_keys",
]
