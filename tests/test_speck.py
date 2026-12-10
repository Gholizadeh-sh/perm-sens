import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from present_perm.ciphers.speck import encrypt_speck64_128, generate_round_keys_128


class SpeckKnownAnswerTest(unittest.TestCase):
    def setUp(self):
        self.plaintext = int.from_bytes(bytes.fromhex("2d4375747465723b"), "little")
        self.key = int.from_bytes(
            bytes.fromhex("0001020308090a0b1011121318191a1b"), "little"
        )

    def test_official_speck64_128_vector(self):
        expected = int.from_bytes(bytes.fromhex("8b024e4548a56f8c"), "little")
        self.assertEqual(encrypt_speck64_128(self.plaintext, self.key, 27), expected)

    def test_first_round_keys(self):
        expected = (
            0x03020100,
            0x131D0309,
            0xBBD80D53,
            0x0D334DF3,
            0x7FA43565,
        )
        self.assertEqual(generate_round_keys_128(self.key, 5), expected)

    def test_reduced_round_is_deterministic(self):
        self.assertEqual(
            encrypt_speck64_128(self.plaintext, self.key, 5),
            encrypt_speck64_128(self.plaintext, self.key, 5),
        )


if __name__ == "__main__":
    unittest.main()
