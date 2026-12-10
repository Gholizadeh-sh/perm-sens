import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from present_perm.ciphers import encrypt_present64_80


class PresentKnownAnswerTest(unittest.TestCase):
    def test_zero_key_zero_plaintext(self):
        expected = 0x5579C1387B228445
        actual = encrypt_present64_80(0x0000000000000000, 0x00000000000000000000, 31)
        self.assertEqual(actual, expected)

    def test_reduced_round_is_deterministic(self):
        pt = 0x0123456789ABCDEF
        key = 0x00010203040506070809
        self.assertEqual(
            encrypt_present64_80(pt, key, 5),
            encrypt_present64_80(pt, key, 5),
        )


if __name__ == "__main__":
    unittest.main()
