import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from present_perm.ciphers.rectangle import MASK64, MASK80, encrypt_rectangle64_80


class RectangleKnownAnswerTest(unittest.TestCase):
    def test_zero_key_zero_plaintext(self):
        # Original RECTANGLE paper, Table 10. Rows are packed Row3..Row0.
        expected = 0x0874E8B1E3542D96
        self.assertEqual(encrypt_rectangle64_80(0, 0, 25), expected)

    def test_all_ones_key_plaintext(self):
        expected = 0x0112AE3DAA349945
        self.assertEqual(encrypt_rectangle64_80(MASK64, MASK80, 25), expected)

    def test_reduced_round_is_deterministic(self):
        pt = 0x0123456789ABCDEF
        key = 0x00010203040506070809
        self.assertEqual(
            encrypt_rectangle64_80(pt, key, 5),
            encrypt_rectangle64_80(pt, key, 5),
        )


if __name__ == "__main__":
    unittest.main()
