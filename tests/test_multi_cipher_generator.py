import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from present_perm.ciphers import get_cipher_spec, supported_ciphers
from present_perm.data.generator import generate_shared_base_split


class MultiCipherGeneratorTest(unittest.TestCase):
    DIFFERENCES = (0x1, 0x2, 0x10, 0x100000001)

    def test_registry_contains_revision_ciphers(self):
        self.assertEqual(
            set(supported_ciphers()),
            {"present64_80", "rectangle64_80", "speck64_128"},
        )
        self.assertEqual(get_cipher_spec("rectangle").family, "SPN")
        self.assertEqual(get_cipher_spec("speck").family, "ARX")

    def test_all_ciphers_generate_same_tensor_shape(self):
        for cipher in supported_ciphers():
            with self.subTest(cipher=cipher):
                X, y = generate_shared_base_split(
                    n_examples=10,
                    rounds=2,
                    row_differences=self.DIFFERENCES,
                    seed=12345,
                    cipher=cipher,
                )
                self.assertEqual(X.shape, (10, 4, 64))
                self.assertEqual(y.shape, (10,))
                self.assertEqual(int(y.sum()), 5)
                self.assertTrue(np.all((X == 0) | (X == 1)))

    def test_cipher_generation_is_reproducible(self):
        for cipher in supported_ciphers():
            with self.subTest(cipher=cipher):
                kwargs = dict(
                    n_examples=10,
                    rounds=3,
                    row_differences=self.DIFFERENCES,
                    seed=777,
                    cipher=cipher,
                )
                X1, y1 = generate_shared_base_split(**kwargs)
                X2, y2 = generate_shared_base_split(**kwargs)
                np.testing.assert_array_equal(X1, X2)
                np.testing.assert_array_equal(y1, y2)


if __name__ == "__main__":
    unittest.main()
