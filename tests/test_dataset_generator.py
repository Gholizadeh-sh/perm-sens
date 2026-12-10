import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import unittest

import numpy as np

from present_perm.data.generator import generate_shared_base_split, int_to_lsb_bits


class DatasetGeneratorTest(unittest.TestCase):
    ROW_DIFFERENCES = (0x1, 0x2, 0x10, 0x100000001)

    def test_bit_conversion_is_lsb_first(self):
        bits = int_to_lsb_bits(0b1001, width=4)
        np.testing.assert_array_equal(bits, np.array([1, 0, 0, 1], dtype=np.uint8))

    def test_shape_balance_and_binary_values(self):
        X, y = generate_shared_base_split(
            n_examples=20,
            rounds=2,
            row_differences=self.ROW_DIFFERENCES,
            seed=1234,
        )
        self.assertEqual(X.shape, (20, 4, 64))
        self.assertEqual(y.shape, (20,))
        self.assertEqual(X.dtype, np.uint8)
        self.assertEqual(y.dtype, np.uint8)
        self.assertEqual(int(y.sum()), 10)
        self.assertTrue(np.all((X == 0) | (X == 1)))

    def test_generation_is_reproducible(self):
        kwargs = dict(
            n_examples=12,
            rounds=2,
            row_differences=self.ROW_DIFFERENCES,
            seed=99,
        )
        X1, y1 = generate_shared_base_split(**kwargs)
        X2, y2 = generate_shared_base_split(**kwargs)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_different_seed_changes_dataset(self):
        common = dict(
            n_examples=12,
            rounds=2,
            row_differences=self.ROW_DIFFERENCES,
        )
        X1, y1 = generate_shared_base_split(seed=1, **common)
        X2, y2 = generate_shared_base_split(seed=2, **common)
        self.assertFalse(np.array_equal(X1, X2) and np.array_equal(y1, y2))

    def test_zero_row_difference_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_shared_base_split(
                n_examples=10,
                rounds=2,
                row_differences=(0x0, 0x1),
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()
