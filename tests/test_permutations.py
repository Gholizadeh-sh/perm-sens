import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import unittest

import numpy as np

from present_perm.data.permutations import (
    all_row_permutations,
    permute_row_ids,
    permute_rows,
    samplewise_permute_rows,
    validate_permutation,
)


class PermutationUtilitiesTest(unittest.TestCase):
    def setUp(self):
        self.X = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)

    def test_all_k4_permutations_are_unique(self):
        orders = all_row_permutations(4)
        self.assertEqual(len(orders), 24)
        self.assertEqual(len(set(orders)), 24)
        self.assertEqual(orders[0], (0, 1, 2, 3))

    def test_global_row_permutation_moves_complete_rows(self):
        order = (2, 0, 3, 1)
        actual = permute_rows(self.X, order)
        np.testing.assert_array_equal(actual[:, 0, :], self.X[:, 2, :])
        np.testing.assert_array_equal(actual[:, 1, :], self.X[:, 0, :])
        np.testing.assert_array_equal(actual[:, 2, :], self.X[:, 3, :])
        np.testing.assert_array_equal(actual[:, 3, :], self.X[:, 1, :])

    def test_row_ids_follow_the_same_order(self):
        ids = (0x1, 0x2, 0x10, 0x100000001)
        self.assertEqual(
            permute_row_ids(ids, (3, 1, 0, 2)),
            (0x100000001, 0x2, 0x1, 0x10),
        )

    def test_invalid_permutation_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_permutation((0, 0, 2, 3), 4)

    def test_samplewise_permutation_preserves_row_multisets(self):
        rng = np.random.default_rng(123)
        output, orders = samplewise_permute_rows(self.X, rng, return_orders=True)
        self.assertEqual(output.shape, self.X.shape)
        self.assertEqual(orders.shape, (2, 4))
        for i in range(len(self.X)):
            original_rows = sorted(map(tuple, self.X[i]))
            output_rows = sorted(map(tuple, output[i]))
            self.assertEqual(original_rows, output_rows)


if __name__ == "__main__":
    unittest.main()
