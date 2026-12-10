import unittest

import numpy as np

from present_perm.data import attach_row_context, permute_rows


class RowContextTest(unittest.TestCase):
    def test_difference_identity_is_concatenated_and_moves_with_row(self):
        X = np.zeros((2, 2, 64), dtype=np.uint8)
        contextual = attach_row_context(
            X,
            ["0x1", "0x2"],
            mode="input_difference_bits",
        )
        self.assertEqual(contextual.shape, (2, 2, 128))
        self.assertEqual(int(contextual[0, 0, 64]), 1)
        self.assertEqual(int(contextual[0, 1, 65]), 1)
        swapped = permute_rows(contextual, (1, 0), copy=True)
        np.testing.assert_array_equal(swapped[:, 0, :], contextual[:, 1, :])
        np.testing.assert_array_equal(swapped[:, 1, :], contextual[:, 0, :])

    def test_none_returns_original_object(self):
        X = np.zeros((1, 4, 64), dtype=np.uint8)
        self.assertIs(attach_row_context(X, [1, 2, 3, 4], mode="none"), X)


if __name__ == "__main__":
    unittest.main()
