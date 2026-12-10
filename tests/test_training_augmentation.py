import unittest

import torch

from present_perm.training import TrainingSpec, samplewise_random_permute_batch


class TrainingAugmentationTest(unittest.TestCase):
    def test_samplewise_permutation_preserves_each_row_multiset(self):
        torch.manual_seed(5)
        x = torch.arange(6 * 4 * 3, dtype=torch.float32).reshape(6, 4, 3)
        transformed = samplewise_random_permute_batch(x)
        self.assertEqual(tuple(transformed.shape), tuple(x.shape))
        for original, candidate in zip(x, transformed, strict=True):
            original_rows = sorted(tuple(row.tolist()) for row in original)
            candidate_rows = sorted(tuple(row.tolist()) for row in candidate)
            self.assertEqual(original_rows, candidate_rows)

    def test_random_mode_parsing(self):
        spec = TrainingSpec.from_config({"input_order_mode": "random_samplewise"})
        self.assertEqual(spec.input_order_mode, "random_samplewise")
        spec.validate_for_k(4)

    def test_fixed_order_validation(self):
        spec = TrainingSpec.from_config(
            {"input_order_mode": "fixed", "fixed_order": [2, 3, 0, 1]}
        )
        spec.validate_for_k(4)
        with self.assertRaises(ValueError):
            spec.validate_for_k(3)

    def test_fixed_order_required(self):
        with self.assertRaises(ValueError):
            TrainingSpec.from_config({"input_order_mode": "fixed"})


if __name__ == "__main__":
    unittest.main()
