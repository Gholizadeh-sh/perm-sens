import unittest

import numpy as np

from present_perm.evaluation.permutation_eval import summarize_probability_ranges


class ProbabilityConsistencyTest(unittest.TestCase):
    def test_identical_predictions_have_zero_range(self) -> None:
        matrix = np.asarray(
            [
                [0.1, 0.4, 0.9],
                [0.1, 0.4, 0.9],
                [0.1, 0.4, 0.9],
            ],
            dtype=np.float64,
        )
        summary = summarize_probability_ranges(matrix)
        self.assertEqual(summary["mean_per_sample_probability_range"], 0.0)
        self.assertEqual(summary["median_per_sample_probability_range"], 0.0)
        self.assertEqual(summary["p95_per_sample_probability_range"], 0.0)
        self.assertEqual(summary["max_per_sample_probability_range"], 0.0)

    def test_known_ranges_are_summarized(self) -> None:
        matrix = np.asarray(
            [
                [0.0, 0.2, 0.8, 0.4],
                [0.2, 0.3, 0.4, 0.9],
                [0.1, 0.1, 0.7, 0.6],
            ],
            dtype=np.float64,
        )
        # Per-example ranges: [0.2, 0.2, 0.4, 0.5]
        summary = summarize_probability_ranges(matrix)
        self.assertAlmostEqual(summary["mean_per_sample_probability_range"], 0.325)
        self.assertAlmostEqual(summary["median_per_sample_probability_range"], 0.3)
        self.assertAlmostEqual(summary["max_per_sample_probability_range"], 0.5)
        self.assertGreaterEqual(summary["p95_per_sample_probability_range"], 0.4)
        self.assertLessEqual(summary["p95_per_sample_probability_range"], 0.5)

    def test_invalid_shape_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            summarize_probability_ranges(np.zeros((2, 3, 4), dtype=np.float64))


if __name__ == "__main__":
    unittest.main()
