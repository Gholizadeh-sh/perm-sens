import unittest

import numpy as np

from present_perm.training.metrics import metrics_from_probabilities


class TrainingMetricsTest(unittest.TestCase):
    def test_perfect_predictions(self):
        metrics = metrics_from_probabilities(
            np.array([0, 0, 1, 1], dtype=np.uint8),
            np.array([0.1, 0.2, 0.8, 0.9]),
            loss=0.1,
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["auc"], 1.0)
        self.assertEqual(metrics["advantage"], 1.0)
        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["tn"], 2)

    def test_label_probability_shape_mismatch(self):
        with self.assertRaises(ValueError):
            metrics_from_probabilities(np.array([0, 1]), np.array([0.5]))


if __name__ == "__main__":
    unittest.main()
