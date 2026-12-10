import unittest

from present_perm.training import TrainingSpec


class TrainingSpecTest(unittest.TestCase):
    def test_defaults_and_override(self):
        spec = TrainingSpec.from_config({"epochs": 5, "selection_metric": "accuracy"})
        self.assertEqual(spec.epochs, 5)
        self.assertEqual(spec.selection_metric, "accuracy")
        self.assertEqual(spec.batch_size, 512)

    def test_invalid_selection_metric(self):
        with self.assertRaises(ValueError):
            TrainingSpec.from_config({"selection_metric": "loss"})


if __name__ == "__main__":
    unittest.main()
