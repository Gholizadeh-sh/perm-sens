import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from present_perm.training.trainer import TrainingSpec


class MatchedBudgetTrainingSpecTest(unittest.TestCase):
    def test_early_stopping_can_be_disabled(self):
        spec = TrainingSpec.from_config(
            {
                "epochs": 30,
                "early_stopping_patience": 7,
                "early_stopping_enabled": False,
            }
        )
        self.assertEqual(spec.epochs, 30)
        self.assertFalse(spec.early_stopping_enabled)


if __name__ == "__main__":
    unittest.main()
