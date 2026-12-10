import json
import tempfile
import unittest
from pathlib import Path

from present_perm.evaluation import aggregate_run_summaries, collect_run_summaries


class AggregateResultsTest(unittest.TestCase):
    def test_collect_and_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed, auc in [(1, 0.8), (2, 0.82)]:
                run_dir = root / "experiment" / f"flattened_mlp_seed{seed}"
                eval_dir = run_dir / "permutation_evaluation"
                eval_dir.mkdir(parents=True)
                (run_dir / "summary.json").write_text(
                    json.dumps(
                        {
                            "run_name": run_dir.name,
                            "seed": seed,
                            "model_type": "flattened_mlp",
                            "input_order_mode": "canonical",
                            "trainable_parameters": 10,
                            "best_epoch": 3,
                            "total_training_seconds": 1.0,
                        }
                    )
                )
                (eval_dir / "summary.json").write_text(
                    json.dumps(
                        {
                            "canonical_auc": auc,
                            "reference_auc": auc,
                            "mean_auc": auc - 0.02,
                            "worst_auc": auc - 0.05,
                            "best_auc": auc,
                            "auc_range": 0.05,
                            "worst_auc_order": "2-3-0-1",
                            "best_auc_order": "0-1-2-3",
                        }
                    )
                )
            rows = collect_run_summaries(run_root=root, experiments=["experiment"])
            self.assertEqual(len(rows), 2)
            aggregate = aggregate_run_summaries(rows)
            self.assertEqual(len(aggregate), 1)
            self.assertAlmostEqual(aggregate[0]["canonical_auc_mean"], 0.81)
            self.assertEqual(aggregate[0]["n_seeds"], 2)


if __name__ == "__main__":
    unittest.main()
