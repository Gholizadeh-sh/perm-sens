from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from present_perm.evaluation.reporting import (
    build_fixed_order_control_row,
    build_main_result_rows,
    write_main_latex_table,
)


class ReportingTest(unittest.TestCase):
    def _row(self, experiment: str, canonical: float, mean: float, worst: float):
        base = {
            "experiment_name": experiment,
            "n_seeds": 3,
            "trainable_parameters_mean": 100.0,
            "trainable_parameters_std": 0.0,
            "canonical_accuracy_mean": 0.8,
            "canonical_accuracy_std": 0.01,
            "canonical_auc_mean": canonical,
            "canonical_auc_std": 0.01,
            "mean_auc_mean": mean,
            "mean_auc_std": 0.01,
            "worst_auc_mean": worst,
            "worst_auc_std": 0.01,
            "auc_range_mean": canonical - worst,
            "auc_range_std": 0.01,
            "mean_flip_rate_vs_reference_mean": 0.1,
            "mean_flip_rate_vs_reference_std": 0.01,
            "max_flip_rate_vs_reference_mean": 0.2,
            "max_flip_rate_vs_reference_std": 0.01,
            "mean_per_sample_probability_range_mean": 0.3,
            "mean_per_sample_probability_range_std": 0.01,
            "p95_per_sample_probability_range_mean": 0.6,
            "p95_per_sample_probability_range_std": 0.01,
            "max_per_sample_probability_range_mean": 0.9,
            "max_per_sample_probability_range_std": 0.01,
        }
        return base

    def test_main_result_selection_and_order(self):
        rows = [
            self._row("present_r5_db_k4_invariant", 0.92, 0.92, 0.92),
            self._row("present_r5_da_k4_pilot", 0.86, 0.82, 0.79),
            self._row("unrelated", 0.5, 0.5, 0.5),
        ]
        result = build_main_result_rows(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["difference_set"], "DA")
        self.assertEqual(result[0]["method"], "baseline")
        self.assertEqual(result[1]["difference_set"], "DB")
        self.assertEqual(result[1]["method"], "invariant")

    def test_fixed_order_uses_reference_auc(self):
        row = self._row("present_r5_da_k4_fixed_2301", 0.80, 0.82, 0.80)
        row["reference_auc_mean"] = 0.86
        row["reference_auc_std"] = 0.01
        result = build_fixed_order_control_row([row])
        self.assertIsNotNone(result)
        assert result is not None
        self.assertAlmostEqual(result["reference_auc_mean"], 0.86)
        self.assertAlmostEqual(result["canonical_auc_mean"], 0.80)

    def test_latex_table_is_written(self):
        rows = build_main_result_rows(
            [self._row("present_r5_da_k4_pilot", 0.86, 0.82, 0.79)]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "table.tex"
            write_main_latex_table(path, rows)
            text = path.read_text(encoding="utf-8")
            self.assertIn("Canonical MLP", text)
            self.assertIn("0.8600", text)
            self.assertIn("\\begin{table*}", text)


if __name__ == "__main__":
    unittest.main()
