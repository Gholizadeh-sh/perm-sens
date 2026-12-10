# Phase 6: paper artifacts

After the final aggregate has been created, run:

```bash
venv/bin/python3 scripts/build_paper_artifacts.py \
  --aggregate-dir outputs/aggregate/present_r5_final \
  --run-root outputs/runs \
  --output-dir outputs/paper_artifacts/present_r5_final
```

The command creates:

- `main_results.csv` and `main_results.tex`
- `fixed_order_control.csv` and `fixed_order_control.tex`
- `permutation_auc_da.png`
- `permutation_auc_db.png`
- `auc_summary.png`
- `paper_summary.json`

The fixed-order table reports `reference_auc` as the performance on the order used for training.
