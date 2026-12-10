# Scripts

Run commands from the repository root after `python3 -m pip install -e .`.

## Data

```bash
python3 scripts/generate_dataset.py --config configs/smoke_r5_da_k4.json
python3 scripts/check_dataset.py --data-dir data/generated/present_r5_da_k4_smoke

python3 scripts/generate_dataset.py --config configs/pilot_r5_da_k4.json
python3 scripts/check_dataset.py --data-dir data/generated/present_r5_da_k4_pilot
```

## Train

Generic entry point:

```bash
python3 scripts/train_model.py --config <config.json> --seed 9001
```

Available pilot configurations:

```text
configs/pilot_r5_da_k4.json             canonical flattened MLP
configs/pilot_r5_da_k4_augmented.json   random sample-wise augmentation
configs/pilot_r5_da_k4_invariant.json   shared-row invariant MLP
configs/pilot_r5_da_k4_fixed_2301.json  fixed alternate-order control
```

`train_baseline.py` is retained as a backward-compatible alias.

## Evaluate all row orders

```bash
python3 scripts/evaluate_permutations.py --checkpoint <best_checkpoint.pt>
```

## Aggregate completed runs

```bash
python3 scripts/aggregate_results.py \
  --experiment present_r5_da_k4_pilot \
  --experiment present_r5_da_k4_augmented \
  --experiment present_r5_da_k4_invariant
```

### Context-aware control

Use `train_model.py` with `configs/pilot_r5_da_k4_context.json` to train a
canonical flattened MLP that receives the same input-difference context as the
mitigation models. Evaluate it with `evaluate_permutations.py` like the other
runs.

## Major-revision suite

Regenerate the revision JSON configurations after changing the registered
experiment matrix:

```bash
python3 scripts/build_revision_configs.py
```

Inspect the complete plan without running experiments:

```bash
python3 scripts/run_revision_suite.py --group all --dry-run
```

Run the original PRESENT round-5 matched-control suite first:

```bash
python3 scripts/run_revision_suite.py --group core --device auto
```

Then run the cross-round/cross-cipher generalization suite:

```bash
python3 scripts/run_revision_suite.py --group generalization --device auto
```

The runner is resumable. Existing datasets and completed runs are reused by
default and checked for compatibility. Use `--regenerate-data` or
`--overwrite-runs` only when replacement is intentional.

Each permutation evaluation now writes
`permutation_probabilities.npz`, which contains per-example probabilities for
all row orders plus the test-time permutation-averaged prediction.

For the main augmented-vs-invariant AUC comparison, use
`paired_auc_bootstrap.py` with matched seed files. Example:

```bash
python3 scripts/paired_auc_bootstrap.py \
  --left outputs/runs/<augmented-exp>/flattened_mlp_seed9001/permutation_evaluation/permutation_probabilities.npz \
  --left outputs/runs/<augmented-exp>/flattened_mlp_seed9002/permutation_evaluation/permutation_probabilities.npz \
  --left outputs/runs/<augmented-exp>/flattened_mlp_seed9003/permutation_evaluation/permutation_probabilities.npz \
  --right outputs/runs/<invariant-exp>/invariant_mlp_seed9001/permutation_evaluation/permutation_probabilities.npz \
  --right outputs/runs/<invariant-exp>/invariant_mlp_seed9002/permutation_evaluation/permutation_probabilities.npz \
  --right outputs/runs/<invariant-exp>/invariant_mlp_seed9003/permutation_evaluation/permutation_probabilities.npz \
  --left-name augmented --right-name invariant --mode canonical \
  --output outputs/revision/statistics/auc_augmented_vs_invariant.json
```

See `docs/major_revision_plan.md` and `docs/revision_experiment_matrix.md` for
the reviewer-to-evidence mapping and the pre-specified experiment grid.
