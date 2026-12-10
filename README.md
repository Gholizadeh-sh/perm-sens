# Permutation Sensitivity and Invariant Modeling in Multi-Difference Neural Differential Cryptanalysis

Research artifact for the original PRESENT study, expanded multi-cipher major-revision experiments, and subsequent verification/audit records. This snapshot preserves the supplied experiment outputs; it does not replace the submitted manuscript or represent that later reruns were available at the original submission date.

## Start here

| Evidence | Location |
|---|---|
| Revised 60-epoch core, PRESENT-5, DA/DB, 5 model configurations | [Core aggregate and runs](outputs/revision/aggregate/core/) |
| Revised 30-epoch generalization, PRESENT/RECTANGLE/SPECK rounds 4–6 | [Generalization aggregate and runs](outputs/revision/aggregate/generalization/) |
| Per-seed configuration, actual budget, checkpoint, and prediction index (84 runs) | [Evidence index](outputs/revision/evidence/README.md) |
| Official Chen published-checkpoint audit | [Standalone audit](Chen_PRESENT_Audit/README.md) |
| Chen paper-level controlled reimplementation and matched comparison | [Protocol](PUBLISHED_ND_AUDIT.md), [results](outputs/revision/published_nd/chen2022_present_r6_k4/) |
| Original study outputs | [Original reporting artifacts](outputs/paper_artifacts/present_r5_final/) |
| Code and experiment configurations | [src](src/), [configs](configs/), [scripts](scripts/README.md) |

## Install and inspect

From the repository root, using Python 3.10+ and a suitable PyTorch installation:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip install pytest
python -m pytest -q
python scripts/run_revision_suite.py --group all --dry-run
```

The original recorded core rerun used PyTorch 2.9.1+cu128 on CPU; hardware and library versions can cause small numerical differences. The separate official checkpoint audit uses its own pinned TensorFlow environment.

## Reproduce the revision experiments

```bash
python scripts/run_revision_suite.py --group core --device cpu
python scripts/run_revision_suite.py --group generalization --device cpu
```

The runner reuses existing datasets and completed runs by default. To train/evaluate afresh, use a separate working copy and `--overwrite-runs`; do not overwrite the archived evidence. Dataset regeneration is explicit (`--regenerate-data`). To evaluate a particular saved model, supply the `best_checkpoint.pt` path from the run index to `scripts/evaluate_permutations.py --checkpoint ...`. The saved datasets are included. Only load checkpoint files from sources you trust.

Each run stores its resolved configuration, history, summary, selected checkpoint and permutation evaluation. The 30-epoch PRESENT-5 generalization configurations are separate from the 60-epoch core configurations; early stopping is disabled for both revised budgets. Smoke and legacy runs are kept separately by name and are not revision evidence.

The historical bootstrap script is preserved; see the [evidence notes](outputs/revision/evidence/README.md) for the shared-test-set resampling limitation. Historical plans under `docs/` should not override the actual archived configurations or records.

## Packaging notes

Python caches, temporary patch files, stale file inventory, and the third-party download cache have been excluded. Generated datasets, trained models, original and revised outputs, and the official audit score archives have been retained. Workstation path prefixes in text records were normalized; binary checkpoints and score archives are unmodified. No additional training or new scientific result was generated as part of this packaging step. Verify the repository against the submitted manuscript before describing any table as exactly reproduced.
