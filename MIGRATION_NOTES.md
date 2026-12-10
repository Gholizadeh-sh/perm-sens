> Historical migration note; this is not the current repository inventory. See [README.md](README.md).

# Migration notes

## Kept as active code

- `src/present_perm/ciphers/present.py`
  - PRESENT-64/80 encryption and key schedule.
  - Verified against the standard zero-key/zero-plaintext test vector.

## Kept only as legacy reference

- PRESENT-specific dataset generator.
- Unified shared-base/independent-pair generator.
- Logistic regression, MLP, Conv1D, and ResNet baseline definitions.
- Single-run and batch training scripts.
- Dataset checker and result aggregation utilities.
- Previous experiment notes and a compact PRESENT-only result summary.

These files are intentionally isolated under `legacy_reference/` so that the new paper
pipeline does not accidentally inherit old assumptions, path conventions, or result files.

## Not carried into the new repository

- GIFT-64, RECTANGLE-64, and SPECK implementations.
- Old full `Reports/` and `Figures/` trees.
- Plaintext dump files (`plaintexts64*.txt`).
- Python caches and compiled files.
- Previous `.git` directory and history.
- Old bulk scripts whose loops were designed for four ciphers and budget-allocation tests.

## Important issues to resolve during implementation

1. Define the exact matrix semantics and keep row identity metadata with every dataset.
2. Decide whether keys are fixed per dataset or independently sampled per example.
3. Save deterministic train/validation/test indices rather than splitting implicitly inside
   every training run.
4. Ensure a row permutation moves the entire 64-bit row and never regenerates samples.
5. Add AUC, confidence intervals, prediction-flip rate, mean/worst permutation accuracy,
   and permutation gap to the old accuracy-based reporting.
6. Save checkpoints so a single trained model can be evaluated on all permutations.
7. Keep legacy results separate; do not merge them into new experiment tables.
