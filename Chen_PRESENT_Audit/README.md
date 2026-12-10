# Audit of an official published neural distinguisher

This standalone audit evaluates the official PRESENT-64/80, six-round, four-pair checkpoint from Chen et al., *A New Neural Distinguisher Considering Features Derived from Multiple Ciphertext Pairs*, DOI: [10.1093/comjnl/bxac019](https://doi.org/10.1093/comjnl/bxac019). It also evaluates three previously trained invariant checkpoints on the same held-out groups. This is separate from the paper-level reimplementation in [../PUBLISHED_ND_AUDIT.md](../PUBLISHED_ND_AUDIT.md).

The upstream repository is pinned to commit `221b649822581ffd0c23269d42303aa4ea3f0a92` at https://github.com/AI-Lab-Y/ND_mc. The audit downloads the required upstream generator and HDF5 checkpoint and verifies their SHA-256 hashes. The temporary upstream cache is not redistributed. The invariant NumPy weights and original training-checkpoint hashes are recorded in [weights/provenance.json](weights/provenance.json).

## Run (Linux, Python 3.11/3.12)

```bash
cd Chen_PRESENT_Audit
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python audit.py --groups 512 --seed 20261202 --threads 4
python audit.py --groups 32768 --seed 20261201 --threads 4
```

A local checkout of the pinned upstream repository can be supplied using `--repo /path/to/ND_mc`. No GPU or retraining is required for this audit. Preserve the archived result files before rerunning.

## Archived results

- [Main 32,768-group summary](results/chen_n32768_seed20261201/summary.json) and [per-order metrics](results/chen_n32768_seed20261201/per_order.csv).
- [Smoke 512-group summary](results/chen_n512_seed20261202/summary.json) and [per-order metrics](results/chen_n512_seed20261202/per_order.csv).
- The corresponding ZIPs contain all 24 permutation score arrays, held-out bit arrays, labels, and metadata. The 512-group result is only a smoke test.

Each group has four independent ciphertext pairs. Both members of each pair move together. The labels and underlying examples remain fixed. The official CNN and invariant models differ in their training history and budgets: their absolute AUC/accuracy difference is not a controlled architecture comparison. The relevant comparison is each model's sensitivity to permutations on identical examples. The mean flip rate including the identity averages over all 24 orders. The published reference accuracy 0.7953 is accuracy, not AUC.

See the original [Persian run notes](README_FA.md) for additional details.
