> This document describes the controlled paper-level reimplementation. For the separate audit using the official published checkpoint, see [Chen_PRESENT_Audit/README.md](Chen_PRESENT_Audit/README.md). The two experiments must not be conflated.

# Published multi-pair ND permutation audit

This addition audits a representative published multi-pair neural distinguisher:

- Y. Chen, Y. Shen, H. Yu, and S. Yuan, **“A New Neural Distinguisher Considering Features Derived From Multiple Ciphertext Pairs,”** *The Computer Journal*, 66(6), 1419–1433, DOI: 10.1093/comjnl/bxac019.
- Representative setting: PRESENT-64/80, 6 rounds, `k=4`, input difference `0x0000000000000009` (the paper writes `(0,0,0,0x9)`).
- The paper reports accuracy `0.7953` for this setting.

## What is reproduced

The code follows the paper-level data protocol and architecture:

1. A sample contains `k=4` ciphertext pairs.
2. Each pair in a group is encrypted under an independently sampled PRESENT-80 key.
3. Positive rows use the fixed input difference; negative rows use random plaintext differences.
4. The published-style network uses a 1x1 convolution, one residual block with 3x3 2D convolutions, two 64-unit dense layers, batch normalization, and a sigmoid output.
5. Training uses 10 epochs, batch size 1000, the cyclic `0.002 -> 0.0001` learning-rate schedule, Adam, and the PRESENT-specific `1e-4` L2/weight-decay coefficient described in the paper.
6. After training, every one of the `4! = 24` global row permutations is evaluated.
7. The same grouped data are also used to train the project’s Deep-Sets-style invariant model under the same training schedule.

This is intentionally called a **controlled paper-level reimplementation**, not a bit-identical reproduction of the authors’ historical Keras environment. The exact data budget used is written to `metadata.json`.

## Default revision audit

The default budget is smaller than the paper’s full `N=10^7`, `M=10^6` ciphertext-pair budget so it can be run practically during revision:

```bash
venv/bin/python3 scripts/run_chen2022_present_audit.py \
  --device auto
```

Default group counts:

- train: 131,072 groups
- validation: 32,768 groups
- test: 32,768 groups
- model seeds: 9001, 9002, 9003

All three seeds use the same fixed train/validation/test datasets. Permutation outcomes are never used for checkpoint selection.

Outputs are written under:

```text
outputs/revision/published_nd/chen2022_present_r6_k4/
```

Important outputs:

```text
metadata.json
runs.csv
aggregate.json
chen2022_seed9001/permutation_audit.json
invariant_seed9001/permutation_audit.json
...
```

## Resume without regenerating data

```bash
venv/bin/python3 scripts/run_chen2022_present_audit.py \
  --device auto \
  --reuse-data
```

## Paper-scale option

The paper’s `N=10^7` and `M=10^6` budgets correspond to `N/k=2,500,000` training groups and `M/k=250,000` groups when `k=4`.

```bash
venv/bin/python3 scripts/run_chen2022_present_audit.py \
  --device auto \
  --paper-scale
```

This is substantially more expensive and is not required for the first revision audit. If the reduced-budget audit shows a stable order-sensitivity effect across seeds, that already provides direct empirical evidence on a representative published architecture. A paper-scale replication can be reserved as a robustness check if needed.

## Tests

```bash
venv/bin/python3 -m pytest -q tests/test_chen2022_audit.py
```

The full project test suite should also continue to pass.
