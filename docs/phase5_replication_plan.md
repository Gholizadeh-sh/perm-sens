# Phase 5: Convergence Check and Difference-Set Replication

This phase has two goals.

1. Re-run the DA-k4 permutation-augmented MLP with a 60-epoch ceiling and patience 10, because all three original augmented runs selected epoch 30, the previous maximum.
2. Replicate the main finding with the independent DB-k4 difference set at five PRESENT rounds.

The DB-k4 rows are:

- `0x000000000000000f`
- `0x0000000000000080`
- `0x0000000000008000`
- `0x0000000080000000`

The DB dataset uses independent generation seeds `20260711`, `20260712`, and `20260713` for train, validation, and test.

## Staged execution

First generate and validate DB-k4. Then train only the canonical baseline with seed 9001. Continue to all three seeds and the mitigation models only if the canonical test AUC is sufficiently above chance to make permutation sensitivity measurable.

For the replication set, the minimum comparison is:

- canonical flattened MLP without row context;
- sample-wise permutation-augmented flattened MLP with difference identity;
- permutation-invariant shared-row MLP with difference identity.

The DA-k4 context-only and fixed-order controls need not be repeated unless DB-k4 produces qualitatively different behavior.
