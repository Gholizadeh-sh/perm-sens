# Context-aware canonical control

The mitigation experiments append the 64-bit input-difference identity to each
64-bit ciphertext-difference row. This is required when rows are randomly
permuted or processed as an unordered set, because row position no longer
identifies which input difference produced the observation.

The original canonical baseline uses no explicit row context: difference
identity is encoded implicitly by the fixed row position. Therefore, raw AUC
improvements from the augmented and invariant models cannot be attributed only
to augmentation or invariance until an otherwise identical context-aware
canonical MLP is evaluated.

This control uses:

- the same data splits as all other PRESENT-64/80 experiments;
- canonical order for training, validation, and reference testing;
- the same `[256, 128]` flattened MLP as the augmented model;
- `input_difference_bits` row context;
- no permutation augmentation.

Primary comparison:

1. canonical MLP without explicit context;
2. canonical MLP with explicit context;
3. context-aware MLP with sample-wise permutation augmentation;
4. context-aware permutation-invariant MLP.

The context-aware canonical model isolates the representation effect. The
comparison between context-aware canonical and context-aware augmented isolates
the augmentation effect. The comparison between context-aware augmented and the
invariant model isolates architectural invariance.
