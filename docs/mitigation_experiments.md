# Mitigation experiments

## Canonical flattened MLP

Rows are flattened, so each row/bit coordinate receives separate learned weights.
This model is intentionally position sensitive.

## Sample-wise permutation augmentation

Each row is first paired with the LSB-first bits of its generating input difference.
For every training batch and every example independently, a fresh random row
permutation is then applied to the complete pair. Validation and test tensors remain in canonical order; the
saved checkpoint is subsequently evaluated on every global permutation.

## Permutation-invariant MLP

Each element concatenates a 64-bit ciphertext difference and the corresponding
64-bit input-difference identity. This 128-bit element is processed by one shared
row encoder. Row embeddings are pooled
using a symmetric mean operation and then classified. The model therefore satisfies
row-permutation invariance up to floating-point reduction noise.

## Fixed alternate-order control

The order `2-3-0-1`, which was the worst unseen order in the initial baseline runs,
is used consistently for training, validation, and reference test evaluation. If
its same-order AUC recovers to the canonical baseline level, the order is not
intrinsically weak; the original failure is cross-order generalization.

## Primary comparison metrics

- canonical AUC and accuracy;
- mean AUC across all 24 permutations;
- worst-case AUC;
- AUC range and reference-to-worst gap;
- mean and maximum prediction-flip rate;
- mean and maximum per-sample probability range across permutations.
