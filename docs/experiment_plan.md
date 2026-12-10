# Experiment plan

## Scope

- Cipher: PRESENT-64/80 only.
- Representation: shared-base multi-difference matrix.
- Primary row count: four difference rows (`k = 4`).
- Primary model: flattened MLP as an explicitly order-sensitive baseline.
- Robust alternatives: permutation augmentation and a shared row encoder with symmetric
  mean/sum pooling.

## Planned experiment groups

### E0 — Baseline validation

Generate one deterministic dataset and confirm that the order-sensitive model learns a
non-trivial distinguisher at the selected round count.

### E1 — Fixed order to unseen orders

Train on the canonical order and evaluate the exact same test examples under all `4! = 24`
row permutations.

### E2 — Alternative fixed-order retraining

Train and test on a second global order. This tests whether one order is intrinsically
better or whether the model merely depends on the convention seen during training.

### E3 — Permutation augmentation

Apply a fresh sample-wise row permutation during training and evaluate all fixed test
orders.

### E4 — Permutation-invariant model

Encode every 64-bit row using shared weights, aggregate row embeddings with a symmetric
operator, and classify the pooled representation.

## Required reporting

- Accuracy and ROC-AUC.
- Mean, standard deviation, minimum, and maximum over test permutations.
- Permutation gap relative to the canonical order.
- Prediction-flip rate across permutations of the same example.
- At least three training seeds for the pilot; increase for final experiments if feasible.
