# Models module

Implemented in phase 2:

- `FlattenedMLP`: an explicitly order-sensitive baseline that flattens `(k, 64)`
  into one feature vector and applies hidden layers `[256, 128]` by default.

Planned later:

- shared row encoder plus symmetric pooling as the permutation-invariant baseline;
- optional Conv1D/ResNet baselines only if the paper schedule permits.
