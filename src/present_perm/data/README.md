# Data module

Planned responsibilities:

- generate shared-base PRESENT multi-difference examples;
- store row-to-difference identities in metadata;
- create deterministic train/validation/test splits;
- apply canonical, global, and sample-wise permutations without regenerating data;
- validate that permuted datasets contain exactly the same examples and labels.

The relevant old generator is preserved in `legacy_reference/code/` and will be adapted,
not imported directly.
