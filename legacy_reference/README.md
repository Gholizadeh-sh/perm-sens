# Legacy reference material

These files were selected from the previous multi-cipher budget-allocation project because
they may accelerate implementation of the new PRESENT-only permutation study.

They are **not active project modules**. Importing them directly is discouraged because they
contain old path conventions and experiment assumptions, including fixed-key datasets and
implicit train/test splitting.

## Retained code

- PRESENT-specific and unified dataset generators.
- Order-sensitive model definitions.
- Training, batch-running, checking, and aggregation scripts.

## Retained results

`results/present64_legacy_summary.csv` is a compact aggregate of earlier PRESENT runs. It is
only useful for selecting plausible pilot rounds and scales. It must not be reported as a
new result or mixed with the new permutation protocol.
