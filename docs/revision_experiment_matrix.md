> Historical planning document. For the actual archived runs, budgets, and evidence, see [the repository README](../README.md) and `outputs/revision/evidence/README.md`. In particular, the archive contains separate 30-epoch PRESENT round-5 generalization runs as well as the 60-epoch core runs.

# Major-revision experiment matrix

## Core PRESENT round-5 controls

Each entry is run for seeds 9001, 9002, and 9003 with a strict 60-epoch budget.

| Difference set | Model | Explicit difference context | Training order |
|---|---|---|---|
| DA | canonical flattened | no | canonical |
| DA | context flattened | yes | canonical |
| DA | augmented flattened | yes | random per sample |
| DA | invariant | yes | order independent |
| DA | invariant | no | order independent |
| DB | canonical flattened | no | canonical |
| DB | context flattened | yes | canonical |
| DB | augmented flattened | yes | random per sample |
| DB | invariant | yes | order independent |
| DB | invariant | no | order independent |

These runs answer the missing-context control, matched-budget, invariant-without-
identifier, permutation-averaging, and statistical-uncertainty questions.

## Generalization audit

All entries use DA, identical data sizes/split seeds, explicit difference
context in both models, three model seeds, and a strict 30-epoch matched budget.

| Cipher | Round | Flattened context model | Invariant model |
|---|---:|---|---|
| PRESENT-64/80 | 4 | yes | yes |
| PRESENT-64/80 | 5 | core matched suite | core matched suite |
| PRESENT-64/80 | 6 | yes | yes |
| RECTANGLE-64/80 | 4 | yes | yes |
| RECTANGLE-64/80 | 5 | yes | yes |
| RECTANGLE-64/80 | 6 | yes | yes |
| SPECK64/128 | 4 | yes | yes |
| SPECK64/128 | 5 | yes | yes |
| SPECK64/128 | 6 | yes | yes |

The round/cipher grid is specified before full-scale evaluation.  It must not be
changed after inspecting outcomes merely to obtain a preferred conclusion.
