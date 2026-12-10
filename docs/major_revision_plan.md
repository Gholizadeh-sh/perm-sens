> Historical planning document. For the actual archived runs, budgets, and evidence, see [the repository README](../README.md) and `outputs/revision/evidence/README.md`. In particular, the archive contains separate 30-epoch PRESENT round-5 generalization runs as well as the 60-epoch core runs.

# CiC Major Revision: implementation and evidence plan

This file maps the editorial requirements to concrete code, experiments, and
manuscript changes.  It is deliberately evidence-first: a claim is added to the
revised paper only after the corresponding experiment has completed and its
artifacts have been checked.

## 1. Broaden the experimental evaluation

**Editorial requirement:** move beyond a single cipher and single round.

### Pre-registered experiment grid

The generalization audit keeps the original four-difference set `DA` fixed and
uses the same train/validation/test sizes and split seeds in every setting.  The
round settings are fixed *before* examining the new sensitivity results.

| Cipher | Family | Round settings | Models compared | Context |
|---|---|---:|---|---|
| PRESENT-64/80 | SPN | 4, 5, 6 | flattened vs invariant | explicit difference ID for both |
| RECTANGLE-64/80 | SPN | 4, 5, 6 | flattened vs invariant | explicit difference ID for both |
| SPECK64/128 | ARX | 4, 5, 6 | flattened vs invariant | explicit difference ID for both |

PRESENT round 5 is supplied by the full matched-budget core experiment rather
than duplicated in the generalization config set.

The new cipher implementations are validated against published reference test
vectors.  Smoke tests are used only to validate the software pipeline and must
never be reported as scientific results.

**Primary robustness outcomes:** canonical AUC, mean/worst/best permutation
AUC, AUC range, canonical-to-worst degradation, prediction flip rates, and
per-sample probability ranges.

## 2. Existing published neural distinguishers

**Editorial requirement:** discuss whether permutation sensitivity affects
existing published neural distinguishers.

This is a literature-analysis task, not a license to assert that published
models are empirically affected without reproducing them.  The revised paper
will:

1. identify published neural-distinguisher designs that combine multiple
   observations/differences in a positional or flattened representation;
2. state whether their architecture *permits* order dependence;
3. clearly distinguish structural susceptibility from demonstrated empirical
   permutation sensitivity;
4. state that a systematic reproduction/audit of heterogeneous published
   implementations is a separate empirical study.

No published result will be labelled affected unless directly tested.

## 3. Strengthen the experimental methodology

### 3.1 Missing context-only control

Run the context-aware fixed-order flattened MLP on both original difference
sets `DA` and `DB`.

### 3.2 Strict matched training budget

For the original PRESENT round-5 comparison, all five configurations use:

- 60 training epochs;
- batch size 512;
- early stopping disabled;
- Adam with learning rate 1e-3;
- the same fixed training/validation/test datasets;
- the same three model seeds 9001, 9002, 9003.

The best checkpoint is still selected using validation AUC only.  Because every
run completes all 60 epochs, the actual optimizer-step budget is identical for
models trained on the same dataset.  `steps_per_epoch`, total optimizer steps,
and best-checkpoint step are stored in each run summary.

The cross-cipher/cross-round pairwise audit uses 30 strict epochs for both
models in each comparison.  Training budgets are matched within each scientific
comparison.

### 3.3 Invariant model without explicit difference identifiers

Run the invariant model with `row_context_mode=none` on both `DA` and `DB`.
This isolates the contribution of explicit difference identity from the
architectural symmetry constraint.

### 3.4 Test-time permutation averaging

For every evaluated checkpoint, save the probability assigned to every test
sample under every global row permutation.  Also report the prediction formed
by averaging each sample's probability over all permutations.  This provides a
computational mitigation baseline distinct from architectural invariance.

### 3.5 Statistical uncertainty

Save per-sample probability matrices and perform a paired stratified bootstrap
for the main AUC comparisons.  With three matched model seeds, bootstrap both
model-seed pairs and positive/negative test examples.  Report the observed AUC
difference and its 95% bootstrap confidence interval.  Do not claim a
statistically reliable AUC advantage if the interval includes zero.

### 3.6 Difference-set and hyperparameter selection

State explicitly that the original difference sets were fixed before the
permutation audit.  They were selected randomly subject to the structural
constraint that their active-bit locations differ; they were not selected in
response to permutation-sensitivity results.

State that conventional shared training settings were used and that test-set
permutation results were not used for hyperparameter selection.

### 3.7 Parameter-efficiency wording

Unless a parameter-matched baseline is added, make only the descriptive claim
that the invariant configuration used fewer trainable parameters in the
reported experiments.  Do not infer general parameter efficiency from this
comparison alone.

## 4. Presentation and practical cryptanalytic relevance

### Presentation

Rewrite the opening technical material in this order:

1. concrete four-row example;
2. why a row permutation preserves the mathematical sample semantics;
3. why flattening makes row position available to the network;
4. formal notation;
5. explicit claim -> control/experiment -> table/figure links.

### Key-recovery implications

Add a dedicated discussion subsection.  The revised paper should explain that
neural-distinguisher scores can feed candidate ranking, score aggregation, or
filtering stages, so order-dependent scores may propagate downstream.  It must
also state that the present experiments do **not** demonstrate a reduction in
key-recovery complexity or an improvement in attack success rate; those require
a direct key-recovery experiment.

## 5. Revision artifacts

The final submission package must contain:

1. clean revised manuscript;
2. highlighted/latexdiff revised manuscript;
3. original manuscript that received Major Revision;
4. response-to-reviewers document mapping every requirement to a manuscript
   location and/or experimental artifact.

The response document should cite exact table/section numbers only after the
revised manuscript is frozen.
