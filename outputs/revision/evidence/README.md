# Archived-run evidence index

These navigation files were derived from the supplied archived run records during packaging; they are not new training runs or new statistical results.

- [revision_run_index.csv](revision_run_index.csv): 84 per-seed records (30 core, 54 generalization). Each points to its configuration, history, summary, selected checkpoint, prediction archive and SHA-256 hashes. The core runs completed 60 epochs (7,680 optimizer steps); the generalization runs completed 30 epochs (3,840 steps). The selected checkpoint can precede the end of training.
- [present_r5_budget_comparison.csv](present_r5_budget_comparison.csv): the separately named 30-epoch and 60-epoch PRESENT-5 context/invariant records. Matching predictions or selected epochs do not imply that the two runs had the same training budget. Archive-byte equality is a check on the supplied files, not proof of independently executing training.
- [Core aggregate and per-seed records](../aggregate/core/) and [generalization aggregate and per-seed records](../aggregate/generalization/) are the archived outputs associated with these run families. The exact correspondence with the submitted Tables 3 and 7 must be checked against the submitted manuscript, not inferred from the directory names alone.
- [Rerun logs](../rerun_logs/) include two unsuccessful environment/setup attempts and the completed core rerun log from 2026-12-02. They are retained for transparency; the files are not evidence that these reruns were performed before the manuscript submission.

The supplied `scripts/paired_auc_bootstrap.py` resamples examples separately within each selected seed pair. It is the historical implementation, not a correction of the shared-test-set dependence issue. No corrected bootstrap output was present in the supplied archive. Per-seed AUCs and saved predictions are available to recompute it separately.

Text records have had the local project path prefix removed for portability. Original checkpoint, NPZ, and audit ZIP bytes are unchanged. Some checkpoint metadata may still contain historical generic workstation paths; these should not be mistaken for required paths on a new installation.
