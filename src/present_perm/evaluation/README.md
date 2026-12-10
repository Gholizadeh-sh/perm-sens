# Evaluation module

The phase-2 evaluator loads one canonical-order checkpoint and evaluates the exact
same test examples under all `k!` global row permutations. For `k=4`, this produces
24 rows containing Accuracy, ROC-AUC, confusion counts, prediction-flip rate, and
probability shift relative to the canonical order.

The exported summary includes canonical, mean, worst, and best performance plus the
canonical-to-worst AUC gap and total AUC range.
