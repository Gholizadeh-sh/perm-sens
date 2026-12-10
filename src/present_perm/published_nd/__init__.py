"""Controlled reproductions/audits of published multi-pair neural distinguishers."""

from .chen2022 import (
    Chen2022MultiPairCNN,
    PublishedAuditTrainSpec,
    MatchedAuditTrainSpec,
    evaluate_all_row_permutations,
    generate_chen2022_present_split,
    train_binary_model,
    train_binary_model_bce,
)

__all__ = [
    "Chen2022MultiPairCNN",
    "PublishedAuditTrainSpec",
    "MatchedAuditTrainSpec",
    "evaluate_all_row_permutations",
    "generate_chen2022_present_split",
    "train_binary_model",
    "train_binary_model_bce",
]
