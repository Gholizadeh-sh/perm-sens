"""Dataset generation, loading, and row-permutation helpers."""

from .context import attach_row_context
from .generator import (
    DatasetSpec,
    SplitSpec,
    generate_dataset_directory,
    generate_shared_base_split,
    int_to_lsb_bits,
    spec_from_config,
)
from .io import load_json, load_split, save_split, write_json
from .permutations import (
    all_row_permutations,
    permute_row_ids,
    permute_rows,
    samplewise_permute_rows,
    validate_permutation,
)

__all__ = [
    "attach_row_context",
    "DatasetSpec",
    "SplitSpec",
    "generate_dataset_directory",
    "generate_shared_base_split",
    "int_to_lsb_bits",
    "spec_from_config",
    "load_json",
    "load_split",
    "save_split",
    "write_json",
    "all_row_permutations",
    "permute_row_ids",
    "permute_rows",
    "samplewise_permute_rows",
    "validate_permutation",
]
