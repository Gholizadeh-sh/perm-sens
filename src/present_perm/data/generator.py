"""Deterministic shared-base multi-difference dataset generation.

The dataset protocol is cipher-agnostic.  All currently registered ciphers use
64-bit blocks, which keeps the neural input representation identical across the
cross-cipher revision experiments.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from present_perm.ciphers import CipherSpec, get_cipher_spec
from present_perm.data.io import save_split, sha256_file, write_json

EncryptMany = Callable[[Sequence[int], Sequence[int]], tuple[int, ...]]
RoundKeyGenerator = Callable[[int, int], tuple[int, ...]]


@dataclass(frozen=True)
class SplitSpec:
    name: str
    examples: int
    seed: int


@dataclass(frozen=True)
class DatasetSpec:
    experiment_name: str
    cipher: str
    rounds: int
    row_differences: tuple[int, ...]
    output_dir: Path
    splits: tuple[SplitSpec, ...]
    positive_fraction: float = 0.5
    progress_every: int = 4096

    @property
    def k(self) -> int:
        return len(self.row_differences)

    @property
    def cipher_spec(self) -> CipherSpec:
        return get_cipher_spec(self.cipher)


def int_to_lsb_bits(value: int, width: int = 64) -> np.ndarray:
    """Convert an integer to a uint8 bit vector in least-significant-bit order."""
    if width < 1:
        raise ValueError("width must be positive")
    return ((value >> np.arange(width, dtype=np.uint64)) & 1).astype(np.uint8)


def _validate_generation_args(
    n_examples: int,
    rounds: int,
    row_differences: Sequence[int],
    positive_fraction: float,
    *,
    cipher_spec: CipherSpec,
) -> tuple[int, ...]:
    if n_examples < 2:
        raise ValueError("n_examples must be at least 2")
    if rounds < 1 or rounds > cipher_spec.max_rounds:
        raise ValueError(
            f"rounds must be in [1, {cipher_spec.max_rounds}] for "
            f"{cipher_spec.display_name}, got {rounds}"
        )
    if not row_differences:
        raise ValueError("at least one row difference is required")
    if len(set(int(d) for d in row_differences)) != len(row_differences):
        raise ValueError("row differences must be unique")
    if any(int(d) == 0 for d in row_differences):
        raise ValueError("row differences exclude the implicit base difference 0")
    if any(int(d) < 0 or int(d) > cipher_spec.block_mask for d in row_differences):
        raise ValueError(
            f"every row difference must fit in {cipher_spec.block_bits} bits"
        )
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError("positive_fraction must be strictly between 0 and 1")

    n_positive = round(n_examples * positive_fraction)
    if n_positive <= 0 or n_positive >= n_examples:
        raise ValueError("positive_fraction produced an empty class")

    return tuple(int(d) & cipher_spec.block_mask for d in row_differences)


def _make_positive_sample(
    *,
    rng: random.Random,
    rounds: int,
    row_differences: tuple[int, ...],
    cipher_spec: CipherSpec,
    round_key_generator: RoundKeyGenerator,
    encrypt_many: EncryptMany,
) -> np.ndarray:
    key = rng.getrandbits(cipher_spec.key_bits) & cipher_spec.key_mask
    base_plaintext = rng.getrandbits(cipher_spec.block_bits) & cipher_spec.block_mask
    round_keys = round_key_generator(key, rounds)

    plaintexts = (base_plaintext,) + tuple(
        (base_plaintext ^ delta) & cipher_spec.block_mask
        for delta in row_differences
    )
    ciphertexts = encrypt_many(plaintexts, round_keys)
    base_ciphertext = ciphertexts[0]

    return np.stack(
        [
            int_to_lsb_bits(
                (ciphertext ^ base_ciphertext) & cipher_spec.block_mask,
                width=cipher_spec.block_bits,
            )
            for ciphertext in ciphertexts[1:]
        ],
        axis=0,
    )


def _make_negative_sample(
    *,
    rng: random.Random,
    rounds: int,
    k: int,
    cipher_spec: CipherSpec,
    round_key_generator: RoundKeyGenerator,
    encrypt_many: EncryptMany,
) -> np.ndarray:
    key = rng.getrandbits(cipher_spec.key_bits) & cipher_spec.key_mask
    round_keys = round_key_generator(key, rounds)

    # Keep the positive and negative tensor layout identical: one shared base
    # ciphertext and k comparison ciphertexts.  The class distinction is only
    # whether the plaintext relations follow the selected differences.
    plaintexts = tuple(
        rng.getrandbits(cipher_spec.block_bits) & cipher_spec.block_mask
        for _ in range(k + 1)
    )
    ciphertexts = encrypt_many(plaintexts, round_keys)
    base_ciphertext = ciphertexts[0]

    return np.stack(
        [
            int_to_lsb_bits(
                (ciphertext ^ base_ciphertext) & cipher_spec.block_mask,
                width=cipher_spec.block_bits,
            )
            for ciphertext in ciphertexts[1:]
        ],
        axis=0,
    )


def generate_shared_base_split(
    *,
    n_examples: int,
    rounds: int,
    row_differences: Sequence[int],
    seed: int,
    positive_fraction: float = 0.5,
    progress_every: int = 0,
    cipher: str = "present64_80",
    round_key_generator: RoundKeyGenerator | None = None,
    encrypt_many: EncryptMany | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one deterministic shared-base split for a registered cipher.

    Key protocol:
        one independently sampled key per example, shared by all k+1
        encryptions within that example.

    Positive class:
        P, P xor delta_1, ..., P xor delta_k.

    Negative class:
        k+1 independent random plaintexts under one common per-example key.

    ``round_key_generator`` and ``encrypt_many`` remain injectable for unit
    testing.  When omitted, the registered implementation for ``cipher`` is
    used.
    """
    cipher_spec = get_cipher_spec(cipher)
    deltas = _validate_generation_args(
        n_examples,
        rounds,
        row_differences,
        positive_fraction,
        cipher_spec=cipher_spec,
    )
    keygen = round_key_generator or cipher_spec.round_key_generator
    encrypt = encrypt_many or cipher_spec.encrypt_many
    rng = random.Random(int(seed))

    n_positive = round(n_examples * positive_fraction)
    n_negative = n_examples - n_positive
    labels = np.concatenate(
        (
            np.ones(n_positive, dtype=np.uint8),
            np.zeros(n_negative, dtype=np.uint8),
        )
    )
    rng.shuffle(labels)

    X = np.empty(
        (n_examples, len(deltas), cipher_spec.block_bits), dtype=np.uint8
    )
    started = time.perf_counter()

    for index, label in enumerate(labels):
        if int(label) == 1:
            X[index] = _make_positive_sample(
                rng=rng,
                rounds=rounds,
                row_differences=deltas,
                cipher_spec=cipher_spec,
                round_key_generator=keygen,
                encrypt_many=encrypt,
            )
        else:
            X[index] = _make_negative_sample(
                rng=rng,
                rounds=rounds,
                k=len(deltas),
                cipher_spec=cipher_spec,
                round_key_generator=keygen,
                encrypt_many=encrypt,
            )

        done = index + 1
        if progress_every > 0 and (done % progress_every == 0 or done == n_examples):
            elapsed = time.perf_counter() - started
            rate = done / elapsed if elapsed > 0 else 0.0
            print(
                f"  generated {done:>8}/{n_examples} samples "
                f"({rate:,.1f} samples/s)",
                flush=True,
            )

    return X, labels


def spec_from_config(config: dict, *, project_root: Path) -> DatasetSpec:
    required = [
        "experiment_name",
        "cipher",
        "rounds",
        "difference_set_name",
        "row_differences",
        "data",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing configuration fields: {', '.join(missing)}")

    cipher_spec = get_cipher_spec(str(config["cipher"]))
    row_differences = tuple(
        int(value, 0) if isinstance(value, str) else int(value)
        for value in config["row_differences"]
    )
    declared_k = int(config.get("k", len(row_differences)))
    if declared_k != len(row_differences):
        raise ValueError(
            f"k={declared_k} but row_differences contains {len(row_differences)} values"
        )
    _validate_generation_args(
        2,
        int(config["rounds"]),
        row_differences,
        float(config.get("positive_fraction", 0.5)),
        cipher_spec=cipher_spec,
    )

    data = config["data"]
    split_specs = tuple(
        SplitSpec(
            name=name,
            examples=int(data[name]["examples"]),
            seed=int(data[name]["seed"]),
        )
        for name in ("train", "validation", "test")
    )

    output_value = config.get(
        "output_dir", f"data/generated/{config['experiment_name']}"
    )
    output_dir = Path(output_value)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    return DatasetSpec(
        experiment_name=str(config["experiment_name"]),
        cipher=cipher_spec.name,
        rounds=int(config["rounds"]),
        row_differences=row_differences,
        output_dir=output_dir,
        splits=split_specs,
        positive_fraction=float(config.get("positive_fraction", 0.5)),
        progress_every=int(config.get("progress_every", 4096)),
    )


def generate_dataset_directory(spec: DatasetSpec, *, overwrite: bool = False) -> dict:
    output_dir = spec.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cipher_spec = spec.cipher_spec

    expected_paths = [output_dir / f"{split.name}.npz" for split in spec.splits]
    expected_paths.append(output_dir / "metadata.json")
    existing = [path for path in expected_paths if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"output already contains {names}; pass --overwrite to replace it"
        )

    split_metadata: dict[str, dict] = {}
    total_started = time.perf_counter()

    for split in spec.splits:
        print(
            f"[{split.name}] cipher={cipher_spec.display_name} "
            f"examples={split.examples} seed={split.seed} "
            f"rounds={spec.rounds} k={spec.k}",
            flush=True,
        )
        started = time.perf_counter()
        X, y = generate_shared_base_split(
            n_examples=split.examples,
            rounds=spec.rounds,
            row_differences=spec.row_differences,
            seed=split.seed,
            positive_fraction=spec.positive_fraction,
            progress_every=spec.progress_every,
            cipher=spec.cipher,
        )
        duration = time.perf_counter() - started
        split_path = output_dir / f"{split.name}.npz"
        save_split(split_path, X, y)

        split_metadata[split.name] = {
            "path": split_path.name,
            "examples": int(len(y)),
            "positives": int(y.sum()),
            "negatives": int(len(y) - y.sum()),
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "seed": split.seed,
            "generation_seconds": duration,
            "sha256": sha256_file(split_path),
        }
        print(
            f"[{split.name}] saved {split_path} in {duration:.2f}s; "
            f"shape={X.shape}",
            flush=True,
        )

    hex_digits = (cipher_spec.block_bits + 3) // 4
    metadata = {
        "format_version": 2,
        "experiment_name": spec.experiment_name,
        "cipher": cipher_spec.name,
        "cipher_display_name": cipher_spec.display_name,
        "cipher_family": cipher_spec.family,
        "block_bits": cipher_spec.block_bits,
        "key_bits": cipher_spec.key_bits,
        "rounds": spec.rounds,
        "representation": "shared_base_multi_difference",
        "tensor_semantics": "X[N, row_difference_id, ciphertext_difference_bit_lsb_first]",
        "bit_order": "least_significant_bit_first",
        "k": spec.k,
        "base_difference": f"0x{0:0{hex_digits}X}",
        "row_differences": [
            f"0x{delta:0{hex_digits}X}" for delta in spec.row_differences
        ],
        "canonical_order": list(range(spec.k)),
        "positive_fraction": spec.positive_fraction,
        "key_protocol": (
            f"independent_uniform_{cipher_spec.key_bits}_bit_key_per_example; "
            "shared_within_example"
        ),
        "positive_protocol": "one base plaintext P and P xor delta_i for every row",
        "negative_protocol": (
            "k+1 independent plaintexts under one per-example key; "
            "shared base ciphertext layout"
        ),
        "splits": split_metadata,
        "total_generation_seconds": time.perf_counter() - total_started,
    }
    write_json(output_dir / "metadata.json", metadata)
    return metadata
