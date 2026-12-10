import sys
import argparse
import secrets
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))

from Ciphers.Gift64.gift64_cipher import gift64_encrypt
from Ciphers.Present64.present64_cipher import encrypt_present64_80
from Ciphers.Rectangle64.rectangle64_cipher import encrypt_rect64_80
from Ciphers.Speck64.speck64_cipher import encrypt_speck64_128

MASK64 = 0xFFFFFFFFFFFFFFFF


# ============================================================
# Bit conversion
# ============================================================


def ct_to_bits(ct: int) -> np.ndarray:
    """
    Convert a 64-bit integer to bits.

    This follows the convention used in your previous generators:
    np.unpackbits(... big-endian bytes) then reversed,
    so the final order is least-significant-bit first.
    """
    return np.unpackbits(np.array([ct & MASK64], dtype=">u8").view(np.uint8))[
        ::-1
    ].astype(np.uint8)


# ============================================================
# Cipher registry
# ============================================================


def get_cipher(cipher_name: str) -> Dict:
    """
    Return encryption function and key size for the selected cipher.

    All encryption functions are normalized to:
        encrypt_fn(plaintext: int, key: int, rounds: int) -> int
    """

    if cipher_name == "gift64":
        return {
            "name": "gift64",
            "block_bits": 64,
            "key_bits": 128,
            "encrypt": lambda pt, key, rounds: gift64_encrypt(pt, key, 0, rounds),
        }

    if cipher_name == "present64":
        return {
            "name": "present64",
            "block_bits": 64,
            "key_bits": 80,
            "encrypt": encrypt_present64_80,
        }

    if cipher_name == "rectangle64":
        return {
            "name": "rectangle64",
            "block_bits": 64,
            "key_bits": 80,
            "encrypt": encrypt_rect64_80,
        }

    if cipher_name == "speck64":
        return {
            "name": "speck64",
            "block_bits": 64,
            "key_bits": 128,
            "encrypt": encrypt_speck64_128,
        }

    raise ValueError(f"Unknown cipher: {cipher_name}")


# ============================================================
# Utility
# ============================================================


def parse_hex_list(s: str) -> List[int]:
    return [int(x.strip(), 0) for x in s.split(",") if x.strip()]


def load_plaintexts(path: Optional[str]) -> Optional[List[int]]:
    if path is None:
        return None

    p = Path(path)
    if not p.exists():
        print(f"plaintext file not found: {path} -> using random plaintexts")
        return None

    pts = []
    with p.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                pts.append(int(line, 16) & MASK64)

    print(f"loaded plaintexts: {len(pts)}")
    return pts


def shuffle_dataset(
    X: np.ndarray, y: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def generate_key(key_bits: int, key_arg: Optional[str]) -> int:
    if key_arg is not None:
        return int(key_arg, 0)
    return secrets.randbits(key_bits)


def generate_seed(seed_arg: Optional[int]) -> int:
    if seed_arg is not None:
        return seed_arg
    return secrets.randbelow(2**32)


def compute_counts(
    generation_type: str,
    representation: str,
    n_real: Optional[int],
    n_random: Optional[int],
    budget: Optional[int],
    k: int,
) -> Tuple[int, int, int, int, int]:
    """
    Returns:
        n_real, n_random, encryptions_per_sample, used_budget, unused_budget
    """

    if representation == "single":
        encryptions_per_sample = 2
    elif representation == "shared_base":
        encryptions_per_sample = k + 1
    elif representation == "independent_pairs":
        encryptions_per_sample = 2 * k
    else:
        raise ValueError(f"Unknown representation: {representation}")

    if generation_type == "fixed_sample":
        if n_real is None or n_random is None:
            raise ValueError("fixed_sample requires --n_real and --n_random")

        used_budget = (n_real + n_random) * encryptions_per_sample
        unused_budget = 0
        return n_real, n_random, encryptions_per_sample, used_budget, unused_budget

    if generation_type == "fixed_budget":
        if budget is None:
            raise ValueError("fixed_budget requires --budget")

        n_total = budget // encryptions_per_sample
        if n_total < 2:
            raise ValueError(
                "budget too small for at least one real and one random sample"
            )

        n_real_calc = n_total // 2
        n_random_calc = n_total - n_real_calc

        used_budget = n_total * encryptions_per_sample
        unused_budget = budget - used_budget

        return (
            n_real_calc,
            n_random_calc,
            encryptions_per_sample,
            used_budget,
            unused_budget,
        )

    raise ValueError(f"Unknown generation_type: {generation_type}")


# ============================================================
# Sample builders
# ============================================================


def make_single_real_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    delta: int,
    rng: random.Random,
    plaintext: Optional[int] = None,
) -> np.ndarray:
    P = plaintext if plaintext is not None else rng.getrandbits(64)

    C0 = encrypt_fn(P, key, rounds)
    C1 = encrypt_fn(P ^ delta, key, rounds)

    return ct_to_bits(C0 ^ C1).reshape(1, 64)


def make_single_random_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    rng: random.Random,
) -> np.ndarray:
    P0 = rng.getrandbits(64)
    P1 = rng.getrandbits(64)

    C0 = encrypt_fn(P0, key, rounds)
    C1 = encrypt_fn(P1, key, rounds)

    return ct_to_bits(C0 ^ C1).reshape(1, 64)


def make_shared_base_real_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    deltas: List[int],
    rng: random.Random,
    plaintext: Optional[int] = None,
) -> np.ndarray:
    """
    Real shared-base multi-difference sample.

    Input:
        P, P ^ delta_1, ..., P ^ delta_k

    Output:
        rows_i = E(P ^ delta_i) xor E(P ^ delta_0), for i = 1..k

    Shape:
        (k, 64)
    """
    P0 = plaintext if plaintext is not None else rng.getrandbits(64)

    cts = []
    for d in deltas:
        pt = (P0 ^ d) & MASK64
        cts.append(encrypt_fn(pt, key, rounds))

    C0 = cts[0]

    rows = []
    for i in range(1, len(deltas)):
        rows.append(ct_to_bits(cts[i] ^ C0))

    return np.stack(rows)


def make_shared_base_random_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    deltas: List[int],
    rng: random.Random,
) -> np.ndarray:
    """
    Random class for shared-base representation.

    Same output shape as real class, but plaintext relation is broken:
        P_0, P_1, ..., P_k are independent random plaintexts.
    """
    cts = []
    for _ in deltas:
        pt = rng.getrandbits(64)
        cts.append(encrypt_fn(pt, key, rounds))

    C0 = cts[0]

    rows = []
    for i in range(1, len(deltas)):
        rows.append(ct_to_bits(cts[i] ^ C0))

    return np.stack(rows)


def make_independent_pairs_real_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    delta: int,
    k: int,
    rng: random.Random,
    plaintexts: Optional[List[int]] = None,
    offset: int = 0,
) -> np.ndarray:
    """
    Real independent-pairs representation.

    Uses k independent plaintext pairs:
        (P_i, P_i xor delta)

    Output:
        row_i = E(P_i) xor E(P_i xor delta)

    Shape:
        (k, 64)

    Per sample encryption cost:
        2k
    """
    rows = []

    for i in range(k):
        if plaintexts is not None:
            P = plaintexts[offset + i]
        else:
            P = rng.getrandbits(64)

        C0 = encrypt_fn(P, key, rounds)
        C1 = encrypt_fn(P ^ delta, key, rounds)

        rows.append(ct_to_bits(C0 ^ C1))

    return np.stack(rows)


def make_independent_pairs_random_sample(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    k: int,
    rng: random.Random,
) -> np.ndarray:
    """
    Random class for independent-pairs representation.

    Each row uses two independent random plaintexts:
        row_i = E(P_i) xor E(Q_i)
    """
    rows = []

    for _ in range(k):
        P = rng.getrandbits(64)
        Q = rng.getrandbits(64)

        C0 = encrypt_fn(P, key, rounds)
        C1 = encrypt_fn(Q, key, rounds)

        rows.append(ct_to_bits(C0 ^ C1))

    return np.stack(rows)


# ============================================================
# Dataset builders
# ============================================================


def generate_single_dataset(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    delta: int,
    n_real: int,
    n_random: int,
    seed: int,
    plaintexts: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)

    X = np.zeros((n_real + n_random, 1, 64), dtype=np.uint8)
    y = np.zeros(n_real + n_random, dtype=np.uint8)

    idx = 0

    for i in range(n_real):
        pt = plaintexts[i] if plaintexts is not None else None
        X[idx] = make_single_real_sample(encrypt_fn, key, rounds, delta, rng, pt)
        y[idx] = 1
        idx += 1

    for _ in range(n_random):
        X[idx] = make_single_random_sample(encrypt_fn, key, rounds, rng)
        idx += 1

    return shuffle_dataset(X, y, seed)


def generate_shared_base_dataset(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    deltas: List[int],
    n_real: int,
    n_random: int,
    seed: int,
    plaintexts: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)

    k = len(deltas) - 1
    X = np.zeros((n_real + n_random, k, 64), dtype=np.uint8)
    y = np.zeros(n_real + n_random, dtype=np.uint8)

    idx = 0

    for i in range(n_real):
        pt = plaintexts[i] if plaintexts is not None else None
        X[idx] = make_shared_base_real_sample(encrypt_fn, key, rounds, deltas, rng, pt)
        y[idx] = 1
        idx += 1

    for _ in range(n_random):
        X[idx] = make_shared_base_random_sample(encrypt_fn, key, rounds, deltas, rng)
        idx += 1

    return shuffle_dataset(X, y, seed)


def generate_independent_pairs_dataset(
    encrypt_fn: Callable[[int, int, int], int],
    key: int,
    rounds: int,
    delta: int,
    k: int,
    n_real: int,
    n_random: int,
    seed: int,
    plaintexts: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)

    required_plaintexts = n_real * k
    if plaintexts is not None and len(plaintexts) < required_plaintexts:
        raise ValueError(
            f"not enough plaintexts for independent_pairs: "
            f"need {required_plaintexts}, got {len(plaintexts)}"
        )

    X = np.zeros((n_real + n_random, k, 64), dtype=np.uint8)
    y = np.zeros(n_real + n_random, dtype=np.uint8)

    idx = 0

    for i in range(n_real):
        offset = i * k
        X[idx] = make_independent_pairs_real_sample(
            encrypt_fn=encrypt_fn,
            key=key,
            rounds=rounds,
            delta=delta,
            k=k,
            rng=rng,
            plaintexts=plaintexts,
            offset=offset,
        )
        y[idx] = 1
        idx += 1

    for _ in range(n_random):
        X[idx] = make_independent_pairs_random_sample(
            encrypt_fn=encrypt_fn,
            key=key,
            rounds=rounds,
            k=k,
            rng=rng,
        )
        idx += 1

    return shuffle_dataset(X, y, seed)


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cipher",
        choices=["gift64", "present64", "rectangle64", "speck64"],
        required=True,
    )

    parser.add_argument(
        "--representation",
        choices=["single", "shared_base", "independent_pairs"],
        required=True,
    )

    parser.add_argument(
        "--generation_type",
        choices=["fixed_sample", "fixed_budget"],
        required=True,
    )

    parser.add_argument("--rounds", type=int, required=True)

    # For fixed_sample
    parser.add_argument("--n_real", type=int)
    parser.add_argument("--n_random", type=int)

    # For fixed_budget
    parser.add_argument("--budget", type=int)

    # Difference controls
    parser.add_argument("--delta", type=str)
    parser.add_argument("--deltas", type=str)
    parser.add_argument("--k", type=int)

    # Reproducibility
    parser.add_argument("--seed", type=int)
    parser.add_argument("--key", type=str)
    parser.add_argument("--plaintext_file", type=str)

    # Output
    parser.add_argument("--out_dir", default="datasets")
    parser.add_argument("--tag", default="main")

    args = parser.parse_args()

    cipher_info = get_cipher(args.cipher)
    encrypt_fn = cipher_info["encrypt"]

    run_seed = generate_seed(args.seed)
    key = generate_key(cipher_info["key_bits"], args.key)

    plaintexts = load_plaintexts(args.plaintext_file)

    if args.representation == "single":
        if args.delta is None:
            raise ValueError("--delta is required for single representation")

        delta = int(args.delta, 0)
        k = 1
        deltas = [0, delta]

    elif args.representation == "shared_base":
        if args.deltas is None:
            raise ValueError("--deltas is required for shared_base representation")

        all_deltas = parse_hex_list(args.deltas)

        if len(all_deltas) < 2:
            raise ValueError(
                "shared_base requires at least two deltas, including delta_0 = 0"
            )

        if all_deltas[0] != 0:
            raise ValueError("For shared_base, deltas[0] must be 0")

        if args.k is None:
            k = len(all_deltas) - 1
        else:
            k = args.k

        if len(all_deltas) < k + 1:
            raise ValueError(f"not enough deltas: need {k + 1}, got {len(all_deltas)}")

        deltas = all_deltas[: k + 1]
        delta = deltas[1]

    elif args.representation == "independent_pairs":
        if args.delta is None:
            raise ValueError("--delta is required for independent_pairs representation")

        if args.k is None:
            raise ValueError("--k is required for independent_pairs representation")

        delta = int(args.delta, 0)
        k = args.k
        deltas = [0, delta]

        if k < 1:
            raise ValueError("k must be >= 1")

    else:
        raise ValueError(f"Unknown representation: {args.representation}")

    n_real, n_random, enc_per_sample, used_budget, unused_budget = compute_counts(
        generation_type=args.generation_type,
        representation=args.representation,
        n_real=args.n_real,
        n_random=args.n_random,
        budget=args.budget,
        k=k,
    )

    if plaintexts is not None:
        if args.representation in ["single", "shared_base"]:
            if len(plaintexts) < n_real:
                raise ValueError(
                    f"not enough plaintexts: need {n_real}, got {len(plaintexts)}"
                )

        if args.representation == "independent_pairs":
            if len(plaintexts) < n_real * k:
                raise ValueError(
                    f"not enough plaintexts: need {n_real * k}, got {len(plaintexts)}"
                )

    print("=" * 70)
    print("Unified dataset generator")
    print("cipher              =", args.cipher)
    print("representation      =", args.representation)
    print("generation_type     =", args.generation_type)
    print("rounds              =", args.rounds)
    print("seed                =", run_seed)
    print("key                 =", hex(key))
    print("k                   =", k)
    print("n_real              =", n_real)
    print("n_random            =", n_random)
    print("encryptions/sample  =", enc_per_sample)
    print("used_budget         =", used_budget)
    print("unused_budget       =", unused_budget)
    print("delta               =", hex(delta))
    if args.representation == "shared_base":
        print("deltas              =", ",".join(hex(d) for d in deltas))
    print("=" * 70)

    if args.representation == "single":
        X, y = generate_single_dataset(
            encrypt_fn=encrypt_fn,
            key=key,
            rounds=args.rounds,
            delta=delta,
            n_real=n_real,
            n_random=n_random,
            seed=run_seed,
            plaintexts=plaintexts,
        )

    elif args.representation == "shared_base":
        X, y = generate_shared_base_dataset(
            encrypt_fn=encrypt_fn,
            key=key,
            rounds=args.rounds,
            deltas=deltas,
            n_real=n_real,
            n_random=n_random,
            seed=run_seed,
            plaintexts=plaintexts,
        )

    elif args.representation == "independent_pairs":
        X, y = generate_independent_pairs_dataset(
            encrypt_fn=encrypt_fn,
            key=key,
            rounds=args.rounds,
            delta=delta,
            k=k,
            n_real=n_real,
            n_random=n_random,
            seed=run_seed,
            plaintexts=plaintexts,
        )

    else:
        raise ValueError(f"Unknown representation: {args.representation}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    budget_part = (
        f"Q{args.budget}"
        if args.generation_type == "fixed_budget"
        else f"N{n_real + n_random}"
    )

    fname = (
        f"{args.cipher}_{args.representation}_"
        f"r{args.rounds}_k{k}_{budget_part}_"
        f"s{run_seed}_{args.tag}.npz"
    )

    out_path = out_dir / fname

    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        cipher=np.array([args.cipher]),
        representation=np.array([args.representation]),
        generation_type=np.array([args.generation_type]),
        key=np.array([key], dtype=object),
        key_bits=np.array([cipher_info["key_bits"]], dtype=np.uint16),
        block_bits=np.array([cipher_info["block_bits"]], dtype=np.uint16),
        seed=np.array([run_seed], dtype=np.uint32),
        rounds=np.array([args.rounds], dtype=np.uint16),
        delta=np.array([delta], dtype=object),
        deltas=np.array(deltas, dtype=object),
        k=np.array([k], dtype=np.uint16),
        n_real=np.array([n_real], dtype=np.uint32),
        n_random=np.array([n_random], dtype=np.uint32),
        n_total=np.array([n_real + n_random], dtype=np.uint32),
        requested_budget=np.array(
            [args.budget if args.budget is not None else used_budget],
            dtype=np.uint64,
        ),
        used_budget=np.array([used_budget], dtype=np.uint64),
        unused_budget=np.array([unused_budget], dtype=np.uint64),
        encryptions_per_sample=np.array([enc_per_sample], dtype=np.uint16),
        bit_order=np.array(["lsb_first"]),
        tag=np.array([args.tag]),
    )

    print("saved:", out_path)
    print("X shape:", X.shape)
    print("y shape:", y.shape)


if __name__ == "__main__":
    main()
