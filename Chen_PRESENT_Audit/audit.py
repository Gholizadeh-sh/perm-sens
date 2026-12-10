"""Audit the released six-round PRESENT four-pair model and three archived controls."""
import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "221b649822581ffd0c23269d42303aa4ea3f0a92"
REPOSITORY = "https://github.com/AI-Lab-Y/ND_mc"
ASSETS = {
    "deep_present/present.py": "171a07dbb9fb1d0fb379d5a82dcec19bc453a5dca11df00d0e249449d8fb446e",
    "deep_present/saved_model/6_4_mc_distinguisher.h5": "058fb44be4eaed5fc05466c9e4484c9c1940163201108ac98b968cca34db3138",
}
ORDERS = list(itertools.permutations(range(4)))
DATA_CHUNK = 1024
SEEDS = (9001, 9002, 9003)
PAPER_ACCURACY = 0.7953


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root):
    for name, fingerprint in ASSETS.items():
        path = root / name
        if not path.is_file() or digest(path) != fingerprint:
            raise ValueError(f"Missing or different official file: {path} (expected SHA-256 {fingerprint})")


def get_assets(repo):
    if repo is not None:
        verify(repo)
        return repo
    root = HERE / "upstream_cache" / REV
    if all((root / name).is_file() for name in ASSETS):
        verify(root)
        return root
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for name in ASSETS:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
        try:
            for name in ASSETS:
                url = f"https://raw.githubusercontent.com/AI-Lab-Y/ND_mc/{REV}/{name}"
                with urllib.request.urlopen(url, timeout=30) as source, (stage / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
            verify(stage)
        except (OSError, ValueError) as err:
            print(f"Raw download unavailable ({err}). Trying the pinned Git commit.", flush=True)
            checkout = stage / "git"
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            git = ["git", "-C", str(checkout)]
            subprocess.run(git + ["remote", "add", "origin", REPOSITORY + ".git"], check=True)
            subprocess.run(git + ["fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", REV], check=True)
            for name in ASSETS:
                with (stage / name).open("wb") as target:
                    subprocess.run(git + ["show", f"FETCH_HEAD:{name}"], stdout=target, check=True)
            verify(stage)
        for name in ASSETS:
            (root / name).parent.mkdir(exist_ok=True, parents=True)
            os.replace(stage / name, root / name)
    return root


def generate_test(root, n, seed):
    loader = importlib.util.spec_from_file_location("chen_present_pinned", root / "deep_present/present.py")
    mod = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(mod)
    # The published generator imports os.urandom into its own namespace.
    # Substitute only its source of random bytes so the complete held-out set replays.
    rng = np.random.Generator(np.random.PCG64(seed))
    mod.urandom = rng.bytes
    rows = np.empty((n, 4, 128), dtype=np.uint8)
    labels = np.empty(n, dtype=np.uint8)
    for start in range(0, n, DATA_CHUNK):
        size = min(DATA_CHUNK, n - start)
        bits, y = mod.make_dataset_with_group_size(n=4 * size, nr=6, diff=9, group_size=4)
        if bits.shape != (size, 512) or y.shape != (size,) or np.count_nonzero(y == 1) != size // 2:
            raise ValueError("Unexpected output from the official generator")
        rows[start:start + size] = bits.reshape(size, 4, 128)
        labels[start:start + size] = y
    return rows, labels


def own_layout(rows):
    # The official code emits each 64-bit ciphertext MSB first. Our checkpoints
    # were trained LSB first on both ciphertexts. Keep each pair intact.
    n = len(rows)
    return np.ascontiguousarray(rows.reshape(n, 4, 2, 64)[..., ::-1]).reshape(n, 4, 128)


def dense(x, weights, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def invariant_scores(rows, weights, batch):
    result = np.empty((24, len(rows)), np.float32)
    for start in range(0, len(rows), batch):
        bits = own_layout(rows[start:start + batch]).astype(np.float32)
        h = np.maximum(dense(bits.reshape(-1, 128), weights, "row_encoder.0"), 0)
        embedding = dense(h, weights, "row_encoder.2").reshape(len(bits), 4, 64)
        for j, order in enumerate(ORDERS):
            # Cache only the independent row encodings; actually sum in each order.
            pooled = np.ascontiguousarray(embedding[:, order, :]).mean(axis=1)
            h = np.maximum(dense(pooled, weights, "classifier.0"), 0)
            logits = dense(h, weights, "classifier.2")[:, 0]
            result[j, start:start + len(bits)] = 1 / (1 + np.exp(-logits))
    return result


def official_scores(rows, model, tf, batch):
    @tf.function(input_signature=[tf.TensorSpec([None, 512], tf.float32)])
    def predict(x):
        return model([x], training=False)

    scores = np.empty((24, len(rows)), np.float32)
    for j, order in enumerate(ORDERS):
        for start in range(0, len(rows), batch):
            bits = rows[start:start + batch, order, :].reshape(-1, 512)
            out = predict(tf.convert_to_tensor(bits, dtype=tf.float32)).numpy()
            if out.shape != (len(bits), 1):
                raise ValueError(f"Unexpected output shape {out.shape}")
            scores[j, start:start + len(bits)] = out[:, 0]
        print(f"Chen official | order {j+1:2d}/24 | {order}", flush=True)
    return scores


def auc(y, p):
    # Mann-Whitney AUC with half credit for each tie.
    _, groups = np.unique(p, return_inverse=True)
    pos = np.bincount(groups, weights=y)
    neg = np.bincount(groups, weights=1-y)
    return float(np.sum(pos * (np.cumsum(neg) - 0.5 * neg)) / (np.count_nonzero(y == 1) * np.count_nonzero(y == 0)))


def summarize(name, y, scores):
    if scores.shape != (24, len(y)) or not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError(f"Invalid probabilities for {name}")
    decisions = scores >= 0.5
    accuracy = np.mean(decisions == y, axis=1)
    aucs = np.array([auc(y, p) for p in scores])
    flips = np.mean(decisions != decisions[0], axis=1)
    ranges = np.ptp(scores, axis=0)
    avg_probs = scores.mean(axis=0, dtype=np.float64)
    rows = [dict(model=name, order="".join(map(str, o)), accuracy=accuracy[i], auc=aucs[i],
                 flip_rate_vs_canonical=flips[i]) for i, o in enumerate(ORDERS)]
    summary = dict(model=name, canonical_accuracy=float(accuracy[0]), canonical_auc=float(aucs[0]),
                   mean_order_accuracy=float(accuracy.mean()), worst_accuracy=float(accuracy.min()),
                   best_accuracy=float(accuracy.max()), mean_order_auc=float(aucs.mean()),
                   worst_auc=float(aucs.min()), best_auc=float(aucs.max()), auc_range=float(np.ptp(aucs)),
                   canonical_minus_worst_auc=float(aucs[0]-aucs.min()),
                   mean_flip_including_identity=float(flips.mean()), mean_flip_nonidentity=float(flips[1:].mean()),
                   max_flip_rate=float(flips.max()), fraction_with_any_flip=float(np.any(decisions != decisions[0], axis=0).mean()),
                   mean_probability_range=float(ranges.mean()), p95_probability_range=float(np.quantile(ranges, .95)),
                   permutation_average_auc=auc(y, avg_probs),
                   permutation_average_accuracy=float(np.mean((avg_probs >= .5) == y)))
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=32768, help="even number of balanced test groups")
    parser.add_argument("--seed", type=int, default=20261201, help="held-out data seed")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--repo", type=Path, help="local ND_mc root, for offline operation")
    parser.add_argument("--out", type=Path, help="new result ZIP (default: results/chen_n..._seed....zip)")
    args = parser.parse_args()
    if args.groups < 2 or args.groups % 2 or args.threads < 1 or args.batch_size < 1 or args.seed < 0:
        parser.error("Use an even --groups >= 2, positive --threads and --batch-size, and nonnegative --seed.")
    out = args.out or Path("results") / f"chen_n{args.groups}_seed{args.seed}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        parser.error(f"{out} exists. Choose a new --out if you want to run again.")
    import keras
    import tensorflow as tf
    from threadpoolctl import threadpool_limits

    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    root = get_assets(args.repo)
    h5path = root / "deep_present/saved_model/6_4_mc_distinguisher.h5"
    model = keras.models.load_model(h5path, compile=False)
    if model.input_shape != (None, 512) or model.output_shape != (None, 1):
        raise ValueError("Released model does not have the expected shapes")
    refs = json.loads((HERE / "weights/provenance.json").read_text())
    for seed in SEEDS:
        if digest(HERE / f"weights/invariant_{seed}.npz") != refs[str(seed)]["npz_sha256"]:
            raise ValueError(f"Invalid invariant weights: {seed}")
    print(f"Generating {args.groups:,} held-out groups using the official generator ...", flush=True)
    rows, y = generate_test(root, args.groups, args.seed)
    summaries, order_rows = [], []
    with tempfile.TemporaryDirectory(dir=out.parent) as temp, threadpool_limits(limits=args.threads, user_api="blas"):
        stage = Path(temp)
        np.savez_compressed(stage / "heldout_bits.npz", X_packed=np.packbits(rows, axis=2, bitorder="big"), y=y)
        for name in ["chen_official", *(f"invariant_{s}" for s in SEEDS)]:
            if name == "chen_official":
                scores = official_scores(rows, model, tf, args.batch_size)
            else:
                print(f"Scoring {name} ...", flush=True)
                with np.load(HERE / f"weights/{name}.npz", allow_pickle=False) as archive:
                    scores = invariant_scores(rows, dict(archive), args.batch_size)
            rec, order_rec = summarize(name, y, scores)
            summaries.append(rec)
            order_rows.extend(order_rec)
            np.savez_compressed(stage / f"scores_{name}.npz", probs=scores, orders=np.array(ORDERS, dtype=np.uint8), y=y)
            print(f"{name}: accuracy={rec['canonical_accuracy']:.5f}  AUC={rec['canonical_auc']:.5f}"
                  f"  mean flip (23)={rec['mean_flip_nonidentity']:.5f}", flush=True)
        with (stage / "per_order.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=order_rows[0])
            writer.writeheader()
            writer.writerows(order_rows)
        provenance = dict(commit=REV, official_file_hashes=ASSETS, invariant_weights=refs, groups=args.groups,
                          positive_groups=int(y.sum()), pairs_per_group=4, rounds=6, difference_hex="0x9",
                          generator="make_dataset_with_group_size; module-local urandom supplied by PCG64.bytes",
                          dataset_seed=args.seed, generator_chunk_groups=DATA_CHUNK, batch_size=args.batch_size,
                          threads=args.threads, python=platform.python_version(), numpy=np.__version__,
                          tensorflow=tf.__version__, keras=keras.__version__, host_byteorder=sys.byteorder,
                          test_bits_sha256=hashlib.sha256(memoryview(rows)).hexdigest(),
                          labels_sha256=hashlib.sha256(y).hexdigest(), audit_script_sha256=digest(Path(__file__)))
        payload = dict(provenance=provenance, summary=summaries, paper_reference_accuracy=PAPER_ACCURACY,
                       official_accuracy_minus_reference=summaries[0]["canonical_accuracy"] - PAPER_ACCURACY,
                       labels="one label per group; predictions use probability >= 0.5",
                       comparison="Identical test groups; released CNN and archived controls have different training histories.")
        (stage / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        result = stage / "return_results.zip"
        files = sorted(stage.iterdir())
        with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.name)
        os.link(result, out)
    print(f"Return this file: {out.resolve()}")


if __name__ == "__main__":
    main()
