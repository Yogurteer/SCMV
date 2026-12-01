"""Synthetic clustered unit vectors for smoke tests and latency benchmarks.

Same family as the scheme doc §8.1 synthetic data: C cluster centers ~ N(0, I) normalised,
points = center + sigma * N(0, I) per coordinate, then L2-normalised. The public
training corpus, the private database and the queries are independent draws.
Recall on this data says nothing about real embeddings (see docs/06_待完成工作.md).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def draw(rng, centers, count, sigma):
    labels = rng.integers(0, len(centers), size=count)
    x = centers[labels] + sigma * rng.standard_normal((count, centers.shape[1]))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32), labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--clusters", type=int, default=2000)
    ap.add_argument("--sigma", type=float, default=0.012)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    centers = rng.standard_normal((args.clusters, args.d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, count in (("train", args.train), ("db", args.N), ("queries", args.queries)):
        x, y = draw(rng, centers, count, args.sigma)
        np.save(out / f"{name}.npy", x)
        np.save(out / f"{name}_labels.npy", y.astype(np.int32))
    (out / "README.json").write_text(json.dumps(vars(args), indent=2))
    print(f"wrote {out}: train={args.train} db={args.N} queries={args.queries} d={args.d}")


if __name__ == "__main__":
    main()
