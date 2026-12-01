"""Train K substitute codebooks on the PUBLIC corpus only (input of attack E5).

    python -m security.kpa.proxies --work W --g 8 --a 50 [--K 4]
"""
import argparse
from pathlib import Path

import numpy as np


def main(argv=None):
    from sklearn.cluster import KMeans
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True)
    ap.add_argument("--g", type=int, required=True)
    ap.add_argument("--a", type=int, required=True)
    ap.add_argument("--K", type=int, default=4)
    args = ap.parse_args(argv)
    path = Path(args.work) / "public" / "proxy_codebooks.npz"
    if path.exists():
        raise SystemExit("refusing to overwrite an existing proxy cache")
    x = np.load(Path(args.work) / "public" / "train_vectors.npy").astype(np.float32)
    h = x.shape[1] // (2 * args.g)
    c = np.empty((args.K, args.g, 2, args.a, h), dtype=np.float32)
    for k in range(args.K):
        for u in range(args.g):
            for s in range(2):
                z = x[:, (2 * u + s) * h:(2 * u + s + 1) * h]
                c[k, u, s] = KMeans(n_clusters=args.a, n_init=1, max_iter=40,
                                    random_state=1000 + 100 * k + 2 * u + s).fit(z).cluster_centers_
        print("proxy_complete", k, flush=True)
    np.savez_compressed(path, centers=c, seeds=np.arange(args.K) * 100 + 1000)


if __name__ == "__main__":
    main()
