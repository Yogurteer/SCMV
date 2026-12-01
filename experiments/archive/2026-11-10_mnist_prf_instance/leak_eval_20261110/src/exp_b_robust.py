"""Experiment B - robustness: repeat the GW alignment over independent target/reference draws.

A single 300-node draw is a small sample, so every claim is repeated over R independent
draws of (300 target ids, 300 public reference images), and the combined-view weights
are probed on a grid.  Only leakage-derived similarities are used by the attack.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from leak_common import FIG, G, N, OUT, RAW, REF, REPO, RES, SEED, log, write_json
from exp_b_attack import build_view
from exp_b_gw import gw_assign


def target_block_similarities(L, V, C, targets):
    m = len(targets)
    S_lab = np.zeros((m, m), dtype=np.float64)
    for u in range(G):
        lab = L[targets, u]
        S_lab += ((lab[:, None] == lab[None, :]) & (lab[:, None] >= 0)).astype(np.float64)
    np.fill_diagonal(S_lab, 0.0)

    def cos_block(X):
        Xt = X[targets]
        nrm = np.sqrt(np.asarray(Xt.multiply(Xt).sum(axis=1)).ravel())
        M = np.asarray((Xt @ Xt.T).todense(), dtype=np.float64)
        d = np.outer(nrm, nrm)
        M = np.divide(M, d, out=np.zeros_like(M), where=d > 0)
        np.fill_diagonal(M, 0.0)
        return M

    S_v = cos_block(V) if V.shape[1] > 1 else np.zeros((m, m))
    S_c = cos_block(C) if C.shape[1] > 1 else np.zeros((m, m))

    def n01(M):
        x = M.max()
        return M / x if x > 0 else M
    return S_lab, S_v, S_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--ts", default="100,200,1000")
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    Ts = [int(x) for x in args.ts.split(",")]
    raw_dir = Path(args.raw_dir)

    data = np.load(REPO / "inputs/mnist_original.npz")
    train_images = np.load(REPO / "public/train_images.npy")
    train_vectors = np.load(REPO / "public/train_vectors.npy")
    train_src = np.load(REPO / "public/train_source_ids.npy")
    ref_pool_labels = data["y_train"][train_src].astype(np.int64)
    db_images = np.load(REPO / "inputs/db_images.npy", mmap_mode="r")
    db_labels = np.load(REPO / "inputs/db_provenance.npz")["label"].astype(np.int64)

    log("building leakage views (attacker side) ...")
    views = {}
    label_index = {}
    for T in Ts:
        views[T] = build_view(T, raw_dir, label_index)
        log(f"  T={T}: label matrix / vote / candidate views ready")

    rows = []
    rng = np.random.default_rng(SEED + 7)
    t0 = time.perf_counter()
    for rep in range(args.reps):
        targets = np.sort(rng.choice(N, size=args.n, replace=False))
        ref_idx = np.sort(rng.choice(len(train_images), size=args.n, replace=False))
        ref_vectors = train_vectors[ref_idx]
        Cref = 1.0 - ref_vectors @ ref_vectors.T
        np.fill_diagonal(Cref, 0.0)
        ref_labels = ref_pool_labels[ref_idx]
        true_labels = db_labels[targets]
        for T in Ts:
            L, V, C, _, _ = views[T]
            S_lab, S_v, S_c = target_block_similarities(L, V, C, targets)
            mx_l, mx_v, mx_c = max(S_lab.max(), 1e-12), max(S_v.max(), 1e-12), max(S_c.max(), 1e-12)
            configs = {
                "opened_labels": S_lab,
                "candidate_votes": S_v,
                "candidate_membership": S_c,
                "combined_0.5/0.3/0.2": 0.5 * S_lab / mx_l + 0.3 * S_v / mx_v + 0.2 * S_c / mx_c,
            }
            for name, S in configs.items():
                assign, info = gw_assign(S, Cref)
                pred = ref_labels[assign]
                acc = float(np.mean(pred == true_labels))
                ssim = float(np.mean([
                    structural_similarity(db_images[targets[i]].astype(np.float64) / 255.0,
                                          train_images[ref_idx[assign[i]]].astype(np.float64) / 255.0,
                                          data_range=1.0) for i in range(len(targets))]))
                rows.append(dict(rep=rep, T=T, view=name, class_acc=acc, ssim=ssim, gw_status=info["status"]))
        log(f"rep {rep} done ({time.perf_counter()-t0:.0f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(RES / f"reconstruction_robustness_raw_{args.tag}.csv", index=False)
    agg = df.groupby(["T", "view"]).agg(
        class_acc_mean=("class_acc", "mean"), class_acc_std=("class_acc", "std"),
        class_acc_min=("class_acc", "min"), class_acc_max=("class_acc", "max"),
        ssim_mean=("ssim", "mean"), ssim_std=("ssim", "std")).reset_index()
    agg.to_csv(RES / f"reconstruction_robustness_{args.tag}.csv", index=False)
    print(agg.to_string(index=False), flush=True)

    # ---- weight sensitivity on the combined view (T = last, rep 0) --------------
    targets = np.sort(rng.choice(N, size=args.n, replace=False))
    ref_idx = np.sort(rng.choice(len(train_images), size=args.n, replace=False))
    Cref = 1.0 - train_vectors[ref_idx] @ train_vectors[ref_idx].T
    np.fill_diagonal(Cref, 0.0)
    ref_labels = ref_pool_labels[ref_idx]
    true_labels = db_labels[targets]
    T = Ts[-1]
    L, V, C, _, _ = views[T]
    S_lab, S_v, S_c = target_block_similarities(L, V, C, targets)
    S_lab, S_v, S_c = S_lab / max(S_lab.max(), 1e-12), S_v / max(S_v.max(), 1e-12), S_c / max(S_c.max(), 1e-12)
    grid = []
    for wl in [0.2, 0.4, 0.5, 0.6, 0.8]:
        for wv, wc in [(0.1, 0.1), (0.2, 0.2), (0.3, 0.2), (0.2, 0.4)]:
            s = wl + wv + wc
            if s > 1.0001:
                continue
            S = wl * S_lab + wv * S_v + wc * S_c
            assign, info = gw_assign(S, Cref)
            acc = float(np.mean(ref_labels[assign] == true_labels))
            grid.append(dict(w_label=wl, w_votes=wv, w_cands=wc, w_sum=s, class_acc=acc))
    gdf = pd.DataFrame(grid).sort_values("class_acc", ascending=False)
    gdf.to_csv(RES / f"gw_weight_sensitivity_{args.tag}.csv", index=False)
    print(gdf.to_string(index=False), flush=True)

    write_json(RES / f"robustness_summary_{args.tag}.json",
               dict(reps=args.reps, n_targets=args.n, Ts=Ts,
                    aggregated=agg.to_dict(orient="records"),
                    weight_grid=gdf.to_dict(orient="records"),
                    note="clean repeated draws; weights other than 0.5/0.3/0.2 were never used for the main table"))
    log("robustness done")


if __name__ == "__main__":
    main()
