"""Experiment B - step 2b: Gromov-Wasserstein alignment to a disjoint public MNIST library.

The attacker never sees any (ID, plaintext) pair.  It has, per target ID, only the
leakage-derived similarity structure.  GW aligns that structure to the *true* cosine
geometry of a public reference library (labels of the reference library are public
knowledge).  The matched public image is the claimed approximate reconstruction.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from leak_common import FIG, OUT, REF, REPO, RES, SEED, VIEWS, log, write_json

import ot

VIEW_KEYS = {
    "opened_labels": "S_opened_labels",
    "candidate_votes": "S_candidate_votes",
    "candidate_membership": "S_candidate_membership",
    "combined": "S_combined",
}


def gw_assign(S, Cref, seed=0):
    """Return (assignment, info) maximising GW agreement between target and ref geometry."""
    m = S.shape[0]
    r = Cref.shape[0]
    if not np.isfinite(S).all():
        S = np.nan_to_num(S)
    mx = float(S.max())
    if mx <= 0:
        return np.zeros(m, dtype=np.int64), dict(status="degenerate_uniform", gw_dist=float("nan"),
                                                 n_iter=0, seconds=0.0)
    Ct = 1.0 - S / mx
    Ct = np.asarray(Ct, dtype=np.float64)
    Ct = Ct / max(Ct.mean(), 1e-12)
    Cr = np.asarray(Cref, dtype=np.float64) / max(np.mean(Cref), 1e-12)
    p = np.ones(m) / m
    q = np.ones(r) / r
    t0 = time.perf_counter()
    try:
        G, logd = ot.gromov.gromov_wasserstein(
            Ct, Cr, p, q, loss_fun="square_loss", log=True, max_iter=200, tol_rel=1e-9,
            tol_abs=1e-9, G0=None, verbose=False,
        )
        info = dict(status="ok", gw_dist=float(logd.get("gw_dist", np.nan)),
                    n_iter=int(len(logd.get("loss", []) or [])), seconds=time.perf_counter() - t0)
    except Exception as e:  # pragma: no cover
        info = dict(status=f"error:{type(e).__name__}", gw_dist=float("nan"), n_iter=0,
                    seconds=time.perf_counter() - t0)
        G = np.ones((m, r)) / (m * r)
    return G.argmax(axis=1).astype(np.int64), info


def evaluate(assign, targets, true_labels, db_images, ref_images, ref_labels):
    pred = ref_labels[assign]
    acc = float(np.mean(pred == true_labels))
    ssim = np.array([structural_similarity(db_images[targets[i]].astype(np.float64) / 255.0,
                                           ref_images[assign[i]].astype(np.float64) / 255.0,
                                           data_range=1.0)
                     for i in range(len(targets))])
    return acc, float(ssim.mean()), float(ssim.std()), pred, ssim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--ts", default="0,100,200,1000")
    ap.add_argument("--n-refs", type=int, default=300)
    ap.add_argument("--n-random-perm", type=int, default=20)
    args = ap.parse_args()
    Ts = [int(x) for x in args.ts.split(",")]

    data = np.load(REPO / "inputs/mnist_original.npz")
    train_images = np.load(REPO / "public/train_images.npy")
    train_vectors = np.load(REPO / "public/train_vectors.npy")
    train_src = np.load(REPO / "public/train_source_ids.npy")
    ref_pool_labels = data["y_train"][train_src].astype(np.int64)
    rng = np.random.default_rng(SEED + 2)
    ref_idx = np.sort(rng.choice(len(train_images), size=args.n_refs, replace=False))
    ref_images = train_images[ref_idx]
    ref_vectors = train_vectors[ref_idx]
    ref_labels = ref_pool_labels[ref_idx]
    # The reference library is disjoint from every DB source image by construction.
    db_prov = np.load(REPO / "inputs/db_provenance.npz")
    assert len(np.intersect1d(train_src[ref_idx], db_prov["source_train_id"])) == 0
    log(f"public reference subset: {len(ref_idx)} images, disjoint from DB sources; "
        f"class counts {np.bincount(ref_labels, minlength=10).tolist()}")
    np.savez(REF / f"gw_reference_{args.tag}.npz", ref_idx=ref_idx, ref_labels=ref_labels)

    db_images = np.load(REPO / "inputs/db_images.npy", mmap_mode="r")
    Cref = 1.0 - ref_vectors @ ref_vectors.T
    np.fill_diagonal(Cref, 0.0)

    # oracle ceiling of this reference pool (evaluation-side only)
    t0 = time.perf_counter()
    oracle_ssim = np.zeros(len(ref_idx))
    rows = []
    metrics = []
    target_blocks = {}
    for T in Ts:
        z = np.load(VIEWS / f"attack_T{T}_{args.tag}.npz")
        targets = z["targets"]
        true_labels = z["true_labels"].astype(np.int64)
        target_blocks[T] = dict(targets=targets, true_labels=true_labels, z=z)
        for vname, key in VIEW_KEYS.items():
            if T == 0 and vname != "combined":
                continue
            S = z[key].astype(np.float64)
            assign, info = gw_assign(S, Cref)
            acc, ssim_m, ssim_s, pred, ssim_vec = evaluate(assign, targets, true_labels,
                                                           db_images, ref_images, ref_labels)
            metrics.append(dict(T=T, view=vname, method="gw", class_acc=acc, ssim_mean=ssim_m,
                                ssim_std=ssim_s, gw_dist=info["gw_dist"], gw_status=info["status"],
                                gw_seconds=info["seconds"]))
            rows.append((T, vname, assign, pred, ssim_vec, info))
            log(f"T={T:>4} {vname:<21} GW acc={acc:.4f} SSIM={ssim_m:.4f} ({info['status']}, "
                f"{info['seconds']:.1f}s)")

    # ---------- baselines (same targets, same public pool) -----------------------
    T_eval = Ts[-1]
    targets = target_blocks[T_eval]["targets"]
    true_labels = target_blocks[T_eval]["true_labels"]
    prior = np.bincount(ref_labels, minlength=10).argmax()
    prior_acc = float(np.mean(true_labels == prior))
    metrics.append(dict(T=T_eval, view="none", method="class_prior", class_acc=prior_acc,
                        ssim_mean=float("nan"), ssim_std=float("nan"), gw_dist=float("nan"),
                        gw_status="analytic", gw_seconds=0.0))
    rand_accs, rand_ssims = [], []
    for _ in range(args.n_random_perm):
        a = rng.permutation(len(ref_idx))[:len(targets)]
        acc, sm, ss, _, _ = evaluate(a, targets, true_labels, db_images, ref_images, ref_labels)
        rand_accs.append(acc)
        rand_ssims.append(sm)
    metrics.append(dict(T=T_eval, view="none", method="random_assignment",
                        class_acc=float(np.mean(rand_accs)), ssim_mean=float(np.mean(rand_ssims)),
                        ssim_std=float(np.std(rand_ssims)), gw_dist=float("nan"),
                        gw_status=f"{args.n_random_perm} random bijections", gw_seconds=0.0))
    log(f"baselines: prior acc={prior_acc:.4f}, random acc={np.mean(rand_accs):.4f} "
        f"SSIM={np.mean(rand_ssims):.4f}")

    # shuffled-ID control: keep the GW assignment, evaluate against a random relabelling
    shuf_accs = []
    for row in rows:
        T, vname, assign, pred, ssim_vec, info = row
        for _ in range(args.n_random_perm):
            perm = rng.permutation(len(targets))
            shuf_accs.append(float(np.mean(pred == true_labels[perm])))
    metrics.append(dict(T=T_eval, view="all", method="shuffled_id_control",
                        class_acc=float(np.mean(shuf_accs)), ssim_mean=float("nan"),
                        ssim_std=float("nan"), gw_dist=float("nan"),
                        gw_status="per-view GW assignments vs random relabelling", gw_seconds=0.0))

    # shuffled-graph control: destroy the node-level structure of the strongest view
    z = target_blocks[T_eval]["z"]
    S = z["S_combined"].astype(np.float64)
    iu = np.triu_indices(len(S), 1)
    vals = S[iu]
    g_accs, g_ssims = [], []
    for _ in range(5):
        perm = rng.permutation(len(vals))
        S2 = np.zeros_like(S)
        S2[iu] = vals[perm]
        S2 = S2 + S2.T
        assign, info = gw_assign(S2, Cref)
        acc, sm, ss, _, _ = evaluate(assign, targets, true_labels, db_images, ref_images, ref_labels)
        g_accs.append(acc)
        g_ssims.append(sm)
    metrics.append(dict(T=T_eval, view="combined", method="shuffled_graph_control",
                        class_acc=float(np.mean(g_accs)), ssim_mean=float(np.mean(g_ssims)),
                        ssim_std=float(np.std(g_ssims)), gw_dist=float("nan"), gw_status="5 value permutations",
                        gw_seconds=0.0))
    log(f"controls: shuffled-ID acc={np.mean(shuf_accs):.4f}, shuffled-graph acc={np.mean(g_accs):.4f}")

    # oracle ceiling of the reference pool
    for i, tid in enumerate(targets):
        vals = np.array([structural_similarity(db_images[tid].astype(np.float64) / 255.0,
                                               ref_images[j].astype(np.float64) / 255.0, data_range=1.0)
                         for j in range(len(ref_idx))])
        oracle_ssim[i] = vals.max()
    log(f"oracle SSIM ceiling of this 300-image pool: {oracle_ssim.mean():.4f} "
        f"({time.perf_counter()-t0:.0f}s)")

    df = pd.DataFrame(metrics)
    df["oracle_ssim_pool"] = float(oracle_ssim.mean())
    df.to_csv(RES / "reconstruction_metrics.csv", index=False)
    print(df.to_string(index=False), flush=True)

    # ---------- figures ---------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    cov = pd.read_csv(RES / "leakage_coverage.csv")
    rec = pd.read_csv(RES / "neighbor_recall.csv")
    for vname in ["opened_labels", "candidate_votes", "candidate_membership", "combined"]:
        sub = df[(df.method == "gw") & (df.view == vname)].sort_values("T")
        sub = sub[sub["T"] > 0]
        if len(sub):
            axes[0].plot(sub["T"], sub.class_acc, "o-", label=vname)
            axes[1].plot(sub["T"], sub.ssim_mean, "o-", label=vname)
        sr = rec[rec.view == vname].sort_values("T")
        sr = sr[sr["T"] > 0]
        if len(sr):
            axes[2].plot(sr["T"], sr.recall_at_10, "o-", label=vname)
    axes[0].axhline(prior_acc, ls=":", c="k", label="class prior")
    axes[0].axhline(np.mean(rand_accs), ls="--", c="grey", label="random match")
    axes[0].set_ylabel("digit-class recovery accuracy")
    axes[1].axhline(np.mean(rand_ssims), ls="--", c="grey", label="random match")
    axes[1].set_ylabel("SSIM (matched public image vs true image)")
    axes[2].set_ylabel("neighbour Recall@10 (vs exact plaintext top-10)")
    for ax, t in zip(axes, ["(a) class recovery via GW", "(b) image similarity", "(c) geometry recovery"]):
        ax.set_xlabel("queries T")
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Experiment B: leakage-only attack, T = 100/200/1000 (T=0 is the no-leakage baseline)", fontsize=11)
    fig.savefig(FIG / "experiment_b_curves.png", dpi=200)
    plt.close(fig)

    # reconstruction grid for the primary configuration
    best_T = 1000
    z = target_blocks[best_T]["z"]
    S = z["S_combined"].astype(np.float64)
    assign, info = gw_assign(S, Cref)
    acc, ssim_m, _, pred, _ = evaluate(assign, targets, true_labels, db_images, ref_images, ref_labels)
    n_show = min(16, len(targets))
    fig, axes = plt.subplots(n_show, 3, figsize=(5.6, 1.12 * n_show), constrained_layout=True)
    col_titles = ["true image (eval only)", "GW-matched public image", "random public image"]
    for r in range(n_show):
        tid = int(targets[r])
        tlab = int(true_labels[r])
        rid = int(rng.integers(0, len(ref_idx)))
        cells = [
            (np.asarray(db_images[tid]), f"id {tid} · true {tlab}"),
            (ref_images[assign[r]], f"GW label {int(pred[r])}"),
            (ref_images[rid], f"random label {int(ref_labels[rid])}"),
        ]
        for c, (img, cap) in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(cap, fontsize=7, labelpad=2)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8)
    fig.suptitle(f"Experiment B, T={best_T}, combined view: class acc={acc:.3f}, SSIM={ssim_m:.3f}\n"
                 "the matched public image is a near-duplicate from a public library, not a pixel decryption",
                 fontsize=9)
    fig.savefig(FIG / "reconstruction_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    log("figures written")

    write_json(RES / f"reconstruction_summary_{args.tag}.json", dict(
        n_refs=int(args.n_refs), Ts=Ts, ref_disjoint_from_db=True,
        oracle_ssim_pool=float(oracle_ssim.mean()),
        metrics=metrics,
        note="Matched images are near-duplicates drawn from a public library; they are not decrypted pixels."))


if __name__ == "__main__":
    main()
