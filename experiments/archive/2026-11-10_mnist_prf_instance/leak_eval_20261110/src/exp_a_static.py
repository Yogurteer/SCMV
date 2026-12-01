"""Experiment A: static-ciphertext category leakage test for SCMV-PRF v1.1 (MNIST instance).

Attacker has only the encrypted storage snapshot `server/Phat.npy` (no query log).
Rows [0,800) are private-centroid rows and are NOT image samples; data rows are
[800, 100800) corresponding to DB ids 0..99999.

Pipeline per arm (plaintext / ciphertext / random control):
  sample 5,000 data rows -> represent -> PCA(50) -> UMAP(2)  and  KMeans(10)
  true digit labels are used ONLY at evaluation time (ARI/NMI/CV accuracy).
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import umap

P = 2147483647
SEED = 20261110
N_SAMPLE = 5000
N_PCS = 50
ROOT = Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110")
OUT = Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110/leak_eval_20261110")
FIG = OUT / "figures"
RES = OUT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def field_to_centered(v):
    """Fixed numeric representation of F_p elements: symmetric range, scaled to [-1,1]."""
    v = np.asarray(v, dtype=np.int64)
    c = np.where(v > P // 2, v - P, v)
    return c.astype(np.float64) * (2.0 / (P - 1))


def run_pipeline(x, labels, name, rng):
    t0 = time.perf_counter()
    x = np.ascontiguousarray(x, dtype=np.float64)
    pca = PCA(n_components=N_PCS, svd_solver="randomized", random_state=SEED)
    z = pca.fit_transform(x)
    evr = pca.explained_variance_ratio_
    log(f"[{name}] PCA50 done in {time.perf_counter()-t0:.1f}s; EVR50={evr.sum():.4f}")

    t = time.perf_counter()
    emb = umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, metric="euclidean",
        random_state=SEED, n_jobs=4,
    ).fit_transform(z)
    log(f"[{name}] UMAP done in {time.perf_counter()-t:.1f}s")

    t = time.perf_counter()
    km = KMeans(n_clusters=10, n_init=10, max_iter=300, random_state=SEED)
    cl = km.fit_predict(z)
    ari = adjusted_rand_score(labels, cl)
    nmi = normalized_mutual_info_score(labels, cl)
    log(f"[{name}] KMeans done in {time.perf_counter()-t:.1f}s; ARI={ari:.4f} NMI={nmi:.4f}")

    t = time.perf_counter()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial")
    acc = cross_val_score(lr, z, labels, cv=cv, scoring="accuracy", n_jobs=1)
    log(f"[{name}] logistic CV acc={acc.mean():.4f}+-{acc.std():.4f} ({time.perf_counter()-t:.0f}s)")

    # Univariate class information in each retained component (best-case linear probe)
    fs, ps = [], []
    for j in range(N_PCS):
        groups = [z[labels == c, j] for c in range(10)]
        f, p = stats.f_oneway(*groups)
        fs.append(float(f))
        ps.append(float(p))
    fs = np.array(fs)
    ps = np.array(ps)

    return dict(
        name=name,
        emb=emb,
        cluster=cl,
        ari=float(ari),
        nmi=float(nmi),
        logreg_cv_acc=float(acc.mean()),
        logreg_cv_acc_std=float(acc.std()),
        evr50=float(evr.sum()),
        evr_top1=float(evr[0]),
        max_pc_anova_F=float(fs.max()),
        max_pc_anova_p=float(ps.min()),
        pc_anova_F=fs.tolist(),
        pca_components=pca.components_,
        z=z,
    )


def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(100000, size=N_SAMPLE, replace=False))
    prov = np.load(ROOT / "inputs/db_provenance.npz")
    labels = prov["label"][idx].astype(np.int64)
    np.save(RES / "expA_sample_ids.npy", idx)
    log(f"sample {N_SAMPLE} data rows, label counts {np.bincount(labels, minlength=10).tolist()}")

    plain = np.load(ROOT / "inputs/db.npy", mmap_mode="r")[idx].astype(np.float64)

    phat = np.load(ROOT / "server/Phat.npy", mmap_mode="r")
    cipher_raw = np.asarray(phat[800 + idx], dtype=np.uint32)
    log(f"cipher rows loaded {cipher_raw.shape}, uniform check min={cipher_raw.min()} max={cipher_raw.max()}")
    cipher = field_to_centered(cipher_raw)

    rand = rng.integers(0, P, size=(N_SAMPLE, 1599), dtype=np.int64)
    randf = field_to_centered(rand)
    del rand

    arms = {}
    arms["plaintext"] = run_pipeline(plain, labels, "plaintext", rng)
    arms["ciphertext"] = run_pipeline(cipher, labels, "ciphertext", rng)
    arms["random_control"] = run_pipeline(randf, labels, "random_control", rng)

    # Field-element uniformity of the ciphertext rows (a necessary condition for
    # "no exploitable static structure"); exact discrete uniform on 0..p-1.
    vals = cipher_raw[:512].ravel().astype(np.float64)
    u = (vals + 0.5) / P
    ks = stats.kstest(u, "uniform")
    row_means = cipher_raw.mean(axis=1)
    row_stds = cipher_raw.std(axis=1)
    exp_mean = (P - 1) / 2.0
    exp_std = np.sqrt((P * P - 1) / 12.0)
    f_mean, p_mean = stats.f_oneway(*[row_means[labels == c] for c in range(10)])
    # plaintext row-statistic comparison (sanity: the probe can detect structure)
    plain_row_means = plain.mean(axis=1)
    f_pmean, p_pmean = stats.f_oneway(*[plain_row_means[labels == c] for c in range(10)])

    dims = {"plaintext": 784, "ciphertext": 1599, "random_control": 1599}
    rows = []
    for k, a in arms.items():
        rows.append(dict(
            arm=k,
            n_samples=N_SAMPLE,
            n_features=dims[k],
            kmeans_ari=a["ari"],
            kmeans_nmi=a["nmi"],
            logreg_cv_acc=a["logreg_cv_acc"],
            logreg_cv_acc_std=a["logreg_cv_acc_std"],
            pc50_explained_variance_ratio=a["evr50"],
            pc1_explained_variance_ratio=a["evr_top1"],
            max_pc_anova_F=a["max_pc_anova_F"],
            max_pc_anova_p=a["max_pc_anova_p"],
        ))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "static_metrics.csv", index=False)
    df.round(6).to_csv(RES / "static_metrics_rounded.csv", index=False)
    print(df.to_string(index=False), flush=True)

    pd.DataFrame({
        "arm": ["plaintext"] * N_PCS + ["ciphertext"] * N_PCS + ["random_control"] * N_PCS,
        "pc": list(range(1, N_PCS + 1)) * 3,
        "anova_F": arms["plaintext"]["pc_anova_F"] + arms["ciphertext"]["pc_anova_F"] + arms["random_control"]["pc_anova_F"],
    }).to_csv(RES / "static_pc_anova.csv", index=False)

    # UMAP comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    titles = {
        "plaintext": "(a) plaintext DB vectors (784-d)",
        "ciphertext": "(b) static ciphertext rows (1599-d)",
        "random_control": "(c) i.i.d. uniform control (1599-d)",
    }
    for ax, k in zip(axes, ["plaintext", "ciphertext", "random_control"]):
        a = arms[k]
        sc = ax.scatter(a["emb"][:, 0], a["emb"][:, 1], c=labels, cmap="tab10",
                        s=3, alpha=0.65, linewidths=0)
        ax.set_title(f"{titles[k]}\nk-means ARI={a['ari']:.3f}  NMI={a['nmi']:.3f}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, ticks=range(10))
    cb.set_label("true digit label (evaluation only)")
    fig.suptitle("Experiment A: PCA(50)+UMAP(2) of 5,000 DB rows -- plaintext vs static ciphertext vs random control",
                 fontsize=11)
    fig.savefig(FIG / "static_clusters.png", dpi=200)
    plt.close(fig)

    # explained-variance figure
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    for k in ["plaintext", "ciphertext", "random_control"]:
        x = {"plaintext": plain, "ciphertext": cipher, "random_control": randf}[k]
        pc = PCA(n_components=50, svd_solver="randomized", random_state=SEED).fit(x)
        evr = pc.explained_variance_ratio_
        ax.plot(np.arange(1, 51), np.cumsum(evr), "-" if k != "random_control" else "--",
                label=f"{k} (top50={evr.sum():.3f})")
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative explained variance ratio")
    ax.set_title("Experiment A: PCA spectrum", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(FIG / "static_explained_variance.png", dpi=200)
    plt.close(fig)

    summary = dict(
        experiment="A: static ciphertext category leakage",
        seed=SEED,
        n_samples=N_SAMPLE,
        data_rows="Phat rows 800..100799 (centroid rows 0..799 excluded)",
        ciphertext_shape=list(phat.shape),
        ciphertext_field_elements="F_p, p=2^31-1, little-endian uint32",
        representation="centered to [-(p-1)/2,(p-1)/2] then scaled by 2/(p-1) -> approx [-1,1]",
        uniformity_ks=dict(statistic=float(ks.statistic), pvalue=float(ks.pvalue), n_values=int(vals.size)),
        ciphertext_row_mean=dict(expected=exp_mean, observed=float(row_means.mean()),
                                 anova_F_vs_label=float(f_mean), p=float(p_mean)),
        ciphertext_row_std=dict(expected=float(exp_std), observed=float(row_stds.mean())),
        plaintext_row_mean_anova_F_vs_label=float(f_pmean),
        plaintext_row_mean_anova_p=float(p_pmean),
        metrics={k: {kk: vv for kk, vv in a.items()
                     if kk in ("ari", "nmi", "logreg_cv_acc", "logreg_cv_acc_std", "evr50",
                               "evr_top1", "max_pc_anova_F", "max_pc_anova_p")}
                 for k, a in arms.items()},
        notes=[
            "True labels are used only for evaluation, never for fitting the attack pipeline.",
            "Ciphertext rows are P_row*D + R_row with a per-row PRF mask; any affine/numeric statistic carries no plaintext semantics.",
            "A near-random ARI here only shows this static clustering attack found no signal; it is not a proof of non-invertibility.",
        ],
        seconds=time.perf_counter() - t_start,
    )
    (RES / "static_probe.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"Experiment A finished in {summary['seconds']:.1f}s")


if __name__ == "__main__":
    main()
