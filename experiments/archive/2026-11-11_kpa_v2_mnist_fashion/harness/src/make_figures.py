"""Figures for the KPA v2 report (both instances)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from instances import load_instance, log

COL = {"E0": "C7", "E1": "C2", "E2": "C1", "E3": "C0", "E4": "C3"}
LBL = {"E0": "E0 static ciphertext KPA", "E1": "E1 leakage only",
       "E2": "E2 KPA + candidates", "E3": "E3 KPA + opened postings",
       "E4": "E4 public-corpus matching"}
MAIN_SRC = {"E2": "frozen_knn", "E3": "frozen_knn", "E4": "public_label"}


def load_tables(inst):
    w = inst["w"]
    ms = pd.read_csv(w / "results" / "metric_summary.csv")
    pg = pd.read_csv(w / "results" / "attack_gain_paired.csv")
    cov = pd.read_csv(w / "results" / "leakage_coverage.csv")
    e1 = pd.read_csv(w / "results" / "e1_neighbors.csv") if (w / "results" / "e1_neighbors.csv").exists() else None
    return ms, pg, cov, e1


def rho_of(s):
    return s.str.extract(r"rho([0-9.]+)")[0].astype(float) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="mnist,fashion")
    args = ap.parse_args()
    insts = {n: load_instance(n) for n in args.instances.split(",")}
    figdir = Path("/home/zzp/code/cx_scmv_kpa_v2_20261111/figures")
    figdir.mkdir(parents=True, exist_ok=True)

    # ---------- fig 1: accuracy vs T (rho = 1%) --------------------------------------
    fig, axes = plt.subplots(1, len(insts), figsize=(6.3 * len(insts), 4.3), squeeze=False)
    for ax, (name, inst) in zip(axes[0], insts.items()):
        ms, pg, cov, e1 = load_tables(inst)
        d = pg[(pg.label_source == "frozen_knn") | (pg.label_source == "public_label")]
        d = d[rho_of(d.anchor_set) == 1.0]
        for grp in ["E2", "E3", "E4"]:
            q = d[d.group == grp].groupby("T").agg(m=("acc", "mean"), s=("acc", "std")).reset_index()
            if q.empty:
                continue
            ax.errorbar(q["T"], q.m * 100, yerr=q.s * 100, fmt="o-", capsize=3, color=COL[grp],
                        label=LBL[grp])
        e0 = ms[(ms.group == "E0") & (ms.method == "anchor_mean_prior")].acc.mean()
        ax.axhline(e0 * 100, ls=":", c=COL["E0"], label="E0 anchor-mean prior")
        if e1 is not None:
            q = e1.groupby("T").recall10.mean().reset_index()
            ax.plot(q["T"], q.recall10 * 100, "s--", color=COL["E1"], label=LBL["E1"] + " (Recall@10)")
        ax.set_xscale("symlog", linthresh=5)
        ticks = [t for t in inst["T_grid"] if t > 0]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("queries T (same key version)")
        ax.set_ylabel("% (class accuracy, or Recall@10 for E1)")
        ax.set_title(f"{inst['dataset']}  (rho=1%, {inst['n_targets']} targets)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
        ax.set_ylim(0, 100)
    fig.suptitle("KPA v2: recovery vs query budget (strict labels = attacker-recognised)", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "accuracy_vs_T.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------- fig 2: accuracy vs rho (T = max) --------------------------------------
    fig, axes = plt.subplots(1, len(insts), figsize=(6.0 * len(insts), 4.0), squeeze=False)
    for ax, (name, inst) in zip(axes[0], insts.items()):
        ms, pg, cov, e1 = load_tables(inst)
        Tm = max(inst["T_grid"])
        d = pg[((pg.label_source == "frozen_knn") | (pg.label_source == "public_label")) & (pg["T"] == Tm)]
        d = d.assign(rho=rho_of(d.anchor_set))
        for grp in ["E2", "E3", "E4"]:
            q = d[d.group == grp].groupby("rho").acc.mean().reset_index()
            if q.empty:
                continue
            ax.plot(q.rho, q.acc * 100, "o-", color=COL[grp], label=LBL[grp])
        ax.set_xscale("log")
        ax.set_xlabel("anchor rate rho (% of N)")
        ax.set_ylabel("class recovery accuracy (%)")
        ax.set_title(f"{inst['dataset']}, T={Tm}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 100)
    fig.suptitle("KPA v2: recovery vs known-plaintext rate", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "accuracy_vs_rho.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------- fig 3: leakage coverage ----------------------------------------------
    fig, axes = plt.subplots(1, len(insts), figsize=(6.0 * len(insts), 4.0), squeeze=False)
    for ax, (name, inst) in zip(axes[0], insts.items()):
        ms, pg, cov, e1 = load_tables(inst)
        d = cov.groupby("T").mean(numeric_only=True).reset_index()
        ax.plot(d["T"], 100 * d.opened_label_ratio, "o-", label="opened anonymous tables")
        ax.plot(d["T"], 100 * d.revealed_record_segment_ratio, "s-", label="record-segment relations")
        ax.plot(d["T"], 100 * d.fully_exposed_id_ratio, "^-", label="IDs with all 8 segments")
        ax.set_xscale("symlog", linthresh=5)
        ticks = [t for t in inst["T_grid"] if t > 0]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("queries T")
        ax.set_ylabel("% of the index")
        ax.set_title(inst["dataset"], fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_ylim(0, 105)
    fig.suptitle("Index leakage coverage vs query budget", fontsize=11)
    fig.tight_layout()
    fig.savefig(figdir / "leakage_coverage_vs_T.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------- fig 4: recovery comparison (rho=1%, T=max) --------------------------
    labels, accs, errs, ssims = [], [], [], []
    for name, inst in insts.items():
        ms, pg, cov, e1 = load_tables(inst)
        Tm = max(inst["T_grid"])
        for method in ["anchor_mean_prior", "ciphertext_knn", "ciphertext_ridge"]:
            q = ms[(ms.group == "E0") & (ms.method == method)]
            labels.append(f"{inst['dataset']}\n{method.replace('_', ' ')}")
            accs.append(q.acc.mean() * 100)
            errs.append(q.acc.std() * 100)
            ssims.append(q.ssim.mean())
        for grp in ["E2", "E3", "E4"]:
            q = pg[(pg.group == grp) & (pg["T"] == Tm) & (pg.anchor_set == "rho0.01_draw0")
                   & (pg.label_source == MAIN_SRC[grp])]
            labels.append(f"{inst['dataset']}\n{grp} {pg[pg.group == grp].method.iloc[0].replace('_', ' ')}")
            accs.append(float(q.acc.mean()) * 100 if len(q) else np.nan)
            errs.append(float(q.acc.std()) * 100 if len(q) else 0.0)
            ssims.append(float(q.ssim.mean()) if len(q) else np.nan)
    x = np.arange(len(labels))
    colors = ["C7"] * 3 + ["C1", "C0", "C3"]
    colors = colors * len(insts)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0))
    axes[0].bar(x, accs, yerr=errs, capsize=3, color=colors)
    axes[0].set_ylabel("class accuracy (%)")
    axes[0].set_title("Class recovery at rho=1%, T=max (E0 is T-independent)", fontsize=10)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(x, ssims, color=colors)
    axes[1].set_ylabel("SSIM")
    axes[1].set_title("Image similarity of the reconstruction", fontsize=10)
    axes[1].grid(alpha=0.3, axis="y")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(figdir / "recovery_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------- fig 5: reconstruction grids ------------------------------------------
    for name, inst in insts.items():
        Tm = max(inst["T_grid"])
        gdir = inst["w"] / "results" / "grid" / name
        seed = inst["traces"][0]
        f_e0 = gdir / "e0" / f"rho0.01_draw0.npz"
        f_T = gdir / f"trace_{seed}" / f"rho0.01_draw0_T{Tm}.npz"
        if not (f_e0.exists() and f_T.exists()):
            log(f"grid missing for {name}")
            continue
        z0, zT = np.load(f_e0), np.load(f_T)
        cols = [("truth (eval only)", zT["truth_images"]),
                ("E0 ridge (static ciphertext)", z0["E0:ciphertext_ridge"]),
                ("E2 candidates", zT["E2:candidate_cooccurrence"]),
                ("E3 opened postings", zT["E3:opened_postings"]),
                ("E4 public corpus", zT["E4:public_corpus_match"])]
        n = min(12, len(cols[0][1]))
        fig, axes = plt.subplots(n, len(cols), figsize=(1.6 * len(cols), 1.55 * n), constrained_layout=True)
        for r in range(n):
            for c, (title, imgs) in enumerate(cols):
                ax = axes[r, c]
                ax.imshow(imgs[r], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                if r == 0:
                    ax.set_title(title, fontsize=7)
        fig.suptitle(f"{inst['dataset']}: fixed targets (rho=1%, T={Tm})", fontsize=9)
        fig.savefig(figdir / f"reconstruction_grid_{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    log("figures written")


if __name__ == "__main__":
    main()
