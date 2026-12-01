"""Main summary figures for experiments A/B (reads only the saved metric tables)."""
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from leak_common import FIG, RES, log

cov = pd.read_csv(RES / "leakage_coverage.csv")
rec = pd.read_csv(RES / "neighbor_recall.csv")
met = pd.read_csv(RES / "reconstruction_metrics.csv")
rob = pd.read_csv(RES / "reconstruction_robustness.csv")

Views = ["opened_labels", "candidate_votes", "candidate_membership", "combined"]
Labels = {"opened_labels": "opened lists + anonymous labels",
          "candidate_votes": "candidate + collision votes",
          "candidate_membership": "Top-300 candidates only",
          "combined": "combined"}
Colors = {"opened_labels": "C0", "candidate_votes": "C1",
          "candidate_membership": "C2", "combined": "C3"}

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

# (a) coverage
ax = axes[0, 0]
ax.plot(cov["T"], 100 * cov["opened_label_fraction"], "o-", label="anonymous tables opened")
ax.plot(cov["T"], 100 * cov["id_segment_relations_exposed"], "s-", label="ID-segment relations exposed")
ax.plot(cov["T"], 100 * cov["ids_with_all_8_segments"], "^-", label="IDs with all 8 segments observed")
ax.set_ylabel("% of the 20,000 tables / 100,000x8 relations")
ax.set_title("(a) anonymous-label coverage", fontsize=10)
ax.set_ylim(0, 105)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# (b) Recall@10
ax = axes[0, 1]
for v in Views:
    sub = rec[rec.view == v].sort_values("T")
    ax.semilogy(sub["T"].clip(lower=1), sub["recall_at_10"].clip(lower=1e-5), "o-",
                color=Colors[v], label=Labels[v])
ax.axhline(10 / 100000, ls=":", c="k", label="random top-10 (0.01%)")
ax.set_ylabel("neighbour Recall@10 (vs exact plaintext top-10)")
ax.set_title("(b) geometry recovery from leakage", fontsize=10)
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=8)

# (c) neighbour class purity
ax = axes[1, 0]
for v in Views:
    sub = rec[rec.view == v].sort_values("T")
    ax.plot(sub["T"], sub["neighbor_class_purity_at_10"], "o-", color=Colors[v], label=Labels[v])
ax.axhline(rec["class_prior_match"].iloc[0], ls=":", c="k", label="class prior")
ax.set_ylim(0, 1)
ax.set_ylabel("fraction of top-10 leak neighbours sharing the target digit")
ax.set_title("(c) semantic (class) content of the leaked neighbourhood", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# (d) GW class recovery, repeated draws (mean +- std) as grouped bars
ax = axes[1, 1]
prior = met[(met.method == "class_prior")]["class_acc"].iloc[0]
rand = met[(met.method == "random_assignment")]["class_acc"].iloc[0]
Ts = [100, 200, 1000]
width = 0.2
rob_names = {"opened_labels": "opened_labels", "candidate_votes": "candidate_votes",
             "candidate_membership": "candidate_membership", "combined": "combined_0.5/0.3/0.2"}
for k, v in enumerate(Views):
    r = rob[rob.view == rob_names[v]].set_index("T").reindex(Ts)
    xs = np.arange(len(Ts)) + (k - 1.5) * width
    ax.bar(xs, r["class_acc_mean"], width, yerr=r["class_acc_std"], capsize=3,
           color=Colors[v], label=Labels[v])
ax.axhline(prior, ls=":", c="k", label="class prior")
ax.axhline(rand, ls="--", c="grey", label="random match")
single = met[(met.method == "gw") & (met.view == "combined") & (met["T"] == 1000)]["class_acc"].iloc[0]
ax.plot([len(Ts) - 1 + 1.5 * width], [single], "*", ms=13, c="k",
        label=f"single planned draw (combined, T=1000) = {single:.2f}")
ax.set_xticks(np.arange(len(Ts)))
ax.set_xticklabels([str(t) for t in Ts])
ax.set_ylim(0, 0.55)
ax.set_ylabel("digit-class recovery accuracy (GW, mean ± s.d. of 5 draws)")
ax.set_title("(d) per-ID class recovery via GW alignment to a public library", fontsize=10)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=6.5, ncol=2, loc="upper left")

for ax in axes.ravel():
    if ax is axes[1, 1]:
        ax.set_xlabel("queries T (same key version)")
        continue
    ax.set_xlabel("queries T (same key version)")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xticks([0, 100, 200, 1000])
    ax.set_xticklabels(["0", "100", "200", "1000"])

fig.suptitle("Experiment B: what the server's query leakage reveals, and what GW can turn it into\n"
             "recall/purity use true labels for evaluation only; the attack never sees them", fontsize=10)
fig.savefig(FIG / "experiment_b_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# SSIM panel
fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
for v in Views:
    g = met[(met.method == "gw") & (met.view == v)].sort_values("T")
    g = g[g["T"] > 0]
    ax.plot(g["T"], g["ssim_mean"], "o-", color=Colors[v], label=Labels[v])
ax.axhline(met[(met.method == "random_assignment")]["ssim_mean"].iloc[0], ls="--", c="grey",
           label="random match")
ax.axhline(met["oracle_ssim_pool"].iloc[0], ls=":", c="k",
           label="oracle ceiling of the 300-image pool")
ax.set_xscale("symlog", linthresh=10)
ax.set_xticks([100, 200, 1000])
ax.set_xticklabels(["100", "200", "1000"])
ax.set_xlabel("queries T")
ax.set_ylabel("SSIM (GW-matched public image vs true image)")
ax.set_title("Experiment B: image similarity of the matched public near-duplicate", fontsize=9)
ax.grid(alpha=0.3)
ax.legend(fontsize=7)
fig.savefig(FIG / "experiment_b_ssim.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Experiment A figure already exists; build a compact A metrics bar chart
a = pd.read_csv(RES / "static_metrics.csv")
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4), constrained_layout=True)
names = {"plaintext": "plaintext", "ciphertext": "static ciphertext", "random_control": "random control"}
order = ["plaintext", "ciphertext", "random_control"]
for ax, col, title in [(axes[0], "kmeans_ari", "k-means ARI"),
                       (axes[1], "logreg_cv_acc", "supervised linear probe (5-fold CV accuracy)"),
                       (axes[2], "pc50_explained_variance_ratio", "PCA(50) explained variance")]:
    vals = [a[a.arm == o][col].iloc[0] for o in order]
    ax.bar([names[o] for o in order], vals, color=["C0", "C3", "C7"])
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3, axis="y")
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
axes[1].axhline(0.1, ls=":", c="k")
fig.suptitle("Experiment A: static ciphertext is statistically indistinguishable from the random control", fontsize=10)
fig.savefig(FIG / "experiment_a_metrics.png", dpi=200, bbox_inches="tight")
plt.close(fig)
log("figures written")
