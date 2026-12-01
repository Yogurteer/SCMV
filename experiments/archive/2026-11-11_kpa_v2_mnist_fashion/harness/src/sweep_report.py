"""Sweep report: class recovery and image reconstruction vs plaintext-leakage rate (rho)
and cumulative query count (T), for both MNIST and Fashion-MNIST instances.

Reads only the artefacts already produced by the KPA v2 runs; no new attack is run.
"""
import base64
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"]:
    try:
        font_manager.fontManager.addfont(_f)
    except Exception:
        pass
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import markdown as mdlib

from instances import load_instance, log

OUT = Path("/home/zzp/code/cx_scmv_kpa_v2_20261111/sweep")
FIG = OUT / "figures"
TAB = OUT / "tables"
for d in (FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

RHO_LABEL = {0.001: "0.1%", 0.01: "1%", 0.05: "5%"}
GROUP_LABEL = {"E2": "E2（KPA + 候选共现）", "E3": "E3（KPA + 开表倒排）", "E4": "E4（公开语料匹配）"}
RHO_COLOR = {0.001: "C2", 0.01: "C0", 0.05: "C3"}


def load(inst):
    w = inst["w"]
    df = pd.read_csv(w / "results" / "attack_gain_paired.csv")
    df["rho"] = df.anchor_set.str.extract(r"rho([0-9.]+)")[0].astype(float)
    df["draw"] = df.anchor_set.str.extract(r"draw(\d+)")[0].astype(int)
    ms = pd.read_csv(w / "results" / "metric_summary.csv")
    e1 = pd.read_csv(w / "results" / "e1_neighbors.csv") if (w / "results" / "e1_neighbors.csv").exists() else None
    cov = pd.read_csv(w / "results" / "leakage_coverage.csv")
    return df, ms, e1, cov


def agg(df, group, col):
    d = df[df.group == group]
    g = d.groupby(["rho", "T"])[col]
    return g.mean().unstack(0), g.std().unstack(0), g.count().unstack(0)


def cell(ma, sa, mss, rhos, T, r, pct=True):
    if r not in ma.columns or T not in ma.index or pd.isna(ma.loc[T, r]):
        return "—"
    a = ma.loc[T, r]
    s = sa.loc[T, r] if r in sa.columns else np.nan
    txt = f"{a*100:.1f}%" if pct else f"{a:.3f}"
    if not pd.isna(s):
        txt += f" ± {s*100:.1f}" if pct else f" ± {s:.3f}"
    return txt


def md_table(ma, sa, rhos, Ts, pct=True):
    head = ["T"] + [f"ρ={RHO_LABEL[r]}" for r in rhos]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for T in Ts:
        lines.append("| " + " | ".join([str(T)] + [cell(ma, sa, None, rhos, T, r, pct=pct) for r in rhos]) + " |")
    return "\n".join(lines)


def md_table_joint(ma, sa, ms, ss, rhos, Ts):
    head = ["T"] + [f"ρ={RHO_LABEL[r]}" for r in rhos]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for T in Ts:
        cells = []
        for r in rhos:
            a = cell(ma, sa, None, rhos, T, r)
            b = cell(ms, ss, None, rhos, T, r, pct=False)
            cells.append("—" if a == "—" and b == "—" else f"{a} / {b}")
        lines.append("| " + " | ".join([str(T)] + cells) + " |")
    return "\n".join(lines)


def fig_sweep(dfs, e0, metric, fname, ylabel, pct=True, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    for ax, (name, df) in zip(axes, dfs.items()):
        d = df[df.group == "E3"]
        for rho in sorted(d.rho.unique()):
            q = d[d.rho == rho].groupby("T")[metric].agg(["mean", "std"]).reset_index()
            y = q["mean"] * (100 if pct else 1)
            ye = q["std"] * (100 if pct else 1)
            ax.errorbar(q["T"], y, yerr=ye if q["std"].notna().any() else None, fmt="o-", capsize=3,
                        color=RHO_COLOR.get(rho, "C0"), label=f"E3, ρ={RHO_LABEL.get(rho, rho)}")
        base = e0[name][metric] * (100 if pct else 1)
        ax.axhline(base, ls=":", c="grey", label="E0 静态密文（无查询）")
        ax.set_xscale("symlog", linthresh=5)
        ticks = sorted(d["T"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("累计查询次数 T")
        ax.set_ylabel(ylabel)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 100) if pct else ax.set_ylim(0, 0.8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rho(dfs, fname, ylabel):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    for ax, (name, df) in zip(axes, dfs.items()):
        d = df[df.group == "E3"]
        Ts = sorted(d["T"].unique())
        cmap = plt.get_cmap("viridis")
        for k, T in enumerate(Ts):
            q = d[d["T"] == T].groupby("rho")["acc"].agg(["mean", "std"]).reset_index()
            ax.errorbar(q["rho"] * 100, q["mean"] * 100, yerr=q["std"] * 100, fmt="o-", capsize=3,
                        color=cmap(k / max(len(Ts) - 1, 1)), label=f"T={T}")
        ax.set_xscale("log")
        ax.set_xlabel("明文泄露率 ρ (% of N)")
        ax.set_ylabel(ylabel)
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle("类别恢复随明文锚点比例的变化（E3，不同查询预算）", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(dfs, metric, fname, title, pct=True, vmin=None, vmax=None):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    for ax, (name, df) in zip(axes, dfs.items()):
        M, _, _ = agg(df, "E3", metric)
        Ts = list(M.index)
        rhos = [r for r in [0.001, 0.01, 0.05] if r in M.columns]
        V = M[rhos].values * (100 if pct else 1)
        im = ax.imshow(V, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(rhos)))
        ax.set_xticklabels([RHO_LABEL[r] for r in rhos])
        ax.set_yticks(range(len(Ts)))
        ax.set_yticklabels([str(t) for t in Ts])
        ax.set_xlabel("明文泄露率 ρ")
        ax.set_ylabel("累计查询次数 T")
        ax.set_title(name, fontsize=10)
        for i in range(V.shape[0]):
            for j in range(V.shape[1]):
                if not np.isnan(V[i, j]):
                    ax.text(j, i, (f"{V[i,j]:.0f}" if pct else f"{V[i,j]:.2f}"), ha="center", va="center",
                            color="w" if V[i, j] < np.nanmax(V) * 0.7 else "k", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def recon_grid(inst, name, items, group, fname, title, n_show=8):
    gdir = inst["w"] / "results" / "grid" / name
    seed = inst["traces"][0]
    cols = []
    for kind, val in items:
        if kind == "T":
            f = gdir / f"trace_{seed}" / f"rho0.01_draw0_T{val}.npz"
            cap = f"T={val}"
        else:
            f = gdir / f"trace_{seed}" / f"rho{val}_draw0_T{max(inst['T_grid'])}.npz"
            cap = f"ρ={RHO_LABEL[val]}"
        if not f.exists():
            log(f"missing grid {f}")
            continue
        z = np.load(f)
        key = {"E3": "E3:opened_postings", "E2": "E2:candidate_cooccurrence",
               "E4": "E4:public_corpus_match"}[group]
        cols.append((cap, z[key], z["truth_images"]))
    if not cols:
        return
    n = min(n_show, len(cols[0][1]))
    fig, axes = plt.subplots(n, len(cols) + 1, figsize=(1.32 * (len(cols) + 1), 1.42 * n),
                             constrained_layout=True)
    for r in range(n):
        ax = axes[r, 0]
        ax.imshow(cols[0][2][r], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title("真值", fontsize=8)
        for c, (cap, imgs, _) in enumerate(cols, start=1):
            ax = axes[r, c]
            ax.imshow(imgs[r], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cap, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(FIG / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    insts = {"MNIST": load_instance("mnist"), "Fashion-MNIST": load_instance("fashion")}
    data, e0, e1, covd = {}, {}, {}, {}
    for name, inst in insts.items():
        df, ms, e1df, cov = load(inst)
        data[name], e1[name], covd[name] = df, e1df, cov
        m = ms[ms.group == "E0"]
        e0[name] = {"acc": float(m[m.method == "anchor_mean_prior"].acc.mean()),
                    "ssim": float(m[m.method == "anchor_mean_prior"].ssim.mean()),
                    "acc_knn": float(m[m.method == "ciphertext_knn"].acc.mean()),
                    "ssim_knn": float(m[m.method == "ciphertext_knn"].ssim.mean()),
                    "acc_ridge": float(m[m.method == "ciphertext_ridge"].acc.mean()),
                    "ssim_ridge": float(m[m.method == "ciphertext_ridge"].ssim.mean())}

    # ---------- long table -----------------------------------------------------
    rows = []
    for name, df in data.items():
        for grp in ["E2", "E3", "E4"]:
            d = df[df.group == grp]
            for (rho, T), q in d.groupby(["rho", "T"]):
                rows.append(dict(dataset=name, group=grp, rho=rho, T=int(T),
                                 n_runs=len(q), acc_mean=q.acc.mean(), acc_std=q.acc.std(),
                                 ssim_mean=q.ssim.mean(), ssim_std=q.ssim.std(),
                                 cosine_mean=q.cosine.mean(), coverage_mean=q.coverage.mean()))
    long = pd.DataFrame(rows).sort_values(["dataset", "group", "T", "rho"])
    long.to_csv(TAB / "sweep_long.csv", index=False)

    for name, df in data.items():
        tag = "mnist" if name == "MNIST" else "fashion"
        for grp in ["E2", "E3", "E4"]:
            for col, suffix in [("acc", "class"), ("ssim", "ssim")]:
                M, S, N = agg(df, grp, col)
                M.to_csv(TAB / f"{tag}_{grp}_{suffix}_mean.csv")
                S.to_csv(TAB / f"{tag}_{grp}_{suffix}_std.csv")

    # ---------- figures --------------------------------------------------------
    fig_sweep(data, e0, "acc", "sweep_class_vs_T.png", "类别恢复准确率 (%)",
              title="类别恢复随查询次数的变化（E3，不同明文泄露率）")
    fig_sweep(data, e0, "ssim", "sweep_ssim_vs_T.png", "图像重构 SSIM", pct=False,
              title="图像重构（SSIM）随查询次数的变化（E3，不同明文泄露率）")
    fig_rho(data, "sweep_class_vs_rho.png", "类别恢复准确率 (%)")
    fig_heatmap(data, "acc", "heatmap_class_E3.png", "E3 类别恢复准确率 (%)：明文泄露率 × 查询次数",
                vmin=0, vmax=100)
    fig_heatmap(data, "ssim", "heatmap_ssim_E3.png", "E3 图像重构 SSIM：明文泄露率 × 查询次数",
                pct=False, vmin=0.2, vmax=0.65)
    recon_grid(insts["MNIST"], "mnist", [("T", t) for t in [1, 5, 10, 25, 50, 100, 200, 1000]],
               "E3", "recon_T_mnist.png",
               "MNIST：E3 重构随查询次数的变化（ρ=1%，固定 8 个目标，未挑选）")
    recon_grid(insts["Fashion-MNIST"], "fashion", [("T", t) for t in [10, 50, 200]],
               "E3", "recon_T_fashion.png",
               "Fashion-MNIST：E3 重构随查询次数的变化（ρ=1%，固定 8 个目标）")
    recon_grid(insts["MNIST"], "mnist", [("rho", 0.001), ("rho", 0.01), ("rho", 0.05)],
               "E3", "recon_rho_mnist.png",
               "MNIST：E3 重构随明文泄露率的变化（T=1000，固定 8 个目标）")
    recon_grid(insts["Fashion-MNIST"], "fashion", [("rho", 0.01), ("rho", 0.05)],
               "E3", "recon_rho_fashion.png",
               "Fashion-MNIST：E3 重构随明文泄露率的变化（T=200，固定 8 个目标）")

    # ---------- key numbers ----------------------------------------------------
    def val(name, T, rho, col):
        M, S, _ = agg(data[name], "E3", col)
        return float(M.loc[T, rho])

    MN, FA = "MNIST", "Fashion-MNIST"
    mn_t1_1, mn_t50_1, mn_t1000_1 = val(MN, 1, 0.01, "acc"), val(MN, 50, 0.01, "acc"), val(MN, 1000, 0.01, "acc")
    mn_t1000_01, mn_t1000_5 = val(MN, 1000, 0.001, "acc"), val(MN, 1000, 0.05, "acc")
    mn_s1_1, mn_s50_1, mn_s1000_1 = val(MN, 1, 0.01, "ssim"), val(MN, 50, 0.01, "ssim"), val(MN, 1000, 0.01, "ssim")
    mn_s1000_01, mn_s1000_5 = val(MN, 1000, 0.001, "ssim"), val(MN, 1000, 0.05, "ssim")
    fa_t10_1, fa_t200_1 = val(FA, 10, 0.01, "acc"), val(FA, 200, 0.01, "acc")
    fa_t200_5 = val(FA, 200, 0.05, "acc")
    fa_s10_1, fa_s200_1 = val(FA, 10, 0.01, "ssim"), val(FA, 200, 0.01, "ssim")
    fa_s200_5 = val(FA, 200, 0.05, "ssim")
    e1r = {n: float(e1[n].groupby("T").recall10.max().max()) for n in data}
    cov_last = {n: float(covd[n].groupby("T").revealed_record_segment_ratio.mean().max()) for n in data}

    # ---------- markdown -------------------------------------------------------
    md = []
    A = md.append
    A("# 类别恢复与图像重构：明文泄露量 × 查询累积次数（MNIST / Fashion-MNIST）")
    A("")
    A("本文件只**整理已有实验数据**，不新增攻击运行。数据来源：`mnist/results/attack_gain_paired.csv`、"
      "`e1_neighbors.csv`、`metric_summary.csv`；图表由 `harness/src/sweep_report.py` 生成，"
      "明细见 `tables/sweep_long.csv` 与 `tables/<dataset>_<group>_{class,ssim}_{mean,std}.csv`。")
    A("")
    A("**口径**：类别恢复 = 攻击者预测类别与真实类别的一致率（%）；图像重构 = 攻击者输出图像与真实图像的 SSIM。"
      "两者都只在评分离计算。表中数字为**均值 ± 标准差**，统计单元是「查询轨迹 × 锚点抽样」："
      "MNIST 3 轨迹 × 3 抽样 = 9 个；Fashion 1 × 2 = 2 个；E4 只跑了 draw0，故 MNIST 3 个 / Fashion 1 个（不报 ±）。"
      "ρ=0（无锚点）时类别/SSIM 无定义，见第 5 节。")
    A("")
    A("## 0. 速览")
    A("")
    A(f"1. **查询预算 T 是主变量。** MNIST、ρ=1% 时 E3 类别恢复 "
      f"{mn_t1_1*100:.1f}%（T=1）→ {mn_t50_1*100:.1f}%（T=50）→ {mn_t1000_1*100:.1f}%（T=1000），"
      f"SSIM {mn_s1_1:.3f} → {mn_s50_1:.3f} → {mn_s1000_1:.3f}；T=50 之后基本饱和。")
    A(f"2. **明文泄露量 ρ 是杠杆，不是主因。** MNIST、T=1000 时 ρ=0.1%/1%/5% 的类别恢复为 "
      f"{mn_t1000_01*100:.1f}% / {mn_t1000_1*100:.1f}% / {mn_t1000_5*100:.1f}%，"
      f"SSIM {mn_s1000_01:.3f} / {mn_s1000_1:.3f} / {mn_s1000_5:.3f}；"
      f"而无锚点基线 E0 只有 {e0[MN]['acc']*100:.1f}% / SSIM {e0[MN]['ssim']:.3f}。")
    A(f"3. **Fashion-MNIST 同样由 T 主导、但 ρ 边际更小。** T=10→200（ρ=1%）类别 "
      f"{fa_t10_1*100:.1f}% → {fa_t200_1*100:.1f}%，SSIM {fa_s10_1:.3f} → {fa_s200_1:.3f}；"
      f"ρ 从 1%→5% 只再加约 {(fa_t200_5-fa_t200_1)*100:.1f}pp（SSIM +{fa_s200_5-fa_s200_1:.3f}），"
      f"因为 N 小、查询很快把索引覆盖完（T=200 时记录-段覆盖率 {cov_last[FA]*100:.2f}%）。")
    A(f"4. **零泄露基线**：E0（纯密文、无查询）MNIST {e0[MN]['acc']*100:.1f}% / SSIM {e0[MN]['ssim']:.3f}，"
      f"Fashion {e0[FA]['acc']*100:.1f}% / {e0[FA]['ssim']:.3f}；"
      f"E1（无锚点、仅查询）全库 Recall@10 最高 {e1r[MN]*100:.1f}%（MNIST）/ {e1r[FA]*100:.1f}%（Fashion），"
      f"但它不产出类别或图像，见第 5 节。")
    A("")
    A("## 1. MNIST（N=100,000；3 条真实轨迹 × 3 组锚点抽样）")
    A("")
    A("### 1.1 E3（KPA + 开表倒排）类别恢复准确率")
    A("")
    M, S, _ = agg(data[MN], "E3", "acc")
    A(md_table(M, S, [0.001, 0.01, 0.05], sorted(M.index)))
    A("")
    A("### 1.2 E3 图像重构（SSIM）")
    A("")
    M2, S2, _ = agg(data[MN], "E3", "ssim")
    A(md_table(M2, S2, [0.001, 0.01, 0.05], sorted(M2.index), pct=False))
    A("")
    A("### 1.3 E2（KPA + 候选共现）类别 / SSIM")
    A("")
    M3, S3, _ = agg(data[MN], "E2", "acc")
    M3s, S3s, _ = agg(data[MN], "E2", "ssim")
    A(md_table_joint(M3, S3, M3s, S3s, [0.001, 0.01, 0.05], sorted(M3.index)))
    A("")
    A("### 1.4 E4（公开语料匹配）类别 / SSIM")
    A("")
    M4, S4, _ = agg(data[MN], "E4", "acc")
    M4s, S4s, _ = agg(data[MN], "E4", "ssim")
    A(md_table_joint(M4, S4, M4s, S4s, [0.001, 0.01, 0.05], sorted(data[MN]["T"].unique())))
    A("")
    A("## 2. Fashion-MNIST（N=20,000；1 条真实轨迹 × 2 组锚点抽样）")
    A("")
    A("### 2.1 E3 类别恢复准确率")
    A("")
    MF, SF, _ = agg(data[FA], "E3", "acc")
    A(md_table(MF, SF, [0.01, 0.05], sorted(MF.index)))
    A("")
    A("### 2.2 E3 图像重构（SSIM）")
    A("")
    MF2, SF2, _ = agg(data[FA], "E3", "ssim")
    A(md_table(MF2, SF2, [0.01, 0.05], sorted(MF2.index), pct=False))
    A("")
    A("### 2.3 E2（KPA + 候选共现）类别 / SSIM")
    A("")
    MF3, SF3, _ = agg(data[FA], "E2", "acc")
    MF3s, SF3s, _ = agg(data[FA], "E2", "ssim")
    A(md_table_joint(MF3, SF3, MF3s, SF3s, [0.01, 0.05], sorted(MF3.index)))
    A("")
    A("### 2.4 E4（公开语料匹配）类别 / SSIM")
    A("")
    MF4, SF4, _ = agg(data[FA], "E4", "acc")
    MF4s, SF4s, _ = agg(data[FA], "E4", "ssim")
    A(md_table_joint(MF4, SF4, MF4s, SF4s, [0.01, 0.05], sorted(MF4.index)))
    A("")
    A("## 3. 图表（E3 为主要攻击，含 E0 基线）")
    A("")
    A("![类别恢复随 T](figures/sweep_class_vs_T.png)")
    A("")
    A("![图像重构 SSIM 随 T](figures/sweep_ssim_vs_T.png)")
    A("")
    A("![类别恢复随 ρ](figures/sweep_class_vs_rho.png)")
    A("")
    A("![热力图：类别恢复](figures/heatmap_class_E3.png)")
    A("")
    A("![热力图：SSIM](figures/heatmap_ssim_E3.png)")
    A("")
    A("## 4. 重构随 T / ρ 的演化（固定目标，未挑选）")
    A("")
    A("![MNIST 重构随 T](figures/recon_T_mnist.png)")
    A("")
    A("![MNIST 重构随 ρ](figures/recon_rho_mnist.png)")
    A("")
    A("![Fashion 重构随 T](figures/recon_T_fashion.png)")
    A("")
    A("![Fashion 重构随 ρ](figures/recon_rho_fashion.png)")
    A("")
    A("## 5. 缺失数据与原因")
    A("")
    A("| 缺失项 | 影响范围 | 原因 |")
    A("|---|---|---|")
    A(f"| **ρ=0（E1）的类别准确率与 SSIM** | 两个数据集全部 T | 无锚点时攻击者拿不到任何 (ID, 明文) 配对，"
      f"无法把类别名或图像贴到具体 ID；E1 只定义近邻 Recall@10 与覆盖率（MNIST {e1r[MN]*100:.1f}%、"
      f"Fashion {e1r[FA]*100:.1f}%）。第 0 节第 4 条给出该值，第 1–2 节的表中不列。|")
    A("| **MNIST 的 T=10,000** | T sweep | T=1000 时 8 段全暴露已达 99.95%、表覆盖 98.9%，继续加 T 不改变曲线形状；"
      "且 10,000 次只能用仿真轨迹，v2 规范禁止把它记为真实交互，故不做。|")
    A("| **Fashion 的 ρ=0.1%、T=1/5/25/100** | Fashion 的 ρ、T sweep | N=20,000 时 0.1% 只有 20 个锚点，kNN 退化；"
      "查询规模按约定缩到 200 次，T 网格取 {10,50,200}。|")
    A("| **E4 在 MNIST 的 T=1/10/25/100/200** | E4，5 个 T | E4 的每段格子预测器最贵，按“削减冗余”只在 "
      "T∈{5,50,1000}、且只在 draw0 上运行；表中这些格子显示为 —（缺测，不是 0）。|")
    A("| **E4 的标准差** | 两个数据集 | 只有 1 组锚点抽样（draw0），`±` 无统计意义，故 E4 只报均值。|")
    A("| **PSNR / MSE / LPIPS** | 图像重构 | 本轮评分子只落盘 SSIM 与余弦；LPIPS 对 28×28 灰度、非自然图像的参考价值有限，"
      "PSNR/MSE 需要重跑全部 225 次评分子，且对“共享黑背景 + 公开尺度复原”的图像不敏感，故以 SSIM 为主指标。|")
    A("| **逐类别混淆矩阵、按目标覆盖率的条件准确率** | 全部 | 不是本次 sweep 的问题，未生成；"
      "`results/raw_runs/` 里保留了逐目标预测，可另行补算。|")
    A("")
    A("## 6. 怎么读这两组 sweep")
    A("")
    A("- **两条轴不是可互换的资源。** MNIST 上把 T 从 1 提到 50（ρ=1%）带来约 "
      f"{(mn_t50_1-mn_t1_1)*100:.0f}pp 的类别提升；而在 T=1000 时把 ρ 从 0.1% 提到 5% 只再带来 "
      f"{(mn_t1000_5-mn_t1000_01)*100:.0f}pp。**开表泄露是主要来源，锚点只是把泄露“贴上标签”的杠杆**，"
      "这也解释了为什么 E3 在 T=1 就有 20% 左右（此时只有一次查询的 600 张表被打开，但哪怕 0.1% 的锚点也能把其中一部分对上号）。")
    A(f"- **Fashion 的 ρ 边际更小**（{(fa_t200_5-fa_t200_1)*100:.1f}pp @ T=200），因为 N=20,000 时每个匿名格子平均只有 "
      "约 8 条记录，200 次查询已把 99.8% 的记录-段关系暴露；此时再加锚点收益递减。"
      "MNIST（N=100,000，每格约 40 条）在同样 ρ 下仍有明显增长空间。")
    A("- **SSIM 的绝对水平**要对照两条线来读：同一公开参考库上随机匹配约 0.21、oracle（每次挑最像的一张）0.61。"
      "MNIST 的 E3 在 ρ=5%、T≥50 时达到 0.62，已经贴近 oracle 上限；但这是“从公开库里找到最像的一张”，"
      "**不是逐像素解密**，所以要看第 4 节的对照图而不是只看数字。")
    text = "\n".join(md)
    (OUT / "类别恢复与图像重构_sweep.md").write_text(text, encoding="utf8")

    html_body = mdlib.markdown(text, extensions=["tables", "fenced_code"])
    for nm in sorted(set(re.findall(r"\(figures/([A-Za-z0-9_]+\.png)\)", text))):
        fp = FIG / nm
        if fp.exists():
            uri = "data:image/png;base64," + base64.b64encode(fp.read_bytes()).decode()
            html_body = html_body.replace(f'src="figures/{nm}"', f'src="{uri}"')
    html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>类别恢复与图像重构 sweep</title>
<style>body{font-family:-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;line-height:1.6;color:#1b1f23}
h1{font-size:1.45em;border-bottom:2px solid #ddd;padding-bottom:.3em}h2{font-size:1.18em;margin-top:1.5em;border-left:4px solid #4a7ebb;padding-left:.5em}
h3{font-size:1.0em;margin-top:1.1em}table{border-collapse:collapse;width:100%;margin:.9em 0;font-size:.85em}
th,td{border:1px solid #d7dbe0;padding:5px 8px;text-align:left}th{background:#f2f5f8}tr:nth-child(even) td{background:#fafbfc}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px}img{max-width:100%;display:block;margin:12px auto;border:1px solid #e3e6ea;border-radius:4px}</style></head><body>
""" + html_body + "\n</body></html>"
    (OUT / "类别恢复与图像重构_sweep.html").write_text(html, encoding="utf8")
    log("sweep report written")


if __name__ == "__main__":
    main()
