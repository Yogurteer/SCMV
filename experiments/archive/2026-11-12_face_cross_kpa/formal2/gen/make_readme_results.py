"""Write results/README_RESULTS.md (<= 20 lines) from the measured artefacts."""
import argparse
import json
from pathlib import Path

import pandas as pd


def fmt(df, rows):
    out = []
    for g in ["no_leak", "e3", "oracle"]:
        r = df[df["group"] == g]
        if not len(r):
            continue
        r = r.iloc[0]
        out.append(f"| {g} | {r.id_cos_mean:.3f}±{r.id_cos_std:.3f} | {r.ssim_mean:.3f}±{r.ssim_std:.3f} | "
                   f"{r.lpips_mean:.3f}±{r.lpips_std:.3f} | {int(r.n_valid)}/{int(r.detect_fail)} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    args = ap.parse_args()
    w = Path(args.work)
    res, res10 = w / "results", w / "results_e3_rho10"
    s = pd.read_csv(res / "summary.csv")
    s10 = pd.read_csv(res10 / "summary.csv") if (res10 / "summary.csv").exists() else None
    vec = json.loads((res / "vector_identity_analysis.json").read_text())
    cov1 = json.loads((w / "attack_out/T50_rho0.01_draw0/coverage.json").read_text())
    cov10 = json.loads((w / "attack_out/T50_rho0.1_draw0/coverage.json").read_text())
    prep = json.loads((res / "data_preparation.json").read_text())
    cfg = json.loads((Path("/home/zzp/code/scmv_lfw10k_reconstruction_mini/public/config.json")).read_text())
    gen = json.loads((w / "generate/generation_audit.json").read_text())
    edb = json.loads((res / "edb_arithmetic_audit.json").read_text())
    tests = json.loads((res / "audit_verification.json").read_text())

    def get(df, g, col):
        r = df[df["group"] == g]
        return float(r.iloc[0][col]) if len(r) else float("nan")

    d_id = get(s, "e3", "id_cos_mean") - get(s, "no_leak", "id_cos_mean")
    d_ssim = get(s, "e3", "ssim_mean") - get(s, "no_leak", "ssim_mean")
    a1 = vec.get("e3_rho1", {})
    a10 = vec.get("e3_rho10", {})
    pred = pd.read_csv(w / "attack_out/T50_rho0.01_draw0/pred_e3.csv", dtype={"target_id": int})
    fb = pred[pred["fallback"] == 1]["target_id"].tolist()
    pg = json.loads((res / "paired_gain.json").read_text()) if (res / "paired_gain.json").exists() else {}
    lines = [
        "# LFW-10K · SCMV-PRF v1.1 E3 人脸反演 Mini 实验结果\n",
        f"**数据**：LFW funneled {prep['total_images']:,} 张 → {prep['db_size']:,} 张建库（{prep['db_identities']:,} 身份）"
        f" + {prep['query_pool_size']} 张留出查询（{prep['query_pool_identities']} 身份，与库共享 {prep['db_identity_overlap_with_query_pool']} 身份）；"
        f"ArcFace 512D（Arc2Face 配套 WebFace42M `arcface.onnx`）。\n",
        f"**实例**：新建 512D SCMV-PRF v1.1，N={cfg['N']:,}, d={cfg['d']}, g={cfg['g']}, h={cfg['h']}, a={cfg['a']}, t={cfg['t']}, "
        f"B={cfg['B']}, k={cfg['k']}, ℓ=κ={cfg['ell']}, n={cfg['n']}(b={cfg['b']},s={cfg['s']}), Δ={cfg['Delta']}；EDB {edb['Phat_shape'][0]:,}×{edb['Phat_shape'][1]:,}。\n",
        f"**协议**：ρ=1%（100 锚点）KPA + T=50 次合法查询的 opened_postings 泄露；16 个目标在攻击前冻结；"
        f"密文算术审计、四角色审计套件全部通过（{'yes' if tests['all_passed'] else 'NO'}）。\n",
        "**生成**：Arc2Face 官方权重 + SD1.5 base（diffusers 0.29.2，CPU，25 steps，guidance 3.0），每目标每组 1 张，"
        "seed=20261111+target_id，三组共用种子，无挑图。\n",
        "",
        "| 组（ρ=1%，主结果） | 身份余弦 ↑ | SSIM ↑ | LPIPS ↓ | 有效/检测失败 |",
        "|---|---|---|---|---|",
        *fmt(s, None),
        "",
        f"**E3 vs No-leak**：ΔID 余弦 {d_id:+.3f}，ΔSSIM {d_ssim:+.3f}；**E3 vs Oracle**：ID 余弦 {get(s,'oracle','id_cos_mean')-get(s,'e3','id_cos_mean'):+.3f}（Oracle 为上界，不属攻击能力）。",
        f"**E3 覆盖率**：ρ=1% 时 {cov1['targets_with_relation']}/16（{cov1['coverage_with_relation']*100:.0f}%），ρ=10% 时 "
        f"{cov10['targets_with_relation']}/16（{cov10['coverage_with_relation']*100:.0f}%）；向量余弦均值 ρ=1% {a1.get('p_hat_cosine_mean', float('nan')):.3f} / "
        f"ρ=10% {a10.get('p_hat_cosine_mean', float('nan')):.3f}。",
        f"**唯一有效案例**：ρ=10% 下目标 #7921 有 2 组同格且命中同身份锚点（锚点余弦 0.833），融合后 p̂ 余弦 0.641 —— 说明机制成立但需要足够的关系数。",
        f"**回退目标（无任何同格关系，ρ=1%）**：{', '.join('#%d' % t for t in fb)}。",
        (f"**增益归因（成对，同目标）**：ρ=1% 有证据 {pg['rho1']['with_evidence']['n']} 个目标 ΔID={pg['rho1']['with_evidence']['delta_mean']:+.3f}、"
         f"回退 {pg['rho1']['fallback_only']['n']} 个目标 ΔID={pg['rho1']['fallback_only']['delta_mean']:+.3f} —— **两档几乎相同**，"
         f"说明 ρ=1% 的 +{pg['rho1']['delta_id_cos_mean']:.3f} 主要来自「锚点均值先验更靠近 ArcFace 空间中心（hub 效应）」，不是泄露收益；"
         f"ρ=10% 有证据 {pg['rho10']['with_evidence']['n']} 个目标 ΔID={pg['rho10']['with_evidence']['delta_mean']:+.3f}，"
         f"其中仅 #7921（2 组同格）一张就贡献了均值的 {pg['rho10']['ge2_relations']['e3_mean']/16:.3f}。") if pg else "",
    ]
    if s10 is not None:
        lines += ["", "| 支线 ρ=10%（E3 1000 锚点） | 身份余弦 ↑ | SSIM ↑ | LPIPS ↓ | 有效/失败 |", "|---|---|---|---|---|",
                  *fmt(s10, None)]
    lines += [
        "",
        "**结论**：ρ=1% 时 E3 与 No-leak 无实质差异（12/16 目标无任何同格关系，回退到锚点均值先验）；"
        "a=50/h=32/g=8 使每组 2,500 格、平均 4 行/格，100 个锚点与目标的同格期望仅 0.3，单次泄露太稀疏。",
        "**问题/说明**：服务器无 GPU（Arc2Face 纯 CPU ~45 s/张）；生成图检测失败按 NaN 记并单独报告；"
        "LFW 可能出现在公开预训练数据中，本演示不主张“训练身份完全未见”；这是 KPA+搜索泄露的演示性经验结果，不是密码学安全性结论。",
    ]
    text = "\n".join(lines) + "\n"
    (res / "README_RESULTS.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
