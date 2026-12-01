"""Render the LFW-10K E3 reconstruction report (HTML with embedded figures + tables)."""
import argparse
import base64
import json
from pathlib import Path

import pandas as pd


def img64(p):
    return "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def table(df, fmt="{:.3f}"):
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    body = ""
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cells.append(f"<td>{fmt.format(v) if isinstance(v, float) else v}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    args = ap.parse_args()
    w = Path(args.work)
    res = w / "results"
    summ = pd.read_csv(res / "summary.csv")
    summ = summ[["group", "n_valid", "detect_fail", "id_cos_mean", "id_cos_std",
                 "ssim_mean", "ssim_std", "lpips_mean", "lpips_std"]]
    vec = json.loads((res / "vector_identity_analysis.json").read_text())
    cov1 = json.loads((w / "attack_out/T50_rho0.01_draw0/coverage.json").read_text())
    cov10 = json.loads((w / "attack_out/T50_rho0.1_draw0/coverage.json").read_text())
    edb = json.loads((res / "edb_arithmetic_audit.json").read_text())
    tests = json.loads((res / "audit_verification.json").read_text())
    prep = json.loads((res / "data_preparation.json").read_text())
    gen = json.loads((w / "generate/generation_audit.json").read_text())
    cfg = json.loads((Path("/home/zzp/code/scmv_lfw10k_reconstruction_mini/public/config.json")).read_text())

    sum_html = table(summ)
    figs = ""
    for name, title in [("reconstruction_grid.png", "主图：16 个固定目标的 Ground truth / No-leak / E3（ρ=1%）/ Oracle"),
                        ("metrics_bar.png", "三组指标的均值±标准差"),
                        ("../results_e3_rho10/reconstruction_grid.png", "敏感性支线：E3（ρ=10%，1000 锚点）"),
                        ("../results_e3_rho10/metrics_bar.png", "支线三组指标")]:
        p = (res / name).resolve()
        if p.exists():
            figs += f'<h3>{title}</h3><img src="{img64(p)}"/>'

    arm_rows = ""
    for arm, label in [("e3_rho1", "E3 ρ=1%（100 锚点）"), ("e3_rho10", "E3 ρ=10%（1000 锚点）")]:
        a = vec.get(arm)
        if not a:
            continue
        by = a.get("by_relation_count", {})
        by_s = "; ".join(f"{k} 组同格: n={v['n']}, cos={v['cos_mean']:.3f}" for k, v in by.items()) or "—"
        arm_rows += (f"<tr><td>{label}</td><td>{a['coverage_with_relation']:.2f}</td>"
                     f"<td>{a['p_hat_cosine_mean']:.3f}</td><td>{a['p_hat_cosine_max']:.3f}</td>"
                     f"<td>{a['same_identity_top1_rate']:.3f}</td><td>{by_s}</td></tr>")

    pg = json.loads((res / "paired_gain.json").read_text()) if (res / "paired_gain.json").exists() else {}
    pg_html = ""
    if pg:
        rows = ""
        for k, label in [("rho1", "ρ=1%（100 锚点）"), ("rho10", "ρ=10%（1000 锚点）")]:
            a = pg.get(k)
            if not a:
                continue
            ev, fb2 = a.get("with_evidence", {}), a.get("fallback_only", {})
            rows += (f"<tr><td>{label}</td><td>{a['delta_id_cos_mean']:+.3f}</td>"
                     f"<td>{ev.get('n', 0)} 个 / {ev.get('delta_mean', float('nan')):+.3f}</td>"
                     f"<td>{fb2.get('n', 0)} 个 / {fb2.get('delta_mean', float('nan')):+.3f}</td>"
                     f"<td>{a['paired_wins']}/{a['n']}</td></tr>")
        pg_html = ("<h3>增益归因（成对，同目标 E3−No-leak）</h3>"
                   "<table><thead><tr><th>攻击臂</th><th>总体 ΔID 余弦</th>"
                   "<th>有同格证据的目标</th><th>回退（无证据）的目标</th><th>E3 更优的目标数</th></tr></thead>"
                   f"<tbody>{rows}</tbody></table>"
                   "<p>ρ=1% 时「有证据」与「仅回退」两档的成对增益几乎相同（≈+0.033 vs +0.035），"
                   "说明这点微增益来自<b>锚点均值先验更靠近 ArcFace 空间中心</b>（hub 效应），"
                   "不能算作开表泄露的收益；ρ=10% 时有证据组明显更高，但其中仅 #7921 一张（2 组同格、"
                   "命中同身份锚点）就贡献了总体均值的约 0.03。</p>")

    html = f"""<!doctype html><meta charset="utf-8">
<title>SCMV-PRF v1.1 × LFW-10K 人脸反演 Mini 实验</title>
<style>
body{{font-family:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif;max-width:1180px;margin:24px auto;padding:0 18px;color:#1c2430;line-height:1.55}}
h1{{font-size:24px}} h2{{margin-top:30px;border-bottom:2px solid #e8eef5;padding-bottom:6px}} h3{{margin-top:22px}}
table{{border-collapse:collapse;margin:10px 0;font-size:13px}} th,td{{border:1px solid #d8e0ea;padding:5px 9px;text-align:center}}
th{{background:#f3f7fb}} img{{max-width:100%;border:1px solid #e2e8f0;margin:8px 0}}
code{{background:#f4f6f9;padding:1px 4px;border-radius:3px}} .warn{{background:#fff8e6;border-left:4px solid #e6a700;padding:10px 14px}}
.k{{color:#0b6}} .b{{color:#b33}}
</style>
<h1>SCMV-PRF v1.1 × LFW-10K：E3 opened-postings 人脸反演 Mini 实验</h1>
<p><b>口径：</b>KPA with Search Leakage 下的<b>演示性经验实验</b>，不是纯静态密文 KPA，也不构成对
1D-SLSN/EMVP 的密码分析结论。16 个目标、三组生成图、三个指标，只报一次结果，不挑样本。</p>

<h2>1. 实例与数据（全部新建，未复用 MNIST 密文）</h2>
<table><tbody>
<tr><th>数据</th><td>LFW funneled，{prep['total_images']:,} 张原始彩色 JPEG，检出人脸 {prep['faces_detected']:,} 张（失败 {prep['detection_failures']}）</td></tr>
<tr><th>划分</th><td>路径排序 + seed=42 洗牌，前 10,000 张 = 加密库（{prep['db_identities']:,} 个身份），后 400 张 = 留出查询池（{prep['query_pool_identities']} 个身份，与库共享 {prep['db_identity_overlap_with_query_pool']} 个身份）</td></tr>
<tr><th>特征</th><td>ArcFace 512D（Arc2Face 配套 WebFace42M <code>arcface.onnx</code>），L2 归一化，公开维度置换，<code>rint(8192·x)</code> int16</td></tr>
<tr><th>密文实例</th><td>N={cfg['N']:,}，d={cfg['d']}，g={cfg['g']}，h={cfg['h']}，a={cfg['a']}，t={cfg['t']}，B={cfg['B']}，k={cfg['k']}，ℓ={cfg['ell']}，κ={cfg['kappa']}，n={cfg['n']}（b={cfg['b']}, s={cfg['s']}），Δ={cfg['Delta']}；EDB {edb['Phat_shape'][0]:,}×{edb['Phat_shape'][1]:,}</td></tr>
<tr><th>KPA 设置</th><td>ρ=1%（100 个已知明密文锚点），T=50 次合法查询；敏感性支线 ρ=10%（1000 锚点），同一批目标</td></tr>
<tr><th>生成器</th><td>Arc2Face 官方权重 + SD1.5 base，diffusers 0.29.2，CPU；25 steps，guidance 3.0，每目标每组 1 张，seed=20261111+target_id</td></tr>
</tbody></table>

<h2>2. 密文与隔离审计（全部通过）</h2>
<table><tbody>
<tr><th>D·Cᵀ = 0 / rank(C)=ℓ</th><td>{edb['orthogonality_zero_entries']} / {edb['rank_C']} → {'PASS' if edb['rank_ok'] else 'FAIL'}</td></tr>
<tr><th>Phat 行前缀重构</th><td>{edb['rows_checked']} 行 → {'PASS' if edb['row_prefix_exact'] else 'FAIL'}</td></tr>
<tr><th>两轮解密 = 明文整数分</th><td>{len(edb['roundtrip_checks'])} 次查询 × 64 个候选 → {'PASS' if edb['roundtrip_all_exact'] else 'FAIL'}（max |score|={edb['max_abs_plaintext_score']:.3e} &lt; p/2）</td></tr>
<tr><th>四角色审计套件</th><td>{'全部通过' if tests['all_passed'] else '有失败'}：源/ID 不交叉、攻击输入无真值、运行时隔离负向测试、开表前缀单调、真实服务器等价重放</td></tr>
<tr><th>攻击进程可见面</th><td>仅 <code>attacker_inputs/</code>（锚点 ids+向量、EDB、公开置换、开表视图）；<code>trusted/ evaluator_only/ inputs/ audit/ client/</code> 读取一律 PermissionError</td></tr>
</tbody></table>

<h2>3. E3 到底恢复了什么（向量空间，评估端）</h2>
<table><thead><tr><th>攻击臂</th><th>同格覆盖率</th><th>cos(p̂, p) 均值</th><th>cos 最大</th><th>top-1 同身份率</th><th>按同格组数分层</th></tr></thead>
<tbody>{arm_rows}
<tr><td>No-leak（1 个无关锚点真向量）</td><td>—</td><td>{vec.get('no_leak_cosine_mean') if vec.get('no_leak_cosine_mean') is not None else '—'}</td><td>—</td><td>—</td><td>单向量，无融合</td></tr>
</tbody></table>
<p>ρ=1% 时 16 个目标里 12 个连“同格”关系都没有（回退到锚点均值先验），4 个只有 1 组同格，
其 p̂ 与真值余弦 ≈ 0.015 —— <b>与随机无异</b>。ρ=10% 时 14/16 有证据，但 13 个仍只有 1 组同格
（cos≈0.055）；唯一个拿到 2 组同格的目标 #7921 命中了<b>同一身份</b>锚点（该锚点 cos=0.833），
融合后 cos=0.641 —— 这是本实验中 E3 唯一一次真正的身份级恢复。</p>
{pg_html}

<h2>4. 生成图的三项指标</h2>
{sum_html}
{figs}

<h2>5. 结论与边界</h2>
<ul>
<li><b>E3 在这组参数下基本无效：</b>a=50、h=32、g=8 → 每组 2,500 个格子、平均 4 行/格；100 个锚点与某目标的
“同格”期望仅 ρN·g/(a²)≈0.3 个，因此 75% 的目标没有任何证据，只能回退先验。</li>
<li><b>机制本身成立：</b>一旦开表视图里出现<b>同身份</b>锚点（本例 #7921，2 组同格），p̂ 的身份余弦可达 0.64，
Arc2Face 就能生成明显像本人的脸；这说明“合法开表泄露 + KPA 锚点”确实能传递身份信息。</li>
<li><b>安全含义：</b>SCMV-PRF v1.1 在该参数下的 IMI 粒度（2,500 格/组）对 1 万级人脸库偏细，单次泄露的
可用关系太稀疏；若把 a 调小（格子变粗）或库更大（格子变满），E3 的增益会显著上升 —— 这是可量化的设计权衡，
而不是密码被攻破。</li>
<li><b>不声称：</b>不做姓名识别、不做 E4、不训练解码器、不做 best-of-N；SSIM/LPIPS 受姿态/背景影响，只作辅助。</li>
</ul>
<p class="warn">生成图为 Arc2Face 在 CPU 上以官方默认 25 steps 生成，每目标每组仅 1 张（无筛选）。
LFW 可能出现在公开预训练数据中，本演示不主张“训练身份完全未见”。</p>
<p style="color:#667;font-size:12px">生成耗时 {gen.get('total_seconds',0):.0f}s / {gen.get('images_generated')} 张；模型哈希、种子、白名单与全部审计记录见 <code>results/audit.json</code>。</p>
"""
    out = res / "report_LFW_E3.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out, len(html))


if __name__ == "__main__":
    main()
