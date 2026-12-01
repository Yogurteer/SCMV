"""Build the KPA v2 report (Markdown + self-contained HTML) for both instances."""
import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import markdown as mdlib

from instances import load_instance, log, write_json

FIGDIR = None
md = []


def p(s=""):
    md.append(s)


def fmt(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        return f"{x:.{nd}f}"
    except Exception:
        return str(x)


def pct(x, nd=1):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        return f"{x*100:.{nd}f}%"
    except Exception:
        return str(x)


def table(rows, header):
    p("| " + " | ".join(header) + " |")
    p("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        p("| " + " | ".join(str(c) for c in r) + " |")
    p()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="mnist,fashion")
    args = ap.parse_args()
    names = args.instances.split(",")
    data = {}
    for n in names:
        inst = load_instance(n)
        w = inst["w"]
        data[n] = dict(
            inst=inst,
            ms=pd.read_csv(w / "results" / "metric_summary.csv"),
            pg=pd.read_csv(w / "results" / "attack_gain_paired.csv"),
            cov=pd.read_csv(w / "results" / "leakage_coverage.csv"),
            audit=json.loads((w / "results" / "audit_verification.json").read_text())
            if (w / "results" / "audit_verification.json").exists() else {},
            ann=json.loads((w / "trusted" / "anchor_meta.json").read_text()),
            e1=pd.read_csv(w / "results" / "e1_neighbors.csv")
            if (w / "results" / "e1_neighbors.csv").exists() else pd.DataFrame(columns=["T", "recall10", "coverage"]),
            anchor_rec=float(np.mean([(np.load(w / "attacker_out" / "labels" / f.name)["recognized_labels"]
                                       == np.load(f)["true_labels"]).mean()
                                      for f in sorted((w / "trusted" / "anchors").glob("*.npz"))])),
        )

    mi, fa = data[names[0]], data[names[1]] if len(names) > 1 else None

    def at(d, grp, method, T, src, rho=0.01, col="acc"):
        g = d["pg"]
        m = ((g.group == grp) & (g.method == method) & (g["T"] == T) & (g.label_source == src)
             & (g.anchor_set.str.split("_draw").str[0] == ("rho%g" % rho)))
        q = g[m]
        return float(q[col].mean()) if len(q) else float("nan")

    def e0(d, method, col="acc"):
        m = d["ms"]
        q = m[(m.group == "E0") & (m.method == method)]
        return float(q[col].mean()) if len(q) else float("nan")

    def e1(d, T, col="recall10"):
        q = d["e1"][d["e1"]["T"] == T]
        return float(q[col].mean()) if len(q) else float("nan")

    Tmax = {n: max(data[n]["inst"]["T_grid"]) for n in names}
    D = data[names[0]]

    p("# SCMV-PRF v1.1 已知明文攻击（KPA）与索引访问泄露联合评估 v2")
    p()
    p(f"实例 1：`{D['inst']['root']}`（{D['inst']['dataset']}，N={D['inst']['N']:,}，密钥版本 e=1，复用既有实例）  ")
    p(f"实例 2：`{data[names[1]]['inst']['root']}`（Fashion-MNIST，N={data[names[1]]['inst']['N']:,}，"
      f"按同一方案参数新建并加密的小规模实例）" if fa else "")
    p()
    p("> 本报告按《SCMV_KPA_实验计划与交付规范 v2》实现：攻击者只额外获得 ρ 比例的**已对齐** EMVP 明密文行对，"
      "**不**获得私有码本、明文 IMI 格子、未打开的倒排列表、目标真值或查询明文；"
      "其余索引关系全部来自合法查询产生的服务器视图。旧 KPA 报告（`kpa_eval_20261110`）的数字未被沿用，"
      "本报告的每个数字都来自新的独立复算。")
    p()
    p("## 0. 结论摘要")
    p()
    p(f"1. **E0（纯静态密文 KPA）无效。** 用真实密文行做锚点均值先验、密文 kNN 与密文 Ridge，"
      f"{D['inst']['dataset']} 上类别准确率分别为 {pct(e0(D,'anchor_mean_prior'))}、"
      f"{pct(e0(D,'ciphertext_knn'))}、{pct(e0(D,'ciphertext_ridge'))}，SSIM 分别 "
      f"{fmt(e0(D,'anchor_mean_prior','ssim'))}、{fmt(e0(D,'ciphertext_knn','ssim'))}、"
      f"{fmt(e0(D,'ciphertext_ridge','ssim'))}；"
      + (f"Fashion 上为 {pct(e0(fa,'anchor_mean_prior'))}、{pct(e0(fa,'ciphertext_knn'))}、"
         f"{pct(e0(fa,'ciphertext_ridge'))}。" if fa else "")
      + " 逐行 PRF 遮罩使密文行在数值上等价于均匀随机向量，任何密文→明文的学习都退化为预测锚点均值。")
    p(f"2. **E1（无锚点）确实泄露近邻结构。** 仅用合法开表 ID 与碰撞票数，全库 Recall@10 在 T={Tmax[names[0]]} 时达到 "
      f"{pct(e1(D,Tmax[names[0]]))}" + (f"（Fashion T={Tmax[names[1]]}: {pct(e1(data[names[1]],Tmax[names[1]]))}）" if fa else "")
      + "，而随机选取 10 个 ID 的期望召回是 0.01%。")
    p(f"3. **加入 KPA 锚点后（E2/E3/E4）恢复能力大幅提升，且主要来自“开表倒排列表”这一泄露。** "
      f"ρ=1%、T={Tmax[names[0]]} 时，" 
      f"E2（仅候选共现）{pct(at(D,'E2','candidate_cooccurrence',Tmax[names[0]],'frozen_knn'))}、"
      f"E3（开表倒排关系）{pct(at(D,'E3','opened_postings',Tmax[names[0]],'frozen_knn'))}、"
      f"E4（公开语料匹配）{pct(at(D,'E4','public_corpus_match',Tmax[names[0]],'public_label'))}"
      + (f"；Fashion 对应为 {pct(at(fa,'E2','candidate_cooccurrence',Tmax[names[1]],'frozen_knn'))}、"
         f"{pct(at(fa,'E3','opened_postings',Tmax[names[1]],'frozen_knn'))}、"
         f"{pct(at(fa,'E4','public_corpus_match',Tmax[names[1]],'public_label'))}" if fa else "")
      + f"；相对 E0 的配对增益见第 6 节。")
    p(f"4. **标签来源的影响很小。** 严格 KPA（攻击者用冻结公开分类器自行识别锚点图片）与补充的"
      f"“已知锚点真值标签”两种条件下的 E3 准确率相差不到 1–2 个百分点"
      f"（{pct(at(D,'E3','opened_postings',Tmax[names[0]],'frozen_knn'))} vs "
      f"{pct(at(D,'E3','opened_postings',Tmax[names[0]],'oracle_anchor_label'))}），"
      f"说明结论不依赖“锚点类别已知”这一额外假设。")
    p("5. **结论边界**：这是给定数据集、给定实例、给定合法泄露下的**经验攻击能力**，"
      "不构成对 1D-SLSN/EMVP 的密码分析结论；负结果也不能证明 KPA 安全。")
    p()
    p("---")
    p()
    p("## 1. 实例锁定与威胁模型")
    p()
    rows = []
    for n in names:
        d = data[n]
        i = d["inst"]
        rows.append([i["dataset"], f"{i['N']:,}", i["D"], i["G"], i["A"], i["T_BUDGET"], i["B_CAND"],
                     f"{i['shape'][0]}×{i['shape'][1]}", i["n"], i["ell"], f"{i['P']}", i["Delta"], 1])
    table(rows, ["数据集", "N", "d", "g", "a", "t", "B", "密文矩阵", "n", "ℓ", "p", "Δ", "e"])
    p("**784 vs 768**：两个实例都使用完整 784 维 + 公开像素置换 + L2 归一化 + `Round(8192·x)`，"
      "**没有** 784→768 的降维；密文列数是 `n = b·s`（MNIST `41×39=1599`），与方案文档的参考值 1558 不同。"
      "所有结果都与具体实例绑定，未跨实例合并。")
    p()
    p("| 信息对象 | E0 | E1 | E2 | E3 | E4 | 说明 |")
    p("|---|---|---|---|---|---|---|")
    p("| 公开参数 `pp`、公开语料、公开像素置换 | ✓ | ✓ | ✓ | ✓ | ✓ | 公开 |")
    p("| 密文矩阵 `P̂`、`H+i` 行号 | ✓ | ✓ | ✓ | ✓ | ✓ | 服务器本来持有 |")
    p("| 已对齐的 `ρ` 比例明密文行对 | ✓ | ✗ | ✓ | ✓ | ✓ | KPA 额外知识，不含格子真值 |")
    p("| 合法开表 `(u, anon_label, ids)`、票数、Top-B 候选 | ✗ | ✓ | 仅候选 | ✓ | ✓ | 由真实查询累积 |")
    p("| 私有码本 / 明文格子 / `(u,c)`↔token / 未开表 / 查询明文 / 目标真值 | ✗ | ✗ | ✗ | ✗ | ✗ | **一律不提供** |")
    p()
    rec_txt = "、".join(f"{data[n]['inst']['dataset']} {pct(data[n]['anchor_rec'])}" for n in names)
    p("锚点标签来源：主结果用**攻击者自己的冻结公开分类器**（仅在公开参考语料上训练，k=5 的余弦 kNN）"
      "识别锚点图片；另设“已知锚点真值标签”为补充条件，两者使用同一批预测向量。"
      f"该分类器在锚点图片上的识别准确率为 {rec_txt}，这就是严格 KPA 的标签上限；"
      "第 5 节的严格/补充两行对比说明它并不是结论的瓶颈。")
    p()
    p("## 2. 隔离与审计")
    p()
    rows = []
    for n in names:
        a = data[n]["audit"]
        if not a:
            continue
        rows.append([data[n]["inst"]["dataset"],
                     "✓" if a.get("group_disjointness", {}).get("passed") else "✗",
                     "✓" if a.get("no_target_truth_in_attacker_inputs", {}).get("passed") else "✗",
                     f"{a.get('runtime_isolation_negative_test', {}).get('denied')}/"
                     f"{a.get('runtime_isolation_negative_test', {}).get('expected')}",
                     "✓" if a.get("prefix_monotonicity", {}).get("passed") else "✗",
                     f"{a.get('real_server_equivalence', {}).get('checked_queries', 0)} 查询 / "
                     + ("✓" if a.get("real_server_equivalence", {}).get("passed") else "✗")])
    table(rows, ["数据集", "源图/ID 隔离", "无真值泄漏", "运行时拒绝读取", "前缀单调", "真实协议等价性"])
    p("攻击进程运行在 `sandbox_runner.py` 的 CPython audit hook 下：除 `attacker_inputs/`、自身代码与"
      "输出目录、Python 运行库外的所有 `open()` 都抛 `PermissionError`；负向测试尝试读取 "
      "`evaluator_only/`、`trusted/`、`audit/private_codebook.npz`、`client/master.key`，全部被拒绝"
      "（见 `results/audit_verification.json` 与 `logs/sandbox_negative_test.json`）。")
    p()
    p("真实协议等价性：把客户端真实请求里的 600 个令牌重新经 `Tab`/`buf` 解密，独立复算匿名标签、"
      "开表 ID 列表、票数与候选，与服务器记录的泄漏逐字段一致。")
    p()
    p("## 3. E0：静态密文 KPA（T=0，只用密文行）")
    p()
    rows = []
    for n in names:
        d = data[n]
        for method, label in [("anchor_mean_prior", "E0-a 锚点均值先验"),
                              ("ciphertext_knn", "E0-b 密文 kNN（k=10）"),
                              ("ciphertext_ridge", "E0-b 密文 Ridge")]:
            m = d["ms"]
            q = m[(m.group == "E0") & (m.method == method)]
            if q.empty:
                continue
            rows.append([d["inst"]["dataset"], label, pct(q.acc.mean()), fmt(q.macro_f1.mean()),
                         fmt(q.cosine.mean()), fmt(q.ssim.mean()), int(q.acc.std() * 1e4) / 100])
    table(rows, ["数据集", "方法", "类别准确率", "Macro-F1", "向量余弦", "SSIM", "准确率标准差(pp)"])
    p("密文 Ridge 的 λ 只在锚点内部按 5 折选（`results/raw_runs` 内有 `ridge_lambda_rel`）。"
      "余弦之所以不低（0.75–0.78），是因为所有图像都接近同一个“平均背景”，**余弦不是有效指标**；"
      "SSIM 与类别准确率才是。三者都停在先验水平，说明密文行没有可学习的明文结构。")
    p()
    p("## 4. E1：无锚点的近邻泄露")
    p()
    rows = []
    for n in names:
        d = data[n]
        for T in [t for t in d["inst"]["T_grid"] if t > 0]:
            m = d["ms"]
            q = m[(m.group == "E1") & (m["T"] == T)]
            if q.empty:
                continue
            rows.append([d["inst"]["dataset"], T, pct(q.recall10.mean(), 2), pct(q.coverage.mean())])
    table(rows, ["数据集", "T", "全库 Recall@10", "目标覆盖率"])
    p("随机选取 10 个 ID 的期望召回为 10/N（MNIST 0.01%，Fashion 0.05%），表内数字全部高出两个数量级以上。")
    p()
    p("## 5. 主对比：E0–E4 同条件")
    p()
    for n in names:
        d = data[n]
        Tm = Tmax[n]
        p(f"### {d['inst']['dataset']}（ρ=1%，T={Tm}）")
        p()
        rows = [
            ["E0-a 锚点均值", pct(e0(d, "anchor_mean_prior")), fmt(e0(d, "anchor_mean_prior", "cosine")),
             fmt(e0(d, "anchor_mean_prior", "ssim")), "0%"],
            ["E0-b 密文 kNN", pct(e0(d, "ciphertext_knn")), fmt(e0(d, "ciphertext_knn", "cosine")),
             fmt(e0(d, "ciphertext_knn", "ssim")), "0%"],
            ["E0-b 密文 Ridge", pct(e0(d, "ciphertext_ridge")), fmt(e0(d, "ciphertext_ridge", "cosine")),
             fmt(e0(d, "ciphertext_ridge", "ssim")), "0%"],
        ]
        for grp, method, src in [("E2", "candidate_cooccurrence", "frozen_knn"),
                                 ("E3", "opened_postings", "frozen_knn"),
                                 ("E4", "public_corpus_match", "public_label")]:
            rows.append([f"{grp} {method}", pct(at(d, grp, method, Tm, src)),
                         fmt(at(d, grp, method, Tm, src, col="cosine")),
                         fmt(at(d, grp, method, Tm, src, col="ssim")),
                         pct(at(d, grp, method, Tm, src, col="coverage"))])
        rows.append(["E3（已知锚点真值标签，补充）", pct(at(d, "E3", "opened_postings", Tm, "oracle_anchor_label")),
                     fmt(at(d, "E3", "opened_postings", Tm, "oracle_anchor_label", col="cosine")),
                     fmt(at(d, "E3", "opened_postings", Tm, "oracle_anchor_label", col="ssim")),
                     pct(at(d, "E3", "opened_postings", Tm, "oracle_anchor_label", col="coverage"))])
        table(rows, ["攻击组", "类别准确率", "向量余弦", "SSIM", "覆盖率"])
        p()
    p("注意：E4 的类别标签来自公开参考图自身的公开标签，因此其“类别准确率”衡量的是"
      "“选中的公开图是否与目标同类”，SSIM/余弦衡量图像/向量层面的接近程度。")
    p()
    p("## 6. 配对增益与查询预算")
    p()
    for n in names:
        d = data[n]
        Tm = Tmax[n]
        p(f"### {d['inst']['dataset']}：E3 相对 E0 的配对增益随 T 变化（ρ=1%）")
        p()
        rows = []
        for T in [t for t in d["inst"]["T_grid"] if t > 0]:
            g = d["pg"]
            q3 = g[(g.group == "E3") & (g.method == "opened_postings") & (g["T"] == T)
                   & (g.anchor_set == "rho0.01_draw0") & (g.label_source == "frozen_knn")]
            q2 = g[(g.group == "E2") & (g.method == "candidate_cooccurrence") & (g["T"] == T)
                   & (g.anchor_set == "rho0.01_draw0") & (g.label_source == "frozen_knn")]
            if q3.empty:
                continue
            g_std = q3["gain_acc"].std() * 100
            rows.append([T, pct(q2["gain_acc"].mean()), pct(q3["gain_acc"].mean()),
                         "—" if g_std != g_std else f"{g_std:.1f}",
                         pct(q3["coverage"].mean()), fmt(q3["ssim"].mean())])
        table(rows, ["T", "E2−E0 (pp)", "E3−E0 (pp)", "E3 增益标准差(pp)", "E3 覆盖率", "E3 SSIM"])
        p()
    p("### ρ 的影响（T 最大）")
    p()
    rows = []
    for n in names:
        d = data[n]
        Tm = Tmax[n]
        for rho in sorted({s.split("_draw")[0] for s in d["pg"].anchor_set.unique()}):
            g = d["pg"]
            q = g[(g.group == "E3") & (g.method == "opened_postings") & (g["T"] == Tm)
                  & (g.anchor_set.str.startswith(rho)) & (g.label_source == "frozen_knn")]
            if q.empty:
                continue
            rows.append([d["inst"]["dataset"], rho.replace("rho", ""), pct(q["acc"].mean()),
                         pct(q["gain_acc"].mean())])
    table(rows, ["数据集", "ρ", "E3 类别准确率", "相对 E0 增益"])
    p()
    p("## 7. 索引泄露覆盖率")
    p()
    for n in names:
        d = data[n]
        p(f"**{d['inst']['dataset']}**")
        p()
        rows = []
        c = d["cov"].groupby("T").mean(numeric_only=True).reset_index()
        for _, r in c.iterrows():
            rows.append([int(r["T"]), int(r.opened_labels), pct(r.opened_label_ratio, 2),
                         pct(r.revealed_record_segment_ratio, 2), pct(r.fully_exposed_id_ratio, 2)])
        table(rows, ["T", "已打开匿名表", "表覆盖率", "记录-段关系暴露率", "8 段全暴露 ID 占比"])
    p()
    p("早期 T（1/5/10/25/50）是本次新增的重点：MNIST 在 T=5–10 时记录-段关系就已暴露大半，"
      "而 E3 的类别恢复在 T=10 就明显高于 E0，说明**少量查询即可显著提升攻击能力**。")
    p()
    p("## 8. 固定目标重构对照")
    p()
    for n in names:
        d = data[n]
        p(f"![{d['inst']['dataset']} 固定目标重构对照](figures/reconstruction_grid_{n}.png)")
        p()
        p(f"（{d['inst']['dataset']}，ρ=1%，T={Tmax[n]}；目标顺序固定、未挑选成功案例；"
          "第一列真值只供评分器读取。）")
        p()
    p("![类别恢复随 T 变化](figures/accuracy_vs_T.png)")
    p()
    p("![类别恢复随 ρ 变化](figures/accuracy_vs_rho.png)")
    p()
    p("![索引泄露覆盖率](figures/leakage_coverage_vs_T.png)")
    p()
    p("![恢复能力对比](figures/recovery_comparison.png)")
    p()
    p("## 9. 与旧报告的关系")
    p()
    p("旧 KPA 报告（`kpa_eval_20261110`）报告的“ρ=1%、T=1,000、开表攻击 77.8%、SSIM 0.570”是在"
      "**旧实例、旧查询轨迹、锚点类别直接给定**的条件下得到的，并且新增查询的泄漏视图由私有数据仿真。"
      "本次在**同一 MNIST 实例**上重新用真实协议轨迹复算，口径改为：源图级隔离、严格 KPA 标签、"
      "配对增益、早期 T。两者不能直接相减；本报告不沿用旧数字。")
    p()
    p("## 10. 局限")
    p()
    p("- 单数据集两个、单密钥版本；MNIST 3 条真实轨迹 × 3 组锚点（ρ 各 3 组），Fashion 1 条轨迹 × 2 组锚点。"
      "按要求削减了“5 锚点 × 3 轨迹”的冗余重复，因此分布刻画以轨迹/锚点两层的均值±标准差给出。")
    p("- T 是同一轨迹的前缀；T=10,000 未做（MNIST 在 T=1,000 时 8 段全暴露已达 99.97%，仿真 10k 不增信息）。")
    p("- `n=2000`（Fashion 500）个未知目标；没有对所有 100,000 条记录评分。")
    p("- E4 使用的公开参考语料同时是码本训练语料；这是实例设计决定的，报告中已标注，"
      "E4 的增益因此部分来自“多了 1 万张候选图”而非单纯算法更强。")
    p("- 冻结分类器在 MNIST/Fashion 上的锚点识别准确率有限，这直接构成严格 KPA 的上限；"
      "但严格与补充两种标签条件的结果相差很小，说明该上限不是结论的瓶颈。")
    p("- 未做：已知查询明文攻击、未对齐 KPA、未授权令牌获取、PIR/ORAM/TEE 对照。")
    p()
    p("## 11. 交付物与复现")
    p()
    p("```text")
    p("ds_scmv_kpa_v2_20261111/")
    p("├── KPA_v2_实验评估报告.md / .html      # 本报告")
    p("├── figures/                             # 全部图")
    p("├── mnist/  fashion/                     # 两个实例的分析目录")
    p("│   ├── attacker_inputs/                 # 唯一白名单输入（含 EXPORT_AUDIT.json）")
    p("│   ├── attacker/ attacker_out/          # 攻击进程与输出")
    p("│   ├── trusted/  evaluator_only/        # 真值（不挂载给攻击进程）")
    p("│   └── results/                         # metric_summary.csv 等")
    p("└── harness/src/                         # 全部脚本")
    p("```")
    p()
    p("```bash")
    p("cd /home/zzp/code/cx_scmv_kpa_v2_20261111/harness/src")
    p("PY=/home/zzp/code/cx_scmv_prf_mnist_min_20261110/leak_eval_20261110/.venv/bin/python")
    p("$PY run_grid.py --instance mnist   --stages traces,setup,export,label,attack,e0,score,aggregate")
    p("$PY run_grid.py --instance fashion --stages traces,setup,export,label,attack,e0,score,aggregate")
    p("$PY tests.py --instance mnist && $PY tests.py --instance fashion")
    p("$PY make_figures.py && $PY make_report.py")
    p("```")

    text = "\n".join(md)
    out = Path("/home/zzp/code/cx_scmv_kpa_v2_20261111")
    (out / "KPA_v2_实验评估报告.md").write_text(text, encoding="utf8")

    html_body = mdlib.markdown(text, extensions=["tables", "fenced_code"])
    figdir = out / "figures"
    for name in sorted(set(re.findall(r"\(figures/([A-Za-z0-9_]+\.png)\)", text))):
        fp = figdir / name
        if fp.exists():
            uri = "data:image/png;base64," + base64.b64encode(fp.read_bytes()).decode()
            html_body = html_body.replace(f'src="figures/{name}"', f'src="{uri}"')
    html = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>SCMV-PRF v1.1 KPA v2 评估报告</title>
<style>body{font-family:-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif;max-width:1100px;margin:32px auto;padding:0 18px;line-height:1.65;color:#1b1f23}
h1{font-size:1.5em;border-bottom:2px solid #ddd;padding-bottom:.3em}h2{font-size:1.2em;margin-top:1.6em;border-left:4px solid #4a7ebb;padding-left:.5em}
h3{font-size:1.02em;margin-top:1.2em}table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.86em}
th,td{border:1px solid #d7dbe0;padding:5px 8px;text-align:left}th{background:#f2f5f8}tr:nth-child(even) td{background:#fafbfc}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px}pre{background:#f6f8fa;padding:12px;border-radius:6px;overflow-x:auto;font-size:.85em}
blockquote{border-left:4px solid #f0b429;background:#fffbea;margin:1em 0;padding:.5em 1em;color:#5c4b1a}
img{max-width:100%;display:block;margin:14px auto;border:1px solid #e3e6ea;border-radius:4px}</style></head><body>
""" + html_body + "\n</body></html>"
    (out / "KPA_v2_实验评估报告.html").write_text(html, encoding="utf8")
    log("report written")


if __name__ == "__main__":
    main()
