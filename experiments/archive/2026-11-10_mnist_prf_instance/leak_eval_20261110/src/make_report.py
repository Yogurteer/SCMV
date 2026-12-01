"""Build the final Markdown + self-contained HTML report from the saved artifacts."""
import base64
import json
import re
from pathlib import Path

import markdown as mdlib
import pandas as pd

from leak_common import FIG, OUT, RES, log

md = []


def p(s=""):
    md.append(s)


A = pd.read_csv(RES / "static_metrics.csv").set_index("arm")
aprobe = json.loads((RES / "static_probe.json").read_text())
cov = pd.read_csv(RES / "leakage_coverage.csv")
rec = pd.read_csv(RES / "neighbor_recall.csv")
met = pd.read_csv(RES / "reconstruction_metrics.csv")
rob = pd.read_csv(RES / "reconstruction_robustness.csv")
wgrid = pd.read_csv(RES / "gw_weight_sensitivity.csv")
camp = json.loads((RES / "query_campaign_main.json").read_text())
ck = json.loads((RES / "config_checks.json").read_text())


def _row(df, T, view, tb=None):
    m = (df["T"] == T) & (df["view"] == view)
    if tb is not None:
        m &= (df["tie_break"] == tb)
    return df[m].iloc[0]


def r10(T, v, tb=None):
    return float(_row(rec, T, v, tb)["recall_at_10"])


def pur(T, v, tb=None):
    return float(_row(rec, T, v, tb)["neighbor_class_purity_at_10"])


def gmet(T, v):
    return _row(met, T, v)


def rb(T, v):
    return _row(rob, T, v)


prior = float(met[met.method == "class_prior"]["class_acc"].iloc[0])
rand_acc = float(met[met.method == "random_assignment"]["class_acc"].iloc[0])
rand_ssim = float(met[met.method == "random_assignment"]["ssim_mean"].iloc[0])
oracle = float(met["oracle_ssim_pool"].iloc[0])
shuf_id = float(met[met.method == "shuffled_id_control"]["class_acc"].iloc[0])
shuf_g = float(met[met.method == "shuffled_graph_control"]["class_acc"].iloc[0])
shuf_g_ssim = float(met[met.method == "shuffled_graph_control"]["ssim_mean"].iloc[0])
covmap = {int(r["T"]): r for _, r in cov.iterrows()}
comb5 = rb(1000, "combined_0.5/0.3/0.2")
n500 = pd.read_csv(RES / "reconstruction_robustness_n500.csv")
n500c = n500[(n500["T"] == 1000) & (n500.view == "combined_0.5/0.3/0.2")].iloc[0]
w500 = pd.read_csv(RES / "gw_weight_sensitivity_n500.csv")
conf = json.loads((RES / "purity_confound_check.json").read_text())

name_map = {
    "opened_labels": "全部已打开列表 + 匿名标签",
    "candidate_votes": "Top-300 候选 + 碰撞票数",
    "candidate_membership": "仅 Top-300 候选",
    "combined": "组合视图",
}

p("# SCMV-PRF v1.1 MNIST 实例：静态密文与查询泄露下的图像隐私泄露实验（实验 A / B）")
p()
p("实例目录：`/home/zzp/code/cx_scmv_prf_mnist_min_20261110`　实验目录：`leak_eval_20261110/`　"
  "密钥版本 `e=1`　维度 `d=784`　数据库 `N=100,000`")
p()
p("> 本报告只包含与需求方确认过的两个实验：**A 静态密文类别泄露** 与 "
  "**B 查询泄露下的近似图像恢复**。实验 C（已知明文锚点 KPA）不在本次范围内。")
p()
p("## 0. 结论摘要")
p()
p(f"1. **实验 A（COA，静态密文）没有发现任何可提取的类别结构。** 5,000 条真实数据密文行经 "
  f"PCA(50)+UMAP(2)+KMeans(10) 后 ARI={A.loc['ciphertext','kmeans_ari']:.4f}、"
  f"NMI={A.loc['ciphertext','kmeans_nmi']:.4f}，与同尺寸 i.i.d. 均匀负对照 "
  f"(ARI={A.loc['random_control','kmeans_ari']:.4f}) 无法区分；监督线性探针 5 折准确率 "
  f"{A.loc['ciphertext','logreg_cv_acc']*100:.1f}%（随机对照 {A.loc['random_control','logreg_cv_acc']*100:.1f}%），"
  f"而同样流程作用于明文向量得到 ARI={A.loc['plaintext','kmeans_ari']:.4f}、探针 "
  f"{A.loc['plaintext','logreg_cv_acc']*100:.1f}%，说明流程本身能检出结构。")
p(f"2. **实验 B（查询泄露）确实泄露了语义类别与邻域结构。** 同一密钥版本上累计 1,000 次真实合法查询后，"
  f"服务器可见的开表 ID 与碰撞票数使得："
  f"{covmap[1000]['ids_with_all_8_segments']*100:.2f}% 的数据库记录 8 段匿名格子被完全观察；"
  f"由泄露重建的 Top-10 邻居中 **{pur(1000,'combined')*100:.1f}% 与目标同属一个数字类别**（类先验 10.1%），"
  f"近邻 Recall@10 = {r10(1000,'combined')*100:.1f}%（随机 0.01%）。")
p(f"3. **但在没有 (ID, 明文) 配对锚点的条件下，这不足以恢复具体图像。** "
  f"以泄露相似图为一方、公开参考图的真实余弦几何为另一方做 Gromov–Wasserstein 对齐，"
  f"逐 ID 类别恢复在 5 次独立抽样下均值为 {comb5['class_acc_mean']*100:.1f}%"
  f"±{comb5['class_acc_std']*100:.1f}%（范围 "
  f"{comb5['class_acc_min']*100:.1f}%–{comb5['class_acc_max']*100:.1f}%），"
  f"类先验 {prior*100:.1f}%、随机匹配 {rand_acc*100:.1f}%；SSIM "
  f"{comb5['ssim_mean']:.3f}（随机 {rand_ssim:.3f}，该 300 张公开图库的 oracle 上限 {oracle:.3f}）；"
  f"ID 打乱对照 {shuf_id*100:.1f}%、相似图数值打乱对照 {shuf_g*100:.1f}%。"
  f"把目标数提高到计划上限 500 后为 {n500c['class_acc_mean']*100:.1f}%±{n500c['class_acc_std']*100:.1f}%，"
  f"与 300 节点一致但方差收窄，说明 ~18% 是该方法的稳定水平。"
  f"协议单次抽样可以偶然达到 {float(gmet(1000,'combined')['class_acc'])*100:.1f}%"
  f"（报告已标注该点位于分布尾部），但权重网格上结果在 {wgrid.class_acc.min()*100:.1f}%–"
  f"{wgrid.class_acc.max()*100:.1f}% 间波动，**不能据此声称“已恢复 MNIST 数字轮廓”**。")
p(f"4. **因此正确的表述是**：静态 PRF 遮罩未暴露可轻易提取的类别结构；累计索引访问泄露（开表 ID、"
  f"碰撞票数、候选关系）会导致**类别与邻域层面的语义泄露**，但在无配对辅助数据时未能转化为逐 ID 的可靠"
  f"图像近似；这不等于“抗反演”，也不等于“泄露已被消除”。")
p()
p("---")
p()
p("## 1. 实例核实与实验口径")
p()
p("完整的自动核验清单见 `results/config.md` 与 `results/config_checks.json`。与实验计划不一致、必须先声明的三点：")
p()
p("| 项目 | 实验计划写法 | 本实例实测 | 处理 |")
p("|---|---|---|---|")
p("| 明文维度 | 768（并要求查明 784→768 删了哪些像素） | **d = 784** | 本实例**没有降维**：完整 784 维经"
  "**公开像素置换**后 L2 归一化。图像显示只是“撤销公开置换”，不存在未知的 16 维，不需要猜测。 |")
p("| 密文矩阵 | 1,558（或 1,588） | **[100800, 1599]** | 实际 `n=b·s=41×39=1599`、`ℓ=κ=785`、冗余 29；"
  "按真实参数记录。 |")
p("| 行语义 | 需分离簇心与数据库行 | `Phat[0:800]`=800 条私有簇心；`Phat[800:100800]`=100,000 条数据库行 | "
  "实验只取后 100,000 行。 |")
p()
p("其它实测口径：")
p()
p("- 每段格子 2,500、每段探测 `t=75`（3%）、精排候选 `B=300`、Top-`k=10`、域 `p=2^31−1`、`Δ=8192`、"
  "`numpy.rint`(ties-to-even)；")
p(f"- 数据库 = {ck['db_original_records']:,} 条原始 MNIST train 图 + {ck['db_augmented_records']:,} 条旋转/平移增强，"
  f"源图 {ck['db_source_unique']:,} 个；")
p(f"- 码本训练语料 = {ck['codebook_train_size']:,} 张（每类 1,000），与数据库源图重叠 "
  f"**{ck['db_source_vs_codebook_train_overlap']}**；该集合同时用作**公开参考图库**（公开、与 DB 源图完全不重叠）；")
p(f"- 查询 = {ck['query_count_used']:,} 条 MNIST **test** 图（前 20 条复用实例原有查询，其余随机抽取）；"
  f"数据库取自 MNIST **train** 划分，两者按构造不共享图像；")
p("- 真实标签与原图**只用于评估**；攻击算法从不读取它们。")
p()
p("### 1.1 实验 B 的数据是真实执行，不是仿真")
p()
p(f"- 在同一密钥版本 `e=1` 上串行跑了 **{camp['n_queries']} 次真实两轮协议**（真实 TCP 载荷、真实 EMVP①、"
  f"真实开表计票、真实 EMVP②、真实客户端解码），平均 {camp['timings']['mean_online_loopback_ms']:.1f} ms/查询"
  f"（本机 loopback，不含 WAN）；")
p(f"- 每次查询使用全新一次性掩码对，pool_id 命名空间 {camp['pool_range'][0]}–{camp['pool_range'][1]}，"
  f"与实例已消费的 0–19 及保留区间完全不相交；")
p(f"- 正确性核验：前 {len(camp['verification'])} 条查询的 800 个簇心距离、300 个候选精排分数与明文精确计算"
  f"**逐比特一致**；重放前 20 条查询得到的探测格子与实例原始存档 `results/q000..q019` **完全一致**"
  f"（`{camp['archived_20_probe_cells_reproduced']}`）。")
p()
p("---")
p()
p("## 2. 实验 A：静态密文的类别信息泄露")
p()
p("### 2.1 设置")
p()
p("- 从 **100,000 条数据密文行**中按固定种子随机取 5,000 条（`Phat` 行 800..100799），不含簇心行；")
p("- 有限域元素 → 固定数值表示：对称映射到 `[-(p-1)/2,(p-1)/2]` 再除以 `(p-1)/2`（≈[-1,1]）；")
p("- `PCA(50)` → `UMAP(2)`（n_neighbors=15, min_dist=0.1, 固定种子）与 `KMeans(10)`（n_init=10）；")
p("- 三个对照臂：**明文向量**（`inputs/db.npy` 同 5,000 行）、**真实密文**、**同尺寸 i.i.d. 均匀负对照**；")
p("- 真实数字标签只在评估时用于 ARI / NMI / 交叉验证准确率。")
p()
p("### 2.2 结果")
p()
p("| 臂 | 维度 | KMeans ARI | KMeans NMI | 线性探针 5 折准确率 | PCA(50) 解释方差比 | 单分量最大 ANOVA F |")
p("|---|---|---|---|---|---|---|")
for arm, name in [("plaintext", "明文向量"), ("ciphertext", "真实静态密文"), ("random_control", "随机负对照")]:
    r = A.loc[arm]
    p(f"| {name} | {int(r.n_features)} | {r.kmeans_ari:.4f} | {r.kmeans_nmi:.4f} | "
      f"{r.logreg_cv_acc*100:.2f}% | {r.pc50_explained_variance_ratio:.4f} | {r.max_pc_anova_F:.2f} |")
p()
p("![实验 A：明文 / 密文 / 随机对照的 PCA(50)+UMAP(2) 投影](figures/static_clusters.png)")
p()
p("![实验 A：三项指标对照](figures/experiment_a_metrics.png)")
p()
p(f"补充统计（`results/static_probe.json`）：密文元素对 `F_p` 均匀分布的 KS 检验 "
  f"D={aprobe['uniformity_ks']['statistic']:.5f}, p={aprobe['uniformity_ks']['pvalue']:.3f}"
  f"（{aprobe['uniformity_ks']['n_values']:,} 个元素）；行均值理论期望 "
  f"{aprobe['ciphertext_row_mean']['expected']:.1f}、实测 {aprobe['ciphertext_row_mean']['observed']:.1f}，"
  f"行均值对类别的单因素 ANOVA F={aprobe['ciphertext_row_mean']['anova_F_vs_label']:.3f}"
  f"（p={aprobe['ciphertext_row_mean']['p']:.3f}）；同样统计在明文行均值上 "
  f"F={aprobe['plaintext_row_mean_anova_F_vs_label']:.1f}"
  f"（p={aprobe['plaintext_row_mean_anova_p']:.1e}）。")
p()
p("### 2.3 解释与边界")
p()
p("- 密文臂在**全部指标**上都与随机负对照重合，而明文臂明显可分（ARI 0.32、探针 82.6%）。这说明不是分析流程失效，"
  "而是静态密文行 `P_row·D + R_row` 中逐行 PRF 遮罩 `R_row` 使该行数值上等价于均匀随机向量，"
  "任何基于数值统计（PCA/ICA/聚类/线性分类）的静态攻击都拿不到信号。")
p("- 这只能说明**该类静态聚类攻击未发现有效语义信号**，不构成“所有 COA 反演都不可行”的证明；它也不涉及查询日志。")
p()
p("---")
p()
p("## 3. 实验 B：查询泄露下的近似图像恢复")
p()
p("### 3.1 攻击者可见的泄露")
p()
p("服务器视角逐查询记录：本轮打开的 **600 个匿名格子标签**（8 段 × 75）、这些标签背后的**完整倒排 ID 列表**、"
  "由此累计的**碰撞票数**、以及 **Top-300 候选 ID**。攻击者**不可见**：查询明文、簇心明文距离、最终 Top-10 分数、"
  "私有簇心/码本、任何 (ID, 明文) 配对。")
p()
p("### 3.2 匿名标签覆盖率")
p()
p("| T | 已打开匿名表 | 表覆盖率 | ID–分段关系暴露率 | 8 段全暴露的 ID | 目标 ID 8 段全暴露 |")
p("|---|---|---|---|---|---|")
for T in [0, 100, 200, 1000]:
    r = covmap[T]
    p(f"| {T} | {int(r.opened_labels_distinct):,} / 20,000 | {r.opened_label_fraction*100:.2f}% | "
      f"{r.id_segment_relations_exposed*100:.4f}% | {r.ids_with_all_8_segments*100:.3f}% | "
      f"{r.target_full8*100:.1f}% |")
p()
p("这些比例与方案 §6.4 的估算（约 100 次查询后 ~68%、200 次后 ~98% 的记录暴露全部 8 段匿名格子码）量级一致，"
  "本实例在 T=100 时略快（86%），原因是查询集中覆盖了主要聚类区域。")
p()
p("### 3.3 相似图与几何恢复")
p()
p("三种攻击视图 + 组合视图，对 300 个固定目标 ID 恢复其近邻与类别。**这是本实验最重要的正面结果**：")
p()
p("| T | 视图 | 近邻 Recall@10 | Top-10 邻居类别纯度 | 类先验 |")
p("|---|---|---|---|---|")
for T in [100, 200, 1000]:
    for v, tb in [("candidate_membership", "none"), ("candidate_votes", "candidate_membership"),
                  ("opened_labels", "none"), ("opened_labels", "candidate_votes"), ("combined", "none")]:
        r = _row(rec, T, v, tb)
        extra = "（票数破平）" if tb == "candidate_votes" else ""
        p(f"| {T} | {name_map[v]}{extra} | {r['recall_at_10']*100:.2f}% | "
          f"{r['neighbor_class_purity_at_10']*100:.2f}% | {r['class_prior_match']*100:.2f}% |")
p()
p("要点：")
p()
p(f"- **仅凭 Top-300 候选**几乎不泄露几何（Recall@10 {r10(100,'candidate_membership')*100:.2f}% → "
  f"{r10(1000,'candidate_membership')*100:.2f}%），这与方案 §6.4 说“候选集只给粗粒度近似相似性”一致；")
p(f"- **碰撞票数**（服务器由开表结果自行计票）把 Recall@10 拉到 {r10(1000,'candidate_votes')*100:.1f}%；"
  f"**开表标签相等性**给出 {r10(1000,'opened_labels')*100:.1f}%，用票数破平后 "
  f"{r10(1000,'opened_labels','candidate_votes')*100:.1f}%；随机 top-10 的期望召回为 0.01%，"
  f"即泄露带来约 **2,000 倍** 的几何恢复优势；")
p(f"- **类别纯度**是本实验最关键的发现：泄露重建的 Top-10 邻居有 "
  f"{pur(1000,'combined')*100:.1f}% 与目标同类别（类先验 10.1%），且在 T=100 时已饱和，"
  f"说明**语义类别信息几乎完整地体现在开表 ID 与票数里**，与方案 §6.4“类别等结构语义不获无条件保护”的判断一致。")
p()
p(f"两项排除性检查（`results/purity_confound_check.json`）：")
p()
p(f"- **不是同源增强的假象**：把相似度限制在 300 个目标彼此之间时，Top-10 邻居中与目标同源"
  f"（同一张 MNIST 源图的旋转/平移副本）的比例为 {conf['leak_top10_same_source_mean']*100:.1f}%，"
  f"因此全库 86% 的纯度来自“真正近邻落在同一匿名格子”，而不是复制样本带来的标签重复；")
p(f"- **但诱发子图明显更弱**：同样在 300 个目标之间，Top-10 邻居的同类率只有 "
  f"{conf['leak_top10_same_class_mean']*100:.1f}%（全库池 {pur(1000,'combined')*100:.1f}%）。"
  f"GW 只能在 300（或 500）个节点构成的诱发子图上工作，该子图的类别信号远弱于全库邻域——"
  f"这是 §3.4 中 GW 效果有限的直接原因，也是“泄露存在 ≠ 可恢复图像”的具体机制。")
p()
p("### 3.4 Gromov–Wasserstein 对齐公开参考图")
p()
p("攻击流程：泄露相似图（300×300）↔ 公开参考图库（从 10,000 张公开 MNIST 中固定抽 300 张，与 DB 源图完全不重叠）"
  "的真实余弦几何；`POT.ot.gromov.gromov_wasserstein`（square_loss，两域代价各自均值归一化，max_iter=200）；"
  "每个目标 ID 取耦合矩阵中质量最大的参考图作为“近似重构”。")
p()
p("#### 3.4.1 协议单次抽样（实验计划指定的做法）")
p()
p("| T | 视图 | 类别恢复准确率 | SSIM | GW 状态 |")
p("|---|---|---|---|---|")
for T in [0, 100, 200, 1000]:
    for v in ["opened_labels", "candidate_votes", "candidate_membership", "combined"]:
        if T == 0 and v != "combined":
            continue
        r = gmet(T, v)
        p(f"| {T} | {name_map[v]} | {r['class_acc']*100:.1f}% | {r['ssim_mean']:.3f} | {r['gw_status']} |")
p(f"| 基线 | 类先验（全部判为多数类） | {prior*100:.1f}% | — | — |")
p(f"| 基线 | 随机匹配（20 次随机双射） | {rand_acc*100:.1f}% | {rand_ssim:.3f} | — |")
p(f"| 对照 | ID 打乱（GW 指派 vs 随机重标号） | {shuf_id*100:.1f}% | — | — |")
p(f"| 对照 | 相似图数值打乱（保持数值分布） | {shuf_g*100:.1f}% | {shuf_g_ssim:.3f} | — |")
p()
p(f"公开参考库这 300 张图的 **oracle SSIM 上限**（每次都选最像的那张）为 {oracle:.3f}，"
  f"随机匹配 {rand_ssim:.3f}。")
p()
p("#### 3.4.2 5 次独立抽样的稳健性（主要证据）")
p()
p("300 个节点的一次抽样太小，因此把“目标 ID”和“公开参考图”各自独立重抽 5 次：")
p()
p("| T | 视图 | 类别准确率 均值±标准差 | 最小–最大 | SSIM 均值 |")
p("|---|---|---|---|---|")
for T in [100, 200, 1000]:
    for v in ["opened_labels", "candidate_votes", "candidate_membership", "combined_0.5/0.3/0.2"]:
        r = rb(T, v)
        nm = "组合视图 (0.5/0.3/0.2)" if v.startswith("combined") else name_map[v]
        p(f"| {T} | {nm} | {r['class_acc_mean']*100:.1f}% ± {r['class_acc_std']*100:.1f}% | "
          f"{r['class_acc_min']*100:.1f}%–{r['class_acc_max']*100:.1f}% | {r['ssim_mean']:.3f} |")
p()
p(f"把目标数提高到实验计划允许的上限 500（3 次独立抽样，T=1000）后，组合视图为 "
  f"**{n500c['class_acc_mean']*100:.1f}% ± {n500c['class_acc_std']*100:.1f}%**"
  f"（{n500c['class_acc_min']*100:.1f}%–{n500c['class_acc_max']*100:.1f}%），SSIM "
  f"{n500c['ssim_mean']:.3f}；权重网格 {w500.class_acc.min()*100:.1f}%–{w500.class_acc.max()*100:.1f}%。"
  f"均值与 300 节点一致、方差明显收窄，说明 **~18% 是该方法稳定的水平**，"
  f"远低于邻居类别纯度的 {pur(1000,'combined')*100:.1f}%，也远不足以支持“轮廓恢复”。")
p("#### 3.4.3 组合权重敏感性（T=1000）")
p()
p("| w_label | w_votes | w_cands | 类别准确率 |")
p("|---|---|---|---|")
for _, r in wgrid.sort_values("class_acc", ascending=False).iterrows():
    p(f"| {r['w_label']:.1f} | {r['w_votes']:.1f} | {r['w_cands']:.1f} | {r['class_acc']*100:.1f}% |")
p()
p("### 3.5 示例：真实原图 / GW 匹配的公开图 / 随机公开图")
p()
p("![实验 B：逐 ID 的重构对照（T=1000，组合视图，固定抽样的前 16 个目标，未挑选成功案例）]"
  "(figures/reconstruction_grid.png)")
p()
p("匹配图是**公开图库中的近似替身**，不是逐像素解密结果；图中既有对齐正确的例子，也有明显错误。")
p()
p("![实验 B：四联总览](figures/experiment_b_curves.png)")
p()
p("![实验 B：匹配图的 SSIM](figures/experiment_b_ssim.png)")
p()
p("### 3.6 解释")
p()
p(f"- **信息确实泄露**：类别纯度 {pur(1000,'combined')*100:.1f}%、Recall@10 {r10(1000,'combined')*100:.1f}%、"
  f"8 段全暴露记录比例 {covmap[1000]['ids_with_all_8_segments']*100:.2f}%。这足以支持"
  f"“累计开表泄露会被滥用为语义/邻域推断”的结论。")
p(f"- **但“知道它和谁像”不等于“知道它是谁”**：没有任何 (ID, 明文) 锚点时，攻击者必须靠公开几何做无配对对齐。"
  f"GW 在这个 300 节点、边极稀疏的图上不稳定：均值 {comb5['class_acc_mean']*100:.1f}%，"
  f"标准差 {comb5['class_acc_std']*100:.1f}%，单次可到 {comb5['class_acc_max']*100:.1f}%，"
  f"也可低到 {comb5['class_acc_min']*100:.1f}%（n=500 时 {n500c['class_acc_mean']*100:.1f}%"
  f"±{n500c['class_acc_std']*100:.1f}%）；权重网格 {wgrid.class_acc.min()*100:.1f}%–"
  f"{wgrid.class_acc.max()*100:.1f}%。因此**本次没有复现出稳定的 MNIST 数字轮廓恢复**。")
p(f"- **SSIM** 与随机匹配相差 {comb5['ssim_mean']-rand_ssim:+.3f}，且远低于 oracle 上限 {oracle:.3f}，"
  f"说明即使类别偶尔对，笔画轮廓也没有被恢复。")
p("- 与方案 §6.4 的预期对照：码本私有化确实阻断了“匿名标签 → 公共格子编号 → 直接读出几何码”的路径；"
  "但开表 ID 与票数本身仍给出类别与邻域，属于**泄露函数内**的信息。**本次实验不能证明该泄露可被消除，"
  "只能说明在所测的无锚点攻击下它没有转化为逐 ID 图像恢复。**")
p()
p("---")
p()
p("## 4. 结论（对应实验计划第 6 节的写法）")
p()
p("- **实验 A 接近随机、实验 B 的类别/邻域泄露随 T 明显增长、但图像恢复未成功。** 说明：静态 PRF 遮罩没有暴露"
  "可轻易提取的类别结构；累计索引访问泄露会导致**语义与邻域层面的信息泄露**；但在没有配对辅助数据的条件下，"
  "本次攻击**未能**把这些泄露转化为可靠的逐 ID 图像近似。")
p("- 因此**不能**声称“该实例抗反演”，也**不能**声称“查询泄露无害”。正确的结论边界是："
  "**当前测试的攻击（COA 静态聚类 + 无锚点 GW 对齐）在给定数据、辅助信息与预算下未成功恢复图像**。")
p(f"- 若要定量说明“泄露是否可被利用”，下一步应做**实验 C（KPA 锚点）**：本次测得的类别纯度 "
  f"{pur(1000,'combined')*100:.1f}% 意味着一旦存在少量已知 (ID, 明文) 锚点，这些泄露可直接转成 kNN 类别/向量预测——"
  f"这正是同类评估里最容易出现“模糊数字轮廓”的设置，但它验证的是 KPA 风险，不能混入 COA。")
p()
p("---")
p()
p("## 5. 交付物")
p()
p("| 文件 | 内容 |")
p("|---|---|")
p("| `results/config.md` | 实例核实、预处理链、数据划分清单（自动生成） |")
p("| `figures/static_clusters.png` | 明文 / 密文 / 随机对照的 PCA(50)+UMAP(2) 并排散点 |")
p("| `results/static_metrics.csv` | ARI / NMI / 线性探针 / 解释方差 / ANOVA |")
p("| `results/static_probe.json` | 均匀性检验与行统计 |")
p("| `results/leakage_coverage.csv` | 匿名标签覆盖率 |")
p("| `results/neighbor_recall.csv` | 三种视图 + 组合视图的 Recall@10、类别纯度 |")
p("| `results/reconstruction_metrics.csv` | GW 类别恢复 / SSIM / 基线与对照 |")
p("| `results/reconstruction_robustness.csv` | 5 次独立抽样的均值/标准差/范围 |")
p("| `results/reconstruction_robustness_n500.csv` | 500 目标 / 3 次独立抽样（n=300 的对照） |")
p("| `results/gw_weight_sensitivity.csv` | 组合权重敏感性 |")
p("| `results/purity_confound_check.json` | 同源增强混淆检查与诱发子图对比 |")
p("| `figures/reconstruction_grid.png` | 原图 / GW 匹配公开图 / 随机公开图 |")
p("| `figures/experiment_b_curves.png` | 覆盖率、Recall、类别纯度、类别恢复四联图 |")
p("| `figures/experiment_b_ssim.png` | SSIM 随 T 变化 |")
p("| `raw/leak_q*.npz` | 1,000 次真实查询的服务器可见泄露原始记录 |")
p("| `src/*.py` | 全部可复现脚本 |")
p()
p("## 6. 复现")
p()
p("```bash")
p("cd /home/zzp/code/cx_scmv_prf_mnist_min_20261110")
p("# 1) 真实查询采集（会消耗新的 1,000 个一次性掩码对，命名空间 7000000-7000999）")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/run_queries.py --n-queries 1000 --pool-base 7000000 --tag main")
p("# 2) 泄露视图重建 + 覆盖率 + 近邻召回")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/exp_b_attack.py --tag main --ts 0,100,200,1000")
p("# 3) GW 对齐与对照")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/exp_b_gw.py --tag main --ts 0,100,200,1000")
p("# 4) 稳健性（5 次独立抽样 + 权重敏感性）")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/exp_b_robust.py --reps 5")
p("# 5) 实验 A、图表、配置文档、报告")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/exp_a_static.py")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/make_figures.py")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/make_config_doc.py")
p("./leak_eval_20261110/.venv/bin/python leak_eval_20261110/src/make_report.py")
p("```")
p()
p("## 7. 限制")
p()
p("- 单数据集（MNIST）、单密钥版本、单查询轨迹；T 的取值是嵌套前缀，不是 1000 次独立重复实验。")
p("- 目标 ID 抽样 300、公开参考图抽样 300；重复 5 次只能刻画**抽样**方差，不能刻画超参不确定性。")
p("- GW 使用固定的 `square_loss`、均值归一化与 `max_iter=200`；换损失/初始化可能改变结果。")
p("- 类别纯度与 Recall@10 使用真实标签/向量**仅作评估**，攻击端未使用。")
p("- 数据库含 50% 同源增强样本（同一源图的旋转/平移）；类别纯度已做同源检查（§3.3，同源占 0.0%），"
  "但近邻 Recall@10 未做“去除同源”的分层统计，可能**高估**召回。")
p("- 未做实验 C（KPA 锚点）、未做像素级（生成式）反演、未测真实 WAN、未跨派生码本实例验证。")
p("- 本实验与 1D-SLSN 密码假设的强度无关，不构成对方案安全性证明的支持或反驳。")

text = "\n".join(md)
(RES / "SCMV_PRF_v1_1_MNIST_泄露实验报告.md").write_text(text, encoding="utf8")

html_body = mdlib.markdown(text, extensions=["tables", "fenced_code", "toc"])


def embed(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


for name in sorted(set(re.findall(r"\(figures/([A-Za-z0-9_]+\.png)\)", text))):
    html_body = html_body.replace(f'src="figures/{name}"', f'src="{embed(FIG / name)}"')

html = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>SCMV-PRF v1.1 MNIST 泄露实验报告（实验 A / B）</title>
<style>
body{font-family:-apple-system,"Segoe UI","Noto Sans CJK SC",sans-serif;max-width:1080px;margin:32px auto;padding:0 18px;line-height:1.65;color:#1b1f23}
h1{font-size:1.55em;border-bottom:2px solid #ddd;padding-bottom:.35em}
h2{font-size:1.25em;margin-top:1.7em;border-left:4px solid #4a7ebb;padding-left:.5em}
h3{font-size:1.05em;margin-top:1.3em}
h4{font-size:.98em;margin-top:1.1em}
table{border-collapse:collapse;width:100%;margin:1em 0;font-size:.88em}
th,td{border:1px solid #d7dbe0;padding:5px 8px;text-align:left}
th{background:#f2f5f8}
tr:nth-child(even) td{background:#fafbfc}
code{background:#f3f4f6;padding:1px 4px;border-radius:3px;font-size:.92em}
pre{background:#f6f8fa;padding:12px;border-radius:6px;overflow-x:auto;font-size:.85em}
blockquote{border-left:4px solid #f0b429;background:#fffbea;margin:1em 0;padding:.5em 1em;color:#5c4b1a}
img{max-width:100%;display:block;margin:14px auto;border:1px solid #e3e6ea;border-radius:4px}
</style></head><body>
""" + html_body + "\n</body></html>"
(RES / "SCMV_PRF_v1_1_MNIST_泄露实验报告.html").write_text(html, encoding="utf8")
log("report written")
