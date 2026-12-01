"""Build the Chinese audit report and query summary from completed result files."""
import csv,json,re,statistics as st
from pathlib import Path
from markdown_it import MarkdownIt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];R=ROOT/"results"
def read(name):return [json.loads(x) for x in (R/name).read_text(encoding="utf8").splitlines()]
raw=read("anchor_metrics.jsonl");quant=read("quantizer_metrics.jsonl");queries=read("known_query_metrics.jsonl")
with (R/"metric_summary.csv").open(encoding="utf-8-sig",newline="") as f: summary=list(csv.DictReader(f))
def s(rho,T,m):
    z=[r for r in summary if float(r["rho"])==rho and int(r["T"])==T and r["method"]==m]
    assert len(z)==1,(rho,T,m)
    return z[0]
def n(r,key):return float(r[key+"_mean"])
def fmt(x):return f"{100*x:.1f}%"
def fmt2(x):return f"{100*x:.2f}%"
def fmt3(x):return f"{x:.3f}"
qsummary=[]
for T in (100,1000,10000):
 for rho in (.001,.01,.05):
  z=[r for r in queries if r["T"]==T and r["query_known_fraction"]==rho]
  qsummary.append(dict(T=T,query_known_fraction=rho,known_queries=z[0]["known_queries"],
      heldout_queries=z[0]["heldout_queries"],frequency_baseline_mean=st.mean(x["frequency_baseline"] for x in z),
      knn_model_mean=st.mean(x["nearest_known_query_model"] for x in z),
      knn_model_min=min(x["nearest_known_query_model"] for x in z),
      knn_model_max=max(x["nearest_known_query_model"] for x in z)))
with (R/"known_query_summary.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(qsummary[0]));w.writeheader();w.writerows(qsummary)

parts=[]
def add(x):parts.append(x.strip()+"\n")
add("""# SCMV-PRF v1.1 实例的已知明文攻击模拟评估

**结论：在本次 MNIST 仿真和给定的查询分布下，当前服务器可见的索引访问模式足以产生明显的语义及近邻关系泄露。** 不能仅依据码本保密来声称该实例抵抗已知明文攻击，也不能据此给出对其他数据集的普适恢复率。以下是对现有实例的实验结果，不是对 1D-SLSN 密码假设的破解或证明。

## 1. 实验对象与威胁模型

- 实例：SCMV-PRF v1.1，两轮；N=100,000，d=784，8 段，每段 50×50=2,500 个格子，每次每段探测 75 个格子，按票选 B=300 个候选。像素置换是公开的，不能把它当作秘密旋转。
- 数据：MNIST 的 50,000 个训练源图和 50,000 个轻微旋转/平移变体；公共参考集有 10,000 个其他训练源图，与数据库源图不重叠。查询为 10,000 个 MNIST 测试图，前 20 个依次使用实例原有查询，其余以固定种子打乱；因此 T=100 的前缀包含 20 个原有、按类别均衡选择的查询。
- 锚点：ρ=0.1%、1%、5%，分别知道 100、1,000、5,000 个 `(ID, 明文图像/向量)`。模拟中假定攻击者可从这些已知数字图识别其类别；公共 MNIST 参考图的类别也视为公开。每种比例独立抽取三组锚点。
- 目标：固定随机抽取 2,000 个未知 ID；锚点从其余记录中抽取，确保目标与锚点的 ID 不重叠。三组锚点共享相同目标和同一条查询轨迹。所有报告均包含没有攻击证据的目标；这部分回退到相应的无泄露先验。
- 查询量：T=100、1,000、10,000。模拟器由私有核验码本和格子归属生成与服务器一致的探测及 ID 列表，再只把已打开的匿名标签及对应 ID、候选 ID 交给攻击程序。使用私有材料是为了模拟客户端和核对结果；攻击程序不把未打开的标签、码本坐标、未知目标明文作为输入。
- 核验：20/20 原有查询的探测格子、100,000 个逐 ID 票数及 300 个候选的顺序均与真实记录一致；原始 EDB 的三个文件摘要与原清单一致。新增查询是泄露视图仿真，**不是 10,000 次真实密文交互**；没有生成额外查询密文，也没有消费一次性掩码。

服务器的实际可见性比“只看到 300 个候选”更强：第二轮代码打开所探测格子的完整倒排 ID 列表，并据此计票。匿名标签及已打开的 `(标签, ID 列表)` 在同一密钥版本内可以关联。""")
add("| T | 已打开的格子标签 / 20,000 | 已暴露的 ID—分段关系 | 已暴露全部 8 段的 ID |\n|---:|---:|---:|---:|")
probes=np.load(ROOT/"views/probes_opaque.npy",mmap_mode="r")
for T in (100,1000,10000):
    v=np.load(ROOT/"views"/f"disclosed_T{T}.npz")["id_label"]
    count=sum(len(np.unique(probes[:T,u])) for u in range(8))
    add(f"| {T:,} | {count:,} / 20,000 | {(v>=0).mean()*100:.4f}% | {(v>=0).all(axis=1).mean()*100:.4f}% |")
add("ID—分段关系以 100,000×8 个关系为分母；该比例不同于格子标签被打开的比例。未打开的少数格子可能没有数据库记录，因而 T=10,000 时全部记录的分段关系已暴露，仍不意味着所有标签都被探测。")
add("""## 2. 评估方法与基线

1. **候选共现图**：两个 ID 在同一查询的 300 个候选里同时出现就累积共现计数；对每个未知目标，选择计数最高的最多 10 个已知锚点，加权预测类别、向量和图像。
2. **已打开倒排列表**：服务器累积已打开的每段匿名标签与 ID 的对应关系；未知目标与锚点共享多少段标签就获得多少权重，选最多 10 个锚点预测。
3. **学习量化器并搜索公共库**：用已知锚点的分段向量与已暴露的匿名格子标签训练每段 1-NN 分类器；预测独立公共库图片的标签，再按与目标可见标签的匹配数选择最多 10 张公共图，重构类别、向量和图像。目标真实向量仅用于评估，不输入攻击。

类别预测由选中参考图的类别加权投票得到，并非对重构图再调用图像分类器；图像和向量分别是这些参考图及其归一化向量的加权平均。SSIM 使用 7×7 默认窗口、像素范围 [0,1]。

无目标相关线索时，攻击者无法对未知目标执行基于其真实向量的 kNN。故无泄露基线使用已知锚点的类别众数、平均向量和平均图像；公共库攻击另用公共库自身众数和平均值作基线。全库真实近邻使用目标真实向量计算，**仅用于度量召回，不交给攻击者**。每个表格数字是三组锚点的均值；图中阴影为三组的最小值至最大值，并非置信区间。""")
add("## 3. 未知 ID 的类别恢复\n\n| 已知比例 ρ | 查询 T | 仅锚点先验 | 候选共现图 | 已打开倒排列表 | 学习量化器＋公共库 |\n|---:|---:|---:|---:|---:|---:|")
for rho in (.001,.01,.05):
 for T in (100,1000,10000):
    add(f"| {rho*100:g}% | {T:,} | {fmt(n(s(rho,0,'prior'),'accuracy'))} | {fmt(n(s(rho,T,'candidate_graph'),'accuracy'))} | {fmt(n(s(rho,T,'opened_postings'),'accuracy'))} | {fmt(n(s(rho,T,'learned_quantizer_public_search'),'accuracy'))} |")
add("""公共库无泄露先验的类别准确率为 11.1%。例如 ρ=0.1%、T=100 时，已打开倒排列表攻击达到 52.2%，相对锚点先验 12.1% 提高约 40.1 个百分点；这并不要求服务器知道秘密码本坐标。候选图攻击在较大的 T 下还会继续积累。

![类别、向量和图像结构重构曲线](figures/reconstruction_matrix.png)

图中每一行对应一个 ρ，横轴为 T；灰虚线为锚点先验，黑点线为公共库先验。向量余弦和 SSIM 均基于 2,000 个未知目标。""")
add("## 4. 向量和图像重构指标\n\n下表选取服务器实际可见的倒排列表攻击；完整三种攻击、所有 ρ/T、均值与三次范围见 `results/metric_summary.csv`。SSIM 越大越相似，LPIPS 越小越相似，CLIP 余弦越大越相似。\n\n| ρ | T | 向量余弦 | SSIM | LPIPS-Alex | CLIP 余弦 |\n|---:|---:|---:|---:|---:|---:|")
for rho in (.001,.01,.05):
 for T in (100,1000,10000):
    z=s(rho,T,"opened_postings")
    add(f"| {rho*100:g}% | {T:,} | {fmt3(n(z,'cosine'))} | {fmt3(n(z,'ssim'))} | {fmt3(n(z,'lpips_alex'))} | {fmt3(n(z,'clip_vit_b32_cosine'))} |")
add("""SSIM 和向量余弦使用 2,000 个目标；LPIPS、CLIP 对固定顺序的前 128 个目标计算，故其抽样误差更大。LPIPS-Alex 和 CLIP ViT-B/32 均是自然图像预训练模型；MNIST 灰度图转为 RGB 后分别缩放至 64×64、224×224，指标可供同设置内比较，但不能单独证明手写数字的人类语义恢复程度。CLIP 相似度的绝对值尤其不应跨域泛化。

![感知指标曲线](figures/perceptual_matrix.png)

下面展示预先固定的前 12 个未知目标，ρ=1%、T=1,000、第一组锚点；示例按抽样顺序排列，并非挑选成功案例。图像为加权参考图平均，不是生成式模型输出。

![固定抽样的重构结果](figures/fixed_reconstructions.png)""")
add("## 5. 全库近邻关系恢复\n\n真实近邻定义为：在 100,000 条数据库中排除自身后，以原始归一化向量余弦求精确 Top-10。这里不使用锚点；候选图按共现次数、倒排列表按共享段数排序。分母为全部 2,000 个目标，未覆盖者召回为 0。随机选择 10 个其他 ID 的期望召回约为 0.01%。\n\n| T | 候选图 Recall@10 | 候选图覆盖率 | 倒排列表 Recall@10 | 倒排列表覆盖率 |\n|---:|---:|---:|---:|---:|")
full=json.loads((R/"full_neighbor_metrics.json").read_text())["results"]
for T in (100,1000,10000):
    g=next(x for x in full if x["T"]==T and x["method"]=="candidate_graph")
    p=next(x for x in full if x["T"]==T and x["method"]=="opened_postings")
    add(f"| {T:,} | {fmt2(g['recall10_all_db'])} | {fmt(g['coverage'])} | {fmt2(p['recall10_all_db'])} | {fmt(p['coverage'])} |")
add("以上是同一条查询轨迹、同一组 2,000 个目标的测量，不能视为跨查询轨迹重复实验。`metric_summary.csv` 中的 `anchor_recall10` 另指在锚点池中恢复真实近邻；对于公共库攻击，它指公共参考池的近邻召回，不能与全库召回直接混用。")
add("## 6. 已知查询明文的探测标签预测\n\n另设已知查询比例 ρ_q∈{0.1%, 1%, 5%}，从前 T 个查询中抽取已知 `(明文查询, 被探测匿名标签)`，用最近的最多 5 个已知查询预测留出查询的每段 75 个匿名标签。下表为预测标签与真实标签的平均重合率；对照是在已知查询中出现频率最高的标签。这里的留出查询明文仅用于测试“给定新查询明文能否预测其探测集合”，不是恢复未知明文，也不是密码密钥恢复。\n\n| T | ρ_q | 已知查询数 | 频率基线 | 最近查询预测 |\n|---:|---:|---:|---:|---:|")
for x in qsummary:add(f"| {x['T']:,} | {x['query_known_fraction']*100:g}% | {x['known_queries']} | {fmt(x['frequency_baseline_mean'])} | {fmt(x['knn_model_mean'])} |")
add("T=100、ρ_q=0.1% 时四舍五入为 0 个已知查询，结果只是固定随机排序的经验重合率；任取 75/2,500 个标签的理论期望为 3%。此测试不能替代对已知查询密文与 1D-SLSN 的代数分析。")
add("## 7. 数据增强及结果边界\n\n同一训练源图可能产生多条数据库记录，锚点和未知 ID 虽不相同，仍可能来自同一源图。以 T=10,000 的倒排列表攻击为例：\n\n| ρ | 目标中存在同源锚点的比例 | 不存在同源锚点时类别准确率 |\n|---:|---:|---:|")
for rho in (.001,.01,.05):
 z=[x for x in raw if x["rho"]==rho and x["T"]==10000 and x["method"]=="opened_postings"]
 add(f"| {rho*100:g}% | {fmt(st.mean(x['same_source_fraction'] for x in z))} | {fmt(st.mean(x['different_source']['accuracy'] for x in z))} |")
add("""该分层只在事后用来源信息统计，攻击时并不知道来源 ID；三次分层样本部分重叠。由此可见结果并非完全由同源变体造成，但 MNIST 本身类别少、背景简单，且查询与库来自相近分布，不能推算人脸、通用图片或其他向量库的恢复率。

每个密钥版本的可接受查询上限尚不能由本实验直接确定：实际可接受泄露阈值未知，且 T<100 未测。特别是 T=100 时多数 ID—分段归属已随倒排列表暴露，单纯把候选上限设置为 300 或仅在 T=1,000 以后轮换不能覆盖这一泄露路径。轮换也不能撤销此前已经观察到的关系。

本实验未评估 TEE、PIR、分段伪名、假探测或噪声防护的召回、通信、48 ms 延迟和安全收益；也未实施基于已知查询密文的 1D-SLSN 代数攻击。建议下一步先明确可容忍的类别/近邻泄露与查询分布，再以真实协议实现针对已打开倒排列表的隐藏或隔离，并独立测量代价及残余泄露。""")
add("""## 8. 可复现材料

- `src/generate_views.py`：基于现有实例产生服务器泄露视图，并核对 20 条真实记录。
- `src/evaluate_anchors.py`、`src/evaluate_quantizer.py`、`src/evaluate_full_neighbors.py`、`src/evaluate_known_queries.py`：四类评估。
- `src/evaluate_perceptual.py`：LPIPS-Alex / CLIP 指标，CPU 推理；依赖预训练权重。
- `src/verify_evaluation.py`：EDB 摘要、访问边界、攻击计数、锚点分离及矩阵完整性检查；结果为 `results/verification.json`。
- `results/metric_summary.csv`、`results/known_query_summary.csv` 与逐次 JSONL：全部数值；`results/individual_*.npz`：逐目标数据。
- `views/`：模拟服务器可见的匿名探测、候选和已打开的标签—ID 映射；`recon/`：预先固定的 128 个目标及各设置的重构图。
- 服务器实验目录保留独立环境、模型和脚本；原有 EDB、密钥和一次性掩码未被修改。源码生成的图包含三次锚点抽样范围；不应将其解释为跨数据集或跨查询轨迹的置信区间。""")
report="\n".join(parts)
report=re.sub(r"(?m)(^\|[^\n]*\|\n)\n(?=\|)",r"\1",report)
(ROOT/"KPA模拟评估报告.md").write_text(report,encoding="utf8")
htmlbody=MarkdownIt("commonmark").enable("table").render(report)
html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SCMV KPA 模拟评估</title><style>body{font-family:"Microsoft YaHei",system-ui,sans-serif;line-height:1.7;color:#17212b;max-width:1100px;margin:2rem auto;padding:0 1.2rem}h1,h2{line-height:1.3;color:#193c53}h2{border-bottom:1px solid #dbe5eb;padding-bottom:.4rem;margin-top:2rem}table{border-collapse:collapse;display:block;overflow:auto;font-size:.95rem;margin:1rem 0}th,td{border:1px solid #d8e1e7;padding:.4rem .7rem}th{background:#edf4f7}tr:nth-child(even){background:#fafcfd}img{max-width:100%;height:auto;border:1px solid #e6eaee}code{background:#edf4f7;padding:.1rem .25rem;border-radius:3px}li{margin:.35rem 0}</style></head><body>'''+htmlbody+'</body></html>'
(ROOT/"KPA模拟评估报告.html").write_text(html,encoding="utf8")
print("report ready")
