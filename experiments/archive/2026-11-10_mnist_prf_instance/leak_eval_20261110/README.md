# leak_eval_20261110 —— 实验 A / B：SCMV-PRF v1.1 MNIST 实例的隐私泄露评估

对应方案文档：`SCMV-PRF方案v1.1(1).md`；实验计划：`SCMV_PRF_v1_1_MNIST_图像反演实验计划.md`。
**本次只做实验 A（静态密文 PCA/UMAP/KMeans）与实验 B（查询泄露 + 匿名标签 + 候选/票数 + GW 对齐）**，
实验 C（KPA 锚点）不在本次范围。

先读：`results/SCMV_PRF_v1_1_MNIST_泄露实验报告.md`（或同名 `.html`，图片已内嵌）。

## 关键结论（详见报告）

1. 实验 A：静态密文与同尺寸随机对照**不可区分**（ARI 0.0002 vs 0.0001，线性探针 10.4% vs 10.5%）；
   同样流程在明文上 ARI 0.32、探针 82.6%，说明流程有效、密文无静态类别泄露。
2. 实验 B：1,000 次**真实**两轮查询（同一密钥版本 e=1）后，泄露重建的 Top-10 邻居 **86.1%** 与目标同类
   （先验 10.1%），近邻 Recall@10 **20.1%**（随机 0.01%）。
3. 但在**没有 (ID, 明文) 锚点**时，GW 无配对对齐只能给出 **~18%** 的逐 ID 类别恢复
   （n=300: 18.1%±11.1%；n=500: 18.0%±4.8%），SSIM 0.24–0.25（随机 0.206，oracle 上限 0.614），
   ID 打乱/图打乱对照均 ~9–10%。**未能复现稳定的数字轮廓恢复**。

## 目录

| 路径 | 内容 |
|---|---|
| `results/config.md` | 实例核实：d=784（不是 768）、矩阵 [100800,1599]、行语义、数据划分（自动生成） |
| `results/static_metrics.csv` | 实验 A 指标（ARI / NMI / 线性探针 / 解释方差 / ANOVA） |
| `results/static_clusters.png` | 实验 A 三联图（明文 / 密文 / 随机） |
| `results/experiment_a_metrics.png` | 实验 A 指标柱状图 |
| `results/leakage_coverage.csv` | 匿名标签覆盖率 |
| `results/neighbor_recall.csv` | Recall@10、邻居类别纯度、类先验 |
| `results/reconstruction_metrics.csv` | GW 类别/SSIM/基线/对照 |
| `results/reconstruction_robustness*.csv` | 5 次（300 目标）/ 3 次（500 目标）独立抽样 |
| `results/gw_weight_sensitivity*.csv` | 组合权重敏感性 |
| `results/purity_confound_check.json` | 同源增强混淆检查 + 诱发子图对比 |
| `figures/` | 报告用全部图片（PNG） |
| `raw/leak_q*.npz` | 1,000 次真实查询服务器端可见泄露的原始记录 |
| `views/attack_T*.npz` | 每个 T 的攻击视图（300 目标的目标-目标相似图） |
| `reference/` | 查询集与客户端侧参考输出（探测格子、Top-10、候选分数） |
| `src/` | 全部脚本 |

## 复现

见报告第 6 节；环境为 `leak_eval_20261110/.venv`（Python 3.10、NumPy 2.2.6、scikit-learn 1.7.2、
umap-learn 0.6.0、POT 0.9.7、scikit-image 0.25.2、cryptography 3.4.8）。

## 边界

- 1,000 次查询是**真实协议执行**（真实 TCP 载荷与真实开表），不是泄漏仿真；
  一次性掩码命名空间 7,000,000–7,000,999，与实例原有 0–19 及保留区间不相交。
- 原始实例目录中的 `server/`、`results/` 未被修改或覆盖。
- 真实标签/原图仅用于评估，攻击脚本从不读取。
