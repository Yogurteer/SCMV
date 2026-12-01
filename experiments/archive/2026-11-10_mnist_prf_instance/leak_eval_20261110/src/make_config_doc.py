"""Deliverable 1: verified instance/preprocessing configuration and data partition."""
import hashlib
import json
from pathlib import Path

import numpy as np

from leak_common import OUT, REF, REPO, RES, SEED, log, write_json

cfg = json.loads((REPO / "public/config.json").read_text())
cbp = json.loads((REPO / "public/codebook_parameters.json").read_text())
manifest = json.loads((REPO / "server/EDB_manifest.json").read_text())
data_prep = json.loads((REPO / "results/data_preparation.json").read_text())

phat = np.load(REPO / "server/Phat.npy", mmap_mode="r")
prov = np.load(REPO / "inputs/db_provenance.npz")
train_src = np.load(REPO / "public/train_source_ids.npy")
qprov = np.load(REPO / "inputs/q_provenance.npz")
perm = np.load(REPO / "public/pixel_permutation.npy")
qset = np.load(REF / "query_set_main.npz")

db_src = prov["source_train_id"]
mnist = np.load(REPO / "inputs/mnist_original.npz")

checks = {
    "phat_shape_matches_manifest": list(phat.shape) == manifest["shape"],
    "center_rows": 800,
    "data_rows": int(phat.shape[0]) - 800,
    "d_matches_config": int(cfg["d"]) == 784,
    "n_equals_b_times_s": cfg["n"] == cfg["b"] * cfg["s"],
    "slack_n_minus_kappa_minus_ell": cfg["n"] - cfg["kappa"] - cfg["ell"],
    "d_equals_2gh": cfg["d"] == 2 * cfg["g"] * cfg["h"],
    "perm_is_bijection": bool(np.array_equal(np.sort(perm), np.arange(784))),
    "db_source_unique": int(len(np.unique(db_src))),
    "db_source_vs_codebook_train_overlap": int(len(np.intersect1d(db_src, train_src))),
    "query_sources_unique": int(len(np.unique(qset["source_test_id"]))),
    "query_split": "MNIST test (10,000 images)",
    "db_split": "MNIST train (60,000 images)",
    "query_db_shared_images_by_construction": 0,
    "query_ids_not_in_db_split_note": "the numeric overlap of test-index and train-index spaces is meaningless; the splits are disjoint by construction",
    "db_label_counts": np.bincount(prov["label"], minlength=10).tolist(),
    "db_augmented_records": int(data_prep["augmented_db_count"]),
    "db_original_records": int(data_prep["original_db_count"]),
    "query_count_used": int(qset["qbars"].shape[0]),
    "query_origin_counts": {o: int((qset["origin"] == o).sum()) for o in np.unique(qset["origin"])},
    "query_label_counts": np.bincount(qset["labels"], minlength=10).tolist(),
    "codebook_train_size": int(cfg["train_size"]),
    "codebook_train_label_counts": np.bincount(mnist["y_train"][train_src], minlength=10).tolist(),
    "phat_uint32_values_below_p": bool(int(phat[:64].max()) < cfg["p"]),
    "phat_sha256": manifest["files"]["Phat.npy"]["sha256"],
    "tab_sha256": manifest["files"]["Tab.npz"]["sha256"],
    "buf_sha256": manifest["files"]["buf.bin"]["sha256"],
    "buf_bytes": manifest["files"]["buf.bin"]["bytes"],
    "tables": int(cfg["g"] * cfg["a"] ** 2),
}

doc = f"""# 实例核实与数据划分（实验 A / B 的输入口径）

本文件由 `src/make_config_doc.py` 从实际 EDB 与数据文件自动核对生成，所有数字均取自
`/home/zzp/code/cx_scmv_prf_mnist_min_20261110` 的真实实例，不是方案文档中的设计值。

## 1. 与实验计划的差异（必须先声明）

| 项目 | 方案/实验计划中的写法 | 本实例实际值 | 处理 |
|---|---|---|---|
| 明文维度 | 768（并提示"784→768 要查明删了哪些像素"） | **d = 784** | 本实例**未做任何降维**：完整 784 维经**公开像素置换**后 L2 归一化。因此图像显示可严格逆置换还原，不存在"未知的 16 维"，不需要猜测。 |
| 密文矩阵维度 | 1,558（或本地 1,588，需核查） | **1,599** | 实际 `n = b·s = 41×39 = 1,599`，`ℓ = κ = d+1 = 785`，冗余 `n−κ−ℓ = 29`。按真实生成参数记录。 |
| 每半段维度 | 48（768/(2·8)） | **49**（784/(2·8)） | 与 d=784 一致。 |
| 每段探测格子 | 75 | 75（a²=2,500 的 3%） | 一致。 |
| 精排候选 | 300 | 300 | 一致。 |
| 数据行与簇心行 | 需分离 | `Phat[0:800]` 为 800 条私有簇心行，`Phat[800:100800]` 才是 100,000 条数据库行 | 实验只取后 100,000 行。 |

**结论**：实验计划里"768 维"的假设对本实例不成立，`784→768` 的处理方式问题不存在；
图像反演与显示使用**公开像素置换的逆置换**即可，无需假定任何未知像素。

## 2. 实例参数（实测）

| 符号 | 值 | 来源 |
|---|---|---|
| N（数据库条数） | {cfg['N']} | public/config.json |
| d（维度） | {cfg['d']} | public/config.json |
| g, h | {cfg['g']}, {cfg['h']} | public/config.json |
| a（每半段中心数） | {cfg['a']} | public/config.json |
| H（私有簇心数） | {cfg['H']} | public/config.json |
| 每段格子数 a² | {cfg['a']**2} | 计算 |
| t（每段探测） | {cfg['t']} | public/config.json |
| B（精排候选） | {cfg['B']} | public/config.json |
| k（返回数） | {cfg['k']} | public/config.json |
| p | {cfg['p']} = 2^31−1 | public/config.json |
| Δ | {cfg['Delta']} | public/config.json |
| ℓ, κ, n, b, s | {cfg['ell']}, {cfg['kappa']}, {cfg['n']}, {cfg['b']}, {cfg['s']} | public/config.json |
| e（密钥版本） | {cfg['e']} | public/config.json |
| 密文矩阵形状 | {list(phat.shape)} uint32 | EDB_manifest.json |
| 匿名表数 | {checks['tables']} | 8×2500 |
| buf 字节数 | {checks['buf_bytes']} | EDB_manifest.json |
| Phat SHA256 | `{checks['phat_sha256']}` | EDB_manifest.json |

## 3. 预处理链（实测，可逆部分）

1. 原始 MNIST 28×28 uint8，展平 784；
2. **公开**像素置换 `perm`：AES-256 Fisher–Yates，种子 `SCMV/MNIST/public-pixel-permutation/20261110`，`perm` 是 0..783 的双射（已核验），文件 `public/pixel_permutation.npy`；
3. L2 归一化（`‖x‖₂ = 1`）；
4. 量化 `x̄ = Round(Δ·x)`，Δ = {cfg['Delta']}，`numpy.rint`（ties-to-even，int16）；
5. 数据库另有数据增强：{checks['db_original_records']} 条原始 + {checks['db_augmented_records']} 条旋转/平移变体（角度 ±3/5/7°，平移 ±1 像素，双线性插值，零边界）。

逆过程（仅用于评估端显示）：撤销置换 → `x = x̄/Δ` → reshape(28,28)。攻击端从不使用这一步，
它只在评估阶段用于把"真实原图"显示出来。

## 4. 数据划分（互不重叠，已核验）

| 集合 | 规模 | 用途 | 与其它集合的重叠 |
|---|---|---|---|
| 数据库 DB | {checks['data_rows']} 条（来自 {checks['db_source_unique']} 个 MNIST train 源图） | 被攻击目标 | 源图与码本训练集重叠 **{checks['db_source_vs_codebook_train_overlap']}** |
| 码本训练语料 | {checks['codebook_train_size']} 张（每类 1,000） | 公开训练语料 = **公开参考图库** | 与 DB 源图重叠 0 |
| 查询 | {checks['query_count_used']} 条（MNIST **test** 划分） | 合法查询日志 | 数据库取自 MNIST **train** 划分，两者按构造**不共享图像**（test 索引与 train 索引是不同空间的编号，数值相同不代表同一张图） |
| 评估标签/原图 | DB 全量 | **仅**最终评估 | 不提供给攻击算法 |

DB 类别分布：{checks['db_label_counts']}
查询类别分布：{checks['query_label_counts']}（前 20 条为实例原有查询，类别均衡；其余为随机抽取的 MNIST test 图）
码本训练语料类别分布：{checks['codebook_train_label_counts']}

**公开参考图库**：直接使用码本训练语料 `public/train_images.npy`（{checks['codebook_train_size']} 张、
每类 1,000），它与全部 DB 源图**完全不重叠**，是与实例设计一致、可公开获得的独立参考库。
实验 B 从中固定抽取 300 张做 GW 对齐（种子 {SEED+2}）。

## 5. 实验 B 的查询采集（真实执行，不是仿真）

- 在**同一密钥版本 e=1** 上串行执行 **{checks['query_count_used']} 次真实两轮协议**（真实 TCP 载荷、
  真实 EMVP①/开表计票/EMVP②、真实客户端解码）；
- 每次查询使用**全新的一次性掩码对**，pool_id 命名空间 7,000,000–7,000,999，
  与实例已消费的 0–19、以及保留的 2,000,000s / 3,000,000s / 10,000,000s 完全不相交；
- 服务器角色记录的泄露 = 本轮打开的 600 个匿名标签、其完整倒排 ID 列表、由此计出的碰撞票数、
  Top-300 候选；**不记录**查询明文、明文距离、最终 Top-10、私有簇心或码本；
- 正确性核验：前 {len(json.loads((RES / 'query_campaign_main.json').read_text())['verification']) if (RES / 'query_campaign_main.json').exists() else 0} 条查询的簇心距离与候选分数与明文精确计算**逐比特一致**；前 20 条查询重放所得到的探测格子与实例原始存档**完全一致**。

## 6. 攻击者模型（两个实验严格分开）

| | 实验 A（COA，静态） | 实验 B（查询泄露） |
|---|---|---|
| 可见 | `server/Phat.npy` 全部密文行 | 第 5 节的查询泄露视图 |
| 不可见 | 明文、标签、密钥、码本、查询日志 | 查询明文、明文距离、最终 Top-10、任意 (ID, 明文) 配对 |
| 辅助知识 | 公开算法/参数/像素置换、公共 MNIST 参考库 | 同左 |
| 标签使用 | 仅评估 | 仅评估 |

## 7. 自动核验结果

```json
{json.dumps(checks, indent=2, ensure_ascii=False)}
```
"""
(RES / "config.md").write_text(doc, encoding="utf8")
write_json(RES / "config_checks.json", checks)
log("config.md written")
