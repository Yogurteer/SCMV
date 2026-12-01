# 实例核实与数据划分（实验 A / B 的输入口径）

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
| N（数据库条数） | 100000 | public/config.json |
| d（维度） | 784 | public/config.json |
| g, h | 8, 49 | public/config.json |
| a（每半段中心数） | 50 | public/config.json |
| H（私有簇心数） | 800 | public/config.json |
| 每段格子数 a² | 2500 | 计算 |
| t（每段探测） | 75 | public/config.json |
| B（精排候选） | 300 | public/config.json |
| k（返回数） | 10 | public/config.json |
| p | 2147483647 = 2^31−1 | public/config.json |
| Δ | 8192 | public/config.json |
| ℓ, κ, n, b, s | 785, 785, 1599, 41, 39 | public/config.json |
| e（密钥版本） | 1 | public/config.json |
| 密文矩阵形状 | [100800, 1599] uint32 | EDB_manifest.json |
| 匿名表数 | 20000 | 8×2500 |
| buf 字节数 | 3200000 | EDB_manifest.json |
| Phat SHA256 | `e5383dc53bdf71b9a9e097bc0f46c44b7d3b889d3f86a404612db1ca6e5bcbc3` | EDB_manifest.json |

## 3. 预处理链（实测，可逆部分）

1. 原始 MNIST 28×28 uint8，展平 784；
2. **公开**像素置换 `perm`：AES-256 Fisher–Yates，种子 `SCMV/MNIST/public-pixel-permutation/20261110`，`perm` 是 0..783 的双射（已核验），文件 `public/pixel_permutation.npy`；
3. L2 归一化（`‖x‖₂ = 1`）；
4. 量化 `x̄ = Round(Δ·x)`，Δ = 8192，`numpy.rint`（ties-to-even，int16）；
5. 数据库另有数据增强：50000 条原始 + 50000 条旋转/平移变体（角度 ±3/5/7°，平移 ±1 像素，双线性插值，零边界）。

逆过程（仅用于评估端显示）：撤销置换 → `x = x̄/Δ` → reshape(28,28)。攻击端从不使用这一步，
它只在评估阶段用于把"真实原图"显示出来。

## 4. 数据划分（互不重叠，已核验）

| 集合 | 规模 | 用途 | 与其它集合的重叠 |
|---|---|---|---|
| 数据库 DB | 100000 条（来自 50000 个 MNIST train 源图） | 被攻击目标 | 源图与码本训练集重叠 **0** |
| 码本训练语料 | 10000 张（每类 1,000） | 公开训练语料 = **公开参考图库** | 与 DB 源图重叠 0 |
| 查询 | 1000 条（MNIST **test** 划分） | 合法查询日志 | 数据库取自 MNIST **train** 划分，两者按构造**不共享图像**（test 索引与 train 索引是不同空间的编号，数值相同不代表同一张图） |
| 评估标签/原图 | DB 全量 | **仅**最终评估 | 不提供给攻击算法 |

DB 类别分布：[9968, 11348, 9952, 10330, 9714, 8836, 9833, 10515, 9627, 9877]
查询类别分布：[95, 111, 108, 97, 86, 97, 105, 110, 99, 92]（前 20 条为实例原有查询，类别均衡；其余为随机抽取的 MNIST test 图）
码本训练语料类别分布：[1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000]

**公开参考图库**：直接使用码本训练语料 `public/train_images.npy`（10000 张、
每类 1,000），它与全部 DB 源图**完全不重叠**，是与实例设计一致、可公开获得的独立参考库。
实验 B 从中固定抽取 300 张做 GW 对齐（种子 20261112）。

## 5. 实验 B 的查询采集（真实执行，不是仿真）

- 在**同一密钥版本 e=1** 上串行执行 **1000 次真实两轮协议**（真实 TCP 载荷、
  真实 EMVP①/开表计票/EMVP②、真实客户端解码）；
- 每次查询使用**全新的一次性掩码对**，pool_id 命名空间 7,000,000–7,000,999，
  与实例已消费的 0–19、以及保留的 2,000,000s / 3,000,000s / 10,000,000s 完全不相交；
- 服务器角色记录的泄露 = 本轮打开的 600 个匿名标签、其完整倒排 ID 列表、由此计出的碰撞票数、
  Top-300 候选；**不记录**查询明文、明文距离、最终 Top-10、私有簇心或码本；
- 正确性核验：前 5 条查询的簇心距离与候选分数与明文精确计算**逐比特一致**；前 20 条查询重放所得到的探测格子与实例原始存档**完全一致**。

## 6. 攻击者模型（两个实验严格分开）

| | 实验 A（COA，静态） | 实验 B（查询泄露） |
|---|---|---|
| 可见 | `server/Phat.npy` 全部密文行 | 第 5 节的查询泄露视图 |
| 不可见 | 明文、标签、密钥、码本、查询日志 | 查询明文、明文距离、最终 Top-10、任意 (ID, 明文) 配对 |
| 辅助知识 | 公开算法/参数/像素置换、公共 MNIST 参考库 | 同左 |
| 标签使用 | 仅评估 | 仅评估 |

## 7. 自动核验结果

```json
{
  "phat_shape_matches_manifest": true,
  "center_rows": 800,
  "data_rows": 100000,
  "d_matches_config": true,
  "n_equals_b_times_s": true,
  "slack_n_minus_kappa_minus_ell": 29,
  "d_equals_2gh": true,
  "perm_is_bijection": true,
  "db_source_unique": 50000,
  "db_source_vs_codebook_train_overlap": 0,
  "query_sources_unique": 1000,
  "query_split": "MNIST test (10,000 images)",
  "db_split": "MNIST train (60,000 images)",
  "query_db_shared_images_by_construction": 0,
  "query_ids_not_in_db_split_note": "the numeric overlap of test-index and train-index spaces is meaningless; the splits are disjoint by construction",
  "db_label_counts": [
    9968,
    11348,
    9952,
    10330,
    9714,
    8836,
    9833,
    10515,
    9627,
    9877
  ],
  "db_augmented_records": 50000,
  "db_original_records": 50000,
  "query_count_used": 1000,
  "query_origin_counts": {
    "mnist_test_reference": 980,
    "original_instance": 20
  },
  "query_label_counts": [
    95,
    111,
    108,
    97,
    86,
    97,
    105,
    110,
    99,
    92
  ],
  "codebook_train_size": 10000,
  "codebook_train_label_counts": [
    1000,
    1000,
    1000,
    1000,
    1000,
    1000,
    1000,
    1000,
    1000,
    1000
  ],
  "phat_uint32_values_below_p": true,
  "phat_sha256": "e5383dc53bdf71b9a9e097bc0f46c44b7d3b889d3f86a404612db1ca6e5bcbc3",
  "tab_sha256": "c575ce3dbd011f21230c85c59d99538a5b650ab7881ad4623839cc59bd939add",
  "buf_sha256": "95f82d4f151ac6bdc4be34c7d7948a5492f713472dc9a5bd53d49e238c01c9da",
  "buf_bytes": 3200000,
  "tables": 20000
}
```
