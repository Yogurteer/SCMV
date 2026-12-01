# security/ — 泄露影响评估（方案 §6 第二层）

`security/kpa/` 是与模态无关的已知明文攻击（KPA）评估流水线，由 2026-11-12 人脸跨库实验（`experiments/archive/2026-11-12_face_cross_kpa/formal2`）移植并参数化，攻击算法与随机规则不变。文本、图像、人脸只在“数据准备”和“反演/核验”两端不同。

## 角色与数据隔离

| 目录 | 谁能读 | 内容 |
|---|---|---|
| `W/trusted/` | 可信侧 | 选择种子、记录标签、锚点、真实查询轨迹、查询明文来源 |
| `W/evaluator_only/` | 评分方 | 目标 ID、真实向量、标签 |
| `W/public/` | 所有人 | 公开语料向量/标签、替代码本、可选图片 |
| `W/views/<tag>/` | 攻击方 | 某 (ρ, T) 下的有界视图：EDB、公开语料、锚点、前 T 次服务端视图 |

`run_grid` 通过 `sandbox.py`（CPython 审计钩子）运行攻击，越界读文件直接报错并记录；这是防误读机制，不是操作系统级隔离。

## 步骤

| 步骤 | 模块 | 输出 |
|---|---|---|
| 1 冻结目标与锚点 | `setup` | 每个 label 一个目标；ρ 嵌套锚点集；可选 ρ=5% 压力集 |
| 2 替代码本 | `proxies` | `W/public/proxy_codebooks.npz`（只用公开数据，E5 用） |
| 3 真实查询轨迹 | `trace` | 每 label 一条查询，真实协议执行，记录 `leak_q%04d.npz`；前 10 条与明文同流程核对 |
| 4 视图 / 攻击 / 评分 | `run_grid`（内部调 `views`、`attacks`、`metrics`） | `W/results/identity_vector_metrics.csv`、`leakage_coverage.csv`、`linkability.json`、`retrieval_metrics.json` |
| 5 （可选）影子实例冻结攻击 | `select_attack` | `attack_selection.json`，供昂贵的反演/生成步骤只用一个预先选定的攻击 |

攻击：P0 先验；E0 静态密文 kNN/Ridge（T=0）；E2 候选共现；E3/E3w 开表匿名列表共享（加权）；E4 锚点子空间代表 + 公开语料匹配；E5 替代码本映射匿名列表。

命令示例见 [docs/03_部署与运行.md §4.4](../docs/03_部署与运行.md)；小规模端到端用例见 `tests/test_security_pipeline.py`。

## 人脸专用部分（未移植，按需取用）

ArcFace 特征提取（CelebA/LFW）、Arc2Face 生成、Buffalo-L 校准核验、直接复制攻击评分仍是原脚本，位于
`experiments/archive/2026-11-12_face_cross_kpa/`：

| 用途 | 原脚本 |
|---|---|
| LFW 公开语料特征与公开置换 | `experiments/archive/2026-11-11_lfw10k_reconstruction/src/prepare_lfw.py`、`2026-11-12_face_cross_kpa/setup_and_shadow/prepare_public.py` |
| CelebA 私有库 / 查询 / 参考 / 影子 / 校准集 | `2026-11-12_face_cross_kpa/setup_and_shadow/prepare_cross.py` |
| 生成目标冻结与输入 | `formal2/prepare_generation.py` |
| Arc2Face 生成（25 步、guidance 3、每目标固定种子） | `formal2/gen/generate_faces.py` |
| 独立识别器校准与身份核验 | `formal2/score_faces_cross.py`、`formal2/score_copy_attack.py` |

模型与数据在 .20 的 `/home/zzp/code/cx_scmv_face_cross_kpa_gpu3h_20261112/`（`models/`、`Arc2Face/`、`trusted/images/`），环境快照见 `formal2/deliverables/final/environment.txt`。

## 文本（下一步）

计划见 [docs/05_待完成工作.md](../docs/05_待完成工作.md) A3：嵌入用 Qwen3-Embedding（MRL 768 维），攻击沿用本流水线，反演端替换为 Vec2Text 类模型。
