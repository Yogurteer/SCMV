# SCMV-PRF：可证明安全的高效密态向量检索

v1.1

date  2026-12-01

华为“火花奖”揭榜题《可证明安全的高效密态向量检索技术》的方案原型与实验代码。

SCMV-PRF = **S**ubspace-**C**ollision 粗筛（Suco-LSH 式 IMI 子空间碰撞计票）+ **M**atrix-**V**ector 密态内积（EMVP，1D-SLSN 构造）+ 逐行 **PRF** 遮罩。
服务器只持有密文矩阵与加密倒排索引，在不解密的前提下完成“簇心距离 → 令牌开表 → 碰撞粗筛 → 候选精排”，客户端只持有一个主密钥。

| 项                         | 状态                                                                                                                               |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| 方案描述（与代码逐条对应） | [docs/02_SCMV方案描述.md](docs/02_SCMV方案描述.md)                                                                                  |
| 默认配置                   | 两轮交互；码本 = 公开训练数据 + 用户私钥派生的训练随机带 + 私钥派生轻微扰动（λ=0.1）；100K×768、Top-10、t=25、B=500              |
| 正确性                     | 33 项测试；加密结果与明文同流程**逐项相等**（簇心距离、候选、候选分数、Top-k）                                               |
| 与历史实验对齐             | 用本库按原主密钥重建 2026-11-10 MNIST 实例，`Phat.npy / Tab.npz / buf.bin` 的 SHA256 与原实例**完全一致**                  |
| 已完成实验                 | MNIST 100K×784 性能（两轮 28 ms，含 10 ms RTT 与带宽模型）；人脸跨库 KPA 安全评估（LFW→CelebA）                                  |
| 下一步                     | 以 Qwen embedding 文本为主、多模态为辅的个人级 AI 记忆检索（100K）性能与安全评估，见 [docs/05_待完成工作.md](docs/05_待完成工作.md) |

## 快速开始（在 222.20.126.20 上已验证）

```bash
git clone git@github.com:Yogurteer/SCMV.git && cd SCMV
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,security]"   # numpy / cryptography / scipy / sklearn / pytest
make native PYTHON=.venv/bin/python   # 编译 C++ 内核（g++ + OpenMP + libssl-dev）
make test   PYTHON=.venv/bin/python   # 33 项测试，约 2 秒
make smoke  PYTHON=.venv/bin/python   # 2 万×768 合成数据：建库 + 两轮/一轮各 50 条查询并与明文核对，约 1 分钟
```

完整部署、资源需求、100K 规模建库与性能测试、安全评估流程见 [docs/03_部署与运行.md](docs/03_部署与运行.md)。

## 仓库结构

```
scmv/                 核心库（方案实现）
  params.py           公共参数 pp 与 Setup 校验（方案 §1.3、算法 1）
  primitives.py       F_p 运算、KDF、AES-CTR 伪随机流
  codebook.py         码本生成（密钥派生 k-means++ + 密钥派生扰动）、IMI 分格、选格排序①
  emvp.py             EMVP 密态内积与逐行 PRF 遮罩（编码/查询/求值/解码）
  index.py            PRF-IMI 加密倒排索引、令牌、碰撞粗筛排序②
  edb.py              离线建库 Build（算法 2）与实例目录
  server.py client.py 两轮协议（算法 3/4）与一轮变体（§7），服务端视图记录
  wire.py             二进制消息格式      reference.py  明文同流程与穷举真值
  native/             C++/OpenMP/OpenSSL 内核（与 Python 参考实现逐比特一致）
  cli.py              python -m scmv {build,query,serve,info}
benchmarks/latency.py 端到端时延（预计算池、流水线、RTT/带宽注入）
security/kpa/         与模态无关的 KPA 评估流水线（建靶→轨迹→视图→攻击 P0/E0/E2/E3/E4/E5→评分）
configs/              text_100k_d768（默认）、mnist_100k_d784、face_celeba_20k_d512（复现用）
scripts/              合成数据生成
tests/                单元与端到端测试
experiments/archive/  2026-11 的 MNIST/Fashion/LFW10K/人脸跨库实验原始代码与报告（只读归档）
docs/                 需求、方案描述、部署、结果、待办、目录对照；references/ 为华为原文、纪要、v1.1 原稿、11.26 汇报 PPT
```

## 文档索引

1. [需求与验收指标](docs/01_需求与验收指标.md)
2. [SCMV 方案描述（与代码对齐）](docs/02_SCMV方案描述.md)
3. [部署与运行](docs/03_部署与运行.md)
4. [已完成实验与结果](docs/04_实验结果.md)
5. [待完成工作](docs/05_待完成工作.md)
6. [代码来源与服务器目录对照](docs/06_代码来源与目录对照.md)

## 重要边界

- 安全性是**条件性**的：依赖 PRF/KDF、带平移随机分块 1D-SLSN（EMVP 作者提出、独立验证不足）以及随机预言机建模；参数点 (n,b,s) 尚未获得 128 位具体安全认证。
- 方案允许的泄露（开表 ID、碰撞票数、候选集、搜索/访问模式）在 KPA 下可被利用：人脸实验 ρ=1%、T=1000 时生成图身份核验 5.4%（无泄露对照 0.4%），**高于华为 1% 目标**，详见 [docs/04](docs/04_实验结果.md)。
- 数据、密钥、实例目录与模型权重不入库（见 `.gitignore`）；人脸图像受数据集授权约束，只保存在服务器。
