# 02 SCMV-PRF 方案描述（与代码逐条对齐）

本文是仓库代码的规范说明：每个算法步骤都标注了实现它的函数，代码中的常量、标签、字节布局以本文为准。
原始方案稿见 [references/SCMV-PRF方案v1.1_原稿.md](references/SCMV-PRF方案v1.1_原稿.md)；本文与原稿的差异集中列在 §8。

**一句话**：数据拥有者用公开语料训练码本（训练随机带与一个轻微扰动都由私钥派生），把簇心与库向量编码成 EMVP 密文矩阵、把子空间格子倒排表加密上传；查询时客户端经两轮交互、服务器两次密态内积、三次排序得到 Top-k，服务器全程不解密。

## 1 模型

### 1.1 参与方

| 角色 | 持有 | 代码 |
|---|---|---|
| 数据拥有者 O（可信建库） | 原始库、主密钥 msk | `scmv.edb.build_instance` |
| 查询客户端 U（与 O 同一信任域） | msk、版本 e、公开参数；一轮变体另持私有码本缓存 | `scmv.client.Client` |
| 服务器 S（单台、半诚实、CPU） | EDB = (e, P̂, Tab, buf) | `scmv.server.Server` |

### 1.2 检索功能

库 DB = {(i, x_i)}，查询 q，均在输入阶段经公开预处理：可选的公开坐标置换 → L2 归一化（拒绝零向量）→ 量化
x̄ = Round(Δx)（`numpy.rint`，四舍六入五成双，int16 存储）。实现：`codebook.prepare_vectors`、`codebook.quantize`。

精排分数 σ_i = ⟨x̄_i, q̄⟩；客户端得到全部候选 (i, σ_i) 与 Top-k（按 (−σ_i, i) 排序）。全库召回取决于粗筛，精排只保证候选内计算精确。

### 1.3 参数（`scmv/params.py`，默认值见 `configs/text_100k_d768.json`）

| 符号 | 含义 | 默认（100K×768） | 代码 |
|---|---|---|---|
| N, d, k | 库大小、维度、返回条数 | 100000, 768, 10 | `N, d, k` |
| g, h = d/(2g) | 子空间段数、半段维度 | 8, 48 | `g, h` |
| a, H = 2ga | 每半段簇心数、簇心行数 | 50, 800 | `a, H` |
| a² | 每段 IMI 格子数 | 2500 | `cells` |
| t | 每段探测格子数 | 25（1%） | `t` |
| B | 精排候选预算 | 500 | `B` |
| p, Δ | 域模数 2³¹−1、量化尺度 | 2147483647, 8192 | `P, Delta` |
| ℓ = d+1, κ = ℓ | 记录长度、秘密码维数 | 769, 769 | `ell, kappa` |
| b, s, n = bs | 块长、块数、码长 | 41, 38, 1558 | `b, n_blocks, n` |
| λ_cb | 码本扰动强度 | 0.1 | `codebook.noise` |
| e | 公开建库版本 | 1 | `e` |

s 未指定时取满足 n − κ − ℓ ≥ ⌈128/log₂p⌉ = 5 的最小值。`SchemeParams.validate()` 实现算法 1 的全部检查：2g | d、1 ≤ t ≤ a²、1 ≤ k ≤ B ≤ N、对偶码余量、无环绕界（§3.2）。

## 2 总体流程

离线（算法 2）：生成码本 → 分格 → 加密倒排索引 → 编码密文矩阵 → 上传 EDB。
在线（两轮，算法 3/4）：

| 步 | 操作 | 执行方 | 代码 |
|---|---|---|---|
| 0 | 闲时预计算一次性 (r, c = Cᵀr) | 客户端 | `Client.reserve`、`emvp.precompute_pair` |
| 1 | 装配并发送加密查询 q̂、公开分块种子 | 客户端→服务器 | `Client.prepare`、`wire.req1` |
| 2 | EMVP①：对 H 个簇心行分块求值 | 服务器 | `Server.round1`、`emvp.evaluate` |
| 3 | 行选择遮罩、解码簇心距离、排序①选格、生成并段内打乱令牌 | 客户端 | `Client.decode_centers`、`codebook.probes_from_distances`、`Client.tokens` |
| 4 | 令牌访问 PRF-IMI、碰撞计票、排序② 取前 B | 服务器 | `Server._open_and_vote`、`index.choose_candidates` |
| 5 | 先回传候选 ID，再做 EMVP② 回传候选分块响应 | 服务器 | `Server._candidates`（生成器） |
| 6 | 行选择遮罩、解码候选分数、排序③ 取 Top-k | 客户端 | `Client.decode_candidates`、`client.topk` |

一轮变体（§7）：客户端用私有码本缓存本地计算第 3 步，第 1、3 步的消息合并为一条，服务器只做第 4–5 步。

## 3 构造

### 3.1 码本：公开训练数据 + 私钥派生随机带 + 私钥派生轻微扰动（`scmv/codebook.py`）

公开：训练语料 D_train、算法与配置，记为
pp_cb = {d, g, h, a, training, train_size, train_max_iter, train_n_init, train_sha256, numpy_version, rounding, permutation, seed, noise}（`default_pp_cb`），其摘要 dig = SHA256(canonical-JSON(pp_cb))。

1. **训练随机带**：ξ_cb = AES-CTR(KDF(msk, "codebook/train/"‖dig))。
2. **GenCodebook**（`kmeans`）：按 (u,j) = (0,0),(0,1),(1,0),… 依次对每个半段做 k-means++ 初始化 + Lloyd（float64、最多 40 轮、空簇用残差最大点补），所有随机选择顺序消耗同一条 ξ_cb。
3. **轻微扰动**：对每个半段 (u,j)，σ_{u,j} 为公开训练集在该半段上的每坐标 RMS 残差；
   ω′_{u,j,r} = ω_{u,j,r} + λ_cb · σ_{u,j} · z，z ~ N(0, I_h) 由 AES-CTR(KDF(msk, "codebook/perturb/"‖dig)) 经 Box–Muller 生成。λ_cb = 0 时跳过（复现 2026-11 实验实例）。
4. 量化 ω̄ = Round(Δω′)。相同 (msk, e, pp_cb) 必得相同 Q_e（`build_instance(verify_codebook=True)` 训练两次比对逐比特一致）。

`seed="public"` 时训练随机带改由公开摘要派生（消融用）；`seed="public", noise=0` 即完全公开码本。
设计意图：索引结构只依赖公开数据，不依赖私有向量；持有同一公开语料的敌手也无法复现具体码本实例。λ_cb=0.1 在合成数据上对召回无可测影响（20K×768：λ=0/0.1/0.25 召回 0.912/0.912/0.916），其安全收益尚未单独评估（见 [05](05_待完成工作.md)）。

**分格**（`assign_cells`）：r_{u,j}(x) = argmin_r ‖x̄_{u,j} − ω̄_{u,j,r}‖²（平局取小编号），c_u(x) = a·r_{u,0} + r_{u,1}，L_{u,c} = 升序 ID 列表。

### 3.2 EMVP 密态内积与逐行 PRF 遮罩（`scmv/emvp.py`）

- **秘密码**（`sample_codes`）：D′ ∈ F_p^{ℓ×m}（m=n−ℓ）均匀，W ∈ F_p^{κ×m} 均匀且满行秩；D = [I_ℓ | D′]，C = [−WD′ᵀ | W]，DCᵀ = 0（建库时对完整 ℓ×κ 矩阵检查全零）。对每个满秩 W，D′ ↦ C_head 是 p^{ℓ(m−κ)} 对一的满射，故 (C, D) 服从“C_tail 满秩条件下”的随机码分布。
- **明文矩阵 P**（(H+N)×ℓ）：簇心行 η(u,j,r) = (2u+j)a + r 为 (2·Embed_{u,j}(ω̄), −‖ω̄‖²)（`center_rows`）；数据行 H+i 为 (x̄_i, 0)。
- **遮罩**：R_r = AES-CTR(HMAC(KDF(msk,"mask"), ⟨QQ e, r⟩)) 拒绝采样到 F_p^n（`mask_rows`）。
- **编码**：P̂_r = [P_r | P_r D′] + R_r mod p（`encode_rows`，按 2048 行分块，P 与 R 不整体物化）。
- **查询**：一次性 r ← F_p^κ（由 KDF(msk,"pool/"‖id)），c = [−D′(Wᵀr) | Wᵀr]；q̃ = (q̄, 1, 0^{n−ℓ}) + c；公开 32 字节种子 → Fisher–Yates 置换切成 s 块（`partition`）；α_j ∈ F_p^* 由 KDF(msk,"alpha/"‖sid) 派生；q̂[B_j] = α_j q̃[B_j]（`assemble`）。
- **服务器求值**：Y_{r,j} = Σ_{v∈B_j} P̂_{r,v} q̂_v mod p（`evaluate`）。
- **行选择解码**：只对实际解码的行计算 ρ_r = ⟨R_r, q̃⟩（`mask_dot`），DecodeRow = Center_p(Σ_j α_j⁻¹ Y_{r,j} − ρ_r)（`decode`）。

正确性：Dq̃ = (q̄,1) ⇒ Σ_j α_j⁻¹Y_{r,j} = P_r(q̄,1)ᵀ + ρ_r。
无环绕：‖x̄‖ ≤ r̄ = Δ + ⌈√d/2⌉，数据分数 ≤ r̄²，簇心分数 |γ| ≤ 2‖ω̄‖r̄ + ‖ω̄‖²；建库时用实际最大簇心范数检查 < (p−1)/2（d=768 时余量约 5.3 倍，记录在 `audit/offline_build.json`）。

一次性要求：(r, c) 与 α 每查询独立；同一会话两轮复用同一 q̂ 与分块。`client.PoolLedger` 以 `state.json` 计数器 + `consumed_pairs.jsonl` 账本保证 pool id 不复用。

### 3.3 PRF-IMI 加密倒排索引（`scmv/index.py`）

| 对象 | 定义 |
|---|---|
| 令牌 | τ_{u,c} = HMAC-SHA256(KDF(msk,"token"), ⟨QII e,u,c⟩) |
| 标签 | label = SHA256("SCMV/label/v1\0" ‖ τ) |
| 列表密文 | W_{u,c}（升序 uint32 LE）⊕ SHAKE256("SCMV/body/v1\0" ‖ τ)[:|W|] |
| 表项 | Tab[label] = ⟨QQ pos,len⟩ ⊕ SHAKE256("SCMV/header/v1\0" ‖ τ)[:16] |
| 缓冲区 | 全部 g·a² 个列表密文（含空表）按秘密随机顺序无分隔拼接，总长 4Ng 字节 |

列表顺序与表项顺序分别来自 AES-CTR(KDF(msk,"index/layout")) 的两次 Fisher–Yates 置换；建库时检查标签无碰撞。

### 3.4 排序①：选格（`codebook.probes_from_distances`）

两轮：γ = 解码簇心行，d_{u,j,r} = ‖q̄_{u,j}‖² − γ_{u,j,r}（`center_distances_from_gamma`）。一轮：d 直接由缓存码本算（`plain_center_distances`），两者整数相等。
每段格子代价 δ(r₀,r₁) = d_{u,0,r₀} + d_{u,1,r₁}，取最小的 t 个（稳定排序，平局按格子编号）。

### 3.5 令牌与开表

客户端对 A_u(q) 生成令牌，并用 AES-CTR(KDF(msk,"token/shuffle/"‖sid)) 对每段做 Fisher–Yates 打乱（`Client.tokens`），不把距离排名带给服务器。服务器检查版本、形状、段内令牌互异后开表（`Server._check`、`IndexReader.open` / 原生 `scmv_index_search`）。

### 3.6 排序②：碰撞粗筛（`index.choose_candidates`）

ν_i = Σ_u 1[c_u(x_i) ∈ A_u(q)]；命中集合按 (−ν_i, i) 排序取前 B；不足 B 时全部返回。

### 3.7 排序③：精排

服务器对行 {H+i : i ∈ I_q} 做 EMVP②；**先发候选 ID 再发分块响应**，客户端可在服务器计算时并行计算候选行的 ρ（`Server.respond` 生成器）。客户端解码 σ_i 后按 (−σ_i, i) 取 Top-k。会话结束丢弃 (r,c,α,q̃)。

## 4 消息与实例格式

消息（`scmv/wire.py`，8 字节大端长度帧，载荷小端）：

| 消息 | 内容 | 两轮 100K×768 大小 |
|---|---|---|
| REQ1 0x01 | sid[16] e[4] seed[32] q̂[n·4] | 6.29 KB |
| RES1 0x11 | sid Yctr[H·s·4] | 121.6 KB |
| REQ2 0x02 | sid e tokens[g·t·32] | 6.42 KB |
| REQ_ONE 0x03 | sid e seed q̂ tokens（一轮） | 12.7 KB |
| RES_IDS 0x12 / RES_Y 0x13 | 候选 ID / 候选 Ydata[B·s·4] | 2.0 KB / 76.0 KB |

实例目录（`scmv/edb.py`）：`config.json`（公开参数）、`public/codebook_parameters.json`（pp_cb，无簇心坐标）、`server/{Phat.npy,Tab.npz,buf.bin,EDB_manifest.json}`（EDB）、`client/master.key`（0600）、`client/codebook.npz`（一轮变体的私有码本缓存）、`audit/`（仅供核验的私有材料，不上传）。100K×768 时 EDB ≈ 100800×1558×4 B + 3.2 MB ≈ 631 MB。

## 5 安全模型（第一层：密码层）

静态腐化、半诚实服务器、可信离线建库。敌手获得服务器全部存储、消息与中间结果，以及公开语料、算法、pp_cb 和辅助知识 Z（已知明文、查询分布），不获得 msk 及其派生密钥、码本 Q_e、客户端临时秘密。不覆盖：密钥泄露、客户端与服务器串谋、恶意篡改/遗漏结果、侧信道、多用户互不信任。

**泄露函数**（同一版本 e 内，查询历史 q₁…q_T）：

- 建库：L_setup = (pp, pp_cb, e, N, H, Shape(P̂), g·a², |buf|, Shape(Tab))——不含 Q_e。
- 第 t 次查询第一轮：L⁽¹⁾_t = (sid_t, e, H, 𝓑_t, Meta)（恒定访问全部簇心行）。
- 第二轮：L⁽²⁾_t = (sid_t, SP_t, Open_t, I_t, |I_t|, Meta)，其中 SP_t 为令牌相等关系（搜索模式），Open_t 为本轮全部开表的 (label, pos, len, ID 列表)，I_t 为候选集；票数与候选次序可由 Open_t 计算。
- 累计：L^{1:T} 保留跨查询的稳定 ID、标签、列表关联。

**目标**：存在 PPT 模拟器 Sim，使 View_S(DB, q_{1:T}; Z) ≈_c Sim(L^{1:T}, Z)。

**证明思路**（条件性）：PRF 替换码本随机带、扰动、令牌及其他派生密钥 → PRF 替换逐行遮罩 R（P̂ 均匀，不再需要 TDM/对偶 LPN）→ 1D-SLSN 替换每次查询的 q̂（两轮复用同一样本）→ 可编程随机预言机模拟 Tab/buf 并在开表时按 Open_t 编程。Adv ≤ ε_PRF + ε_1D-SLSN + ε_bad。
**1D-SLSN 是唯一非常规假设**：由 EMVP 作者提出、独立攻击分析不足；带平移版本强于零平移；随机分块参数改善为启发式；(n,b,s)=(1558,41,38) 未获 128 位认证。应表述为“在该假设成立下具有可说明的安全性”。

## 6 泄露影响（第二层：需实验评估）

模拟安全只限制“泄露之外”的额外优势。泄露本身（开表 ID、碰撞票数、候选集、跨查询共现）在 KPA 下可被利用：近邻图 + 已知锚点可做语义级恢复；码本私有化与扰动只阻断“用公共码本直接解码格子几何”的路径。按每段探测 t/a² 估算，数百次查询后绝大多数记录的匿名格子码暴露（人脸实验 T=1000 时 96.86% 记录在全部 8 段被观察到）。因此结论只能写成“在给定 ρ 与查询预算 T 下，攻击成功率为 x”，见 [04](04_实验结果.md)。进一步降低泄露需要响应隐藏、伪名分段、查询侧噪声、限制累积（定期重建/轮换）等泄露层改造。

## 7 一轮变体

客户端缓存同一 (e, Q_e) 的量化码本（800×48×int16 = 76.8 KB，属于客户端秘密），本地完成排序①，令牌与 q̂ 一并发送（REQ_ONE）；服务器不做 EMVP①。检索结果与两轮版逐项相同（`tests/test_protocol.py::test_two_round_and_one_round_agree`）。代价是端侧持有秘密状态，与“客户端只持一个 secret”的诉求相冲突，因此两轮为默认。

**运维要求**：重建必须更新 e 并整体刷新 (Q_e, C, D, R) 与全部派生密钥（KDF 前缀含 e，代码中自动满足）；不得用旧随机性重编码，否则 ΔP̂ = ΔP·D 的前 ℓ 列直接泄露明文差。

## 8 与原稿 v1.1 及 11.26 汇报的差异

| 项 | v1.1 原稿 / PPT | 本仓库 |
|---|---|---|
| 码本 | 私钥派生训练随机带 | 同左，**新增私钥派生轻微扰动** λ_cb（默认 0.1；0 即原稿行为） |
| t, B | 75, 300（3% 探测） | 25, 500（1% 探测，2026-11-10 起所有实验所用） |
| 证明中的 LPN 项 | PPT 写 ε_PRF+ε_1D-SLSN+ε_LPN | 逐行 PRF 遮罩已不需要对偶 LPN，界为 ε_PRF+ε_1D-SLSN+ε_bad |
| 一轮版码本缓存 | PPT 写约 40 KB | int16 量化码本 800×48×2 B = 76.8 KB（d=768） |
| 原型 | 沙箱 2 核、TDM/PRG 替身 | 真实 HMAC-SHA256 + AES-256-CTR + SHAKE256；C++ 内核与 Python 参考实现逐比特一致 |
| 实现语言/结构 | 各实验目录各有一份写死维度的 `common.py` | 统一参数化的 `scmv` 包；λ_cb=0 时与 2026-11-10 MNIST 实例 EDB 逐字节相同 |
