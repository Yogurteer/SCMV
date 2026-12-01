# scmv_lfw10k_reconstruction_mini —— SCMV-PRF v1.1 × LFW-10K 人脸反演 Mini 实验

按 `SCMV方案/人脸反演评估/SCMV_LFW10K_E3.md` 实施：在 **LFW-10K 真实人脸**上新建 512 维
SCMV-PRF v1.1 实例，复用 `cx_scmv_kpa_v2_20261111` 的 **E3 opened_postings** 攻击与四角色隔离框架，
做一次「KPA + 合法查询泄露」下的可视化重构评估。**不训练生成器、不做 best-of-N、不按效果挑样本。**

**口径**：这是 `KPA with Search Leakage` 下的演示性经验实验，不是纯静态密文 KPA，也不能据此证明或
否定一般密码学安全性。

## 结果入口

- `work/lfw/results/README_RESULTS.md` —— 20 行以内的结论与三组指标
- `work/lfw/results/report_LFW_E3.html` —— 图文报告（内嵌重构图与指标图）
- `work/lfw/results/reconstruction_grid.png` —— 主图：16 目标 × (GT | No-leak | E3 ρ=1% | Oracle)
- `work/lfw/results/audit.json` —— 白名单、模型哈希、种子、密文/隔离审计汇总
- `work/lfw/results_e3_rho10/` —— ρ=10%（1000 锚点）敏感性支线的四列图与指标

## 与 MNIST/Fashion 旧实例的差别（数据集换了，参数全换）

| 项 | MNIST 旧实例 | 本实验 |
|---|---|---|
| 数据 | MNIST 28×28（含增强） | LFW funneled 原始彩色 250×250：10,000 张建库 + 400 张留出查询 |
| 特征 | 784 维像素（公开置换） | **ArcFace 512D**，Arc2Face 配套 WebFace42M `arcface.onnx`，L2 归一化 |
| d / h | 784 / 49 | **512 / 32**（d = 2·g·h） |
| ℓ / κ / n | 785 / 785 / 1599 (b=41,s=39) | **513 / 513 / 1120 (b=56,s=20)**，slack=94 |
| Δ | 8192 | 8192（int16，`rint(Δ·x)`，实测 max|q|=1855） |
| N / g / a / t / B / k | 100000 / 8 / 50 / 75 / 300 / 10 | **10000 / 8 / 50 / 75 / 300 / 10** |
| ρ / T / 目标数 | 0.1–5% / ≤1000 / 2000 | **1%（100 锚点）/ 50 / 16**，另加 ρ=10%（1000 锚点）支线 |
| 重构器 | 无（像素 SSIM） | **Arc2Face**（SD1.5，25 steps，guidance 3.0，CPU） |

## 目录

```text
scmv_lfw10k_reconstruction_mini/
├── src/
│   ├── common.py / build.py / native.cpp / native.so   # 由旧实例参数化改造的 SCMV 核心
│   └── prepare_lfw.py                                  # LFW → ArcFace 512D → 10K 库 + 查询池 + 公开置换
├── harness/src/            # 复用自 cx_scmv_kpa_v2_20261111
│   ├── instances.py  gen_trace.py  kpa_server.py        # 真实两轮协议 + 服务器视角泄露记录
│   ├── trusted_setup.py  export_whitelist.py            # 目标/锚点冻结 + 唯一数据出界口（含字段白名单）
│   ├── attack_e3.py  attack_main.py                     # E3 攻击（沙箱内运行，只读 attacker_inputs）
│   ├── sandbox_runner.py  tests.py  verify_edb.py       # 运行时隔离、五组审计、密文算术校验
│   └── run_all.py                                       # 一键流水线
├── gen/
│   ├── generate_faces.py   # Arc2Face 四组生成（固定种子、断点续跑、审计 json）
│   ├── score_visualize.py  # 身份余弦 / SSIM / LPIPS + 四列重构图（多尺度人脸检测）
│   ├── analyze_pred.py     # 向量空间：p̂ 与真值的余弦、同身份命中、按同格组数分层
│   ├── assemble_audit.py   # results/audit.json
│   ├── make_readme_results.py / make_report.py          # README_RESULTS.md 与 HTML 报告
│   └── fix_manifest.py / merge_gen_time.py              # 清单绝对路径、生成耗时回填
├── data/lfw/               # LFW funneled 13,233 张（仅可信端）
├── models/                 # antelopev2(scrfd + arcface.onnx) / arc2face / encoder / sd15
├── Arc2Face/               # 官方代码（project_face_embs / CLIPTextModelWrapper）
├── public/ inputs/ audit/ client/ server/                # 公开参数 / 明文向量 / 私有码本 / 密钥 / EDB
├── work/lfw/               # 实验工作区（harness 约定 <WORK_ROOT>/<instance>）
│   ├── trusted/ evaluator_only/ attacker_inputs/ attack_out/ generate/ results/
└── logs/
```

## 复现（服务器 zzp@222.20.126.40）

```bash
ROOT=/home/zzp/code/scmv_lfw10k_reconstruction_mini
PY=$ROOT/.venv/bin/python          # py3.10 + torch 2.3(CPU) + diffusers 0.29.2 + insightface 0.7.3

# 1) LFW 特征抽取（8 分片并行）
bash /tmp/extract.sh && $PY $ROOT/src/prepare_lfw.py --stage finalize

# 2) 建库 → 密文算术审计 → 冻结目标/锚点 → T=50 真实轨迹 → 白名单 → E3 → 审计套件
cd $ROOT/harness/src && $PY run_all.py --instance lfw --force \
  --stages build,verify,setup,trace,export,attack,tests

# 3) Arc2Face 生成（--smoke 先测速；已存在的 png 会跳过）
$PY $ROOT/gen/generate_faces.py --work $ROOT/work/lfw \
  --groups no_leak,e3,e3_rho10,oracle \
  --extra-e3 e3_rho10=attack_out/T50_rho0.1_draw0/pred_e3.npz

# 4) 评分 + 向量分析 + 审计 + 报告
bash /tmp/finalize_report.sh
```

## 关键实现细节（踩过的坑）

1. **公开置换必须逆变换**：密文里的 512D 向量是 `x[perm]`（公开置换）后的坐标，直接喂 Arc2Face 会生成
   崩坏人脸；生成前用 `out[:, perm] = v` 还原（置换公开，逆变换不算额外泄露）。修完 Oracle 身份余弦
   0.05 → **0.78–0.87**。
2. **检测尺度**：Arc2Face 出图是 512×512 紧裁剪，SCRFD 在 640 输入下把脸放大到超出 anchor 范围而漏检
   （16 张漏检 13 张）；评分改为 **320/640/160 多尺度**依次尝试，漏检仍按 NaN 记录并单独统计失败率。
3. **环境**：共享 site-packages 的 protobuf 7.x 会让 transformers 的 CLIP 图像处理器导入失败 →
   脚本内设 `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python`；SD1.5 以 `variant="fp16"` 权重加载后统一
   转 fp32（CPU 无 fp16 算子）；lpips 0.1.4 调用 `alexnet(pretrained=True, requires_grad=False)` 与
   torchvision≥0.15 不兼容，评分脚本内做了兼容包装。
4. **无 GPU**：Arc2Face 纯 CPU 约 30–45 s/张，64 张约 40 分钟；脚本支持断点续跑（已有 png 跳过）。
5. **数据划分**：严格按文档「路径排序 + seed=42 洗牌」，否则 LFW 按身份字母序排列会让查询池身份与库
   完全不相交（第一版就是这样，已修正并重跑）。

## 边界

- 不做身份姓名识别、不做 E4 公共图库检索、不训练解码器、不追加对照组。
- 16 个目标在攻击前用固定种子冻结；ρ=10% 支线共用同一批目标，只作为「更强 KPA」的敏感性对照单独标注。
- Arc2Face 权重研究用途（CC BY-NC），SD1.5 为 CreativeML OpenRAIL-M，LFW 仅研究用途。
