# experiments/archive — 2026-11 历史实验（只读归档）

只收录代码、原始报告与小体积结果；数据、密钥、模型、图片、虚拟环境与重复拷贝未收录。脚本含原服务器绝对路径，依赖原目录结构，仅供追溯。可运行的新版实现见仓库根目录 `scmv/`、`benchmarks/`、`security/kpa/`。结论汇总见 [docs/04_实验结果.md](../../docs/04_实验结果.md)。

| 目录 | 原位置 | 内容 | 入口文档 |
|---|---|---|---|
| `2026-11-10_mnist_prf_instance` | .40 `/home/zzp/code/cx_scmv_prf_mnist_min_20261110` | SCMV-PRF v1.1 两轮 MNIST 100K 实例；1000 查询精度/时延评测（`eval25_*`）；优化两轮 MVP（`mvp_*`）；KPA 模拟（`kpa_eval_20261110`）；静态/查询泄露实验（`leak_eval_20261110`） | `README.txt`、`results/实例说明与结果.txt`、`eval_t25_b500_1000_20261110/results/实测报告.txt`、`mvp_t25_b500_fast_20261110/results/MVP实测说明.txt` |
| `2026-11-11_fashion_prf_instance` | .40 `/home/zzp/code/cx_scmv_prf_fashion_min_20261111` | Fashion-MNIST 20K 实例构建代码 | — |
| `2026-11-11_kpa_v2_mnist_fashion` | .40 `/home/zzp/code/cx_scmv_kpa_v2_20261111` | KPA v2 评估框架（E0–E4）与报告 | `KPA_v2_实验评估报告.md` |
| `2026-11-11_lfw10k_reconstruction` | .40 `/home/zzp/code/scmv_lfw10k_reconstruction_mini` | LFW10K 512 维实例 + Arc2Face 重建 mini 实验 | `README.md` |
| `2026-11-12_face_cross_kpa` | .20 `/home/zzp/code/cx_scmv_face_cross_kpa_gpu3h_20261112` | 人脸跨库 KPA 正式实验：`setup_and_shadow/`（数据准备、影子实例、攻击冻结）、`formal2/`（正式运行代码与报告）、`results/`（指标文件） | `formal2/deliverables/final/report.md`、`README_RESULTS.md`、`REPRODUCE.md` |
