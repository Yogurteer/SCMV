# SCMV-PRF v1.1 KPA 模拟：复现说明

本目录包含评估代码、攻击者可见的模拟视图、逐次结果、图和报告。必须保留它相对于原始实例目录的位置；脚本从上一级实例目录读取公开配置、原始 EDB、MNIST、现有 20 条查询记录以及仅供模拟/核验的 `audit/` 材料。脚本不会修改原 EDB、密钥或一次性掩码。重新运行会覆盖**本评估目录内**的对应输出，想保留原始结果时先复制本目录。

本次运行发生在 Linux 服务器，目录为 `/home/zzp/code/cx_scmv_prf_mnist_min_20261110/kpa_eval_20261110/`。服务器保留了独立的 `.venv/`、`model_deps/` 与 `model_cache/`。主要版本：Python 3.10、NumPy 2.2.6、SciPy 1.15.3、scikit-learn 1.7.2、scikit-image 0.25.2；感知指标使用另一现成环境中的 PyTorch 2.3.0 和 torchvision 0.18.0、LPIPS 0.1.4、OpenAI CLIP。

按顺序执行：

```bash
cd /home/zzp/code/cx_scmv_prf_mnist_min_20261110/kpa_eval_20261110
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv/bin/python src/generate_views.py
.venv/bin/python src/evaluate_anchors.py
.venv/bin/python src/evaluate_quantizer.py
.venv/bin/python src/evaluate_full_neighbors.py
.venv/bin/python src/evaluate_known_queries.py
.venv/bin/python src/verify_evaluation.py
```

感知指标的预训练权重及依赖保留在服务器实验目录，不向外部模型接口上传任何图像：

```bash
PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/model_deps" TORCH_HOME="$PWD/model_cache" \
  /home/zzp/miniforge3/envs/py310/bin/python src/evaluate_perceptual.py
```

指标生成后，`src/plot_results.py` 需要 matplotlib 和环境变量 `NATURE_FIGURE_SCRIPTS` 指向现有绘图校验工具目录。`src/write_report.py` 需要 numpy 与 markdown-it-py。两者用已生成的结果创建汇总 CSV、图和中英文路径均可相对打开的报告。

三组锚点重用同一查询轨迹和固定未知目标；报告中的最小/最大值仅表示锚点抽样的范围。感知指标只覆盖固定前 128 个目标。生成的匿名标签和候选列表是依据私有核验材料构造的**泄露视图模拟**，并非额外的真实密文流量；前 20 条模拟与真实记录逐项对照。

预训练权重 SHA-256：

- OpenAI CLIP ViT-B/32：`40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`
- torchvision AlexNet ImageNet：`7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`
- LPIPS 0.1 Alex 校准权重：`df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0`
