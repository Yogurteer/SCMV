SCMV-PRF v1.1 / MNIST 最小完整实例

原始运行目录：/home/zzp/code/cx_scmv_prf_mnist_min_20261110
先阅读 results/实例说明与结果.html 或同名 .txt。

本实例只运行一组固定参数，全部 20 个查询均已完成；不含后续调参。
主流程为两轮交互，簇心坐标私有，不是旧版 KCP 随机方向量化器。

文件对应
  inputs/db.npy                 归一化后的 DB，float64 [100000,784]
  inputs/q.npy                  归一化后的查询，float64 [20,784]
  inputs/db_quantized.npy       DB 整数坐标，int16 [100000,784]
  inputs/q_quantized.npy        查询整数坐标，int16 [20,784]
  inputs/db_images.npy          原图及变换图，uint8 [100000,28,28]
  inputs/db_provenance.npz      DB 的原图编号、类别、角度和平移
  inputs/q_provenance.npz       查询测试集编号及类别
  public/config.json            完整公开参数及实现版本
  public/codebook_parameters.json 公共码本训练配置与训练语料摘要
  public/train_vectors.npy      独立的公开码本训练语料
  public/pixel_permutation.npy  所有输入统一使用的公开像素置换
  server/Phat.npy               离线密文矩阵，uint32 [100800,1599]
  server/Tab.npz                20000 个匿名标签及加密地址/长度
  server/buf.bin                随机排列、无分隔拼接的加密 ID 列表
  server/EDB_manifest.json       EDB 文件大小、形状与 SHA256
  audit/private_codebook.npz    私有码本：真实簇心及量化簇心，仅供核验
  audit/private_random_codes.npz 私密随机码 C、D、W，仅供核验
  audit/private_db_cells.npy    全部 DB 的明文格子坐标，仅供核验
  client/master.key             私密主密钥（不会打印在报告或日志）
  client/consumed_pairs.jsonl   一次性掩码的消费记录
  results/q000...q019/req1.npz  第一轮实际请求：qhat 和公开分块种子
  results/q000...q019/res1.npz  第一轮实际响应：800x39 个域元素
  results/q000...q019/req2.npz  第二轮实际请求：8x75 个 32 字节令牌
  results/q000...q019/res2.npz  第二轮实际响应：300 个 ID 和 300x39 个域元素
  results/q000...q019/decoded.npz 解码后的距离、候选分数和 Top-10
  results/q000...q019/verification.json 与同流程及全库结果的逐查询对比
  results/q000_walkthrough_private.json 第一条查询的完整数值示例
  results/full_scan_ground_truth.npz    全库量化/浮点精确 Top-10
  results/verification_report.json      所有检查及汇总
  results/per_query_comparison.tsv      20 个查询的可读对照表

读取 NPZ
  使用 np.load(path, allow_pickle=False)。
  请求/响应的 meta 字段是 uint8 编码的 UTF-8 JSON，可通过：
  json.loads(f['meta'].tobytes()) 读取；其他字段为实际数组。
  四个请求/响应文件的内容与 TCP 发送载荷逐字节相同。
  TCP 另有每条消息 8 字节长度前缀。

复核现有结果（不会再次使用已消费的掩码）
  cd /home/zzp/code/cx_scmv_prf_mnist_min_20261110
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONHASHSEED=0 python3 src/verify.py

如需重新运行，必须使用新目录和新密钥；以下是复现入口，本次未额外运行：
  python3 src/reproduce.py --target /home/zzp/code/cx_scmv_prf_mnist_min_repeat
  不要直接重跑 src/build.py 或 src/run.py 覆盖现有实例。

依赖与环境
  Linux x86_64；Python 3.10.12；NumPy 2.2.6；cryptography 3.4.8；g++；OpenMP。
  本次使用现有环境，无需安装额外软件；BLAS/OpenMP 固定 4 线程。
  src/native.cpp 为精确模域运算内核，src/selfcheck.py 与 Python 大整数参考计算对拍。
  modmm 把右矩阵分成 limb，保证每个浮点中间整数和的绝对值小于 2^52。

随机码采样
  不使用固定系统型 W。D' 为均匀随机 ell x (n-ell) 矩阵；
  W 为均匀随机满行秩 kappa x (n-ell) 矩阵；C=[-W D'^T | W]。
  给定满秩 W，每个 C_head 恰好有 p^(ell*(n-ell-kappa)) 个 D' 原像，
  所以联合分布等同于先采样随机 C（条件为 C_tail 满行秩）、再均匀采样系统型正交 D。
  不满足该尾部秩条件的概率在此参数下可忽略；不是任意满足 DC^T=0 的结构码。

边界
  服务器独立进程只打开 public/ 与 server/；本次三角色在同一 SSH 用户下模拟。
  client/ 与 audit/ 属于私密核验材料，不是外包 EDB，也不应解释为公共码本。
  在线耗时是本机 TCP 原型耗时，不包含广域网，不能替代实际 WAN 测量。
  解码正确性与全库召回分别报告；不声称该参数点已获 128 位具体安全认证。
