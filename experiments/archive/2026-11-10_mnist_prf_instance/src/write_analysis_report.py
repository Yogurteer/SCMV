"""Summarize measured follow-up diagnostics without rewriting original reports."""
import html,json
from common import ROOT,json_write

def main():
    a=ROOT/'analysis_suco_emvp';r=json.loads((a/'recall_diagnostics.json').read_text());l=json.loads((a/'latency_comparison.json').read_text());m=json.loads((a/'parameters_storage_sources.json').read_text())
    wanted=['fixed_cells=75,B=300','fixed_cells=25,B=300','fixed_cells=25,B=500','fixed_cells=25,B=1000','fixed_cells=75,B=300,include_boundary_ties','point_alpha=0.03,B=300','point_alpha=0.03,B=300,include_boundary_ties','point_alpha=0.03,B=500','point_alpha=0.03,B=500,include_boundary_ties']
    lines=['SCMV-PRF MNIST 实例：SuCo 参数、召回、EMVP 存储与延迟补充核验','',
        '本次补充保留原始 EDB 与原始 20-query 报告；召回消融为同码本明文计算，性能另用全新一次性查询掩码。',
        '', 'SuCo 原文对应关系：',
        'SuCo Algorithm 3（PDF p.15）以累计取到的数据点数 >= alpha*N 为停止条件。',
        '当前协议每段取固定 75/2500 格子，格子比例 3%，不等于原文的数据点碰撞比例 alpha=3%。',
        f"当前实际点比例：平均 {r['alpha_points_effective']['mean']*100:.6f}%，最小 {r['alpha_points_effective']['min']*100:.3f}%，最大 {r['alpha_points_effective']['max']*100:.3f}%。",
        'beta=300/100000=0.003；原协议固定 300 个候选，同票时 ID 升序。',
        'SuCo Table 4（PDF p.19）：alpha=0.03，beta=0.003，k=50；Sift10M recall=0.9346；Sift100M recall=0.9822。',
        '论文没有给出本次 MNIST-100k / Top-10 / 独立公共训练码本的召回结果，因此没有可直接套用的“应达到”数值。',
        'beta 相同时，Sift10M 精排 30000 个候选，Sift100M 精排 300000 个候选，本实例只精排 300 个。',
        '当前作者仓库 query.cpp 将候选边界分数组整体纳入精排；与本实例硬截取 300 个存在实现差异。该仓库快照不等于已复现 2025 年论文二进制。',
        '', '79.5% 的直接原因：',
        '200 个真近邻全部至少在一个子空间开表结果中出现；159 个进入最终 300 候选；41 个被截断。',
        '41 个遗漏中，31 个与候选截断边界同票，被 ID 排序排除；10 个票数低于边界。',
        'q000 的 10 个真近邻都得 8 票；734 条数据都得 8 票，硬取 300 个后只保留 6 个真近邻。',
        '数据库每格平均 40 条，但最大格 2371 条，20000 格中 2713 格为空；格子占用不均匀。',
        '', '同一批 20 查询的明文消融（探索性，未在新查询上验证）：']
    for setting in wanted:
        entry=next(z for z in r['ablations'] if z['setting']==setting)
        extra=f"；实际候选均值={entry['actual_candidate_count_mean']:.2f}，最大={entry['actual_candidate_count_max']}" if 'actual_candidate_count_mean' in entry else ''
        lines.append(f"{setting} => Recall@10={entry['recall10_mean']*100:.2f}%{extra}")
    lines += ['', '优先实践方向：',
        '1. 固定格子路径先尝试 t=25、B=500 或 B=1000；保持 EDB 不变，联动比较召回与在线成本。',
        '2. 对候选边界同票组完整精排，报告实际 B 的均值、P95 和最大值；不把名义 B 当成实际候选数。',
        '3. 对齐原文点数 alpha：客户端需知道各格子计数，保留受保护的 20000 个 uint32 计数约 80KB。该方案变更客户端状态及可变令牌数量元数据，应明确记录。',
        '4. 再研究更多/不同子空间、公开正交旋转、码本训练迭代与独立密钥实例；不保证单独增加探测格子提高召回。',
        '5. 使用独立验证集/测试集和至少 1000 个测试查询，按查询统计置信区间，避免在现有 20 条查询上调参后直接报最终精度。',
        '', 'EMVP 参数：',
        f"f=n/ell=1599/785={m['EMVP']['f']:.9f}；名义约 2，实际因补齐块长多 29 列。",
        'C 为 785x1599，rank(C)=785；完整 C^perp 维数=814。',
        'D=[I_785|Dprime] 为 785x1599，rank(D)=785；是 C^perp 的 785 维子码，与完整对偶码相差 29 维。',
        'DC^T 的 785x785 全矩阵为零；Dprime 的实测秩也为 785。',
        'f 只描述相同域元素宽度下的矩阵列数/运算量膨胀，不是完整系统的时间倍数。',
        '', '服务器持久密文状态（Phat、Tab、buf；不含调试视图、公开训练语料、客户端密钥与私密核验文件）：',
        'Phat.npy 644716928 字节；Tab.npz 960532 字节；buf.bin 3200000 字节。',
        '总计 648877460 字节 = 618.818 MiB。',
        '与同一 DB 的 float32 坐标（313600000 字节）相比：2.069125 倍，增加 106.912%。',
        '与 int16 量化明文（156800000 字节）相比：4.138249 倍。',
        '与原始 uint8 图像（78400000 字节）相比：8.276498 倍。',
        '与本实例为核验保留的 float64 明文（627200000 字节）相比：1.034562 倍。浮点位宽不同会改变这一数字。',
        '', '延迟补测：同数据、同码本、固定 75 格子/300 候选、4 线程，20 次预热 + 100 次计时；密文使用 120 个全新一次性预计算对。']
    for key in ['same_flow_plain_local','same_flow_plain_2round_tcp','cipher_2round_tcp']:
        v=l[key];lines.append(f"{key}：均值 {v['mean_ms']:.3f} ms；P50 {v['p50_ms']:.3f} ms；P95 {v['p95_ms']:.3f} ms。")
    lines += [f"两轮 TCP 下密文/明文均值比={l['mean_slowdown_ratio']:.3f} 倍；增加 {l['mean_added_ms']:.3f} ms，即增加 {l['mean_extra_latency_percent']:.2f}%。",
        '该对照使用同一 Python/NumPy/C 原型框架；尚未编译运行作者优化 C++ SuCo 程序，不能作为相对作者实现的速度结论。',
        '本机 TCP 不含 WAN；原始 20-query 密文均值为 71.435 ms，另记于原始报告，未被本补测覆盖。',
        '原型开销含逐行 PRF 生成、客户端解码、逐字节索引解密、令牌生成、随机分块和序列化。',
        '可优先优化按行 AES 批处理、索引 XOR/解析的本地内核、令牌批量处理和消息编码，再考虑低 f 参数；低 f 需要重新核算 1D-SLSN 参数依据。',
        '', '原始测量：recall_diagnostics.json、groundtruth_loss_details.tsv、latency_comparison.json、parameters_storage_sources.json。']
    text='\n'.join(lines)+'\n';(a/'补充核验说明.txt').write_text(text,encoding='utf8')
    (a/'补充核验说明.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SuCo与EMVP补充核验</title><style>body{max-width:1100px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#20262e}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><body><pre>'+html.escape(text)+'</pre></body></html>',encoding='utf8')

if __name__=='__main__':main()
