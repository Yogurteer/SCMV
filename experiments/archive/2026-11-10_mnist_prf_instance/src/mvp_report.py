"""Explain implementation costs and measured small-MVP optimization results."""
import html,platform,sys
from mvp_fast import *

def main():
    r=json.loads((OUT/'results/summary.json').read_text());p=r['offline_preparation']
    vals={x['tag']:x for x in r['validation']};local=vals['validate_local'];rtt=vals['validate_RTT10'];bw=vals['validate_RTT10_100M_1G']
    explanations={
        'old_query_14ms':'Client/server each ran Fisher-Yates in Python and requested one 8-byte AES stream piece for each draw; NPZ encoding and Python dispatch added work. New client partition/scalars/inverses are prepared before q; server generates the exact same AES stream in bulk and shuffles natively.',
        'old_centers_19ms':'About 18.52ms was row-mask generation/unmasking, not centroid arithmetic. Original code created 800 HMAC/AES objects/arrays. New center masks and <R,c> are prepared ahead; the remaining query-dependent head dot runs online while round 1 is in flight.',
        'old_index_16ms':'About 12.6ms was Python byte-at-a-time XOR plus per-table object work. New OpenSSL SHAKE/XOR, table lookup and counting are native and batched; per-thread vote arrays are combined, then the eight vote buckets select exactly B=500 in original tie order.',
        'old_candidates_12ms':'The actual candidate EMVP was ~0.85ms; most time was regenerating 500 mask rows. New HMAC/AES rows are generated and dotted in parallel without materializing a full Python matrix. IDs are streamed first so this work overlaps server candidate EMVP and response reception.'}
    measured=dict(local=local,rtt_only=rtt,rtt_plus_bandwidth=bw,
        theoretical_payload_ms=bw['mean_up_bytes']*8/100000000*1000+bw['mean_down_bytes']*8/1000000000*1000,
        preparation=p,explanations=explanations,resource_note=r['resource_note'])
    json_write(OUT/'results/explanation_and_measurements.json',measured)
    def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    rows=[]
    for label_,v in [('仅本机 TCP / 计算',local),('每轮 RTT=10ms',rtt),('RTT=10ms + 上行100Mbps/下行1Gbps',bw)]:
        s=v['latency_ms'];rows.append([label_,f"{s['mean']:.3f}",f"{s['p50']:.3f}",f"{s['p95']:.3f}",f"{s['min']:.3f}"])
    tune=[[v['threads_per_role'],'预处理＋流水线' if v['precompute_pipeline'] else '本地编译/批处理',f"{v['latency_ms']['mean']:.3f}",f"{v['latency_ms']['p95']:.3f}"] for v in r['tuning']]
    paragraphs=[
        '固定 N=100000、d=784、g=8、a=50、H=800、t=25、B=500、n=1599、b=41、s=39、p=2^31−1、Delta=8192。EDB、PRF/PRG、随机分块分布及硬截取候选的顺序保持一致；客户端没有缓存明文码本。',
        '范围：原20条查询用于小范围比较4/8/16线程；从新增集按类别各抽4条，共40条独立验证。200次正式计时、35次预热，共235个独立加密会话，均使用新的一次性掩码。没有重新运行完整1000查询测试。',
        '最优表示本次MVP范围内观测到的最快配置，不是全局最优。最快配置为客户端与服务器各8线程；客户端亦在AMD EPYC 9354服务器上模拟，两个角色的流水阶段可以同时使用各自线程池。',
        '网络部分在独立进程本机TCP上按每轮注入10ms RTT，并按实际消息字节数模拟指定带宽；这是链路仿真，不是现场5G/Wi-Fi测量。仅RTT条件不限制带宽；100Mbps/1Gbps为沿用原方案的示例链路参数。',
        '所有在线、依赖q或候选ID的工作均在端到端计时内；核验、结果落盘、索引/代码加载及以下明确列出的查询无关预处理在计时外。没有跨查询攒批等待，批处理发生在单条查询内部。',
        '正确性：235个会话的候选ID、全部候选分数、簇心分数、探测格子及Top-10逐项等于原t=25/B=500明文参考；原EDB三份文件SHA256核对一致。']
    text=['SCMV-PRF 两轮最小优化MVP','',*paragraphs,'','40条独立查询实测（ms）：']
    for row in rows:text.append(' | '.join(row))
    text+=['','20条调试查询上的优化配置（每角色线程数 / 配置 / 平均ms / P95ms）：']+[' | '.join(map(str,row)) for row in tune]
    text+=['','旧阶段为何慢以及处理方式：',
        '14ms查询编码/分块：Python逐次取8字节随机流并交换元素；客户端提前生成分块/缩放因子，服务器改为批量AES流加原生Fisher-Yates。在线客户端装配约0.026ms，服务器重建分块约0.083ms。',
        '19ms簇心阶段：约18.52ms用于800行PRF遮罩。提前准备R_head和<R,c>；在线只算<R_head,(qbar,1)>，与第一轮请求重叠。新服务器簇心EMVP约0.580ms，客户端rho约0.183ms，解码选格约0.139ms。',
        '16ms开表阶段：Python逐字节XOR是大项。原生SHAKE/XOR与并行局部票数、票数桶选择使开表计票降至约1.953ms。',
        '12ms候选阶段：主要是500行遮罩，EMVP内核本身不重。新候选EMVP约0.884ms，客户端遮罩约1.360ms，解码Top-10约0.072ms；两者通过先发候选ID并行重叠。',
        '分模块执行时间存在重叠，不能直接求和。实测关键路径：本机第一轮1.073ms、第二轮3.530ms；加入RTT与示例带宽后第一轮13.235ms、第二轮14.814ms。',
        '', '预处理与内存代价：',
        f"版本级恢复码矩阵 {p['regenerate_codes_s']*1000:.3f}ms；生成静态令牌表 {p['static_token_table_s']*1000:.3f}ms；生成簇心遮罩及头部 {p['static_center_masks_s']*1000:.3f}ms。",
        f"235个预计算条目用时 {p['pool_total_s']*1000:.3f}ms，平均 {p['pool_ms_per_entry']:.3f}ms/条；每条含独立c、alpha/inverse、seed/partition、令牌打乱顺序与800个<R,c>。",
        f"保留静态辅助状态 {p['static_retained_bytes']}字节（令牌640000、遮罩头2512000）；每个一次性条目 {p['bytes_per_pool_entry']}字节。1000条池约23.15MB，消耗后删除/回收。",
        '这些状态均不含明文码本。条目与查询内容无关，可在闲时或后台提前补充；上述延迟以预计算池已就绪为条件，预处理不是零成本。',
        '候选ID在第二轮才确定；本MVP没有预存全库遮罩，仍在线为选中的500行生成遮罩并计算点积。',
        '16线程比8线程慢：开表的局部票数组清零/合并、线程同步等开销上升，更多线程并不保证更低延迟。',
        '', '文件：results/summary.json为全部配置与验证结果；raw/保存逐查询双端计时与一次性掩码消费编号；traces/保存各配置示例二进制请求响应。',
        '源码位于父实验目录src/mvp_fast.cpp、mvp_fast.py、mvp_pipeline.py、mvp_report.py；libmvp_fast.so为本次编译内核。']
    (OUT/'results/MVP实测说明.txt').write_text('\n'.join(text)+'\n',encoding='utf8')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCMV两轮优化MVP</title><style>body{max-width:1180px;margin:36px auto;padding:0 24px;font:16px/1.85 system-ui;color:#20262e;background:#fafbfc}h1{font-size:28px}h2{font-size:21px;margin-top:30px}table{border-collapse:collapse;width:100%;background:white}th,td{border:1px solid #dce3eb;padding:10px 12px;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf3f8}.note{padding:12px 18px;border-left:4px solid #3c77ad;background:#edf5fc}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175f9d}</style><body><h1>SCMV-PRF 两轮：批处理、预计算与流水线 MVP</h1>'''
    body+='<p class="note">固定检索与密码参数。独立40条验证：本机平均4.60ms；每轮RTT=10ms时平均25.73ms；再计入100Mbps上行/1Gbps下行，平均28.05ms、P95 28.41ms。网络数值为明确参数下的仿真实测。</p>'
    body+='<h2>独立验证的完整端到端结果</h2>'+table(['场景','均值ms','P50ms','P95ms','最小值ms'],rows)
    body+='<h2>小范围配置比较</h2>'+table(['每角色线程数','优化配置','均值ms','P95ms'],tune)
    body+='<h2>测试范围与口径</h2>'+''.join('<p>'+html.escape(v)+'</p>' for v in paragraphs)
    body+='<h2>预处理与关键路径</h2><pre>'+html.escape('\n'.join(text[text.index('旧阶段为何慢以及处理方式：'):]))+'</pre>'
    body+='<p><a href="summary.json">完整结果JSON</a> · <a href="explanation_and_measurements.json">说明与测量数据</a> · <a href="../selfcheck.json">内核一致性校验</a></p></body></html>'
    (OUT/'results/MVP实测说明.html').write_text(body,encoding='utf8')
    log('MVP REPORT WRITTEN')

if __name__=='__main__':main()
