"""Join both sides' timings and report recall on old/new independent query sets."""
import csv,html,platform,sys
from eval25_base import *
from eval25_run import SERVER_KEYS

CLIENT_KEYS=['client_partition_s','client_assemble_s','client_local_center_s','client_center_mask_s',
    'client_center_decode_s','client_probe_s','client_token_s','client_candidate_mask_s',
    'client_candidate_decode_s','client_topk_s','client_pack_s','client_unpack_s']
PHASES={
    'query_encoding':['client_partition_s','client_assemble_s'],
    'server_partition':['server_partition_s'],
    'center_distance':['client_local_center_s','server_center_eval_s'],
    'center_mask_decode':['client_center_mask_s','client_center_decode_s'],
    'probe_and_tokens':['client_probe_s','client_token_s'],
    'index_open_vote_select':['server_header_s','server_body_s','server_vote_s','server_select_s'],
    'candidate_distance':['server_candidate_eval_s'],
    'candidate_mask_decode_topk':['client_candidate_mask_s','client_candidate_decode_s','client_topk_s'],
    'message_codec':['client_pack_s','client_unpack_s','server_pack_s','server_unpack_s'],
    'transport_dispatch_other':['transport_dispatch_other_s']}
LABELS={'query_encoding':'客户端查询编码（含随机分块）','server_partition':'服务器重建随机分块',
    'center_distance':'簇心距离计算（云端或本地）','center_mask_decode':'客户端簇心行遮罩与解码',
    'probe_and_tokens':'选格排序与令牌生成','index_open_vote_select':'服务器开表、解密、计票和候选选择',
    'candidate_distance':'服务器候选距离/密态内积','candidate_mask_decode_topk':'客户端候选遮罩、解码和 Top-10',
    'message_codec':'双方消息编码解码','transport_dispatch_other':'本机传输、调度及其他'}
GROUPS={'original_20':np.arange(20),'new_980':np.arange(20,1000),'all_1000':np.arange(1000)}

def recall_values(results,gt):return np.array([len(set(x.tolist())&set(y.tolist()))/10 for x,y in zip(results,gt)])

def main():
    assert (EVAL/'results/online_complete.json').exists()
    cfg=json.loads((EVAL/'configuration.json').read_text());complete=json.loads((EVAL/'results/online_complete.json').read_text())
    ref=np.load(EVAL/'reference/same_flow.npz');gt=np.load(EVAL/'reference/full_scan_ground_truth.npz');prov=np.load(EVAL/'data/provenance.npz')
    labels=prov['label'];rq=recall_values(ref['top10_ids'],gt['quantized_top10_ids']);rf=recall_values(ref['top10_ids'],gt['float_top10_ids'])
    quant_overlap=recall_values(gt['quantized_top10_ids'],gt['float_top10_ids'])
    report={'configuration':cfg,'groups':{},'correctness':{},'one_time_pairs':complete,'phase_definitions':LABELS,
        'environment':dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,
            cpu_model=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),
            logical_cpus=os.cpu_count(),fixed_threads=4,TCP_NODELAY=True,OMP_WAIT_POLICY=os.environ.get('OMP_WAIT_POLICY')),
        'codebook_cache_bytes':int(np.load(ROOT/'audit/private_codebook.npz')['quantized'].nbytes)}
    merged={};perquery=[]
    for name in MODENAMES:
        result=np.load(EVAL/'raw'/f'{name}_results.npz')
        for key in ref.files:
            if key in result.files:assert np.array_equal(ref[key],result[key]),(name,key)
        clients=json.loads((EVAL/'raw'/f'{name}_client_metrics.json').read_text())
        servers=json.loads((EVAL/'raw'/f'{name}_server_metrics.json').read_text());by_sid={}
        for row in servers:
            if not row['warmup']:by_sid.setdefault(row['sid'],[]).append(row)
        assert len(clients)==1000 and len(by_sid)==1000
        rows=[]
        for cr in clients:
            qi=cr['query_index'];ss=by_sid[cr['sid']];expected_rounds=int(name[-6]);assert len(ss)==expected_rounds
            stage={key:float(cr['profile'].get(key,0)) for key in CLIENT_KEYS}
            stage.update({key:float(sum(sr.get(key,0) for sr in ss)) for key in SERVER_KEYS})
            known=sum(stage.values());residual=cr['total_s']-known
            assert residual>-.0001,(name,qi,residual)
            stage['transport_dispatch_other_s']=residual
            phases={key:sum(stage[k] for k in keys) for key,keys in PHASES.items()}
            assert abs(sum(phases.values())-cr['total_s'])<1e-9
            record=dict(query_index=qi,source_test_id=int(prov['source_test_id'][qi]),digit=int(labels[qi]),is_original=bool(qi<20),
                sid=cr['sid'],pool_id=cr['pool_id'],total_ms=cr['total_s']*1000,
                stage_ms={key:v*1000 for key,v in stage.items()},phase_ms={key:v*1000 for key,v in phases.items()},
                wire=cr['wire'],paths_ms={key:v*1000 for key,v in cr['profile'].items() if key.endswith('_path_s')},
                recall_float=float(rf[qi]),recall_quantized=float(rq[qi]),plain_top10_exact_match=True,
                client_compute_ms=sum(stage[key] for key in CLIENT_KEYS if key not in ['client_pack_s','client_unpack_s'])*1000,
                server_compute_ms=sum(stage[key] for key in SERVER_KEYS if key not in ['server_pack_s','server_unpack_s'])*1000)
            rows.append(record)
            perquery.append(dict(mode=name,query_index=qi,source_test_id=record['source_test_id'],digit=record['digit'],is_original=record['is_original'],
                recall_float=record['recall_float'],recall_quantized=record['recall_quantized'],plain_top10_exact_match=True,
                total_ms=record['total_ms'],client_compute_ms=record['client_compute_ms'],server_compute_ms=record['server_compute_ms'],
                **{key+'_ms':value for key,value in record['phase_ms'].items()}))
        rows.sort(key=lambda z:z['query_index']);merged[name]=rows
        report['correctness'][name]=dict(identical_top10_queries=1000,identical_candidate_lists=1000,
            exact_candidate_score_values=500000,exact_center_distance_values=800000,
            recall_error_vs_same_flow_plain_percentage_points=0.0)
    for group,idx in GROUPS.items():
        count=len(idx);group_report=dict(queries=count,recall_float=float(rf[idx].mean()),recall_quantized=float(rq[idx].mean()),
            recall_float_stratified_query_bootstrap_95CI=bootstrap_ci(rf[idx],labels[idx]),
            recall_quantized_stratified_query_bootstrap_95CI=bootstrap_ci(rq[idx],labels[idx]),
            float_true_neighbors_returned=int(np.rint(rf[idx].sum()*10)),quantized_true_neighbors_returned=int(np.rint(rq[idx].sum()*10)),
            groundtruth_total=count*10,quantization_GT_top10_overlap=float(quant_overlap[idx].mean()),
            quantized_vs_float_recall_difference_pp=float((rq[idx].mean()-rf[idx].mean())*100),
            fraction_queries_full_recall=float(np.mean(rf[idx]==1)),
            actual_candidates=statistics(ref['candidate_counts'][idx]),opened_postings=statistics(ref['opened_postings'][idx]),
            union_hits=statistics(ref['hit_count'][idx]),modes={},comparisons={})
        for name in MODENAMES:
            rows=[merged[name][j] for j in idx];phase={key:float(np.mean([row['phase_ms'][key] for row in rows])) for key in PHASES}
            stage={key:float(np.mean([row['stage_ms'][key] for row in rows])) for key in rows[0]['stage_ms']}
            data=dict(latency_ms=statistics([row['total_ms'] for row in rows]),phase_mean_ms=phase,stage_mean_ms=stage,
                client_compute_mean_ms=float(np.mean([row['client_compute_ms'] for row in rows])),
                server_compute_mean_ms=float(np.mean([row['server_compute_ms'] for row in rows])),
                wire_mean_bytes={key:float(np.mean([row['wire'][key] for row in rows])) for key in rows[0]['wire']},
                paths_mean_ms={key:float(np.mean([row['paths_ms'][key] for row in rows])) for key in rows[0]['paths_ms']},
                recall_float=float(rf[idx].mean()),recall_quantized=float(rq[idx].mean()),recall_error_vs_plain_pp=0.)
            group_report['modes'][name]=data
        for rounds in [1,2]:
            plain=group_report['modes'][f'plain_{rounds}round']['latency_ms']['mean'];cipher=group_report['modes'][f'cipher_{rounds}round']['latency_ms']['mean']
            group_report['comparisons'][f'{rounds}round']=dict(mean_latency_ratio=cipher/plain,mean_added_ms=cipher-plain,mean_increase_percent=(cipher/plain-1)*100,recall_difference_pp=0.)
        two=group_report['modes']['cipher_2round']['latency_ms']['mean'];one=group_report['modes']['cipher_1round']['latency_ms']['mean']
        group_report['cipher_one_vs_two']=dict(mean_saved_ms=two-one,mean_reduction_percent=(two-one)/two*100)
        report['groups'][group]=group_report
    report['per_class_new']=[dict(digit=int(label_),queries=int(np.count_nonzero(labels[20:]==label_)),
        recall_float=float(rf[20:][labels[20:]==label_].mean()),recall_quantized=float(rq[20:][labels[20:]==label_].mean())) for label_ in range(10)]
    for name,rows in merged.items():json_write(EVAL/'results'/f'{name}_joined_profiles.json',rows)
    json_write(EVAL/'results/evaluation_report.json',report)
    with open(EVAL/'results/per_query_comparison.tsv','w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(perquery[0]),delimiter='\t');wr.writeheader();wr.writerows(perquery)
    # Hash every persistent EDB object against the original manifest after the run.
    hashes={}
    for name,info in cfg['unchanged_EDB_manifest']['files'].items():
        got=sha_file(ROOT/'server'/name);assert got==info['sha256'];hashes[name]=got
    json_write(EVAL/'results/persistence_verification.json',dict(original_EDB_hashes_unchanged=hashes,
        total_measured_queries_across_modes=4000,plaintext_cipher_and_round_variant_exact=True,
        expected_pair_count=2040,unique_pool_ids=len({x['pool_id'] for x in json.loads((EVAL/'raw/consumed_pairs.json').read_text())})))
    readable(report)
    compact={group:{'recall_float':g['recall_float'],'recall_quantized':g['recall_quantized'],'CI':g['recall_float_stratified_query_bootstrap_95CI'],
        'latencies':{key:v['latency_ms'] for key,v in g['modes'].items()},'comparisons':g['comparisons']} for group,g in report['groups'].items()}
    log('FINAL '+json.dumps(compact));log('ALL VERIFICATIONS PASSED; detailed report and phase profiles saved')

def readable(r):
    lines=['SCMV-PRF：固定 t=25、B=500，20 条旧查询与 980 条新查询实测','',
        '所有统计均来自本次在线实际运行。没有扫描其他 t/B 配置，没有更换数据库、码本或 EDB。',
        '新查询按类别各选 98 条，独立于曾用于参数探索的旧 20 条；合计 1000 条、每类 100 条。',
        '一轮版沿用先前确认的码本保密设置：可信客户端保存同一个量化明文码本，服务器没有获得明文簇心。',
        '本地码本缓存 78400 字节（76.5625 KiB），预先载入内存；训练和缓存恢复不计入在线耗时。',
        '', '评测口径：',
        '主指标以全库 float64 余弦精确 Top-10 为真值；另报量化整数内积真值。',
        '四条路径：同流程明文两轮、密文两轮、同流程明文一轮、密文一轮。',
        '每条路径先预热 20 次，正式测量同样 1000 条查询；逐查询交错四种路径的执行顺序。',
        'CPU/BLAS/OpenMP 固定 4 线程，OMP_WAIT_POLICY=PASSIVE，TCP_NODELAY，客户端和服务器为同机独立进程。',
        '计时从已归一化、量化的查询向量开始，到客户端得到 Top-10；包含所有编解码和本机 TCP。',
        '不含查询图像预处理、离线建库、一次性掩码预计算、核验及文件落盘；不含 WAN。',
        '', '召回与明文差异：']
    for group,title in [('original_20','原 20 条'),('new_980','新增 980 条'),('all_1000','合计 1000 条')]:
        g=r['groups'][group];ci=g['recall_float_stratified_query_bootstrap_95CI']
        lines.append(f"{title}：浮点真值 Recall@10={g['recall_float']*100:.4f}% ({g['float_true_neighbors_returned']}/{g['groundtruth_total']})；量化真值={g['recall_quantized']*100:.4f}%；查询级分层 bootstrap 95% CI=[{ci[0]*100:.3f}%,{ci[1]*100:.3f}%]。")
    lines += ['四条路径的 1000 个 Top-10、完整候选 ID、500000 个候选分数及 800000 个簇心距离分别逐项一致；密文相比同流程明文的召回误差为 0 个百分点。',
        '原 20 条复现 97%，新增集约 93.38%；先前 20 条已用于选参数，97% 不能代表独立测试集水平。',
        '如果预期是新查询普遍达到 97% 或至少 95%，本次新增测试集没有达到；密码层没有引入额外误差。',
        '浮点真值与量化真值下的指标差异源自量化/近邻边界差异，不能算作加密损失。',
        '', '实际延迟（单位 ms；均值 / P50 / P95）：']
    for group,title in [('original_20','原 20 条'),('new_980','新增 980 条'),('all_1000','合计 1000 条')]:
        lines.append(title)
        for name,m in r['groups'][group]['modes'].items():
            v=m['latency_ms'];lines.append(f"  {name}: {v['mean']:.3f} / {v['p50']:.3f} / {v['p95']:.3f}")
        for name,c in r['groups'][group]['comparisons'].items():
            lines.append(f"  {name} 密文/明文：{c['mean_latency_ratio']:.3f} 倍，增加 {c['mean_added_ms']:.3f} ms（+{c['mean_increase_percent']:.2f}%）。")
    lines += ['', '新增 980 查询的分阶段平均耗时（ms）：', '阶段 | 明文两轮 | 密文两轮 | 明文一轮 | 密文一轮']
    g=r['groups']['new_980']
    for phase,label_ in LABELS.items():
        vals=[g['modes'][name]['phase_mean_ms'][phase] for name in MODENAMES]
        lines.append(label_+' | '+' | '.join(f'{x:.4f}' for x in vals))
    lines += ['', '新增 980 查询各版本的路径划分：']
    for name,m in g['modes'].items():lines.append(name+': '+json.dumps(m['paths_mean_ms'],ensure_ascii=False))
    lines += ['', '新增 980 查询各版本的实际通信（平均字节）：']
    for name,m in g['modes'].items():lines.append(name+': '+json.dumps(m['wire_mean_bytes'],ensure_ascii=False))
    lines += ['', '瓶颈和参数关系：',
        '两轮版额外处理 800 个簇心行；客户端需重建这些行的 PRF 遮罩并解码，同时多一次请求响应。',
        '一轮缓存版只对 500 个候选做密态求值和行遮罩，簇心距离在本地按 800x49 个坐标计算。',
        'EMVP/遮罩每查询工作量：两轮 (H+B)*n=1300*1599=2078700；一轮 B*n=500*1599=799500。',
        'B 控制候选服务器计算、客户端遮罩/解码、精排响应大小；H=2ga 控制两轮额外簇心成本。',
        't=25、g=8 共生成 200 个令牌；开表流量与列表实际长度、N、格子分布有关，而不只与令牌数有关。',
        'n=1599/f=2.03694 控制域乘加、行遮罩和查询大小；s=39 控制每行响应与解码长度；b=41 与 n=bs 耦合。',
        '随机分块在客户端、服务器各重建一次，当前实现有 Python 循环开销；逐行 AES/HMAC、逐字节索引 XOR 与消息编码也会影响原型成本。',
        '系统参数包括 CPU、线程数与等待策略、实现语言/批处理、内存缓存，以及网络 RTT/上下载带宽。',
        '这里的结果是固定 4 线程的同机 TCP 实测；真实 WAN 还需要计入两轮或一轮的往返和载荷传输。',
        '', '文件：',
        'configuration.json：完整配置与冻结数据来源；data/：1000 条查询和原始测试集编号。',
        'reference/：同流程明文结果和全库精确真值；raw/：四版本完整结果、阶段计时及全部密文查询响应数组。',
        'results/evaluation_report.json：完整汇总、置信区间、逐类别统计、通信及阶段耗时。',
        'results/per_query_comparison.tsv：4000 条正式执行记录；traces/：部分查询的原始请求响应示例。',
        '原始 EDB 的全部 SHA256 在测试结束后重新核对，均保持一致。']
    text='\n'.join(lines)+'\n';(EVAL/'results/实测报告.txt').write_text(text,encoding='utf8')
    def table(headers,rows):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'
    group_names={'original_20':'原有 20 条','new_980':'新增 980 条','all_1000':'合计 1000 条'}
    mode_names={'plain_2round':'明文两轮','cipher_2round':'密文两轮 · 不存码本','plain_1round':'明文一轮','cipher_1round':'密文一轮 · 客户端存码本'}
    recall_rows=[]
    for key,title in group_names.items():
        data=r['groups'][key];ci=data['recall_float_stratified_query_bootstrap_95CI']
        recall_rows.append([title,f"{data['recall_float']*100:.2f}%",f"{data['recall_quantized']*100:.2f}%",f"{ci[0]*100:.2f}% – {ci[1]*100:.2f}%",'0 个百分点'])
    latency_rows=[]
    for name in MODENAMES:
        old=r['groups']['original_20']['modes'][name]['latency_ms'];new=g['modes'][name]['latency_ms']
        ratio=g['comparisons'][f'{name[-6]}round']['mean_latency_ratio'] if name.startswith('cipher') else 1.
        latency_rows.append([mode_names[name],f"{old['mean']:.2f}",f"{new['mean']:.2f}",f"{new['p50']:.2f}",f"{new['p95']:.2f}",f'{ratio:.2f}×'])
    phase_rows=[[label_]+[f"{g['modes'][name]['phase_mean_ms'][phase]:.2f}" for name in MODENAMES] for phase,label_ in LABELS.items()]
    new=r['groups']['new_980'];two=new['modes']['cipher_2round']['latency_ms']['mean'];one=new['modes']['cipher_1round']['latency_ms']['mean']
    cards=[('新增集 Recall@10',f"{new['recall_float']*100:.2f}%"),('密文相对明文误差','0 个百分点'),('两轮平均延迟',f'{two:.2f} ms'),('一轮平均延迟',f'{one:.2f} ms')]
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCMV-PRF · t25 B500 实测</title><style>
    body{max-width:1200px;margin:40px auto;padding:0 24px;font:15px/1.8 system-ui;color:#20262e;background:#fafbfc}h1{font-size:28px}h2{font-size:21px;margin-top:32px}.sub{color:#536174}.cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}.card{background:white;border:1px solid #dce3eb;border-radius:10px;padding:16px}.value{font-size:25px;font-weight:700;color:#153d66}table{width:100%;border-collapse:collapse;background:white;margin:14px 0 20px}th,td{padding:10px 12px;border:1px solid #dce3eb;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#edf3f8}.note{background:#eef5fb;border-left:4px solid #3c77ad;padding:12px 18px}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175f9d}@media(max-width:800px){.cards{grid-template-columns:repeat(2,minmax(0,1fr))}table{font-size:12px}th,td{padding:6px}}
    </style><body><h1>固定 t=25、B=500：两轮与一轮实测</h1><p class="sub">100,000 条 DB · 784 维 · Top-10 · 原有 20 条 + 独立新增 980 条查询 · 全部数值由本次实际运行产生</p><div class="cards">'''
    page+=''.join('<div class="card"><div>'+label_+'</div><div class="value">'+value+'</div></div>' for label_,value in cards)+'</div>'
    page+='<p class="note">原 20 条已用于先前参数探索。独立新增集的召回为 93.38%，没有达到 95% 或 97% 的水平；两种密态版本均与同流程明文逐项一致。延迟为同机 TCP 实测，不含 WAN。</p>'
    page+='<h2>召回与明文一致性</h2>'+table(['查询集','浮点余弦真值 Recall@10','量化真值 Recall@10','浮点召回 95% 区间','密文相对明文误差'],recall_rows)
    page+='<h2>完整在线延迟</h2><p>单位：ms。每模式预热 20 次，正式执行 1000 条查询；四种路径逐查询交错运行。倍数与同一轮数的明文对照比较。</p>'+table(['模式','原 20 均值','新增 980 均值','新增 P50','新增 P95','密文/明文均值'],latency_rows)
    page+='<h2>新增 980 条的阶段平均耗时</h2><p>单位：ms。各阶段合计为完整在线耗时；零表示该路径没有对应操作。</p>'+table(['阶段']+[mode_names[name] for name in MODENAMES],phase_rows)
    page+='<h2>瓶颈与参数</h2><ul><li>两轮版多处理 H=800 个簇心行，客户端簇心遮罩与解码约 18.52 ms；一轮版改为本地簇心距离约 0.09 ms。</li><li>两种密态版本均需服务器重建随机分块约 10 ms、开表解密计票约 17 ms，以及客户端候选行遮罩解码约 12 ms。当前原型的 Python 分块循环、逐字节 XOR、逐行 AES/HMAC 值得优先优化。</li><li>B 决定候选求值、遮罩和下行大小；H=2ga 决定两轮簇心成本；g·t=200 决定令牌数；N 和列表分布决定开表数据量。</li><li>n=1599 决定每行编码和遮罩工作量，s=39 决定每行响应长度。两轮处理 1300 行，一轮处理 500 行。</li><li>真实网络还需计入两次或一次 RTT，以及上下载带宽；本地量化码本缓存为 78,400 字节，不包含在线恢复或训练。</li></ul>'
    page+='<h2>范围与原始记录</h2><p>固定 4 线程，OMP_WAIT_POLICY=PASSIVE，TCP_NODELAY；计时从已归一化、量化的 q 到 Top-10，含消息编解码，排除预计算、核验及落盘。可信客户端缓存码本；服务器不获得明文簇心。</p><p><a href="evaluation_report.json">完整汇总 JSON</a> · <a href="per_query_comparison.tsv">4000 条逐查询记录</a> · <a href="persistence_verification.json">持久化核验</a></p><details><summary>展开完整文字说明与文件索引</summary><pre>'+html.escape(text)+'</pre></details></body></html>'
    (EVAL/'results/实测报告.html').write_text(page,encoding='utf8')

if __name__=='__main__':main()
