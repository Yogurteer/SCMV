"""Post-run verification. Full plaintext oracles never feed the online protocol."""
import csv,io,html,time
from common import *
from build import make_p_centers

def ref_mv(a,v):
    """Independent NumPy Mersenne reduction; every product folded before sum."""
    z=np.asarray(a,dtype=np.uint64)*np.asarray(v,dtype=np.uint64)[None,:]
    z=(z&np.uint64(P))+(z>>np.uint64(31))
    return (z.sum(axis=1,dtype=np.uint64)%np.uint64(P)).astype(np.uint32)

def check_index(msk,cells):
    f=np.load(ROOT/'server/Tab.npz');tab={x.tobytes():y.tobytes() for x,y in zip(f['labels'],f['encrypted_headers'])}
    buf=(ROOT/'server/buf.bin').read_bytes();segments=[];total=0
    for u in range(8):
        counts=np.zeros(100000,dtype=np.uint8)
        for cell in range(2500):
            tok=token(msk,u,cell);pos,size=struct.unpack('<QQ',xor(tab[label(tok)],pad(tok,16,b'header')))
            assert pos+size<=len(buf) and size%4==0
            ids=np.frombuffer(xor(buf[pos:pos+size],pad(tok,size,b'body')),dtype='<u4')
            assert np.all(ids<100000)
            assert len(ids)<2 or np.all(ids[1:]>ids[:-1])
            assert np.all(cells[ids,u]==cell)
            counts[ids]+=1;total+=len(ids)
            if size:segments.append((pos,pos+size))
        assert np.all(counts==1)
    segments.sort();assert segments[0][0]==0 and segments[-1][1]==len(buf)
    assert all(a[1]==b[0] for a,b in zip(segments,segments[1:]))
    assert total==800000
    return {'tables_verified':20000,'postings_verified':total,'one_id_per_segment':True,'buffer_has_no_gaps_or_overlaps':True}

def main():
    start=time.perf_counter();native=Native();msk=(ROOT/'client/master.key').read_bytes()
    dbq=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');db=np.load(ROOT/'inputs/db.npy',mmap_mode='r')
    qbar=np.load(ROOT/'inputs/q_quantized.npy');q=np.load(ROOT/'inputs/q.npy');qp=np.load(ROOT/'inputs/q_provenance.npz')
    cbar=np.load(ROOT/'audit/private_codebook.npz')['quantized'];cells=np.load(ROOT/'audit/private_db_cells.npy')
    keys=np.load(ROOT/'audit/private_random_codes.npz');dp=keys['D'][:,785:];w=keys['W'];C=keys['C'];D=keys['D']
    assert np.all(modmm(D,C.T)==0)
    # Also check selected orthogonality entries using Python arbitrary precision.
    for i,j in [(0,0),(784,784),(31,472),(527,108)]:
        assert sum(int(x)*int(y) for x,y in zip(D[i],C[j]))%P==0
    assert np.array_equal(assignments(dbq,cbar),cells)
    index_report=check_index(msk,cells);log('all 20,000 index tables and 800,000 postings verified')
    # Float64 is exact for this integer product: sums of absolute products <2^52.
    assert 784*int(np.max(np.abs(dbq))) *int(np.max(np.abs(qbar)))<2**52
    qscore=np.rint(dbq.astype(np.float64)@qbar.astype(np.float64).T).astype(np.int64)
    fscore=db@q.T;allids=np.arange(100000,dtype=np.uint32)
    gtq=np.stack([topk(allids,qscore[:,j]) for j in range(20)])
    gtf=np.stack([topk(allids,fscore[:,j]) for j in range(20)])
    np.savez(ROOT/'results/full_scan_ground_truth.npz',quantized_top10_ids=gtq,float_cosine_top10_ids=gtf,
        quantized_top10_scores=np.stack([qscore[gtq[j],j] for j in range(20)]),
        float_top10_scores=np.stack([fscore[gtf[j],j] for j in range(20)]))
    phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r');online=json.loads((ROOT/'results/online_run.json').read_text())
    records=[];max_gamma=0;max_score=0;center_values=0;candidate_values=0;payloads=[];qhat_hashes=[];seed_hashes=[]
    for rec in online['queries']:
        qi=rec['query_index'];d=ROOT/'results'/f'q{qi:03d}';got=np.load(d/'decoded.npz')
        m1,a1=unpack((d/'req1.npz').read_bytes());mr1,ar1=unpack((d/'res1.npz').read_bytes())
        m2,a2=unpack((d/'req2.npz').read_bytes());mr2,ar2=unpack((d/'res2.npz').read_bytes())
        assert m1['sid']==m2['sid']==mr1['sid']==mr2['sid']==rec['sid']
        assert set(a1)=={'qhat','partition_seed'} and set(a2)=={'tokens'}
        seed=a1['partition_seed'].tobytes();idx=partition(seed);alpha=alphas(msk,rec['sid'])
        r,cc=precompute_pair(msk,dp,w,rec['pool_id'],native)
        # Independent C^T r formula agrees with the optimized precompute path.
        assert np.array_equal(ref_mv(C.T,r),cc)
        qt,qhat=assemble(qbar[qi],cc,alpha,idx);assert np.array_equal(qhat,a1['qhat'])
        v=np.r_[qbar[qi].astype(np.int64),1]
        assert np.array_equal(ref_mv(D,qt),v.astype(np.uint32)%P)
        ids=ar2['candidate_ids'];rows=np.r_[np.arange(800,dtype=np.int64),ids.astype(np.int64)+800]
        y=np.concatenate([ar1['Yctr'],ar2['Ydata']]);inv=np.array([pow(int(a),P-2,P) for a in alpha],dtype=np.uint32)
        rho=ref_mv(mask_rows(msk,rows),qt)
        decoded=centered((ref_mv(y,inv).astype(np.int64)-rho.astype(np.int64))%P)
        assert np.array_equal(decoded[:800],got['gamma']) and np.array_equal(decoded[800:],got['candidate_scores'])
        # Direct Python integer server dot products in every block for 3 rows/query.
        for location in [0,799,len(rows)-1]:
            row=phat[rows[location]]
            reference=np.array([sum(int(row[c])*int(qhat[c]) for c in block)%P for block in idx],dtype=np.uint32)
            assert np.array_equal(reference,y[location])
        pctr=make_p_centers(cbar);expected_gamma=pctr@v
        expected_dist=plain_ctr_dist(qbar[qi],cbar)
        assert np.array_equal(got['gamma'],expected_gamma)
        assert np.array_equal(got['center_distances'],expected_dist)
        probes=probes_from_dist(expected_dist);assert np.array_equal(probes,got['probe_cells'])
        for u in range(8):
            expected_tokens={token(msk,u,int(cell)) for cell in probes[u]}
            assert expected_tokens=={x.tobytes() for x in a2['tokens'][u]}
        votes=np.zeros(100000,dtype=np.uint16)
        for u in range(8):votes+=np.isin(cells[:,u],probes[u]).astype(np.uint16)
        plain_ids=choose_candidates(votes);view=np.load(ROOT/'server'/f"view_{rec['sid']}.npz")
        assert np.array_equal(votes,view['votes']) and np.array_equal(ids,plain_ids)
        want=qscore[ids,qi]
        assert np.array_equal(want,got['candidate_scores'])
        # Direct arbitrary-precision reference for all 300 candidate plaintext dots.
        for ii,score in zip(ids,want):
            assert sum(int(x)*int(z) for x,z in zip(dbq[ii],qbar[qi]))==int(score)
        plain_top=topk(plain_ids,qscore[plain_ids,qi]);result=got['top10_ids']
        assert np.array_equal(result,plain_top)
        max_gamma=max(max_gamma,int(np.max(np.abs(expected_gamma))));max_score=max(max_score,int(np.max(np.abs(want))))
        center_values+=800;candidate_values+=len(ids)
        rq=len(set(result.tolist())&set(gtq[qi].tolist()))/10
        rf=len(set(result.tolist())&set(gtf[qi].tolist()))/10
        quant_overlap=len(set(gtq[qi].tolist())&set(gtf[qi].tolist()))/10
        item=dict(query_index=qi,label=int(qp['label'][qi]),source_test_id=int(qp['source_test_id'][qi]),
            protocol_plain_top10_equal=True,center_distance_exact=True,candidate_scores_exact=True,
            recall10_quantized=rq,recall10_float=rf,quantization_top10_overlap=quant_overlap,
            full_quantized_order_equal=bool(np.array_equal(result,gtq[qi])),
            full_float_order_equal=bool(np.array_equal(result,gtf[qi])),
            result_top10_ids=result.tolist(),full_quantized_top10_ids=gtq[qi].tolist(),full_float_top10_ids=gtf[qi].tolist(),
            missed_quantized_ids=sorted(set(gtq[qi].tolist())-set(result.tolist())),
            candidate_count=len(ids),hit_count=rec['hit_count'],opened_postings=rec['opened_postings'],
            online_loopback_ms=rec['online_loopback_s']*1000)
        records.append(item);payloads.append(rec['wire_payload_bytes'])
        qhat_hashes.append(hashlib.sha256(qhat.tobytes()).hexdigest());seed_hashes.append(seed.hex())
        json_write(d/'verification.json',item)
        log(f'verified q{qi:03d}: exact protocol match; recall@10={rq:.1f}, float recall={rf:.1f}')
    ledger=[json.loads(line) for line in (ROOT/'client/consumed_pairs.jsonl').read_text().splitlines()]
    assert len(ledger)==20 and len({v['pool_id'] for v in ledger})==20
    assert len(set(qhat_hashes))==20 and len(set(seed_hashes))==20
    assert not list((ROOT/'client/pool_unused').glob('*.npz'))
    online_ms=np.array([z['online_loopback_s']*1000 for z in online['queries']])
    module_keys=['query_encode_s','server_center_eval_s','center_decode_probe_s','token_generation_s','server_open_vote_s','server_candidate_eval_s','candidate_decode_topk_s']
    report=dict(status='PASS',N=100000,d=784,queries=20,topk=10,center_values_verified=center_values,
        candidate_values_verified=candidate_values,protocol_plain_identical_queries=20,
        full_quantized_top10_exact_queries=sum(z['full_quantized_order_equal'] for z in records),
        recall10_quantized_mean=float(np.mean([z['recall10_quantized'] for z in records])),
        recall10_quantized_min=float(np.min([z['recall10_quantized'] for z in records])),
        recall10_float_mean=float(np.mean([z['recall10_float'] for z in records])),
        quantization_top10_overlap_mean=float(np.mean([z['quantization_top10_overlap'] for z in records])),
        quantized_vs_float_full_order_equal_queries=sum(np.array_equal(gtq[j],gtf[j]) for j in range(20)),
        max_abs_center_gamma=max_gamma,max_abs_candidate_score=max_score,centered_limit=P//2,
        index=index_report,one_time_pairs_consumed=20,pool_entries_remaining=0,unique_qhat_count=len(set(qhat_hashes)),
        online_loopback_ms={'mean':float(online_ms.mean()),'p50':float(np.percentile(online_ms,50)),'p95':float(np.percentile(online_ms,95))},
        module_mean_ms={key:float(np.mean([z[key] for z in online['queries']])*1000) for key in module_keys},
        average_payload_bytes={key:float(np.mean([z[key] for z in payloads])) for key in payloads[0]},
        timing_scope=online['queries'][0]['timing_scope'],verification_seconds=time.perf_counter()-start,per_query=records)
    # Convert NumPy scalar counts to builtin ints before serialization.
    report['quantized_vs_float_full_order_equal_queries']=int(report['quantized_vs_float_full_order_equal_queries'])
    json_write(ROOT/'results/verification_report.json',report)
    with open(ROOT/'results/per_query_comparison.tsv','w',encoding='utf8',newline='') as f:
        columns=['query_index','label','source_test_id','protocol_plain_top10_equal','recall10_quantized','recall10_float','quantization_top10_overlap','candidate_count','hit_count','online_loopback_ms']
        writer=csv.DictWriter(f,fieldnames=columns,delimiter='\t',extrasaction='ignore');writer.writeheader();writer.writerows(records)
    write_readable(report,online)
    log('FINAL '+json.dumps({k:v for k,v in report.items() if k!='per_query'}))

def write_readable(report,online):
    offline=json.loads((ROOT/'results/offline_build.json').read_text());data=json.loads((ROOT/'results/data_preparation.json').read_text())
    qi=0;folder=ROOT/'results/q000';dec=np.load(folder/'decoded.npz');q=np.load(ROOT/'inputs/q.npy')[0];qb=np.load(ROOT/'inputs/q_quantized.npy')[0]
    _,a1=unpack((folder/'req1.npz').read_bytes());_,r1=unpack((folder/'res1.npz').read_bytes());_,r2=unpack((folder/'res2.npz').read_bytes())
    cb=np.load(ROOT/'audit/private_codebook.npz')['quantized'];prov=np.load(ROOT/'inputs/db_provenance.npz')
    # One centre demonstrates the distance algebra with actual measured integers.
    u=j=r=0;center=cb[u,j,r].astype(np.int64);qh=qb[:49].astype(np.int64)
    example={'query_index':0,'digit_label':report['per_query'][0]['label'],'q_vector':q.tolist(),'q_quantized':qb.tolist(),
        'encrypted_qhat':a1['qhat'].tolist(),'public_partition_seed_hex':a1['partition_seed'].tobytes().hex(),
        'center_example':{'center_row':0,'private_center_quantized':center.tolist(),
            'two_dot':int(2*center@qh),'center_norm2':int(center@center),'query_half_norm2':int(qh@qh),
            'decoded_gamma':int(dec['gamma'][0]),'decoded_squared_distance':int(dec['center_distances'][0]),
            'server_response_39_blocks':r1['Yctr'][0].tolist()},
        'probe_cells_all_segments':dec['probe_cells'].tolist(),
        'candidate_ids':dec['candidate_ids'].tolist(),'candidate_scores':dec['candidate_scores'].tolist(),
        'first_candidate_response_39_blocks':r2['Ydata'][0].tolist(),
        'top10_ids':dec['top10_ids'].tolist(),'full_scan_quantized_top10_ids':report['per_query'][0]['full_quantized_top10_ids'],
        'top10_source_records':[{'id':int(ii),'source_train_id':int(prov['source_train_id'][ii]),'label':int(prov['label'][ii]),
            'rotation_deg':int(prov['angle_deg'][ii]),'dx':int(prov['dx'][ii]),'dy':int(prov['dy'][ii])} for ii in dec['top10_ids']]}
    json_write(ROOT/'results/q000_walkthrough_private.json',example)
    r=report;mean=r['recall10_quantized_mean'];tim=r['online_loopback_ms'];m=offline['manifest']
    lines=['SCMV-PRF v1.1 / MNIST 最小完整实例 — 实测结果',
        '',f"服务器目录：{ROOT}",'全部结果由本次运行产生，未复用方案文档的历史实验数字。',
        '',f"输入：N=100000，d=784，20 个查询（每类 2 个），Top-10。",
        '数据：50,000 张原图 + 50,000 张轻微旋转/平移图；量化后 100,000 条唯一向量。',
        '码本训练：独立 10,000 张原图，与 DB 来源隔离；查询取自测试集。',
        '预处理：固定公开像素置换、L2 归一化、Delta=8192、ties-to-even 量化。',
        '参数：g=8，h=49，a=50，H=800，t=75，B=300，p=2147483647。',
        '编码：ell=kappa=785，b=41，s=39，n=1599。',
        '',f"协议数值正确性：PASS；{r['center_values_verified']} 个簇心距离、{r['candidate_values_verified']} 个候选分数逐项完全一致。",
        '20/20 查询的探测格子、票数、候选 ID、候选次序及最终 Top-10 与明文同流程完全一致。',
        'DC^T 完整 785x785 矩阵为零；码本重建逐比特相同；全部 20,000 张索引表、800,000 条 ID 记录通过验证。',
        f"全库量化精确 Top-10：平均 Recall@10={mean:.4f}；最低={r['recall10_quantized_min']:.4f}；完全相同查询数={r['full_quantized_top10_exact_queries']}/20。",
        f"全库浮点余弦 Top-10：平均 Recall@10={r['recall10_float_mean']:.4f}。",
        f"量化全库 Top-10 与浮点全库 Top-10 的平均集合重合率={r['quantization_top10_overlap_mean']:.4f}。",
        '上述召回率用于描述粗筛效果，与密文解码的精确性分开验收。',
        f"最大绝对簇心分数={r['max_abs_center_gamma']}；候选内积={r['max_abs_candidate_score']}；中心化上限={r['centered_limit']}，未发生环绕。",
        '',f"密文矩阵：{m['files']['Phat.npy']['bytes']:,} 字节（含 NPY 文件头）；索引缓冲区：{m['buf_bytes']:,} 字节。",
        f"离线建库总耗时（含重复训练核验、编码和文件摘要）：{offline['total_seconds']:.3f} 秒。",
        f"在线本机 TCP：均值={tim['mean']:.3f} ms，P50={tim['p50']:.3f} ms，P95={tim['p95']:.3f} ms。",
        '在线耗时含序列化、本机 TCP、客户端与服务器计算；不含 WAN、文件落盘、核验、码本训练与一次性掩码预计算。',
        '服务器使用独立进程，拥有者/客户端/服务器在同一 SSH 账户中模拟，不将其当作操作系统隔离或密码安全认证。',
        '本次只运行一组参数，不调参筛选结果；该编码参数未获具体 128 位安全认证。',
        '', '输出位置：',
        'inputs/：原始 MNIST、DB、q、量化向量、原始图片与来源变换记录。',
        'public/：公共训练语料、像素置换、参数与码本训练配置，不包含簇心坐标。',
        'server/：Phat.npy、Tab.npz、buf.bin、EDB_manifest.json 与允许的服务器视图。',
        'client/：私密主密钥、一次性掩码消费记录；20 个预计算条目已用完并移除。',
        'audit/：仅供实验核验的私有码本、码矩阵和 DB 格子；不是上传的 EDB。',
        'results/q000...q019/：每查询 req1/res1/req2/res2 的原始消息、解码结果、对比记录。',
        'results/q000_walkthrough_private.json：第 1 个查询的实际数值逐步示例（包含私密核验信息）。',
        'results/full_scan_ground_truth.npz：全库量化与浮点精确 Top-10。',
        'results/verification_report.json、per_query_comparison.tsv：完整核验与逐查询对照。',
        '', '第一条查询实际数值：',
        f"测试集 ID={r['per_query'][0]['source_test_id']}，数字={r['per_query'][0]['label']}。",
        f"第 0 个簇心：2<omega,q>={example['center_example']['two_dot']}，||omega||²={example['center_example']['center_norm2']}。",
        f"解码 gamma={example['center_example']['decoded_gamma']}；平方距离={example['center_example']['decoded_squared_distance']}。",
        f"协议 Top-10={example['top10_ids']}",f"全库精确 Top-10={example['full_scan_quantized_top10_ids']}",
        '', '逐查询结果：query / digit / recall@10(quantized) / recall@10(float) / exact protocol match']
    lines += [f"{z['query_index']:02d} / {z['label']} / {z['recall10_quantized']:.1f} / {z['recall10_float']:.1f} / PASS" for z in r['per_query']]
    text='\n'.join(lines)+'\n';(ROOT/'results/实例说明与结果.txt').write_text(text,encoding='utf8')
    body=html.escape(text)
    (ROOT/'results/实例说明与结果.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SCMV-PRF MNIST 实例结果</title><style>body{max-width:1050px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;background:#fafafa;color:#20262e}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#175f9d}</style><body><pre>'+body+'</pre></body></html>',encoding='utf8')

if __name__=='__main__':main()
