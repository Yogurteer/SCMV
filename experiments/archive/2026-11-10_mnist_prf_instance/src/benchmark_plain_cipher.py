"""Same data, codebook, candidates, 4 threads and TCP framing for plain/cipher.
All new encrypted evaluations use disjoint, logged one-time pool IDs >=100000.
No original result, EDB, or original consumption ledger is modified.
"""
import argparse,socket,subprocess,sys,time
from common import *

OUT=ROOT/'analysis_suco_emvp'

def plain_index():
    cells=np.load(ROOT/'audit/private_db_cells.npy');tables=[]
    for u in range(8):
        order=np.argsort(cells[:,u],kind='stable');counts=np.bincount(cells[:,u],minlength=2500);st=np.r_[0,np.cumsum(counts)]
        tables.append([order[st[j]:st[j+1]].astype(np.uint32) for j in range(2500)])
    return tables

def server(mode,ready):
    native=Native();sessions={}
    if mode=='cipher':
        phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r');a=np.load(ROOT/'server/Tab.npz')
        tab={x.tobytes():y.tobytes() for x,y in zip(a['labels'],a['encrypted_headers'])};buf=(ROOT/'server/buf.bin').read_bytes()
    else:
        db=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');cbar=np.load(ROOT/'audit/private_codebook.npz')['quantized'];tables=plain_index()
    sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(1);json_write(ready,{'port':sock.getsockname()[1]})
    conn,_=sock.accept();conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    while True:
        meta,a=unpack(receive(conn));kind=meta['kind']
        if kind=='stop':send(conn,pack({'kind':'stopped'}));break
        sid=meta['sid'];t=time.perf_counter()
        if kind=='req1':
            if mode=='cipher':
                q=a['qhat'];idx=partition(a['partition_seed'].tobytes());partition_s=time.perf_counter()-t;t=time.perf_counter()
                y=native.blocks(phat,np.arange(800,dtype=np.int64),idx,q);eval_s=time.perf_counter()-t
                sessions[sid]=(q,idx);send(conn,pack({'kind':'res1','partition_s':partition_s,'eval_s':eval_s},Yctr=y))
            else:
                q=a['qbar'];dist=plain_ctr_dist(q,cbar);eval_s=time.perf_counter()-t;sessions[sid]=q
                send(conn,pack({'kind':'res1','eval_s':eval_s},dist=dist))
        else:
            votes=np.zeros(100000,dtype=np.uint16)
            if mode=='cipher':
                q,idx=sessions.pop(sid)
                for u in range(8):
                    for z in a['tokens'][u]:
                        tok=z.tobytes();pos,size=struct.unpack('<QQ',xor(tab[label(tok)],pad(tok,16,b'header')))
                        ids=np.frombuffer(xor(buf[pos:pos+size],pad(tok,size,b'body')),dtype='<u4');votes[ids]+=1
            else:
                q=sessions.pop(sid)
                for u in range(8):
                    for cell in a['probe_cells'][u]:votes[tables[u][int(cell)]]+=1
            ids=choose_candidates(votes);open_s=time.perf_counter()-t;t=time.perf_counter()
            if mode=='cipher':out=native.blocks(phat,ids.astype(np.int64)+800,idx,q)
            else:out=db[ids].astype(np.int64)@q.astype(np.int64)
            eval_s=time.perf_counter()-t;send(conn,pack({'kind':'res2','open_s':open_s,'eval_s':eval_s},ids=ids,values=out))
    conn.close();sock.close();Path(ready).unlink()

def local_plain(qs,expected):
    db=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');cbar=np.load(ROOT/'audit/private_codebook.npz')['quantized'];tables=plain_index()
    rows=[]
    for rep in range(6):
        for qi,q in enumerate(qs):
            t0=time.perf_counter();dist=plain_ctr_dist(q,cbar);probes=probes_from_dist(dist);votes=np.zeros(100000,dtype=np.uint16)
            for u in range(8):
                for cell in probes[u]:votes[tables[u][int(cell)]]+=1
            ids=choose_candidates(votes);scores=db[ids].astype(np.int64)@q.astype(np.int64);result=topk(ids,scores)
            elapsed=time.perf_counter()-t0
            assert np.array_equal(result,expected[qi])
            if rep:rows.append(elapsed*1000)
    return rows

def bench(mode,qs,expected,pairs,msk):
    native=Native();ready=OUT/f'bench_{mode}_ready.json';logfile=open(OUT/f'bench_{mode}_server.log','wb')
    proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--server',mode,'--ready',str(ready)],stdout=logfile,stderr=subprocess.STDOUT)
    for _ in range(400):
        if ready.exists():break
        if proc.poll() is not None:raise RuntimeError('benchmark server failed')
        time.sleep(.025)
    sock=socket.create_connection(('127.0.0.1',json.loads(ready.read_text())['port']),timeout=60)
    sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);records=[]
    for serial in range(120):
        qi=serial%20;q=qs[qi];sid=os.urandom(16).hex();seed=os.urandom(32)
        if mode=='cipher':
            pool_id=100000+serial
            # A separate ledger permanently burns this benchmark namespace.
            with open(OUT/'benchmark_pool_consumed.jsonl','ab') as f:
                f.write(canonical({'pool_id':pool_id,'sid':sid})+b'\n');f.flush();os.fsync(f.fileno())
        t0=time.perf_counter()
        if mode=='cipher':
            alpha=alphas(msk,sid);idx=partition(seed);qt,qhat=assemble(q,pairs[serial],alpha,idx)
            req=pack({'kind':'req1','sid':sid},qhat=qhat,partition_seed=np.frombuffer(seed,dtype=np.uint8))
        else:req=pack({'kind':'req1','sid':sid},qbar=q)
        send(sock,req);m1,a1=unpack(receive(sock))
        if mode=='cipher':dist=ctr_dist_from_gamma(q,decode(msk,np.arange(800),a1['Yctr'],qt,alpha,native))
        else:dist=a1['dist']
        probes=probes_from_dist(dist)
        if mode=='cipher':
            tokens=np.empty((8,75,32),dtype=np.uint8);shuffle=Stream(kdf(msk,'token/shuffle/'+sid))
            for u in range(8):tokens[u]=np.array([np.frombuffer(token(msk,u,int(probes[u,j])),dtype=np.uint8) for j in shuffle.permutation(75)])
            req=pack({'kind':'req2','sid':sid},tokens=tokens)
        else:req=pack({'kind':'req2','sid':sid},probe_cells=probes)
        send(sock,req);m2,a2=unpack(receive(sock));ids=a2['ids']
        scores=decode(msk,ids.astype(np.int64)+800,a2['values'],qt,alpha,native) if mode=='cipher' else a2['values']
        result=topk(ids,scores);elapsed=time.perf_counter()-t0
        assert np.array_equal(result,expected[qi])
        if serial>=20:records.append({'query':qi,'ms':elapsed*1000,'server_center_ms':m1['eval_s']*1000,'server_open_ms':m2['open_s']*1000,'server_candidate_ms':m2['eval_s']*1000})
    send(sock,pack({'kind':'stop'}));receive(sock);sock.close();proc.wait(timeout=20);assert proc.returncode==0;logfile.close()
    return records

def stats(vals):
    return {'mean_ms':float(np.mean(vals)),'p50_ms':float(np.percentile(vals,50)),'p95_ms':float(np.percentile(vals,95))}

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'benchmark_pool_consumed.jsonl').exists():raise RuntimeError('benchmark namespace already consumed; choose a new namespace before repeating')
    qs=np.load(ROOT/'inputs/q_quantized.npy');expected=[np.load(ROOT/'results'/f'q{j:03d}'/'decoded.npz')['top10_ids'] for j in range(20)]
    msk=(ROOT/'client/master.key').read_bytes();native=Native();dp,w,_=sample_codes(msk,native)
    pairs=[precompute_pair(msk,dp,w,100000+i,native)[1] for i in range(120)]
    local=local_plain(qs,expected);plain=bench('plain',qs,expected,pairs,msk);cipher=bench('cipher',qs,expected,pairs,msk)
    pstat=stats([z['ms'] for z in plain]);cstat=stats([z['ms'] for z in cipher]);orig=json.loads((ROOT/'results/verification_report.json').read_text())['online_loopback_ms']
    report={'same_flow_plain_local':stats(local),'same_flow_plain_2round_tcp':pstat,'cipher_2round_tcp':cstat,
        'mean_slowdown_ratio':cstat['mean_ms']/pstat['mean_ms'],'mean_extra_latency_percent':(cstat['mean_ms']/pstat['mean_ms']-1)*100,
        'mean_added_ms':cstat['mean_ms']-pstat['mean_ms'],
        'original_20_query_cipher_run':orig,'original_run_vs_new_plain_mean_ratio':orig['mean']/pstat['mean_ms'],
        'original_run_vs_local_plain_mean_ratio':orig['mean']/float(np.mean(local)),
        'measured_queries_per_mode':100,'warmup_queries_per_mode':20,'fixed_threads':4,'TCP_NODELAY':True,
        'plaintext_and_cipher_top10_equal':True,'recall10_all_modes':.795,
        'precomputed_fresh_pairs':120,'pool_id_range':[100000,100119],
        'baseline_scope':'same fixed-75-cell algorithm, same integer codebook/data/candidates, NumPy/C Python prototype; NOT upstream optimized C++ SuCo',
        'timing_scope':'Two independent-process TCP rounds, includes NPZ serialization and all query/decoding work; excludes offline build, one-time pair precompute, verification, disk trace writes, WAN',
        'plain_records':plain,'cipher_records':cipher}
    json_write(OUT/'latency_comparison.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ['plain_records','cipher_records']},indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--server',choices=['plain','cipher']);ap.add_argument('--ready');args=ap.parse_args()
    if args.server:server(args.server,args.ready)
    else:main()
