"""Four matched online paths, fixed t=25/B=500, fresh one-time pairs only."""
import argparse,subprocess,sys
from eval25_base import *

SERVER_KEYS=['server_unpack_s','server_partition_s','server_center_eval_s','server_header_s',
             'server_body_s','server_vote_s','server_select_s','server_candidate_eval_s','server_pack_s']

def server(mode_name):
    mode,roundtag=mode_name.split('_');rounds=int(roundtag[0]);native=Native();sessions={};records=[]
    if mode=='cipher':
        phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r');tabfile=np.load(ROOT/'server/Tab.npz')
        tab={x.tobytes():y.tobytes() for x,y in zip(tabfile['labels'],tabfile['encrypted_headers'])};buf=(ROOT/'server/buf.bin').read_bytes()
    else:
        db=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');tables=plain_tables()
        if rounds==2:cb=np.load(ROOT/'audit/private_codebook.npz')['quantized']
    ready=EVAL/'logs'/f'{mode_name}_ready.json';sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(1)
    json_write(ready,{'port':sock.getsockname()[1],'pid':os.getpid()});conn,_=sock.accept()
    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    try:
        while True:
            raw=receive(conn);t=time.perf_counter();meta,a=unpack(raw);unpack_s=time.perf_counter()-t
            kind=meta['kind']
            if kind=='stop':send(conn,pack({'kind':'stopped'}));break
            sid=meta['sid'];record={key:0.0 for key in SERVER_KEYS};record.update(sid=sid,kind=kind,query_index=meta['query_index'],warmup=meta['warmup'],server_unpack_s=unpack_s)
            if kind in ['req1','single']:
                if mode=='cipher':
                    q=a['qhat'];t=time.perf_counter();idx=partition(a['partition_seed'].tobytes());record['server_partition_s']=time.perf_counter()-t
                else:q=a['qbar']
            if kind=='req1':
                assert rounds==2;t=time.perf_counter()
                if mode=='cipher':out=native.blocks(phat,np.arange(800,dtype=np.int64),idx,q);sessions[sid]=(q,idx)
                else:out=plain_ctr_dist(q,cb);sessions[sid]=q
                record['server_center_eval_s']=time.perf_counter()-t
                arrays={'Yctr':out} if mode=='cipher' else {'center_distances':out}
                response={'kind':'res1','sid':sid}
            else:
                assert kind in ['req2','single']
                if kind=='req2':
                    state=sessions.pop(sid)
                    if mode=='cipher':q,idx=state
                    else:q=state
                votes=np.zeros(100000,dtype=np.uint16);postings=0
                if mode=='cipher':
                    assert a['tokens'].shape==(8,25,32)
                    for u in range(8):
                        for z in a['tokens'][u]:
                            t=time.perf_counter();tok=z.tobytes();pos,size=struct.unpack('<QQ',xor(tab[label(tok)],pad(tok,16,b'header')))
                            record['server_header_s']+=time.perf_counter()-t
                            t=time.perf_counter();pp=np.frombuffer(xor(buf[pos:pos+size],pad(tok,size,b'body')),dtype='<u4')
                            record['server_body_s']+=time.perf_counter()-t
                            t=time.perf_counter();votes[pp]+=1;record['server_vote_s']+=time.perf_counter()-t;postings+=len(pp)
                else:
                    assert a['probe_cells'].shape==(8,25)
                    for u in range(8):
                        for cell in a['probe_cells'][u]:
                            t=time.perf_counter();pp=tables[u][int(cell)];record['server_header_s']+=time.perf_counter()-t
                            t=time.perf_counter();votes[pp]+=1;record['server_vote_s']+=time.perf_counter()-t;postings+=len(pp)
                t=time.perf_counter();ids=choose_candidates(votes);record['server_select_s']=time.perf_counter()-t
                t=time.perf_counter()
                if mode=='cipher':out=native.blocks(phat,ids.astype(np.int64)+800,idx,q)
                else:out=db[ids].astype(np.int64)@q.astype(np.int64)
                record['server_candidate_eval_s']=time.perf_counter()-t
                arrays={'candidate_ids':ids,'Ydata':out} if mode=='cipher' else {'candidate_ids':ids,'candidate_scores':out}
                response={'kind':'res2','sid':sid};record.update(candidate_count=len(ids),opened_postings=postings)
            t=time.perf_counter();raw=pack(response,**arrays);record['server_pack_s']=time.perf_counter()-t
            send(conn,raw);records.append(record)
    finally:
        conn.close();sock.close();ready.unlink(missing_ok=True)
        json_write(EVAL/'raw'/f'{mode_name}_server_metrics.json',records)

def exchange(conn,meta,arrays,stage,profile,messages):
    t=time.perf_counter();req=pack(meta,**arrays);profile['client_pack_s']+=time.perf_counter()-t
    t=time.perf_counter();send(conn,req);res=receive(conn);profile[f'{stage}_exchange_s']=time.perf_counter()-t
    t=time.perf_counter();m,a=unpack(res);profile['client_unpack_s']+=time.perf_counter()-t
    assert m['sid']==meta['sid'];messages.append((meta['kind'],req,res))
    return a

def client_query(mode_name,qi,q,cc,msk,cb,native,conn,sid,seed,warmup):
    mode,roundtag=mode_name.split('_');rounds=int(roundtag[0]);profile=dict(client_pack_s=0.0,client_unpack_s=0.0)
    messages=[];wire={};saved={};t0=time.perf_counter()
    if rounds==1:
        t=time.perf_counter();dist=plain_ctr_dist(q,cb);profile['client_local_center_s']=time.perf_counter()-t
        t=time.perf_counter();probes=probes_from_dist(dist);profile['client_probe_s']=time.perf_counter()-t
        profile['local_center_probe_path_s']=time.perf_counter()-t0
    if mode=='cipher':
        t=time.perf_counter();idx=partition(seed);profile['client_partition_s']=time.perf_counter()-t
        t=time.perf_counter();alpha=alphas(msk,sid);qt,qhat=assemble(q,cc,alpha,idx);profile['client_assemble_s']=time.perf_counter()-t
        query_arrays={'qhat':qhat,'partition_seed':np.frombuffer(seed,dtype=np.uint8)}
        saved.update(qhat=qhat,partition_seed=np.frombuffer(seed,dtype=np.uint8))
    else:query_arrays={'qbar':q}
    base_meta=dict(sid=sid,query_index=qi,warmup=warmup,e=1)
    if rounds==2:
        a=exchange(conn,dict(base_meta,kind='req1'),query_arrays,'round1',profile,messages)
        if mode=='cipher':
            gamma,mask_s,decode_s=decode_profile(msk,np.arange(800),a['Yctr'],qt,alpha,native)
            profile.update(client_center_mask_s=mask_s,client_center_decode_s=decode_s)
            t=time.perf_counter();dist=ctr_dist_from_gamma(q,gamma);profile['client_center_decode_s']+=time.perf_counter()-t;saved['Yctr']=a['Yctr']
        else:dist=a['center_distances']
        t=time.perf_counter();probes=probes_from_dist(dist);profile['client_probe_s']=time.perf_counter()-t
        profile['round1_path_s']=time.perf_counter()-t0
    second_path_start=time.perf_counter()
    if mode=='cipher':
        t=time.perf_counter();tokens=np.empty((8,25,32),dtype=np.uint8);shuffle=Stream(kdf(msk,'token/shuffle/'+sid))
        for u in range(8):tokens[u]=np.array([np.frombuffer(token(msk,u,int(probes[u,j])),dtype=np.uint8) for j in shuffle.permutation(25)])
        profile['client_token_s']=time.perf_counter()-t;selection_arrays={'tokens':tokens};saved['tokens']=tokens
    else:selection_arrays={'probe_cells':probes}
    request_arrays={**query_arrays,**selection_arrays} if rounds==1 else selection_arrays
    a=exchange(conn,dict(base_meta,kind='single' if rounds==1 else 'req2'),request_arrays,'single' if rounds==1 else 'round2',profile,messages)
    ids=a['candidate_ids']
    if mode=='cipher':
        scores,mask_s,decode_s=decode_profile(msk,ids.astype(np.int64)+800,a['Ydata'],qt,alpha,native)
        profile.update(client_candidate_mask_s=mask_s,client_candidate_decode_s=decode_s);saved['Ydata']=a['Ydata']
    else:scores=a['candidate_scores']
    t=time.perf_counter();result=topk(ids,scores);profile['client_topk_s']=time.perf_counter()-t
    total=time.perf_counter()-t0
    if rounds==2:profile['round2_path_s']=time.perf_counter()-second_path_start
    else:profile['single_path_s']=total-profile['local_center_probe_path_s']
    wire['uplink_payload_bytes']=sum(len(item[1]) for item in messages)
    wire['downlink_payload_bytes']=sum(len(item[2]) for item in messages)
    wire['framing_bytes']=len(messages)*16;wire['round_trips']=len(messages)
    return dict(sid=sid,query_index=qi,warmup=warmup,total_s=total,profile=profile,wire=wire),dict(candidate_ids=ids,candidate_scores=scores,top10_ids=result,center_distances=dist,probe_cells=probes),saved,messages

def empty_results():
    return dict(candidate_ids=np.full((1000,500),np.iinfo(np.uint32).max,dtype=np.uint32),
        candidate_scores=np.zeros((1000,500),dtype=np.int64),candidate_counts=np.zeros(1000,dtype=np.int32),
        top10_ids=np.zeros((1000,10),dtype=np.uint32),center_distances=np.zeros((1000,800),dtype=np.int64),
        probe_cells=np.zeros((1000,8,25),dtype=np.uint16))

def empty_cipher(rounds):
    out=dict(qhat=np.empty((1000,1599),dtype=np.uint32),partition_seed=np.empty((1000,32),dtype=np.uint8),
        tokens=np.empty((1000,8,25,32),dtype=np.uint8),Ydata=np.zeros((1000,500,39),dtype=np.uint32))
    if rounds==2:out['Yctr']=np.empty((1000,800,39),dtype=np.uint32)
    return out

def run():
    assert (EVAL/'results/preparation.json').exists()
    if (EVAL/'fresh_pair_namespace.json').exists():raise RuntimeError('Evaluation namespace already reserved; refusing to reuse queries/pairs')
    # Burn both entire disjoint namespaces before any query can be transmitted.
    reserve=ROOT/'client/eval25_reserved_pool_ranges.json'
    ranges={'cipher_2round':[2000000,2001019],'cipher_1round':[3000000,3001019]}
    with open(reserve,'x',encoding='utf8') as f:f.write(json.dumps(ranges))
    json_write(EVAL/'fresh_pair_namespace.json',{'ranges':ranges,'status':'permanently reserved; never reuse even after a crash'})
    started=time.perf_counter();native=Native();msk=(ROOT/'client/master.key').read_bytes();dp,w,_=sample_codes(msk,native)
    t=time.perf_counter();pairs={name:np.stack([precompute_pair(msk,dp,w,ranges[name][0]+j,native)[1] for j in range(1020)]) for name in ranges}
    precompute_s=time.perf_counter()-t
    qbars=np.load(EVAL/'data/q_quantized.npy');cb=np.load(ROOT/'audit/private_codebook.npz')['quantized']
    expected=np.load(EVAL/'reference/same_flow.npz');procs={};connections={};handles={}
    for name in MODENAMES:
        handles[name]=open(EVAL/'logs'/f'{name}_server.log','wb')
        procs[name]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--server',name],stdout=handles[name],stderr=subprocess.STDOUT,cwd=ROOT)
    for name in MODENAMES:
        ready=EVAL/'logs'/f'{name}_ready.json'
        for _ in range(800):
            if ready.exists():break
            if procs[name].poll() is not None:raise RuntimeError('server failed '+name)
            time.sleep(.025)
        else:raise RuntimeError('server startup timeout '+name)
        connections[name]=socket.create_connection(('127.0.0.1',json.loads(ready.read_text())['port']),timeout=120)
        connections[name].setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    results={name:empty_results() for name in MODENAMES};cipher_arrays={name:empty_cipher(int(name[-6])) for name in ranges}
    metrics={name:[] for name in MODENAMES};consumed=[];mode_rng=np.random.default_rng(20261110500)
    measured_order=mode_rng.permutation(1000).tolist();schedule=list(range(20))+measured_order
    log('online evaluation starts: 20 warmup + 1000 measured queries for each of 4 interleaved paths')
    try:
        for serial,qi in enumerate(schedule):
            warmup=serial<20
            for mi in mode_rng.permutation(4):
                name=MODENAMES[int(mi)];sid=os.urandom(16).hex();seed=os.urandom(32)
                if name in ranges:
                    pool_id=ranges[name][0]+serial;cc=pairs[name][serial]
                    consumed.append({'mode':name,'pool_id':pool_id,'sid':sid,'query_index':int(qi),'warmup':warmup})
                else:pool_id=None;cc=None
                rec,got,saved,messages=client_query(name,int(qi),qbars[qi],cc,msk,cb,native,connections[name],sid,seed,warmup)
                rec['pool_id']=pool_id
                # Verification and artifact writes happen after the online timer.
                nc=int(expected['candidate_counts'][qi]);ids=got['candidate_ids'];assert len(ids)==nc
                for key in ['candidate_ids','candidate_scores']:
                    assert np.array_equal(got[key],expected[key][qi,:nc]),(name,qi,key)
                for key in ['top10_ids','center_distances','probe_cells']:
                    assert np.array_equal(got[key],expected[key][qi]),(name,qi,key)
                if not warmup:
                    metrics[name].append(rec);res=results[name];res['candidate_counts'][qi]=nc
                    for key in ['candidate_ids','candidate_scores']:res[key][qi,:nc]=got[key]
                    for key in ['top10_ids','center_distances','probe_cells']:res[key][qi]=got[key]
                    if name in cipher_arrays:
                        for key,value in saved.items():
                            if key=='Ydata':cipher_arrays[name][key][qi,:nc]=value
                            else:cipher_arrays[name][key][qi]=value
                    if qi in [0,1,20,21]:
                        for tag,req,resbytes in messages:
                            stem=EVAL/'traces'/f'{name}_q{qi:04d}_{tag}';stem.with_suffix('.request.npz').write_bytes(req);stem.with_suffix('.response.npz').write_bytes(resbytes)
            if serial>=20 and (serial-19)%50==0:
                count=serial-19;log(f'ONLINE {count}/1000 complete in all four modes')
                json_write(EVAL/'results/progress.json',{'measured_complete_per_mode':count,'elapsed_s':time.perf_counter()-started})
        for name in MODENAMES:send(connections[name],pack({'kind':'stop'}));receive(connections[name])
    finally:
        for conn in connections.values():conn.close()
        for name,proc in procs.items():
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
            handles[name].close()
    assert all(proc.returncode==0 for proc in procs.values())
    assert len(consumed)==2040 and len({z['pool_id'] for z in consumed})==2040 and len({z['sid'] for z in consumed})==2040
    for name in MODENAMES:
        np.savez(EVAL/'raw'/f'{name}_results.npz',**results[name]);json_write(EVAL/'raw'/f'{name}_client_metrics.json',metrics[name])
    for name,arrays in cipher_arrays.items():np.savez(EVAL/'raw'/f'{name}_encrypted_transcripts.npz',**arrays)
    json_write(EVAL/'raw/consumed_pairs.json',consumed)
    json_write(EVAL/'results/online_complete.json',dict(status='complete',measured_unique_queries=1000,warmup_per_mode=20,
        modes=MODENAMES,pairs_consumed=2040,pool_ranges=ranges,precompute_pairs_seconds=precompute_s,
        wall_seconds=time.perf_counter()-started,all_results_exact_equal_to_same_flow_plain=True,
        original_EDB_unchanged=True,host_loadavg=list(os.getloadavg()),
        env={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OMP_WAIT_POLICY','PYTHONHASHSEED']},
        interleaved_mode_order=True,query_order_seed=20261110500))
    log('ONLINE COMPLETE: 4000 measured requests paths, exact plaintext agreement; 2040 fresh pairs consumed')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--server',choices=MODENAMES);args=ap.parse_args()
    if args.server:server(args.server)
    else:run()
