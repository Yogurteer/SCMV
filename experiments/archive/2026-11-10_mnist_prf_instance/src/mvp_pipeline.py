"""Small two-round MVP: unchanged t/B/EDB/PRF, prepared masks + streamed replies."""
import argparse,subprocess,sys
from mvp_fast import *

def wire_send(conn,raw,down_bps=0):
    if down_bps:time.sleep(len(raw)*8/down_bps)
    send(conn,raw)

def server(threads,rtt_ms,up_bps,down_bps,tag):
    fast=Fast(threads);phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r');index=fast.index();sessions={};records=[]
    sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(1)
    ready=OUT/'logs'/f'{tag}_ready.json';json_write(ready,{'port':sock.getsockname()[1],'pid':os.getpid()})
    conn,_=sock.accept();conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    try:
        while True:
            raw=receive(conn)
            if raw[0]==0:send(conn,b'\0');break
            sid=raw[1:17];assert int.from_bytes(raw[17:21],'little')==1
            rec=dict(sid=sid.hex(),kind=int(raw[0]));net=time.perf_counter()
            # Explicit link emulator: one complete RTT budget per request/response.
            # Payload serialization is added separately; no claim of field 5G measurement.
            if rtt_ms:time.sleep(rtt_ms/1000)
            if up_bps:time.sleep(len(raw)*8/up_bps)
            rec['injected_request_network_s']=time.perf_counter()-net
            if raw[0]==1:
                seed=raw[21:53];qh=np.frombuffer(raw[53:],dtype='<u4').copy();assert len(qh)==1599
                t=time.perf_counter();idx=fast.partition(seed);rec['partition_s']=time.perf_counter()-t
                t=time.perf_counter();y=fast.blocks(phat,np.arange(800,dtype=np.int64),idx,qh);rec['center_eval_s']=time.perf_counter()-t
                sessions[sid]=(qh,idx);payload=b'\x11'+sid+y.tobytes()
                t=time.perf_counter();wire_send(conn,payload,down_bps);rec['response_send_with_downlink_s']=time.perf_counter()-t
                rec['down_bytes']=len(payload)
            else:
                assert raw[0]==2;qh,idx=sessions.pop(sid);tokens=np.frombuffer(raw[21:],dtype=np.uint8).copy().reshape(8,25,32)
                t=time.perf_counter();ids,votes,hits=fast.search(index,tokens);rec['index_vote_select_s']=time.perf_counter()-t
                # IDs are sent first, with no extra client message / extra RTT.
                # The client can unmask these rows while the server computes Y.
                payload=b'\x12'+sid+struct.pack('<I',len(ids))+ids.astype('<u4').tobytes()
                t=time.perf_counter();wire_send(conn,payload,down_bps);rec['ids_send_with_downlink_s']=time.perf_counter()-t
                t=time.perf_counter();y=fast.blocks(phat,ids+800,idx,qh);rec['candidate_eval_s']=time.perf_counter()-t
                payload_y=b'\x13'+sid+y.tobytes();t=time.perf_counter();wire_send(conn,payload_y,down_bps)
                rec['candidate_send_with_downlink_s']=time.perf_counter()-t;rec['down_bytes']=len(payload)+len(payload_y)
                rec['candidate_count']=len(ids);rec['opened_postings']=hits
            rec['up_bytes']=len(raw);records.append(rec)
    finally:
        conn.close();sock.close();ready.unlink(missing_ok=True);fast.lib.fast_index_free(index)
        json_write(OUT/'raw'/f'{tag}_server.json',records)

def prepare(msk,count=235):
    reserve=ROOT/'client/mvp_fast_reserved_pool_10000000_10000999.json'
    with open(reserve,'x',encoding='utf8') as f:f.write(json.dumps({'range':[10000000,10000999],'status':'burned before any query; no reuse'}))
    native=Native();fast=Fast(4,kdf(msk,'mask'));timings={};t=time.perf_counter()
    dp,w,_=sample_codes(msk,native);timings['regenerate_codes_s']=time.perf_counter()-t
    t=time.perf_counter();table=token_table(msk);timings['static_token_table_s']=time.perf_counter()-t
    t=time.perf_counter();rfull=fast.masks(np.arange(800,dtype=np.int64));head=np.ascontiguousarray(rfull[:,:785]);timings['static_center_masks_s']=time.perf_counter()-t
    entries=[];t=time.perf_counter()
    for serial in range(count):
        sid=os.urandom(16);seed=os.urandom(32);pool_id=10000000+serial
        c=precompute_pair(msk,dp,w,pool_id,native)[1];alpha=alphas(msk,sid.hex())
        iv=np.array([pow(int(a),P-2,P) for a in alpha],dtype=np.uint32);idx=fast.partition(seed)
        shuffle=Stream(kdf(msk,'token/shuffle/'+sid.hex()));order=np.stack([shuffle.permutation(25) for _ in range(8)]).astype(np.uint16)
        rc=fast.mv(rfull,c)
        entries.append(dict(sid=sid,seed=seed,pool_id=pool_id,c=c,alpha=alpha,iv=iv,idx=idx,order=order,rc=rc))
    timings['pool_total_s']=time.perf_counter()-t;timings['pool_entries']=count;timings['pool_ms_per_entry']=timings['pool_total_s']*1000/count
    timings['static_retained_bytes']=table.nbytes+head.nbytes
    timings['static_token_table_bytes']=table.nbytes;timings['static_center_mask_head_bytes']=head.nbytes
    timings['bytes_per_pool_entry']=sum(v.nbytes for v in entries[0].values() if isinstance(v,np.ndarray))+len(entries[0]['sid'])+len(entries[0]['seed'])
    del rfull
    json_write(OUT/'preparation.json',timings)
    return entries,table,head

def query(fast,conn,q,entry,table,head,msk,advanced):
    sid=entry['sid'];seed=entry['seed'];profile={};start=time.perf_counter()
    t=time.perf_counter()
    if advanced:idx=entry['idx'];alpha=entry['alpha'];iv=entry['iv'];order=entry['order']
    else:
        idx=fast.partition(seed);alpha=alphas(msk,sid.hex());iv=np.array([pow(int(a),P-2,P) for a in alpha],dtype=np.uint32)
        shuffle=Stream(kdf(msk,'token/shuffle/'+sid.hex()));order=np.stack([shuffle.permutation(25) for _ in range(8)]).astype(np.uint16)
    qt,qh=fast.query(q,entry['c'],alpha,idx);profile['query_prepare_s']=time.perf_counter()-t
    req1=b'\x01'+sid+struct.pack('<I',1)+seed+qh.tobytes();send(conn,req1)
    if advanced:
        t=time.perf_counter();rho_center=fast.center_rho(head,q,entry['rc']);profile['center_rho_s']=time.perf_counter()-t
    raw1=receive(conn);assert raw1[0]==17 and raw1[1:17]==sid
    y1=np.frombuffer(raw1[17:],dtype='<u4').copy().reshape(800,39)
    if not advanced:
        t=time.perf_counter();rho_center=fast.rho(np.arange(800,dtype=np.int64),qt);profile['center_rho_s']=time.perf_counter()-t
    t=time.perf_counter();gamma=fast.decode(y1,iv,rho_center);probes=fast.probes(q,gamma);profile['center_decode_probes_s']=time.perf_counter()-t
    profile['round1_path_s']=time.perf_counter()-start;t2=time.perf_counter()
    t=time.perf_counter();tokens=fast.tokens(table,probes,order);profile['tokens_s']=time.perf_counter()-t
    req2=b'\x02'+sid+struct.pack('<I',1)+tokens.tobytes();send(conn,req2)
    raw_ids=receive(conn);assert raw_ids[0]==18 and raw_ids[1:17]==sid
    count=struct.unpack('<I',raw_ids[17:21])[0];ids=np.frombuffer(raw_ids[21:],dtype='<u4').copy();assert len(ids)==count
    if advanced:
        t=time.perf_counter();rho_data=fast.rho(ids.astype(np.int64)+800,qt);profile['candidate_rho_s']=time.perf_counter()-t
    raw_y=receive(conn);assert raw_y[0]==19 and raw_y[1:17]==sid
    y2=np.frombuffer(raw_y[17:],dtype='<u4').copy().reshape(count,39)
    if not advanced:
        t=time.perf_counter();rho_data=fast.rho(ids.astype(np.int64)+800,qt);profile['candidate_rho_s']=time.perf_counter()-t
    t=time.perf_counter();scores=fast.decode(y2,iv,rho_data);result=topk(ids,scores);profile['candidate_decode_topk_s']=time.perf_counter()-t
    total=time.perf_counter()-start;profile['round2_path_s']=time.perf_counter()-t2
    return (dict(total_s=total,profile=profile,sid=sid.hex(),pool_id=entry['pool_id'],
                up_bytes=len(req1)+len(req2),down_bytes=len(raw1)+len(raw_ids)+len(raw_y),framing_bytes=40),
           dict(candidate_ids=ids,candidate_scores=scores,top10_ids=result,gamma=gamma,probe_cells=probes),
           [('req1',req1,raw1),('req2',req2,raw_ids+raw_y)])

def trial(tag,threads,advanced,qindices,entries,table,head,msk,offset,rtt_ms=0,up_bps=0,down_bps=0):
    fast=Fast(threads,kdf(msk,'mask'));qbar=np.ascontiguousarray(np.load(EVAL/'data/q_quantized.npy'));reference=np.load(EVAL/'reference/same_flow.npz')
    serverlog=open(OUT/'logs'/f'{tag}_server.log','wb')
    args=[sys.executable,'-u',str(Path(__file__).resolve()),'--server','--threads',str(threads),'--rtt-ms',str(rtt_ms),'--up-bps',str(up_bps),'--down-bps',str(down_bps),'--tag',tag]
    proc=subprocess.Popen(args,cwd=ROOT,stdout=serverlog,stderr=subprocess.STDOUT)
    ready=OUT/'logs'/f'{tag}_ready.json'
    for _ in range(500):
        if ready.exists():break
        if proc.poll() is not None:raise RuntimeError('server failed '+tag)
        time.sleep(.02)
    else:raise RuntimeError('startup timeout '+tag)
    conn=socket.create_connection(('127.0.0.1',json.loads(ready.read_text())['port']),timeout=60)
    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);records=[];consumed=[]
    schedule=qindices[:5]+qindices
    try:
        for serial,qi in enumerate(schedule):
            entry=entries[offset+serial];record,result,traces=query(fast,conn,qbar[qi],entry,table,head,msk,advanced)
            consumed.append(dict(pool_id=entry['pool_id'],sid=entry['sid'].hex(),query_index=int(qi),warmup=serial<5))
            # All checking / writing is outside the online timer.
            for key in ['candidate_ids','candidate_scores','top10_ids','probe_cells']:assert np.array_equal(result[key],reference[key][qi]),(tag,qi,key)
            expected_gamma=(np.sum(qbar[qi].astype(np.int64).reshape(8,2,49)**2,axis=2)[:,:,None]-reference['center_distances'][qi].reshape(8,2,50)).reshape(-1)
            assert np.array_equal(result['gamma'],expected_gamma)
            if serial>=5:
                record['query_index']=int(qi);records.append(record)
                if serial==5:
                    for kind,req,res in traces:(OUT/'traces'/f'{tag}_{kind}.request.bin').write_bytes(req);(OUT/'traces'/f'{tag}_{kind}.response.bin').write_bytes(res)
        send(conn,b'\0');receive(conn)
    finally:
        conn.close()
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
        serverlog.close()
    assert proc.returncode==0
    json_write(OUT/'raw'/f'{tag}_client.json',records);json_write(OUT/'raw'/f'{tag}_consumed.json',consumed)
    servers=json.loads((OUT/'raw'/f'{tag}_server.json').read_text());valid={r['sid'] for r in records}
    server_means={key:float(np.mean([r.get(key,0) for r in servers if r['sid'] in valid and key in r]))*1000 for key in ['partition_s','center_eval_s','index_vote_select_s','candidate_eval_s']}
    report=dict(tag=tag,threads_per_role=threads,precompute_pipeline=advanced,measured_queries=len(qindices),warmup_queries=5,
        rtt_ms_per_round=rtt_ms,uplink_bps=up_bps,downlink_bps=down_bps,
        latency_ms=statistics([r['total_s']*1000 for r in records]),
        client_stage_mean_ms={key:float(np.mean([r['profile'][key]*1000 for r in records])) for key in records[0]['profile']},
        server_stage_mean_ms=server_means,mean_up_bytes=float(np.mean([r['up_bytes'] for r in records])),
        mean_down_bytes=float(np.mean([r['down_bytes'] for r in records])),correct_queries=len(qindices),
        timing_note='All online query-dependent work included; center-rho/candidate-rho overlap server work and response receipt; module times are NOT additive.',
        link_note='Local TCP with explicitly injected RTT/payload serialization; not physical 5G/Wi-Fi measurement.')
    json_write(OUT/'results'/f'{tag}.json',report);log('TRIAL '+json.dumps(report));return report,offset+len(schedule)

def main():
    msk=(ROOT/'client/master.key').read_bytes();entries,table,head=prepare(msk);offset=0;reports=[]
    for threads,advanced in [(4,False),(4,True),(8,True),(16,True)]:
        tag=f'tune_{threads}t_'+('pipeline' if advanced else 'native_only')
        report,offset=trial(tag,threads,advanced,list(range(20)),entries,table,head,msk,offset);reports.append(report)
    candidates=[r for r in reports if r['precompute_pipeline']];best=min(candidates,key=lambda r:r['latency_ms']['mean']);threads=best['threads_per_role']
    prov=np.load(EVAL/'data/provenance.npz');rng=np.random.default_rng(202611101010);validation=[]
    for label_ in range(10):
        choices=np.flatnonzero((prov['label']==label_)&(np.arange(1000)>=20));validation+=rng.choice(choices,size=4,replace=False).tolist()
    rng.shuffle(validation);json_write(OUT/'validation_queries.json',{'indices':validation,'selection_seed':202611101010,'used_for_thread_selection':False})
    valid_reports=[]
    for tag,rtt,up,down in [('validate_local',0,0,0),('validate_RTT10',10,0,0),('validate_RTT10_100M_1G',10,100000000,1000000000)]:
        report,offset=trial(tag,threads,True,validation,entries,table,head,msk,offset,rtt,up,down);valid_reports.append(report)
    assert offset==235
    consumed=[]
    for f in (OUT/'raw').glob('*_consumed.json'):consumed+=json.loads(f.read_text())
    assert len(consumed)==235 and len({x['pool_id'] for x in consumed})==235 and len({x['sid'] for x in consumed})==235
    for name,info in json.loads((ROOT/'server/EDB_manifest.json').read_text())['files'].items():assert sha_file(ROOT/'server'/name)==info['sha256']
    json_write(OUT/'results/summary.json',dict(status='PASS',fixed_parameters=dict(N=100000,d=784,g=8,a=50,H=800,t=25,B=500,p=P,Delta=8192,n=1599,b=41,s=39),
        no_client_codebook=True,EDB_unchanged=True,same_PRF_PRG_and_random_partition_distribution=True,
        tuned_on_original_20=True,independent_validation_queries=40,best_tuning_configuration=best,
        tuning=reports,validation=valid_reports,unique_one_time_pairs_consumed=235,
        offline_preparation=json.loads((OUT/'preparation.json').read_text()),
        resource_note='Client and server logical roles run on this EPYC host, each with the stated native thread count; simultaneous pipeline work can use both role thread pools.',
        no_cross_query_batch_wait=True,do_not_claim_global_optimum=True))
    log('MVP COMPLETE: 60 unique queries; all 235 encrypted sessions agree with plaintext; EDB unchanged')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--server',action='store_true');ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--rtt-ms',type=float,default=0);ap.add_argument('--up-bps',type=float,default=0);ap.add_argument('--down-bps',type=float,default=0);ap.add_argument('--tag');args=ap.parse_args()
    if args.server:server(args.threads,args.rtt_ms,args.up_bps,args.down_bps,args.tag)
    else:main()
