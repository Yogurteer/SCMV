"""Real two-round TCP exchange on loopback; trace files are exact wire payloads."""
import os, socket, subprocess, sys, time
from common import *

def main():
    native=Native();msk=(ROOT/'client/master.key').read_bytes();dp,w,_=sample_codes(msk,native)
    qbars=np.load(ROOT/'inputs/q_quantized.npy');records=[]
    server_log=open(ROOT/'logs/server.log','wb')
    proc=subprocess.Popen([sys.executable,'-u',str(ROOT/'src/server.py')],cwd=ROOT,stdout=server_log,stderr=subprocess.STDOUT)
    for _ in range(200):
        ready=ROOT/'server/ready.json'
        if ready.exists():break
        if proc.poll() is not None:raise RuntimeError('server failed; inspect logs/server.log')
        time.sleep(.05)
    else:raise RuntimeError('server startup timeout')
    port=json.loads(ready.read_text())['port'];sock=socket.create_connection(('127.0.0.1',port),timeout=60)
    try:
        for qi,qbar in enumerate(qbars):
            directory=ROOT/'results'/f'q{qi:03d}';directory.mkdir(exist_ok=False)
            sid=os.urandom(16).hex();seed=os.urandom(32);pool_id=qi
            pool=ROOT/'client/pool_unused'/f'{pool_id:04d}.npz'
            used=ROOT/'client'/f'pool_in_use_{pool_id:04d}.npz'
            # Claim a pair before network transmission. A crash burns the entry.
            os.rename(pool,used)
            with np.load(used) as z:cc=z['c'].copy()
            used.unlink()
            with open(ROOT/'client/consumed_pairs.jsonl','ab') as ledger:
                ledger.write(canonical({'pool_id':pool_id,'sid':sid})+b'\n');ledger.flush();os.fsync(ledger.fileno())
            t0=time.perf_counter();alpha=alphas(msk,sid);idx=partition(seed);qt,qhat=assemble(qbar,cc,alpha,idx)
            query_encode_s=time.perf_counter()-t0
            req1=pack({'kind':'req1','sid':sid,'e':1},qhat=qhat,partition_seed=np.frombuffer(seed,dtype=np.uint8))
            t=time.perf_counter();send(sock,req1);res1=receive(sock);round1_s=time.perf_counter()-t
            m1,a1=unpack(res1);assert m1['sid']==sid and m1['kind']=='res1'
            t=time.perf_counter();gamma=decode(msk,np.arange(800),a1['Yctr'],qt,alpha,native)
            dist=ctr_dist_from_gamma(qbar,gamma);probes=probes_from_dist(dist);ctr_decode_probe_s=time.perf_counter()-t
            t=time.perf_counter();tokens=np.empty((8,75,32),dtype=np.uint8);shuffle=Stream(kdf(msk,'token/shuffle/'+sid))
            for u in range(8):
                order=shuffle.permutation(75)
                tokens[u]=np.array([np.frombuffer(token(msk,u,int(probes[u,j])),dtype=np.uint8) for j in order])
            token_s=time.perf_counter()-t;req2=pack({'kind':'req2','sid':sid,'e':1},tokens=tokens)
            t=time.perf_counter();send(sock,req2);res2=receive(sock);round2_s=time.perf_counter()-t
            m2,a2=unpack(res2);assert m2['sid']==sid and m2['kind']=='res2'
            t=time.perf_counter();ids=a2['candidate_ids'];scores=decode(msk,ids.astype(np.int64)+800,a2['Ydata'],qt,alpha,native)
            result=topk(ids,scores);candidate_decode_topk_s=time.perf_counter()-t;online_s=time.perf_counter()-t0
            for name,raw in [('req1.npz',req1),('res1.npz',res1),('req2.npz',req2),('res2.npz',res2)]:
                (directory/name).write_bytes(raw)
            np.savez(directory/'decoded.npz',gamma=gamma,center_distances=dist,probe_cells=probes,
                     candidate_ids=ids,candidate_scores=scores,top10_ids=result)
            item=dict(query_index=qi,sid=sid,pool_id=pool_id,candidate_count=len(ids),top10_ids=result.tolist(),
                query_encode_s=query_encode_s,round1_tcp_s=round1_s,center_decode_probe_s=ctr_decode_probe_s,
                token_generation_s=token_s,round2_tcp_s=round2_s,candidate_decode_topk_s=candidate_decode_topk_s,
                online_loopback_s=online_s,server_center_eval_s=m1['eval_s'],server_open_vote_s=m2['open_vote_s'],
                server_candidate_eval_s=m2['eval_s'],opened_postings=m2['opened_postings'],hit_count=m2['hit_count'],
                wire_payload_bytes={'req1':len(req1),'res1':len(res1),'req2':len(req2),'res2':len(res2)},
                tcp_framing_bytes=32,timing_scope='Includes serialization and local TCP; excludes trace writes, pool precompute, verification, WAN')
            json_write(directory/'query_summary.json',item);records.append(item)
            log(f'query {qi+1}/20 complete; {len(ids)} candidates, online {online_s*1000:.2f} ms')
            # No session secrets saved to the server or ordinary result artifacts.
            del cc,qt,alpha
        send(sock,pack({'kind':'stop'}));receive(sock)
    finally:
        sock.close()
        try:proc.wait(timeout=15)
        except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
        server_log.close()
    assert proc.returncode==0
    assert not list((ROOT/'client/pool_unused').glob('*.npz'))
    json_write(ROOT/'results/online_run.json',{'queries':records,'used_pairs':20,'unused_pairs':0,
        'independent_server_process':True,'transport':'127.0.0.1 TCP length-framed uncompressed NPZ',
        'trust_note':'Owner/client/server are logical roles on the same SSH host/account; not an OS-isolation/security experiment'})
    log('all online queries complete')

if __name__=='__main__':main()
