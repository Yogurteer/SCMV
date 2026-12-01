"""Resident server: opens only public/ and server/, never plaintext or keys."""
import argparse,socket,time,traceback
from common import *

def main():
    native=Native();phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r')
    manifest=json.loads((ROOT/'server/EDB_manifest.json').read_text())
    assert list(phat.shape)==manifest['shape']
    tables=np.load(ROOT/'server/Tab.npz');tab={a.tobytes():b.tobytes() for a,b in zip(tables['labels'],tables['encrypted_headers'])}
    buf=(ROOT/'server/buf.bin').read_bytes();sessions={};history=[]
    sock=socket.socket();sock.bind(('127.0.0.1',0));sock.listen(1)
    json_write(ROOT/'server/ready.json',{'port':sock.getsockname()[1],'pid':os.getpid()})
    log('server ready; only EDB loaded')
    conn,_=sock.accept()
    try:
        while True:
            raw=receive(conn);meta,a=unpack(raw);kind=meta['kind']
            if kind=='stop':send(conn,pack({'kind':'stopped'}));break
            sid=meta['sid'];assert meta['e']==CFG['e']
            if kind=='req1':
                assert sid not in sessions
                q=a['qhat'];seed=a['partition_seed'];assert q.shape==(1599,) and q.dtype==np.uint32 and np.all(q<P)
                assert seed.shape==(32,) and seed.dtype==np.uint8
                idx=partition(seed.tobytes());t=time.perf_counter()
                y=native.blocks(phat,np.arange(800,dtype=np.int64),idx,q);elapsed=time.perf_counter()-t
                sessions[sid]=(q,idx);send(conn,pack({'kind':'res1','sid':sid,'e':1,'eval_s':elapsed},Yctr=y))
            elif kind=='req2':
                q,idx=sessions.pop(sid);tokens=a['tokens'];assert tokens.shape==(8,75,32) and tokens.dtype==np.uint8
                t=time.perf_counter();votes=np.zeros(100000,dtype=np.uint16)
                labels=[];positions=[];lengths=[];opened=[]
                for u in range(8):
                    assert len({z.tobytes() for z in tokens[u]})==75
                    for z in tokens[u]:
                        tok=z.tobytes();lab=label(tok);pos,size=struct.unpack('<QQ',xor(tab[lab],pad(tok,16,b'header')))
                        assert pos+size<=len(buf) and size%4==0
                        body=xor(buf[pos:pos+size],pad(tok,size,b'body'));ids=np.frombuffer(body,dtype='<u4')
                        assert np.all(ids<100000) and (len(ids)<2 or np.all(ids[1:]>ids[:-1]))
                        votes[ids]+=1;labels.append(np.frombuffer(lab,dtype=np.uint8));positions.append(pos);lengths.append(size);opened.append(ids)
                ids=choose_candidates(votes);open_s=time.perf_counter()-t;t=time.perf_counter()
                y=native.blocks(phat,ids.astype(np.int64)+800,idx,q);eval_s=time.perf_counter()-t
                send(conn,pack({'kind':'res2','sid':sid,'e':1,'open_vote_s':open_s,'eval_s':eval_s,
                    'opened_postings':sum(len(v) for v in opened),'hit_count':int(np.count_nonzero(votes))},candidate_ids=ids,Ydata=y))
                # Retain only information already in the server's declared view.
                np.savez(ROOT/'server'/f'view_{sid}.npz',labels=np.array(labels),positions=np.array(positions,dtype=np.uint64),
                    byte_lengths=np.array(lengths,dtype=np.uint64),opened_ids=np.concatenate(opened),votes=votes,candidate_ids=ids)
                history.append({'sid':sid,'open_vote_s':open_s,'candidate_eval_s':eval_s,'candidate_count':len(ids)})
            else:raise ValueError('invalid message kind')
    finally:
        conn.close();sock.close();json_write(ROOT/'server/server_run.json',{'queries':history,'remaining_sessions':len(sessions)})
        (ROOT/'server/ready.json').unlink(missing_ok=True)
    log('server stopped')

if __name__=='__main__':main()
