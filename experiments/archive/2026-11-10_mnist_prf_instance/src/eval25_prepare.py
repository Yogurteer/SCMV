"""Freeze 20 old + 980 new held-out test queries and plaintext ground truth."""
from eval25_base import *

def main():
    EVAL.mkdir(mode=0o700,exist_ok=False)
    for name in ['data','reference','raw','traces','logs','results']:(EVAL/name).mkdir(mode=0o700)
    started=time.perf_counter();original=np.load(ROOT/'inputs/mnist_original.npz');prov=np.load(ROOT/'inputs/q_provenance.npz')
    old_ids=prov['source_test_id'];old_labels=prov['label'];assert len(old_ids)==20
    dbq=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r');perm=np.load(ROOT/'public/pixel_permutation.npy')
    seen={hashlib.sha256(row.tobytes()).digest() for row in dbq}
    q_old=np.load(ROOT/'inputs/q.npy');qb_old=np.load(ROOT/'inputs/q_quantized.npy')
    q_seen={hashlib.sha256(row.tobytes()).digest() for row in qb_old};assert not q_seen&seen
    rng=np.random.default_rng(2026111025);new_ids=[];duplicates_db=0;duplicates_query=0
    for label_ in range(10):
        choices=rng.permutation(np.flatnonzero(original['y_test']==label_));accepted=0
        for idx in choices:
            if int(idx) in set(old_ids.tolist()):continue
            vec=normalize(original['x_test'][idx:idx+1],perm)[0];bar=quantize(vec);digest=hashlib.sha256(bar.tobytes()).digest()
            if digest in seen:duplicates_db+=1;continue
            if digest in q_seen:duplicates_query+=1;continue
            q_seen.add(digest);new_ids.append(int(idx));accepted+=1
            if accepted==98:break
        assert accepted==98
    new_ids=np.array(new_ids,dtype=np.int32);new_ids=new_ids[rng.permutation(len(new_ids))]
    ids=np.r_[old_ids,new_ids].astype(np.int32);labels=original['y_test'][ids];images=original['x_test'][ids]
    q=np.concatenate([q_old,normalize(images[20:],perm)]);qb=np.concatenate([qb_old,quantize(q[20:])])
    assert len(set(ids.tolist()))==1000 and len(q_seen)==1000
    assert np.all(np.bincount(labels,minlength=10)==100)
    np.save(EVAL/'data/q.npy',q);np.save(EVAL/'data/q_quantized.npy',qb);np.save(EVAL/'data/q_images.npy',images)
    np.savez(EVAL/'data/provenance.npz',source_test_id=ids,label=labels,is_original=np.arange(1000)<20)
    json_write(EVAL/'configuration.json',dict(t=25,B=500,N=100000,d=784,k=10,g=8,h=49,a=50,H=800,
        p=P,Delta=8192,ell=785,kappa=785,n=1599,b=41,s=39,threads=4,
        queries_total=1000,original_queries=20,new_queries=980,query_sampling_seed=2026111025,
        new_queries_per_class=98,query_duplicates_db_rejected=duplicates_db,query_duplicates_query_rejected=duplicates_query,
        unchanged_EDB_manifest=json.loads((ROOT/'server/EDB_manifest.json').read_text()),
        mode_names=MODENAMES,warmup_per_mode=WARMUP,
        codebook_policy='Two-round online client does not use centroid coordinates. One-round uses the same quantized codebook in trusted client RAM; no publication to server.',
        parameter_selection='Only t=25,B=500 evaluated; old 20 were used in prior exploratory selection; new 980 held out until this run.',
        timing_scope='Normalized/quantized q to final Top-10, in-memory EDB, localhost TCP. Offline/precompute, query preparation, correctness checks, trace disk writes and WAN excluded.'))
    log('1000 queries frozen: old 20 + new 980; class balanced, no DB/query exact overlaps')
    cb=np.load(ROOT/'audit/private_codebook.npz')['quantized'];tables=plain_tables()
    cids=np.full((1000,500),np.iinfo(np.uint32).max,dtype=np.uint32);cscores=np.zeros((1000,500),dtype=np.int64)
    counts=np.empty(1000,dtype=np.int32);ctrdist=np.empty((1000,800),dtype=np.int64)
    results=np.empty((1000,10),dtype=np.uint32);probes_all=np.empty((1000,8,25),dtype=np.uint16)
    opened=np.empty(1000,dtype=np.int64);hits=np.empty(1000,dtype=np.int32)
    for qi in range(1000):
        dist=plain_ctr_dist(qb[qi],cb);probes=probes_from_dist(dist);votes=np.zeros(100000,dtype=np.uint16);postings=0
        for u in range(8):
            for cell in probes[u]:
                pp=tables[u][int(cell)];votes[pp]+=1;postings+=len(pp)
        ii=choose_candidates(votes);ss=dbq[ii].astype(np.int64)@qb[qi].astype(np.int64)
        count=len(ii);cids[qi,:count]=ii;cscores[qi,:count]=ss;counts[qi]=count
        ctrdist[qi]=dist;probes_all[qi]=probes;results[qi]=topk(ii,ss);opened[qi]=postings;hits[qi]=np.count_nonzero(votes)
        if qi%100==0:log(f'plaintext same-flow reference {qi}/1000')
    np.savez(EVAL/'reference/same_flow.npz',candidate_ids=cids,candidate_scores=cscores,candidate_counts=counts,
        center_distances=ctrdist,probe_cells=probes_all,top10_ids=results,opened_postings=opened,hit_count=hits)
    gtq=np.empty((1000,10),dtype=np.uint32);gtf=np.empty((1000,10),dtype=np.uint32)
    db_float=np.load(ROOT/'inputs/db.npy',mmap_mode='r');dbqf=dbq.astype(np.float64)
    for lo in range(0,1000,50):
        hi=min(lo+50,1000);qs=qb[lo:hi].astype(np.float64)
        qscore=np.rint(dbqf@qs.T).astype(np.int64);fscore=db_float@q[lo:hi].T
        for j in range(hi-lo):
            gtq[lo+j]=exact_full_top10(qscore[:,j]);gtf[lo+j]=exact_full_top10(fscore[:,j])
        log(f'exact full scan ground truth {hi}/1000')
    oldgt=np.load(ROOT/'results/full_scan_ground_truth.npz')
    assert np.array_equal(gtq[:20],oldgt['quantized_top10_ids'])
    assert np.array_equal(gtf[:20],oldgt['float_cosine_top10_ids'])
    np.savez(EVAL/'reference/full_scan_ground_truth.npz',quantized_top10_ids=gtq,float_top10_ids=gtf)
    recalls_q=np.array([len(set(result)&set(gt))/10 for result,gt in zip(results,gtq)])
    recalls_f=np.array([len(set(result)&set(gt))/10 for result,gt in zip(results,gtf)])
    json_write(EVAL/'results/preparation.json',dict(seconds=time.perf_counter()-started,
        recall_quantized_old=float(recalls_q[:20].mean()),recall_quantized_new=float(recalls_q[20:].mean()),
        recall_float_old=float(recalls_f[:20].mean()),recall_float_new=float(recalls_f[20:].mean()),
        candidates_min=int(counts.min()),candidates_max=int(counts.max()),
        opened_postings_mean=float(opened.mean()),hit_count_mean=float(hits.mean()),
        status='complete',input_hashes={name:sha_file(EVAL/'data'/name) for name in ['q.npy','q_quantized.npy','provenance.npz']}))
    log('PREPARED '+json.dumps(json.loads((EVAL/'results/preparation.json').read_text())))

if __name__=='__main__':main()
