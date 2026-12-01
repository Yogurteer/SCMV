"""Recall@10 for ID-to-ID neighbors over all 100k DB rows, no anchors needed."""
import json
import os
import time
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
os.environ.setdefault("OMP_NUM_THREADS","4")
import numpy as np
from scipy.sparse import csr_matrix
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]
N=100000; K=10

def main():
    start=time.time()
    targets=np.load(OUT/"results/evaluation_target_ids.npy")
    db=np.asarray(np.load(ROOT/"inputs/db.npy",mmap_mode="r"),dtype=np.float32)
    queries=db[targets]
    rng=np.random.default_rng(2026111007)
    perm=rng.permutation(N); inverse=np.empty(N,np.int32);inverse[perm]=np.arange(N)
    db=db[perm]
    ideal=np.empty((len(targets),K),np.int32)
    for lo in range(0,len(targets),100):
        hi=min(lo+100,len(targets))
        s=queries[lo:hi]@db.T
        s[np.arange(hi-lo),inverse[targets[lo:hi]]]=-np.inf
        ideal[lo:hi]=perm[np.argpartition(-s,K-1,axis=1)[:,:K]]
    np.save(OUT/"results/full_database_true_nn10.npy",ideal)
    candidates=np.load(OUT/"views/candidates.npy",mmap_mode="r")
    result=[]
    for T in (100,1000,10000):
        c=candidates[:T]
        row=np.repeat(np.arange(T,dtype=np.int32),300)
        b=csr_matrix((np.ones(len(row),np.int32),(row,c.reshape(-1))),shape=(T,N))
        g=(b[:,targets].T@b).tocsr()
        graph_recall=np.zeros(len(targets)); graph_cov=np.zeros(len(targets),bool)
        for i in range(len(targets)):
            idx=g.indices[g.indptr[i]:g.indptr[i+1]]
            val=g.data[g.indptr[i]:g.indptr[i+1]]
            keep=idx!=targets[i]; idx,val=idx[keep],val[keep]
            if len(idx):
                # Random but deterministic tie order, independent of plaintext.
                order=np.lexsort((inverse[idx],-val))[:K]
                graph_recall[i]=np.isin(idx[order],ideal[i]).sum()/K
                graph_cov[i]=True
        rec={"T":T,"method":"candidate_graph","target_count":len(targets),
             "recall10_all_db":float(graph_recall.mean()),"coverage":float(graph_cov.mean()),
             "covered_recall10":float(graph_recall[graph_cov].mean()) if graph_cov.any() else None,
             "random_baseline_expectation":10/(N-1)}
        result.append(rec);print(json.dumps(rec),flush=True)
        view=np.load(OUT/"views"/f"disclosed_T{T}.npz")["id_label"]
        ordered=view[perm]
        recall=np.zeros(len(targets));coverage=np.zeros(len(targets),bool)
        for lo in range(0,len(targets),50):
            hi=min(lo+50,len(targets)); target=view[targets[lo:hi]]
            weights=np.zeros((hi-lo,N),np.uint8)
            for u in range(8):
                weights+=((target[:,None,u]>=0)&(target[:,None,u]==ordered[None,:,u]))
            weights[np.arange(hi-lo),inverse[targets[lo:hi]]]=0
            chosen=np.argpartition(-weights.astype(np.int16),K-1,axis=1)[:,:K]
            vals=np.take_along_axis(weights,chosen,axis=1)
            for j in range(hi-lo):
                hits=perm[chosen[j,vals[j]>0]]
                recall[lo+j]=np.isin(hits,ideal[lo+j]).sum()/K
                coverage[lo+j]=len(hits)>0
        rec={"T":T,"method":"opened_postings","target_count":len(targets),
             "recall10_all_db":float(recall.mean()),"coverage":float(coverage.mean()),
             "covered_recall10":float(recall[coverage].mean()) if coverage.any() else None,
             "random_baseline_expectation":10/(N-1)}
        result.append(rec);print(json.dumps(rec),flush=True)
    (OUT/"results/full_neighbor_metrics.json").write_text(json.dumps({"results":result,"seconds":time.time()-start,
       "reference":"float L2-normalized vector cosine over all 100000 DB rows excluding self",
       "query_trace_repetitions":1,"target_sample":len(targets)},indent=2),encoding="utf8")
if __name__=="__main__":main()
