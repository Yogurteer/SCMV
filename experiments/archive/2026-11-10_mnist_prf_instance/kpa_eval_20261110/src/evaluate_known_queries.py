"""Can known plaintext queries predict opaque probe tokens of held-out queries?"""
import json
import os
import time
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parents[1]

def main():
    start=time.time()
    order=np.load(OUT/"views/query_test_order.npy")
    src=np.load(ROOT/"inputs/mnist_original.npz")
    perm=np.load(ROOT/"public/pixel_permutation.npy")
    q=src["x_test"][order].reshape(-1,784)[:,perm].astype(np.float32)
    q/=np.linalg.norm(q,axis=1)[:,None]
    probes=np.load(OUT/"views/probes_opaque.npy")
    with (OUT/"results/known_query_metrics.jsonl").open("w",encoding="utf8") as f:
        for T in (100,1000,10000):
            for rho in (0.001,0.01,0.05):
                known_n=round(T*rho)
                for rep in (1,2,3):
                    rng=np.random.default_rng(2026111+T*7+known_n*3+rep)
                    order2=rng.permutation(T); known=order2[:known_n]; held=order2[known_n:][:500]
                    random_ties=rng.permutation(2500)
                    priority=np.empty(2500,np.int32);priority[random_ties]=np.arange(2500)
                    prior_results=[];knn_results=[]
                    for u in range(8):
                        if known_n:
                            freq=np.bincount(probes[known,u].reshape(-1),minlength=2500)
                        else:freq=np.zeros(2500,np.int64)
                        prior_order=np.lexsort((priority,-freq))[:75]
                        prior_results.extend([len(np.intersect1d(p,prior_order,assume_unique=True))/75 for p in probes[held,u]])
                        if known_n:
                            qt=q[held,u*98:(u+1)*98]; qk=q[known,u*98:(u+1)*98]
                            sims=2*(qt@qk.T)-np.sum(qk*qk,axis=1)[None,:]
                            neighbors=np.argpartition(-sims,min(4,known_n-1),axis=1)[:,:min(5,known_n)]
                        for j in range(len(held)):
                            score=np.zeros(2500,np.int32)
                            if known_n:
                                score+=np.bincount(probes[known[neighbors[j]],u].reshape(-1),minlength=2500)
                            prediction=np.lexsort((priority,-freq,-score))[:75]
                            knn_results.append(len(np.intersect1d(probes[held[j],u],prediction,assume_unique=True))/75)
                    result=dict(T=T,query_known_fraction=rho,known_queries=known_n,replicate=rep,
                                heldout_queries=len(held),segments=8,probes_per_segment=75,
                                random_expected=75/2500,frequency_baseline=float(np.mean(prior_results)),
                                nearest_known_query_model=float(np.mean(knn_results)),
                                interpretation="prediction of opaque probe tokens for held-out plaintext queries, not ciphertext key recovery")
                    f.write(json.dumps(result)+"\n");f.flush()
                    print(json.dumps(result),flush=True)
    print("seconds",round(time.time()-start,2),flush=True)
if __name__=="__main__":main()
