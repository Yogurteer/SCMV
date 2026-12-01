"""Learn opaque segment labels from known plaintexts and search a public corpus."""
import hashlib
import json
import os
import time
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from evaluate_anchors import predict, score_summary

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
K = 10

def nearest_train(x, train):
    """1-NN in the 98 public permuted coordinates of one segment."""
    penalty = np.sum(train*train, axis=1)
    result = np.empty(len(x), np.int32)
    for start in range(0, len(x), 512):
        score = 2.0 * (x[start:start+512] @ train.T) - penalty[None,:]
        result[start:start+512] = np.argmax(score, axis=1)
    return result

def main():
    start=time.time()
    targets=np.load(OUT/"results/evaluation_target_ids.npy"); n=len(targets)
    db=np.load(ROOT/"inputs/db.npy",mmap_mode="r")
    dbimg=np.load(ROOT/"inputs/db_images.npy",mmap_mode="r")
    prov=np.load(ROOT/"inputs/db_provenance.npz"); labels=prov["label"]; source=prov["source_train_id"]
    tv=np.asarray(db[targets],dtype=np.float32)
    ti=np.asarray(dbimg[targets],dtype=np.float32).reshape(n,784)/255
    tl=labels[targets]
    pv=np.asarray(np.load(ROOT/"public/train_vectors.npy"),dtype=np.float32)
    pi=np.asarray(np.load(ROOT/"public/train_images.npy"),dtype=np.float32).reshape(-1,784)/255
    pids=np.load(ROOT/"public/train_source_ids.npy")
    mn=np.load(ROOT/"inputs/mnist_original.npz")
    pl=mn["y_train"][pids].astype(np.int16)
    assert not np.intersect1d(source, pids).size
    priorv, priorimg, priorcls=pv.mean(axis=0),pi.mean(axis=0),int(np.bincount(pl,minlength=10).argmax())
    oracle=tv@pv.T
    ideal=np.argpartition(-oracle,K-1,axis=1)[:,:K]
    fixed_random=np.tile(np.arange(K),(n,1))
    random_recall=np.any(fixed_random[:,:,None]==ideal[:,None,:],axis=2).sum(axis=1)/K
    del oracle
    all_inputs=np.concatenate([pv,tv],axis=0)
    disclosures={t:np.load(OUT/"views"/f"disclosed_T{t}.npz")["id_label"] for t in (100,1000,10000)}
    path=OUT/"results/quantizer_metrics.jsonl"
    with path.open("w",encoding="utf8") as f:
        for count in (100,1000,5000):
            for rep in (1,2,3):
                anchors=np.load(OUT/"results"/f"anchors_{count}_r{rep}.npy")
                av=np.asarray(db[anchors],dtype=np.float32)
                same=np.isin(source[targets],source[anchors])
                bv=np.broadcast_to(priorv,(n,784)); bi=np.broadcast_to(priorimg,(n,784)); bc=np.full(n,priorcls)
                base,_=score_summary(targets,bc,bv,bi,tl,tv,ti,random_recall,np.zeros(n,bool),same)
                f.write(json.dumps(dict(rho=count/100000,anchors=count,replicate=rep,T=0,method="public_prior",**base))+"\n");f.flush()
                np.savez_compressed(OUT/"recon"/f"public_prior_a{count}_r{rep}.npz",images=np.rint(np.clip(bi[:128],0,1)*255).astype(np.uint8))
                cache={}
                for t in (100,1000,10000):
                    disclosed=disclosures[t]
                    predicted=np.empty((len(all_inputs),8),np.int16)
                    diag=[]
                    for u in range(8):
                        cell=disclosed[anchors,u]; mask=cell>=0
                        assert mask.any()
                        cachekey=(u,hashlib.sha256(mask.tobytes()).digest())
                        if cachekey not in cache:
                            sl=slice(u*98,(u+1)*98)
                            nn=nearest_train(all_inputs[:,sl],av[mask,sl])
                            cache[cachekey]=cell[mask][nn]
                        predicted[:,u]=cache[cachekey]
                        target_visible=disclosed[targets,u]>=0
                        diag.append(float(np.mean(predicted[10000:,u][target_visible]==disclosed[targets,u][target_visible])))
                    matches=np.zeros((n,len(pv)),np.uint8)
                    for u in range(8):
                        target_cell=disclosed[targets,u]
                        matches+=((target_cell[:,None]>=0)&(target_cell[:,None]==predicted[None,:10000,u]))
                    chosen,valid,cls,vect,img,coverage=predict(matches,pv,pi,pl,priorv,priorimg,priorcls)
                    recall=(np.any(chosen[:,:,None]==ideal[:,None,:],axis=2)&valid).sum(axis=1)/K
                    stats,raw=score_summary(targets,cls,vect,img,tl,tv,ti,recall,coverage,same)
                    record=dict(rho=count/100000,anchors=count,replicate=rep,T=t,method="learned_quantizer_public_search",
                                heldout_segment_label_accuracy=float(np.mean(diag)),**stats)
                    f.write(json.dumps(record)+"\n");f.flush()
                    np.savez_compressed(OUT/"results"/f"individual_quantizer_a{count}_r{rep}_t{t}.npz",target_ids=targets,metrics=raw)
                    np.savez_compressed(OUT/"recon"/f"quantizer_a{count}_r{rep}_t{t}.npz",images=np.rint(np.clip(img[:128],0,1)*255).astype(np.uint8))
                    print(json.dumps({"rho":count/100000,"rep":rep,"T":t,"acc":round(stats["accuracy"],4),
                                      "cos":round(stats["cosine"],4),"segment_acc":round(np.mean(diag),4),
                                      "elapsed_s":round(time.time()-start,1)}),flush=True)
    (OUT/"results/quantizer_config.json").write_text(json.dumps({"classifier":"1-NN per public 98-dimensional segment",
      "public_reference_count":len(pv),"source_overlap_db":0,"top_k":10,
      "true_unknown_features_used_only_for_metric_evaluation":True,"seconds":time.time()-start},indent=2),encoding="utf8")

if __name__=="__main__":
    main()
