"""Public-corpus E4/E5 attacks, using only a bounded attacker view."""
import argparse
from pathlib import Path
import numpy as np

def norm(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def cells(x, centers):
    n=len(x);out=np.empty((n,8),dtype=np.int32)
    for u in range(8):
        halves=[]
        for side in range(2):
            z=x[:,(2*u+side)*32:(2*u+side+1)*32]
            c=centers[u,side]
            d=(z*z).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*z@c.T
            halves.append(np.argmin(d,axis=1))
        out[:,u]=50*halves[0]+halves[1]
    return out

def mapping(proxy, obs, use):
    maps=np.full((8,2500),-1,dtype=np.int32)
    for u in range(8):
        for cell in np.unique(proxy[use,u]):
            j=use[(proxy[use,u]==cell)&(obs[use,u]>=0)]
            if len(j):
                a,n=np.unique(obs[j,u],return_counts=True);maps[u,cell]=a[np.argmax(n)]
    return maps

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--view',required=True);ap.add_argument('--basic-out',required=True);ap.add_argument('--out',required=True);ap.add_argument('--e5',action='store_true');args=ap.parse_args()
    view,out=Path(args.view),Path(args.out);out.mkdir(parents=True,exist_ok=False)
    a=np.load(view/'anchors/anchors.npz');aid=a['ids'].astype(np.int64);av=a['vectors'].astype(np.float32);ay=a['labels'].astype(np.int64)
    unknown=np.load(view/'target_ids.npy').astype(np.int64)
    if not len(aid):
        (out/'not_applicable.txt').write_text('E4/E5 require known anchors')
        return
    L=np.load(Path(args.basic_out)/'anonymous_labels.npy');pub=np.load(view/'public/train_vectors.npy').astype(np.float32)
    ref=np.concatenate([pub,av]);prior=norm(av.mean(0));N=len(L);G=8
    result={'record_ids':unknown}
    # E4: nearest publicly known vector to the observed anchor-derived subspace centers.
    centers=[];labsets=[]
    for u in range(G):
        observed=L[aid,u];labs=np.unique(observed[observed>=0]);labsets.append(labs)
        if not len(labs):centers.append(None);continue
        lo=u*64;z=av[:,lo:lo+64]
        mu=np.stack([z[observed==l].mean(0) for l in labs])
        rr=ref[:,lo:lo+64]
        centers.append(np.maximum((rr*rr).sum(1)[:,None]+(mu*mu).sum(1)[None,:]-2*rr@mu.T,0))
    best=np.full(len(unknown),-1,dtype=np.int32);evidence=np.zeros(len(unknown),dtype=np.int8)
    for lo in range(0,len(unknown),256):
        hi=min(lo+256,len(unknown));score=np.zeros((len(ref),hi-lo),dtype=np.float32);support=np.zeros(hi-lo,dtype=np.int8)
        for u in range(G):
            labs=labsets[u]
            if not len(labs):continue
            obs=L[unknown[lo:hi],u];j=np.searchsorted(labs,obs);valid=(obs>=0)&(j<len(labs))
            valid &= labs[np.minimum(j,len(labs)-1)]==obs
            if valid.any():score[:,valid]+=centers[u][:,j[valid]];support[valid]+=1
        good=support>0
        if good.any():best[lo:hi][good]=np.argmin(score[:,good],axis=0)
        evidence[lo:hi]=support
    v=np.tile(prior,(len(unknown),1));valid=best>=0;v[valid]=ref[best[valid]]
    result.update(e4_vector=norm(v),e4_candidate=best,e4_evidence=evidence,e4_fallback=(~valid).astype(np.uint8))
    if args.e5:
        Z=np.load(view/'public/proxy_codebooks.npz')['centers'].astype(np.float32)
        if Z.shape!=(4,8,2,50,32):raise RuntimeError('proxy cache shape mismatch')
        anchor_cells=[cells(av,z) for z in Z]
        # Identity-grouped validation never exposes unknown target truth.
        ids=np.unique(ay); val_ids=ids[::5]; val=np.flatnonzero(np.isin(ay,val_ids));train=np.flatnonzero(~np.isin(ay,val_ids))
        quality=[]
        for ac in anchor_cells:
            m=mapping(ac,L[aid],train);correct=total=0
            for u in range(G):
                actual=L[aid[val],u]; pred=m[u,ac[val,u]];good=(actual>=0)&(pred>=0)
                total+=int(good.sum());correct+=int((actual[good]==pred[good]).sum())
            quality.append(correct/total if total else 0.)
        which=int(np.argmax(quality));mp=mapping(anchor_cells[which],L[aid],np.arange(len(aid)))
        rc=cells(ref,Z[which]);pred=np.stack([mp[u,rc[:,u]] for u in range(G)],axis=1)
        score=np.zeros((len(unknown),len(ref)),dtype=np.float32)
        for u in range(G):
            obs=L[unknown,u];alllabs=L[:,u];labs,cnt=np.unique(alllabs[alllabs>=0],return_counts=True)
            for lab,count in zip(labs,cnt):
                ti=np.flatnonzero(obs==lab);ri=np.flatnonzero(pred[:,u]==lab)
                if len(ti) and len(ri):score[np.ix_(ti,ri)]+=np.log((N+1)/(count+1))
        ix=np.argmax(score,axis=1);ev=score[np.arange(len(unknown)),ix];fallback=ev<=0
        v=ref[ix].copy();v[fallback]=prior;ix[fallback]=-1
        result.update(e5_vector=norm(v),e5_candidate=ix.astype(np.int32),e5_evidence=ev,
                      e5_fallback=fallback.astype(np.uint8),e5_proxy=np.array(which),e5_validation=np.array(quality))
    np.savez_compressed(out/'public_predictions.npz',**result)
    print('PUBLIC_ATTACK_COMPLETE',len(unknown),'E5',args.e5,flush=True)

if __name__=='__main__':main()
