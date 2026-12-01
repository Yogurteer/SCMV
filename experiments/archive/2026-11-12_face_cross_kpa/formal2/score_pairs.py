"""Trusted same-identity linkage evaluation, with fixed common pair sample."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score,roc_curve
R=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--basic',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
lab=np.load(R/'inputs/db_provenance.npz')['label'];excluded=np.load(R/'work/lfw/trusted/anchors/rho0.05_draw0.npz')['ids'];pool=np.setdiff1d(np.arange(len(lab)),excluded);rng=np.random.default_rng(20261112)
groups=[pool[lab[pool]==y] for y in np.unique(lab[pool])];positive=[]
for g in groups:
    for _ in range(10):
        if len(g)>=2:positive.append(rng.choice(g,2,replace=False))
positive=np.array(positive);a0=rng.choice(pool,110000);a1=rng.choice(pool,110000);take=lab[a0]!=lab[a1];negative=np.stack([a0[take][:100000],a1[take][:100000]],axis=1);pairs=np.concatenate([positive,negative]);truth=np.r_[np.ones(len(positive)),np.zeros(len(negative))]
L=np.load(Path(a.basic)/'anonymous_labels.npy');C=sparse.load_npz(Path(a.basic)/'candidate_incidence.npz');u,v=pairs.T
raw=np.zeros(len(u),dtype=np.float32);weighted=raw.copy()
for col in range(L.shape[1]):
    x=L[u,col];hit=(x>=0)&(x==L[v,col]);raw+=hit
    allx=L[:,col];ids,cnt=np.unique(allx[allx>=0],return_counts=True);ix=np.searchsorted(ids,np.maximum(x,0));ix=np.minimum(ix,max(len(ids)-1,0));w=np.zeros(len(x),np.float32)
    if len(ids):w[hit]=np.log((len(lab)+1)/(cnt[ix[hit]]+1))
    weighted+=w
dot=np.asarray(C[u].multiply(C[v]).sum(axis=1)).ravel();n=np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).ravel());cos=dot/np.maximum(n[u]*n[v],1e-12)
res=[]
for name,s in [('candidate_cosine',cos),('opened_shared',raw),('opened_weighted',weighted)]:
    fpr,tpr,_=roc_curve(truth,s);res.append({'method':name,'positive_pairs':len(positive),'negative_pairs':len(negative),'auc':float(roc_auc_score(truth,s)),'tpr_at_fpr_le_0.001':float(tpr[fpr<=.001].max())})
Path(a.out).write_text(json.dumps(res,indent=2));print(json.dumps(res),flush=True)
