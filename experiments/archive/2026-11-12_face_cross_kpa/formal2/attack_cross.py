"""Attacks use only the provided per-condition view; no target truth is read."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'harness/src'))
from attack_main import load_leakage

def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def outputs_from_scores(scores, anchor_ids, anchor_vec, anchor_y, prior):
    # Rows are unknown records; columns are anchors sorted by actual DB ID.
    n, na = scores.shape
    k = min(10, na)
    if not na:
        return {'vector': np.tile(prior, (n, 1)), 'label': np.full(n, -1),
                'top_anchor': np.full(n, -1), 'evidence': np.zeros(n),
                'fallback': np.ones(n, dtype=np.uint8)}
    best = np.argmax(scores, axis=1)
    ev = scores[np.arange(n), best]
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(scores, idx, axis=1)
    vals = np.maximum(vals, 0)
    weights = vals / np.maximum(vals.sum(axis=1, keepdims=True), 1e-12)
    v = np.einsum('nk,nkd->nd', weights, anchor_vec[idx], optimize=True)
    fallback = ev <= 0
    v[fallback] = prior
    v = normalize(v)
    y = anchor_y[best].astype(np.int64)
    if len(anchor_y):
        labels, counts = np.unique(anchor_y, return_counts=True)
        y[fallback] = labels[np.argmax(counts)]
    top = anchor_ids[best].astype(np.int64)
    top[fallback] = -1
    return {'vector': v, 'label': y, 'top_anchor': top,
            'evidence': ev, 'fallback': fallback.astype(np.uint8)}

def ridge_static(x, y, groups, x_test_loader, n_test):
    """Identity-grouped CV with validation rows excluded from fitting."""
    from sklearn.model_selection import GroupKFold
    from scipy.linalg import eigh
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    candidates = [0.001, 0.01, 0.1, 1.0]
    losses = np.zeros(len(candidates)); folds = 0
    if len(np.unique(groups)) >= 3:
        splitter = GroupKFold(n_splits=3)
        for tr, va in splitter.split(x, groups=groups):
            mu=x[tr].mean(0); sd=x[tr].std(0)+1e-8
            z=(x[tr]-mu)/sd; zv=(x[va]-mu)/sd
            ym=y[tr].mean(0); yc=y[tr]-ym
            K=z@z.T; eig,U=eigh(K,check_finite=False); uy=U.T@yc
            cross=zv@z.T
            for j,rel in enumerate(candidates):
                pred=cross@(U@(uy/(eig[:,None]+rel*len(tr))))+ym
                losses[j]+=np.mean((pred-y[va])**2)
            folds+=1
    best=candidates[int(np.argmin(losses))] if folds else 0.1
    mu=x.mean(0);sd=x.std(0)+1e-8;z=(x-mu)/sd;ym=y.mean(0)
    K=z@z.T; eig,U=eigh(K,check_finite=False)
    dual=U@((U.T@(y-ym))/(eig[:,None]+best*len(x)))
    pred=np.empty((n_test,y.shape[1]),dtype=np.float32)
    for lo in range(0,n_test,512):
        hi=min(n_test,lo+512);test=(x_test_loader(lo,hi).astype(np.float64)-mu)/sd
        pred[lo:hi]=((test@z.T)@dual+ym).astype(np.float32)
    return normalize(pred),best,losses/max(folds,1),folds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--view', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    view, out = Path(args.view), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((view / 'manifest.json').read_text())
    N, G, T, t = int(cfg['N']), int(cfg['g']), int(cfg['T']), int(cfg['t'])
    a = np.load(view / 'anchors/anchors.npz')
    aid, avec, ay = a['ids'].astype(np.int64), a['vectors'].astype(np.float32), a['labels'].astype(np.int64)
    unknown = np.load(view / 'target_ids.npy').astype(np.int64)
    pub = np.load(view / 'public/train_vectors.npy', mmap_mode='r')
    prior = normalize(avec.mean(axis=0) if len(aid) else np.asarray(pub).mean(axis=0))
    (out / 'manifest.json').write_text(json.dumps({'N':N,'T':T,'rho':cfg['rho'],
       'anchors':len(aid),'unknown':len(unknown),'input_view':view.name,
       'methods':['P0','E0_knn','E0_ridge','E2','E3','E3w'],
       'note':'E4/E5 and generator selection require separate implementation'}, indent=2))
    result = {'record_ids': unknown, 'prior': prior}
    if T:
        L,V,C = load_leakage(view, 'trace_301', T, N, G, t)
    else:
        L = np.full((N,G),-1,dtype=np.int32)
        V = sparse.csr_matrix((N,1),dtype=np.float32)
        C = sparse.csr_matrix((N,1),dtype=np.float32)
    np.save(out/'anonymous_labels.npy',L)
    sparse.save_npz(out/'candidate_incidence.npz',C)
    if len(aid):
        if T == 0:
            phat = np.load(view/'encrypted/Phat.npy',mmap_mode='r')
            p, H = int(cfg['p']), int(cfg['H'])
            def row(ids):
                x = np.asarray(phat[H+ids],dtype=np.float64)
                return np.where(x>p//2,x-p,x).astype(np.float32)
            xa_raw=row(aid);xa = normalize(xa_raw)
            best_scores = np.zeros((len(unknown),len(aid)), dtype=np.float32)
            for lo in range(0,len(unknown),512):
                hi=min(lo+512,len(unknown));best_scores[lo:hi] = normalize(row(unknown[lo:hi])) @ xa.T
            best_scores = np.maximum(best_scores, 0)
            e0=outputs_from_scores(best_scores,aid,avec,ay,prior)
            for k,v in e0.items():result['e0_knn_'+k]=v
            rv,alpha,cv,folds=ridge_static(xa_raw,avec,ay,lambda lo,hi:row(unknown[lo:hi]),len(unknown))
            result['e0_ridge_vector']=rv;result['e0_ridge_alpha_relative']=np.array(alpha)
            result['e0_ridge_cv_mse']=np.asarray(cv);result['e0_ridge_cv_folds']=np.array(folds)
        if T:
            e2=(C[unknown] @ C[aid].T).toarray().astype(np.float32)
            norm=np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).reshape(-1))
            e2/=np.maximum(norm[unknown,None]*norm[aid][None,:],1e-12)
            for k,v in outputs_from_scores(e2,aid,avec,ay,prior).items():result['e2_'+k]=v
            del e2
            s3=np.zeros((len(unknown),len(aid)),dtype=np.float32)
            s3w=np.zeros_like(s3)
            for u in range(G):
                la=L[aid,u]; lu=L[unknown,u]
                match=(lu[:,None]==la[None,:]) & (lu[:,None]>=0) & (la[None,:]>=0)
                s3+=match
                valid=L[:,u]; unique, counts=np.unique(valid[valid>=0],return_counts=True)
                table=dict(zip(unique.tolist(),counts.tolist()))
                weight=np.array([np.log((N+1)/(table.get(int(x),N)+1)) if x>=0 else 0 for x in la],dtype=np.float32)
                s3w+=match*weight[None,:]
            for prefix,S in [('e3',s3),('e3w',s3w)]:
                for k,v in outputs_from_scores(S,aid,avec,ay,prior).items():result[prefix+'_'+k]=v
    np.savez_compressed(out/'predictions.npz',**result)
    print(json.dumps({'T':T,'rho':cfg['rho'],'unknown':len(unknown),'anchors':len(aid),
                      'outputs':sorted(result)}),flush=True)

if __name__ == '__main__':
    main()
