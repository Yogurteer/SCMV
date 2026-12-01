"""Fixed-parameter evaluation; original config/results/EDB are immutable."""
from common import *
CFG.update(t=25,B=500)
EVAL=ROOT/'eval_t25_b500_1000_20261110'
MODES=[('plain',2),('cipher',2),('plain',1),('cipher',1)]
MODENAMES=[f'{mode}_{rounds}round' for mode,rounds in MODES]
COUNT=1000
WARMUP=20

def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    return dict(mean=float(a.mean()),p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),
                min=float(a.min()),max=float(a.max()))

def bootstrap_ci(values,labels,seed=2026111001):
    rng=np.random.default_rng(seed);draws=np.zeros(5000,dtype=np.float64);labels=np.asarray(labels)
    for label_ in sorted(set(labels.tolist())):
        z=np.asarray(values)[labels==label_]
        draws+=rng.choice(z,size=(5000,len(z)),replace=True).mean(1)*len(z)/len(values)
    return [float(v) for v in np.percentile(draws,[2.5,97.5])]

def plain_tables():
    cells=np.load(ROOT/'audit/private_db_cells.npy');tables=[]
    for u in range(8):
        order=np.argsort(cells[:,u],kind='stable');counts=np.bincount(cells[:,u],minlength=2500);st=np.r_[0,np.cumsum(counts)]
        tables.append([order[st[j]:st[j+1]].astype(np.uint32) for j in range(2500)])
    return tables

def decode_profile(msk,rows,y,qt,alpha,native):
    t=time.perf_counter();r=mask_rows(msk,rows);rho=native.mv(r,qt);mask_s=time.perf_counter()-t
    t=time.perf_counter();iv=np.array([pow(int(a),P-2,P) for a in alpha],dtype=np.uint32)
    result=centered((native.mv(y,iv).astype(np.int64)-rho.astype(np.int64))%P);decode_s=time.perf_counter()-t
    return result,mask_s,decode_s

def exact_full_top10(vals):
    # Select the score boundary, then resolve EVERY boundary tie by ID.
    cut=np.partition(vals,len(vals)-10)[len(vals)-10]
    above=np.flatnonzero(vals>cut);ties=np.flatnonzero(vals==cut)
    chosen=np.r_[above,ties[:10-len(above)]]
    return topk(chosen,vals[chosen])
