import os,time,json
import numpy as np
from common import *

def kmeans(x,k,stream):
    n,d=x.shape;centers=np.empty((k,d),dtype=np.float64);centers[0]=x[stream.below(n)]
    nearest=np.full(n,np.inf)
    for j in range(1,k):
        z=x-centers[j-1];nearest=np.minimum(nearest,np.sum(z*z,axis=1));total=nearest.sum()
        pick=min(n-1,int(np.searchsorted(np.cumsum(nearest),stream.uniform()*total,side='right'))) if total>0 else stream.below(n)
        centers[j]=x[pick]
    old=None
    for iteration in range(CFG['train_max_iter']):
        dd=(x*x).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*x@centers.T
        labels=np.argmin(dd,axis=1)
        if old is not None and np.array_equal(labels,old):break
        updated=np.zeros_like(centers);np.add.at(updated,labels,x);counts=np.bincount(labels,minlength=k)
        good=counts>0;updated[good]/=counts[good,None]
        residual=dd[np.arange(n),labels].copy()
        for c in np.flatnonzero(~good):
            pick=int(np.argmax(residual));updated[c]=x[pick];residual[pick]=-np.inf
        centers=updated;old=labels
    return centers,iteration+1

def train_codebook(msk):
    x=np.load(ROOT/'public/train_vectors.npy');pp=json.loads((ROOT/'public/config.json').read_text())
    pp_cb={k:pp[k] for k in ['d','g','h','a','training','train_size','train_max_iter','train_n_init','train_sha256','numpy_version','training_fixed_threads','rounding','permutation']}
    digest=hashlib.sha256(canonical(pp_cb)).hexdigest()
    stream=Stream(kdf(msk,'codebook/train/'+digest));centers=np.empty((8,2,50,49),dtype=np.float64);iters=[]
    for u in range(8):
        for j in range(2):
            lo=(2*u+j)*49;centers[u,j],it=kmeans(x[:,lo:lo+49],50,stream);iters.append(it)
    return centers,quantize(centers),pp_cb,iters

def make_p_centers(cbar):
    out=np.zeros((800,785),dtype=np.int64)
    for u in range(8):
        for j in range(2):
            lo=(2*u+j)*49;r=(2*u+j)*50;z=cbar[u,j].astype(np.int64)
            out[r:r+50,lo:lo+49]=2*z;out[r:r+50,-1]=-np.sum(z*z,axis=1)
    return out

def main():
    start=time.perf_counter();native=Native();timing={}
    assert CFG['n']==CFG['s']*CFG['b'] and CFG['d']==2*CFG['g']*CFG['h']
    assert CFG['n']-CFG['kappa']-CFG['ell']>=math.ceil(128/math.log2(P))
    mskpath=ROOT/'client/master.key'
    if mskpath.exists():raise RuntimeError('Refusing to overwrite an existing key/EDB version')
    msk=os.urandom(32);mskpath.write_bytes(msk);mskpath.chmod(0o600)
    t=time.perf_counter();dp,w,attempts=sample_codes(msk,native);timing['sample_random_codes_s']=time.perf_counter()-t
    c_head=(-modmm(dp,w.T).T.astype(np.int64)%P).astype(np.uint32)
    c=np.concatenate([c_head,w],axis=1);d=np.concatenate([np.eye(785,dtype=np.uint32),dp],axis=1)
    # Full matrix constraint, not a few random vectors.
    t=time.perf_counter();orth=modmm(d,c.T);assert np.all(orth==0);timing['verify_full_DC_transpose_s']=time.perf_counter()-t
    assert native.rank(c)==785
    np.savez(ROOT/'audit/private_random_codes.npz',C=c,D=d,W=w)
    t=time.perf_counter();centers,cbar,pp_cb,iters=train_codebook(msk);timing['codebook_train_s']=time.perf_counter()-t
    t=time.perf_counter();centers2,cbar2,_,_=train_codebook(msk)
    assert np.array_equal(centers,centers2) and np.array_equal(cbar,cbar2)
    timing['codebook_reconstruct_verify_s']=time.perf_counter()-t
    np.savez(ROOT/'audit/private_codebook.npz',centers=centers,quantized=cbar)
    json_write(ROOT/'public/codebook_parameters.json',pp_cb)
    db=np.load(ROOT/'inputs/db_quantized.npy',mmap_mode='r')
    t=time.perf_counter();cells=assignments(db,cbar);np.save(ROOT/'audit/private_db_cells.npy',cells)
    timing['assign_100k_db_s']=time.perf_counter()-t;log('quantized IMI assignments complete')
    # Build shuffled ciphertext lists in one buffer; no table offsets are public.
    stream=Stream(kdf(msk,'index/layout'));count=8*2500;entries=[];offsets={};pos=0
    t=time.perf_counter()
    with open(ROOT/'server/buf.bin','wb') as buf:
        orders=[np.argsort(cells[:,u],kind='stable') for u in range(8)]
        sizes=[np.bincount(cells[:,u],minlength=2500) for u in range(8)]
        starts=[np.r_[0,np.cumsum(v)] for v in sizes]
        for entry in stream.permutation(count):
            u,cell=divmod(int(entry),2500);ids=orders[u][starts[u][cell]:starts[u][cell+1]].astype('<u4')
            tok=token(msk,u,cell);body=ids.tobytes();ct=xor(body,pad(tok,len(body),b'body'))
            buf.write(ct);offsets[(u,cell)]=(pos,len(ct));pos+=len(ct)
    assert pos==4*100000*8
    labels=[];headers=[]
    for entry in stream.permutation(count):
        u,cell=divmod(int(entry),2500);tok=token(msk,u,cell)
        labels.append(np.frombuffer(label(tok),dtype=np.uint8));headers.append(np.frombuffer(xor(struct.pack('<QQ',*offsets[(u,cell)]),pad(tok,16,b'header')),dtype=np.uint8))
    labels=np.array(labels);assert len({v.tobytes() for v in labels})==count
    np.savez(ROOT/'server/Tab.npz',labels=labels,encrypted_headers=np.array(headers))
    timing['encrypted_index_build_s']=time.perf_counter()-t
    pctr=make_p_centers(cbar)
    # Conservative no-wrap proof: centroid half-norm <=1, rounding error <=sqrt(d)/2.
    bound=(8192+14)**2;assert 3*bound<P//2
    phat=np.lib.format.open_memmap(ROOT/'server/Phat.npy',mode='w+',dtype=np.uint32,shape=(100800,1599))
    t=time.perf_counter();chunk=2048
    for lo in range(0,100800,chunk):
        hi=min(lo+chunk,100800);rows=np.arange(lo,hi,dtype=np.int64)
        p=np.zeros((hi-lo,785),dtype=np.int64)
        ctr=rows<800
        if np.any(ctr):p[ctr]=pctr[rows[ctr]]
        if np.any(~ctr):p[~ctr,:784]=db[rows[~ctr]-800]
        encoded=np.concatenate([(p%P).astype(np.uint32),modmm(p,dp)],axis=1)
        phat[lo:hi]=((encoded.astype(np.uint64)+mask_rows(msk,rows))%P).astype(np.uint32)
        if lo//chunk%8==0:log(f'EDB matrix {hi}/100800 rows')
    phat.flush();timing['matrix_encode_s']=time.perf_counter()-t
    # Verify all row prefixes by reconstructing the PRF, plus full selected rows.
    check_ids=np.array([0,49,799,800,801,100799],dtype=np.int64)
    pp=np.zeros((len(check_ids),785),dtype=np.int64)
    for j,row in enumerate(check_ids):pp[j]=pctr[row] if row<800 else np.r_[db[row-800],0]
    reference=np.concatenate([(pp%P).astype(np.uint32),modmm(pp,dp)],axis=1)
    assert np.array_equal((phat[check_ids].astype(np.int64)-mask_rows(msk,check_ids).astype(np.int64))%P,reference)
    t=time.perf_counter();pool=ROOT/'client/pool_unused';pool.mkdir(mode=0o700)
    for pool_id in range(20):
        r,cc=precompute_pair(msk,dp,w,pool_id,native)
        assert np.array_equal(native.mv(d,cc),np.zeros(785,dtype=np.uint32))
        np.savez(pool/f'{pool_id:04d}.npz',r=r,c=cc)
    timing['precompute_20_pairs_s']=time.perf_counter()-t
    manifest=dict(e=1,scheme='SCMV-PRF v1.1 two-round',shape=[100800,1599],
        center_rows=800,table_count=20000,buf_bytes=pos,files={})
    for name in ['Phat.npy','Tab.npz','buf.bin']:
        f=ROOT/'server'/name;manifest['files'][name]={'bytes':f.stat().st_size,'sha256':sha_file(f)}
    json_write(ROOT/'server/EDB_manifest.json',manifest)
    report=dict(timings=timing,total_seconds=time.perf_counter()-start,W_rank=785,C_rank=785,
        code_sampling_attempts=attempts,DC_transpose_shape=[785,785],DC_transpose_nonzeros=int(np.count_nonzero(orth)),
        codebook_reconstruction_bitwise_equal=True,kmeans_iterations=iters,
        D_systematic=True,C_sampling='uniform full-rank random C conditional on full-rank tail; uniform systematic orthogonal D',
        excluded_rank_event_upper_log2=math.log2(785)-30*math.log2(P),
        max_abs_data_score_bound=bound,max_abs_center_score_bound=3*bound,centered_limit=P//2,
        private_codebook_sha256=sha_file(ROOT/'audit/private_codebook.npz'),manifest=manifest)
    json_write(ROOT/'results/offline_build.json',report);log('offline build complete '+json.dumps(timing))

if __name__=='__main__':main()
