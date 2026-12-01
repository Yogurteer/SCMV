"""ctypes interface to the byte-for-byte compatible batched kernels."""
from eval25_base import *
import ctypes
OUT=ROOT/'mvp_t25_b500_fast_20261110'

class Fast:
    def __init__(self,threads=4,mask_key=None):
        self.lib=ctypes.CDLL(str(ROOT/'src/libmvp_fast.so'));p=ctypes.c_void_p;i=ctypes.c_int;u=ctypes.c_uint64
        signatures={
            'fast_threads':[i], 'fast_partition':[p,p,i], 'fast_mask_rows':[p,p,i,i,p],
            'fast_mask_dot':[p,p,i,i,p,p], 'fast_mv':[p,p,p,i,i], 'fast_query':[p,p,p,p,p,p],
            'fast_decode':[p,p,p,p,i], 'fast_center_rho':[p,p,p,p], 'fast_blocks':[p,p,p,p,p,i],
            'fast_probes':[p,p,p], 'fast_tokens':[p,p,p,p], 'fast_index_create':[p,p,i,p,u],
            'fast_index_free':[p], 'fast_index_search':[p,p,p,p,p]}
        for name,args in signatures.items():getattr(self.lib,name).argtypes=args
        self.lib.fast_index_create.restype=p;self.lib.fast_index_search.restype=i
        self.lib.fast_threads(threads);self.threads=threads
        self.maskkey=np.frombuffer(mask_key,dtype=np.uint8).copy() if mask_key is not None else None
    def partition(self,seed):
        seed=np.frombuffer(seed,dtype=np.uint8);out=np.empty(1599,dtype=np.int64)
        self.lib.fast_partition(seed.ctypes.data,out.ctypes.data,1599);return out.reshape(39,41)
    def masks(self,rows):
        rows=np.ascontiguousarray(rows,dtype=np.int64);out=np.empty((len(rows),1599),dtype=np.uint32)
        self.lib.fast_mask_rows(self.maskkey.ctypes.data,rows.ctypes.data,len(rows),1599,out.ctypes.data);return out
    def rho(self,rows,qt):
        rows=np.ascontiguousarray(rows,dtype=np.int64);out=np.empty(len(rows),dtype=np.uint32)
        self.lib.fast_mask_dot(self.maskkey.ctypes.data,rows.ctypes.data,len(rows),1599,qt.ctypes.data,out.ctypes.data);return out
    def mv(self,a,v):
        a=np.ascontiguousarray(a,dtype=np.uint32);v=np.ascontiguousarray(v,dtype=np.uint32);out=np.empty(len(a),dtype=np.uint32)
        self.lib.fast_mv(a.ctypes.data,v.ctypes.data,out.ctypes.data,*a.shape);return out
    def query(self,q,c,alpha,idx):
        q=np.ascontiguousarray(q,dtype=np.int16)
        qt=np.empty(1599,dtype=np.uint32);qh=np.empty(1599,dtype=np.uint32)
        self.lib.fast_query(q.ctypes.data,c.ctypes.data,alpha.ctypes.data,idx.ctypes.data,qt.ctypes.data,qh.ctypes.data);return qt,qh
    def decode(self,y,iv,rho):
        out=np.empty(len(y),dtype=np.int64)
        self.lib.fast_decode(y.ctypes.data,iv.ctypes.data,rho.ctypes.data,out.ctypes.data,len(y));return out
    def center_rho(self,head,q,rc):
        q=np.ascontiguousarray(q,dtype=np.int16)
        out=np.empty(800,dtype=np.uint32)
        self.lib.fast_center_rho(head.ctypes.data,q.ctypes.data,rc.ctypes.data,out.ctypes.data);return out
    def blocks(self,a,rows,idx,qh):
        rows=np.ascontiguousarray(rows,dtype=np.int64);out=np.empty((len(rows),39),dtype=np.uint32)
        self.lib.fast_blocks(a.ctypes.data,rows.ctypes.data,idx.ctypes.data,qh.ctypes.data,out.ctypes.data,len(rows));return out
    def probes(self,q,gamma):
        q=np.ascontiguousarray(q,dtype=np.int16)
        out=np.empty((8,25),dtype=np.uint16)
        self.lib.fast_probes(q.ctypes.data,gamma.ctypes.data,out.ctypes.data);return out
    def tokens(self,table,probes,order):
        out=np.empty((8,25,32),dtype=np.uint8)
        self.lib.fast_tokens(table.ctypes.data,probes.ctypes.data,order.ctypes.data,out.ctypes.data);return out
    def index(self):
        tab=np.load(ROOT/'server/Tab.npz');labels=tab['labels'];headers=tab['encrypted_headers'];buf=np.frombuffer((ROOT/'server/buf.bin').read_bytes(),dtype=np.uint8)
        return self.lib.fast_index_create(labels.ctypes.data,headers.ctypes.data,len(labels),buf.ctypes.data,len(buf))
    def search(self,index,tokens):
        out=np.empty(500,dtype=np.int64);votes=np.empty(100000,dtype=np.uint16);hits=ctypes.c_uint64()
        count=self.lib.fast_index_search(index,tokens.ctypes.data,out.ctypes.data,votes.ctypes.data,ctypes.addressof(hits))
        if count<0:raise RuntimeError('Native index lookup/decryption rejected a request')
        return out[:count],votes,hits.value

def token_table(msk):
    table=np.empty((8,2500,32),dtype=np.uint8)
    for u in range(8):
        for c in range(2500):table[u,c]=np.frombuffer(token(msk,u,c),dtype=np.uint8)
    return table

def selfcheck():
    msk=(ROOT/'client/master.key').read_bytes();fast=Fast(4,kdf(msk,'mask'));native=Native()
    rows=np.array([0,1,799,800,100799],dtype=np.int64)
    assert np.array_equal(fast.masks(rows),mask_rows(msk,rows))
    stream=Stream(hashlib.sha256(b'mvp-fast-selfcheck').digest());q=stream.field(1599)
    assert np.array_equal(fast.rho(rows,q),native.mv(mask_rows(msk,rows),q))
    for seed in [bytes(32),hashlib.sha256(b'partition-1').digest(),os.urandom(32)]:
        assert np.array_equal(fast.partition(seed),partition(seed))
    a=stream.field((7,1599));iv=stream.field(39,True);r=stream.field(7);y=stream.field((7,39))
    assert np.array_equal(fast.mv(a,q),native.mv(a,q))
    assert np.array_equal(fast.decode(y,iv,r),centered((native.mv(y,iv).astype(np.int64)-r.astype(np.int64))%P))
    dp,w,_=sample_codes(msk,native);bar=np.load(EVAL/'data/q_quantized.npy')[0];alpha=alphas(msk,'mvp-selfcheck');cc=precompute_pair(msk,dp,w,7999999,native)[1]
    idx=fast.partition(bytes(32));qt,qh=fast.query(bar,cc,alpha,idx);qt0,qh0=assemble(bar,cc,alpha,idx)
    assert np.array_equal(qt,qt0) and np.array_equal(qh,qh0)
    phat=np.load(ROOT/'server/Phat.npy',mmap_mode='r');assert np.array_equal(fast.blocks(phat,rows,idx,qh),native.blocks(phat,rows,idx,qh))
    masks=fast.masks(np.arange(800));head=np.ascontiguousarray(masks[:,:785]);rc=fast.mv(masks,cc)
    assert np.array_equal(fast.center_rho(head,bar,rc),fast.rho(np.arange(800),qt))
    cb=np.load(ROOT/'audit/private_codebook.npz')['quantized'];dist=plain_ctr_dist(bar,cb)
    gamma=bar.astype(np.int64).reshape(8,2,49);norm=(gamma*gamma).sum(2)
    gamma=(norm[:,:,None]-dist.reshape(8,2,50)).reshape(-1)
    assert np.array_equal(fast.probes(bar,gamma),probes_from_dist(dist))
    table=token_table(msk);index=fast.index();ref=np.load(EVAL/'reference/same_flow.npz');db_cells=np.load(ROOT/'audit/private_db_cells.npy')
    for qi in [0,20,579]:
        probes=ref['probe_cells'][qi];order=np.tile(np.arange(25,dtype=np.uint16),(8,1));tokens=fast.tokens(table,probes,order)
        ids,votes,hits=fast.search(index,tokens);want=np.zeros(100000,dtype=np.uint16)
        for u in range(8):want+=np.isin(db_cells[:,u],probes[u]).astype(np.uint16)
        assert np.array_equal(votes,want)
        assert np.array_equal(ids,ref['candidate_ids'][qi]) and hits==int(ref['opened_postings'][qi])
    fast.lib.fast_index_free(index)
    json_write(OUT/'selfcheck.json',{'status':'PASS','checks':['AES/HMAC field masks bitwise equal','rejection Fisher-Yates same seed identical','full mask dot and precomputed center-rho identity','query assembly and all server blocks identical','center probes stable tie ordering identical','all 100000 collision votes and exact 500 candidate order identical in 3 fixtures','SHAKE/label/header/body compatible with original EDB']})
    log('FAST KERNELS SELF-CHECK PASSED')
