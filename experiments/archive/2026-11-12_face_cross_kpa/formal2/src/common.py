"""SCMV-PRF v1.1 minimum instance. All arithmetic uses F_(2^31-1)."""
import ctypes, hashlib, hmac, io, json, math, os, socket, struct, time
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

ROOT=Path(__file__).resolve().parents[1]
P=2147483647
CFG=dict(N=20000,d=512,k=10,g=8,h=32,a=50,H=800,t=25,B=500,p=P,
         Delta=8192,ell=513,kappa=513,n=1120,b=56,s=20,e=1,queries=50,
         dataset_seed=20261111,threads=4,rounding='numpy.rint/ties-to-even',
         training='keyed-kmeans++/Lloyd-float64-v1',train_size=10000,
         train_max_iter=40,train_n_init=1,permutation='public-AES256-Fisher-Yates-v1',
         PRF='HMAC-SHA256',PRG='AES-256-CTR/rejection-to-Fp',
         index_hash='SHA256(label),SHAKE256(header/body),domain-separated',
         field_storage='little-endian uint32',id_storage='little-endian uint32',
         security_note='Functional instance; no certified 128-bit 1D-SLSN security claim')

def canonical(o):return json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def json_write(path,o):Path(path).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf8')
def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def log(s):print(time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())+' UTC '+s,flush=True)
def kdf(master,label):return hmac.new(master,b'SCMV-PRF/v1.1/e=1/'+label.encode(),hashlib.sha256).digest()

class Stream:
    def __init__(self,key):self.enc=Cipher(algorithms.AES(key),modes.CTR(bytes(16))).encryptor()
    def read(self,n):return self.enc.update(bytes(n))
    def field(self,shape,nonzero=False):
        count=int(np.prod(shape)) if isinstance(shape,tuple) else int(shape)
        out=np.empty(count,dtype=np.uint32);pos=0
        while pos<count:
            a=np.frombuffer(self.read((count-pos)*4),dtype='<u4')&np.uint32(P)
            a=a[a<P]
            if nonzero:a=a[a>0]
            take=min(len(a),count-pos);out[pos:pos+take]=a[:take];pos+=take
        return out.reshape(shape) if isinstance(shape,tuple) else out
    def below(self,n):
        lim=(1<<64)//n*n
        while True:
            x=int.from_bytes(self.read(8),'little')
            if x<lim:return x%n
    def uniform(self):return (int.from_bytes(self.read(8),'little')>>11)/float(1<<53)
    def permutation(self,n):
        a=np.arange(n,dtype=np.int64)
        for i in range(n-1,0,-1):
            j=self.below(i+1);a[i],a[j]=a[j],a[i]
        return a

class Native:
    def __init__(self):
        self.lib=ctypes.CDLL(str(ROOT/'src'/'native.so'))
        ptr=ctypes.c_void_p;ii=ctypes.c_int
        self.lib.mv.argtypes=[ptr,ptr,ptr,ii,ii]
        self.lib.blocks.argtypes=[ptr,ptr,ptr,ptr,ptr,ii,ii,ii,ii]
        self.lib.rank_mod.argtypes=[ptr,ii,ii];self.lib.rank_mod.restype=ii
        self.lib.set_threads(CFG['threads'])
    def mv(self,a,v):
        a=np.ascontiguousarray(a,dtype=np.uint32);v=np.ascontiguousarray(v,dtype=np.uint32)
        assert a.ndim==2 and a.shape[1]==len(v)
        o=np.empty(len(a),dtype=np.uint32)
        self.lib.mv(a.ctypes.data,v.ctypes.data,o.ctypes.data,*a.shape);return o
    def blocks(self,a,ids,idx,q):
        assert a.flags.c_contiguous and a.dtype==np.uint32
        ids=np.ascontiguousarray(ids,dtype=np.int64);idx=np.ascontiguousarray(idx,dtype=np.int64)
        q=np.ascontiguousarray(q,dtype=np.uint32);o=np.empty((len(ids),len(idx)),dtype=np.uint32)
        self.lib.blocks(a.ctypes.data,ids.ctypes.data,idx.ctypes.data,q.ctypes.data,o.ctypes.data,len(ids),a.shape[1],*idx.shape)
        return o
    def rank(self,a):
        a=np.ascontiguousarray(a,dtype=np.uint32)
        return self.lib.rank_mod(a.ctypes.data,*a.shape)

def modmm(a,b):
    """Exact signed integer multiplication, split into float64-exact limbs.
    Every intermediate sum of absolute products is <2^52 (no BLAS rounding).
    No ordinary overflowing uint64 matrix dot products are used.
    """
    a=np.asarray(a,dtype=np.int64);b=np.asarray(b,dtype=np.uint32)
    bound=max(1,int(np.abs(a).max()))
    bits=min(31,52-bound.bit_length()-int(a.shape[1]).bit_length())
    assert bits>0
    assert a.shape[1]*bound*((1<<bits)-1)<(1<<52)
    af=a.astype(np.float64);bi=b.astype(np.int64);out=np.zeros((len(a),b.shape[1]),dtype=np.int64)
    for shift in range(0,31,bits):
        limb=((bi>>shift)&((1<<bits)-1)).astype(np.float64)
        part=np.rint(af@limb).astype(np.int64)%P
        out=(out+part*pow(2,shift,P))%P
    return out.astype(np.uint32)

def centered(v):
    v=np.asarray(v,dtype=np.int64);return np.where(v>P//2,v-P,v)
def quantize(x):return np.rint(x*CFG['Delta']).astype(np.int16)
def normalize(images,perm):
    x=np.asarray(images,dtype=np.float64).reshape(-1,CFG['d'])[:,perm]
    norms=np.linalg.norm(x,axis=1)
    if np.any(norms==0):raise ValueError('zero input vector')
    return x/norms[:,None]

def sample_codes(msk,native):
    """Uniform D' plus uniform FULL-RANK W (not a fixed systematic W).
    m=n-ell. C=[-W D'^T | W], D=[I | D']; W is kappa x m.
    For each full-row-rank W, D' -> C_head is a surjection with exactly
    p^(ell*(m-kappa)) preimages. Thus this samples the stated random C/D
    joint law conditioned on full-rank C_tail; failure <=sum p^(i-m).
    The excluded rank event is negligible at slack=29. No structure code.
    """
    ell,k,m=CFG['ell'],CFG['kappa'],CFG['n']-CFG['ell']
    dp=Stream(kdf(msk,'code/Dprime')).field((ell,m))
    stream=Stream(kdf(msk,'code/W-full-random'))
    for attempt in range(16):
        w=stream.field((k,m))
        if native.rank(w)==k:return dp,w,attempt+1
    raise RuntimeError('full rank random-code sampling failed')

def mask_rows(msk,ids):
    rootkey=kdf(msk,'mask');rows=[]
    for row in ids:
        rowkey=hmac.new(rootkey,struct.pack('<QQ',CFG['e'],int(row)),hashlib.sha256).digest()
        rows.append(Stream(rowkey).field(CFG['n']))
    return np.array(rows,dtype=np.uint32)
def precompute_pair(msk,dp,w,pool_id,native):
    r=Stream(kdf(msk,'pool/'+str(pool_id))).field(CFG['kappa'])
    u=native.mv(w.T,r)
    c=np.concatenate([(-native.mv(dp,u).astype(np.int64)%P).astype(np.uint32),u])
    return r,c
def partition(seed):return Stream(bytes(seed)).permutation(CFG['n']).reshape(CFG['s'],CFG['b'])
def alphas(msk,sid):return Stream(kdf(msk,'alpha/'+sid)).field(CFG['s'],True)
def assemble(qbar,c,alpha,blocks):
    v=np.r_[qbar.astype(np.int64),1,np.zeros(CFG['n']-CFG['ell'],dtype=np.int64)]
    qt=((v+c.astype(np.int64))%P).astype(np.uint32);qh=np.empty(CFG['n'],dtype=np.uint32)
    qh[blocks]=((qt[blocks].astype(np.uint64)*alpha[:,None])%P).astype(np.uint32)
    return qt,qh
def decode(msk,ids,y,qt,alpha,native):
    inv=np.array([pow(int(a),P-2,P) for a in alpha],dtype=np.uint32)
    rho=native.mv(mask_rows(msk,ids),qt)
    return centered((native.mv(y,inv).astype(np.int64)-rho.astype(np.int64))%P)
def token(msk,u,c):return hmac.new(kdf(msk,'token'),struct.pack('<QII',CFG['e'],u,c),hashlib.sha256).digest()
def label(tok):return hashlib.sha256(b'SCMV/label/v1\0'+tok).digest()
def pad(tok,n,kind):return hashlib.shake_256(b'SCMV/'+kind+b'/v1\0'+tok).digest(n)
def xor(a,b):return bytes(x^y for x,y in zip(a,b))

def distances(x,centers):
    x=np.asarray(x,dtype=np.int64);c=np.asarray(centers,dtype=np.int64)
    return (x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*(x@c.T)
def assignments(db,cbar):
    out=np.empty((len(db),CFG['g']),dtype=np.uint16)
    for u in range(CFG['g']):
        halves=[]
        for j in range(2):
            z=(2*u+j)*CFG['h'];halves.append(np.argmin(distances(db[:,z:z+CFG['h']],cbar[u,j]),axis=1))
        out[:,u]=halves[0]*CFG['a']+halves[1]
    return out
def probes_from_dist(dist):
    ds=dist.reshape(CFG['g'],2,CFG['a']);out=[]
    for u in range(CFG['g']):
        costs=(ds[u,0,:,None]+ds[u,1,None,:]).reshape(-1)
        out.append(np.argsort(costs,kind='stable')[:CFG['t']])
    return np.array(out,dtype=np.uint16)
def ctr_dist_from_gamma(qbar,gamma):
    qnorm=np.sum(qbar.astype(np.int64).reshape(CFG['g'],2,CFG['h'])**2,axis=2)
    return (qnorm[:,:,None]-gamma.reshape(CFG['g'],2,CFG['a'])).reshape(-1)
def plain_ctr_dist(qbar,cbar):
    q=qbar.astype(np.int64).reshape(CFG['g'],2,1,CFG['h'])
    return np.sum((q-cbar.astype(np.int64))**2,axis=3).reshape(-1)
def choose_candidates(votes):
    hit=np.flatnonzero(votes>0)
    return hit[np.lexsort((hit,-votes[hit].astype(np.int64)))[:CFG['B']]].astype(np.uint32)
def topk(ids,scores):return np.asarray(ids)[np.lexsort((ids,-np.asarray(scores)))[:CFG['k']]].astype(np.uint32)

def pack(meta,**arrays):
    b=io.BytesIO();np.savez(b,meta=np.frombuffer(canonical(meta),dtype=np.uint8),**arrays);return b.getvalue()
def unpack(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        meta=json.loads(f['meta'].tobytes());arrays={k:f[k].copy() for k in f.files if k!='meta'}
    return meta,arrays
def read_exact(sock,n):
    pieces=[]
    while n:
        x=sock.recv(min(n,1048576))
        if not x:raise EOFError('short wire message')
        pieces.append(x);n-=len(x)
    return b''.join(pieces)
def send(sock,data):sock.sendall(struct.pack('!Q',len(data))+data)
def receive(sock):
    n=struct.unpack('!Q',read_exact(sock,8))[0]
    if n>128*1024*1024:raise ValueError('oversized wire message')
    return read_exact(sock,n)
