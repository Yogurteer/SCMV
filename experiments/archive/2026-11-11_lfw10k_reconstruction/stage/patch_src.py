#!/usr/bin/env python3
"""Patch the reused SCMV KPA v2 harness for the 512-D LFW instance.

Every replacement is exact-match; a mismatch aborts (never silently degrades).
Run from the new project root after copying:
  src/{common.py,build.py,native.cpp,native.so}            <- MNIST instance
  harness/src/*.py                                         <- KPA v2 harness
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sub(path, old, new, count=1):
    p = ROOT / path
    text = p.read_text()
    n = text.count(old)
    if n != count:
        sys.exit(f"PATCH FAIL {path}: expected {count} occurrence(s), found {n} of:\n{old[:200]}")
    p.write_text(text.replace(old, new))
    print(f"patched {path}: {old.splitlines()[0][:70]!r} -> ok")


# ---------------------------------------------------------------- src/common.py
sub("src/common.py",
    "CFG=dict(N=100000,d=784,k=10,g=8,h=49,a=50,H=800,t=75,B=300,p=P,",
    "CFG=dict(N=10000,d=512,k=10,g=8,h=32,a=50,H=800,t=75,B=300,p=P,")
sub("src/common.py",
    "Delta=8192,ell=785,kappa=785,n=1599,b=41,s=39,e=1,queries=20,",
    "Delta=8192,ell=513,kappa=513,n=1120,b=56,s=20,e=1,queries=50,")
sub("src/common.py", "dataset_seed=20261110", "dataset_seed=20261111")
sub("src/common.py", "train_size=10000", "train_size=10000")
sub("src/common.py",
    "x=np.asarray(images,dtype=np.float64).reshape(-1,784)[:,perm]",
    "x=np.asarray(images,dtype=np.float64).reshape(-1,CFG['d'])[:,perm]")

# ---------------------------------------------------------------- src/build.py
sub("src/build.py",
    "centers=np.empty((8,2,50,49),dtype=np.float64);iters=[]",
    "centers=np.empty((CFG['g'],2,CFG['a'],CFG['h']),dtype=np.float64);iters=[]")
sub("src/build.py",
    "    for u in range(8):\n        for j in range(2):\n"
    "            lo=(2*u+j)*49;centers[u,j],it=kmeans(x[:,lo:lo+49],50,stream);iters.append(it)",
    "    for u in range(CFG['g']):\n        for j in range(2):\n"
    "            lo=(2*u+j)*CFG['h'];centers[u,j],it=kmeans(x[:,lo:lo+CFG['h']],CFG['a'],stream);iters.append(it)")
sub("src/build.py",
    "    out=np.zeros((800,785),dtype=np.int64)\n    for u in range(8):\n        for j in range(2):\n"
    "            lo=(2*u+j)*49;r=(2*u+j)*50;z=cbar[u,j].astype(np.int64)\n"
    "            out[r:r+50,lo:lo+49]=2*z;out[r:r+50,-1]=-np.sum(z*z,axis=1)",
    "    out=np.zeros((CFG['H'],CFG['ell']),dtype=np.int64)\n    for u in range(CFG['g']):\n        for j in range(2):\n"
    "            lo=(2*u+j)*CFG['h'];r=(2*u+j)*CFG['a'];z=cbar[u,j].astype(np.int64)\n"
    "            out[r:r+CFG['a'],lo:lo+CFG['h']]=2*z;out[r:r+CFG['a'],-1]=-np.sum(z*z,axis=1)")
sub("src/build.py", "np.concatenate([np.eye(785,dtype=np.uint32),dp],axis=1)",
    "np.concatenate([np.eye(CFG['ell'],dtype=np.uint32),dp],axis=1)")
sub("src/build.py", "assert native.rank(c)==785", "assert native.rank(c)==CFG['ell']")
sub("src/build.py", "count=8*2500", "count=CFG['g']*CFG['a']**2")
sub("src/build.py", "u,cell=divmod(int(entry),2500)", "u,cell=divmod(int(entry),CFG['a']**2)", count=2)
sub("src/build.py", "assert pos==4*100000*8", "assert pos==4*CFG['N']*CFG['g']")
sub("src/build.py",
    "phat=np.lib.format.open_memmap(ROOT/'server/Phat.npy',mode='w+',dtype=np.uint32,shape=(100800,1599))",
    "phat=np.lib.format.open_memmap(ROOT/'server/Phat.npy',mode='w+',dtype=np.uint32,"
    "shape=(CFG['H']+CFG['N'],CFG['n']))")
sub("src/build.py",
    "    for lo in range(0,100800,chunk):\n        hi=min(lo+chunk,100800);rows=np.arange(lo,hi,dtype=np.int64)\n"
    "        p=np.zeros((hi-lo,785),dtype=np.int64)\n        ctr=rows<800\n"
    "        if np.any(ctr):p[ctr]=pctr[rows[ctr]]\n"
    "        if np.any(~ctr):p[~ctr,:784]=db[rows[~ctr]-800]",
    "    for lo in range(0,CFG['H']+CFG['N'],chunk):\n        hi=min(lo+chunk,CFG['H']+CFG['N']);rows=np.arange(lo,hi,dtype=np.int64)\n"
    "        p=np.zeros((hi-lo,CFG['ell']),dtype=np.int64)\n        ctr=rows<CFG['H']\n"
    "        if np.any(ctr):p[ctr]=pctr[rows[ctr]]\n"
    "        if np.any(~ctr):p[~ctr,:CFG['d']]=db[rows[~ctr]-CFG['H']]")
sub("src/build.py", "if lo//chunk%8==0:log(f'EDB matrix {hi}/100800 rows')",
    "if lo//chunk%8==0:log(f'EDB matrix {hi}/{CFG[\"H\"]+CFG[\"N\"]} rows')")
sub("src/build.py", "check_ids=np.array([0,49,799,800,801,100799],dtype=np.int64)",
    "check_ids=np.array([0,49,CFG['H']-1,CFG['H'],CFG['H']+1,CFG['H']+CFG['N']-1],dtype=np.int64)")
sub("src/build.py",
    "pp=np.zeros((len(check_ids),785),dtype=np.int64)\n"
    "    for j,row in enumerate(check_ids):pp[j]=pctr[row] if row<800 else np.r_[db[row-800],0]",
    "pp=np.zeros((len(check_ids),CFG['ell']),dtype=np.int64)\n"
    "    for j,row in enumerate(check_ids):pp[j]=pctr[row] if row<CFG['H'] else np.r_[db[row-CFG['H']],0]")
sub("src/build.py", "center_rows=800,table_count=20000", "center_rows=CFG['H'],table_count=CFG['g']*CFG['a']**2")
sub("src/build.py", "W_rank=785,C_rank=785", "W_rank=CFG['ell'],C_rank=CFG['ell']")
sub("src/build.py", "DC_transpose_shape=[785,785]", "DC_transpose_shape=[CFG['ell'],CFG['ell']]")
sub("src/build.py", "math.log2(785)-30*math.log2(P)", "math.log2(CFG['ell'])-30*math.log2(P)")
sub("src/build.py", "for pool_id in range(20):", "for pool_id in range(128):")

# ---------------------------------------------------------------- harness/src/instances.py
sub("harness/src/instances.py",
    'WORK_ROOT = Path("/home/zzp/code/cx_scmv_kpa_v2_20261111")',
    'WORK_ROOT = Path("/home/zzp/code/scmv_lfw10k_reconstruction_mini/work")')
sub("harness/src/instances.py",
    "}\n\nSEED = 20261110",
    '''    "lfw": {
        "root": Path("/home/zzp/code/scmv_lfw10k_reconstruction_mini"),
        "dataset": "LFW",
        "n_targets": 16,
        "n_queries": 50,
        "rhos": [0.01],
        "anchor_draws": 1,
        "T_grid": [0, 10, 50],
        "traces": [301],
        "query_pool": "LFW held-out funneled images",
        "query_pool_file": "inputs/lfw_original.npz",
    },
}

SEED = 20261111''')
sub("harness/src/instances.py",
    '"permutation_seed": ("SCMV/MNIST/public-pixel-permutation/20261110"\n'
    '                                 if inst["dataset"] == "MNIST"\n'
    '                                 else "SCMV/Fashion-MNIST/public-pixel-permutation/20261110"),',
    '"permutation_seed": "SCMV/LFW/public-pixel-permutation/20261110",')
sub("harness/src/instances.py",
    '"dimension_note": "d=784 (full image); no 784->768 reduction exists in this instance",',
    '"dimension_note": "d=512 ArcFace (Arc2Face WebFace42M arcface.onnx) embedding, L2-normalised; '
    're-encrypted instance, no 784-D MNIST ciphertext is reused",')
sub("harness/src/instances.py",
    '"order": ["flatten 28x28", "public pixel permutation", "L2 normalise", "Round(Delta*x)"],',
    '"order": ["ArcFace 512-D embedding", "public dimension permutation", "L2 normalise", "Round(Delta*x)"],')

# ---------------------------------------------------------------- harness/src/gen_trace.py
sub("harness/src/gen_trace.py",
    'src = np.load(root / "inputs/fashion_original.npz" if inst["dataset"] != "MNIST"\n'
    '                  else root / "inputs/mnist_original.npz")\n'
    "    x_test, y_test = src[\"x_test\"], src[\"y_test\"]",
    'src = np.load(root / inst["query_pool_file"])\n'
    "    x_test, y_test = src[\"x_test\"], src[\"y_test\"]")
sub("harness/src/gen_trace.py",
    "    qids = rng.permutation(len(x_test))[: args.n_queries]",
    "    pool = np.arange(len(x_test))\n"
    "    blacklist = root / \"trusted/target_identities.npy\"\n"
    "    if blacklist.exists():\n"
    "        bad = set(np.load(blacklist).tolist())\n"
    "        pool = pool[~np.isin(y_test[pool], list(bad))]\n"
    "    qids = pool[rng.permutation(len(pool))[: args.n_queries]]")
sub("harness/src/gen_trace.py", "gamma = decode(msk, np.arange(800), a1[\"Yctr\"], qt, alpha, native)",
    "gamma = decode(msk, np.arange(inst[\"H\"]), a1[\"Yctr\"], qt, alpha, native)")
sub("harness/src/gen_trace.py",
    "scores = decode(msk, ids.astype(np.int64) + 800, a2[\"Ydata\"], qt, alpha, native)",
    "scores = decode(msk, ids.astype(np.int64) + inst[\"H\"], a2[\"Ydata\"], qt, alpha, native)")

# ---------------------------------------------------------------- harness/src/kpa_server.py
sub("harness/src/kpa_server.py", "np.arange(800, dtype=np.int64)", "np.arange(inst[\"H\"], dtype=np.int64)")
sub("harness/src/kpa_server.py", "ids_out.astype(np.int64) + 800", "ids_out.astype(np.int64) + inst[\"H\"]")
print("ALL PATCHES APPLIED")
