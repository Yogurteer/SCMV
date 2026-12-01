"""Create an isolated, independently keyed shadow experiment."""
from pathlib import Path
import shutil,json,os,sys
import numpy as np
R=Path(__file__).resolve().parent; S=R/'shadow_run'
if S.exists():raise RuntimeError('shadow exists; refusing to overwrite')
for d in ['src','harness/src','inputs','public','client','server','audit','results','trusted/images','work/lfw/logs','work/lfw/trusted/anchors','work/lfw/evaluator_only']:(S/d).mkdir(parents=True,exist_ok=True)
for p in (R/'src').iterdir():
    if p.is_file():shutil.copy2(p,S/'src'/p.name)
for p in (R/'harness/src').glob('*.py'):shutil.copy2(p,S/'harness/src'/p.name)
for name in ['export_cross_view.py','attack_cross.py','attack_public_cross.py'] :shutil.copy2(R/name,S/name)
(S/'public/train_images').symlink_to(R/'public/train_images',target_is_directory=True)
for name in ['train_vectors.npy','train_labels.npy','pixel_permutation.npy','proxy_codebooks.npz']:os.link(R/'public'/name,S/'public'/name)
p=S/'src/common.py';p.write_text(p.read_text().replace('N=20000,d=512','N=2000,d=512'))
p=S/'harness/src/instances.py';p.write_text(p.read_text().replace(str(R),str(S)).replace('"n_targets": 1000,','"n_targets": 100,').replace('"n_queries": 1000,\n        "rhos": [0.001','"n_queries": 200,\n        "rhos": [0.001'))
p=S/'harness/src/gen_trace.py';s=p.read_text();s=s.replace('if args.n_queries > len(unique_ids):\n        raise RuntimeError("main trajectory requires distinct query identities")\n    selected = np.array([rng.choice(pool[y_test[pool] == y]) for y in unique_ids], dtype=np.int64)\n    qids = selected[rng.permutation(len(selected))[:args.n_queries]]','if args.n_queries > len(pool):\n        raise RuntimeError("not enough shadow queries")\n    qids = rng.permutation(pool)[:args.n_queries]');p.write_text(s)
p=S/'export_cross_view.py';s=p.read_text().replace("if args.T not in [0, 10, 50, 200, 1000]:","if args.T not in [200]:").replace('np.arange(20000, dtype=np.int64)','np.arange(2000, dtype=np.int64)').replace('20000-len(ids)','2000-len(ids)');p.write_text(s)
sys.path.insert(0,str(S/'src'));from common import normalize,quantize,CFG
z=np.load(R/'trusted/shadow.npz');labels=z['labels'];imageids=z['image_id'];emb=z['embeddings'];rng=np.random.default_rng(20261112);db=[];qs=[]
for y in np.unique(labels):
    ix=np.flatnonzero(labels==y);assert len(ix)==24;db.extend(ix[:20]);qs.extend(ix[20:22])
db=np.array(db)[rng.permutation(2000)];qs=np.array(qs);perm=np.load(S/'public/pixel_permutation.npy');x=normalize(emb[db],perm)
np.save(S/'inputs/db.npy',x);np.save(S/'inputs/db_quantized.npy',quantize(x));np.savez(S/'inputs/lfw_original.npz',x_test=emb[qs],y_test=labels[qs])
for i in db:os.link(R/'trusted/images'/f'{imageids[i]:07d}.jpg',S/'trusted/images'/f'{imageids[i]:07d}.jpg')
targets=np.sort(np.array([rng.choice(np.flatnonzero(labels[db]==y)) for y in np.unique(labels)]));pool=np.setdiff1d(np.arange(2000),targets);a=np.sort(rng.choice(pool,20,replace=False));paths=np.array([f'trusted/images/{i:07d}.jpg' for i in imageids[db]])
np.savez(S/'work/lfw/trusted/anchors/rho0.01_draw0.npz',ids=a,vectors=x[a],true_labels=labels[db][a],image_path=paths[a]);np.savez(S/'work/lfw/evaluator_only/truths.npz',target_ids=targets,vectors=x[targets],labels=labels[db][targets])
cfg=json.loads((R/'public/config.json').read_text());cfg['N']=2000;(S/'public/config.json').write_text(json.dumps(cfg));print('SHADOW_SETUP_COMPLETE',flush=True)
