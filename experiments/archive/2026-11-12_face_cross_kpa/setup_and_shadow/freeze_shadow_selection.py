"""Freeze the generation attack using only the isolated shadow experiment."""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path(__file__).resolve().parent;S=R/'shadow_run/work/lfw'; out=R/'attack_selection.json'
if out.exists():raise RuntimeError('selection already frozen')
t=np.load(S/'evaluator_only/truths.npz'); ids=t['target_ids'];y=t['labels'];gt=t['vectors'];gt=gt/np.linalg.norm(gt,axis=1,keepdims=True)
b=np.load(S/'attacks/basic/predictions.npz');p=np.load(S/'attacks/public/public_predictions.npz');assert np.array_equal(b['record_ids'],p['record_ids'])
index=np.full(2000,-1);index[b['record_ids']]=np.arange(len(b['record_ids']));ix=index[ids];assert np.all(ix>=0)
scores={}
for name,z in [('e3w',b),('e4',p),('e5',p)]:
    x=z[name+'_vector'][ix];x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12);cs=(x*gt).sum(1)
    scores[name]=float(np.mean([cs[y==k].mean() for k in np.unique(y)]))
names=['e3w','e4','e5'];winner=max(names,key=lambda k:scores[k]);obj={'method':winner,'shadow_identity_mean_cosine':scores,'shadow_targets':len(ids),'shadow_identities':len(np.unique(y)),'rho':0.01,'T':200,'tie_break':names,'selection_data':'independent shadow identities only','formal_status':'prior exploratory runs precede this freeze; new key and fresh target/anchor sample will be evaluated after freeze'}
raw=(json.dumps(obj,indent=2,sort_keys=True)+'\n').encode();out.write_bytes(raw);(R/'attack_selection.sha256').write_text(hashlib.sha256(raw).hexdigest()+'  attack_selection.json\n');print(raw.decode(),flush=True)
