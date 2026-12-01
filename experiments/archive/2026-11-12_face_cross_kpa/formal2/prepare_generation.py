"""Freeze 500 generation targets, then prepare evaluator-only generation inputs."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
R=Path(__file__).resolve().parent; W=R/'work/lfw'; G=R/'generation_eval';p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');a=p.parse_args()
t=np.load(W/'evaluator_only/truths.npz');choice=R/'trusted/generation_target_rows.npy'
if a.freeze:
    if choice.exists():raise RuntimeError('already frozen')
    seed=hashlib.sha256((R/'trusted/selection_seed.bin').read_bytes()+b'generation-500').digest();rng=np.random.default_rng(int.from_bytes(seed[:16],'big'));ix=np.sort(rng.choice(len(t['target_ids']),500,replace=False));np.save(choice,ix);print('GENERATION_TARGETS_FROZEN',len(ix),flush=True);raise SystemExit
ix=np.load(choice);ids=t['target_ids'][ix];sel=json.loads((R/'attack_selection.json').read_text())['method'];z=np.load(W/'attacks/random_rho0.01_T1000/public/public_predictions.npz');lookup=np.full(20000,-1);lookup[z['record_ids']]=np.arange(len(z['record_ids']));jj=lookup[ids];assert np.all(jj>=0)
for d in ['evaluator_only','attack_out','trusted/anchors']:(G/d).mkdir(parents=True,exist_ok=True)
np.savez(G/'evaluator_only/truths.npz',target_ids=ids,vectors=t['vectors'][ix],labels=t['labels'][ix],image_path=t['image_path'][ix]);np.savez(G/'attack_out/pred_e3.npz',target_ids=ids,p_hat=z[sel+'_vector'][jj]);
import shutil
shutil.copy2(W/'trusted/anchors/rho0.01_draw0.npz',G/'trusted/anchors/rho0.01_draw0.npz')
(G/'selection_provenance.json').write_text(json.dumps({'actual_attack':sel,'generator_arm_name':'e3 is historical output label; actual method is frozen selection','targets':len(ids)},indent=2));print('GENERATION_INPUT_READY',sel,len(ids),flush=True)
