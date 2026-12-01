"""Score public-or-known-photo copying separately from synthetic images."""
from pathlib import Path
import json,concurrent.futures
import numpy as np
from score_faces_cross import init,extract,norm
R=Path(__file__).resolve().parent;W=R/'work/lfw';G=R/'generation_eval';view=W/'views/random_rho0.01_T1000';t=np.load(G/'evaluator_only/truths.npz');anchors=np.load(view/'anchors/anchors.npz');p=np.load(W/'attacks/random_rho0.01_T1000/public/public_predictions.npz');idx=np.full(20000,-1);idx[p['record_ids']]=np.arange(len(p['record_ids']));ix=idx[t['target_ids']];assert np.all(ix>=0);candidates=p['e4_candidate'][ix];items=[];fallback=0
for i,(tid,c) in enumerate(zip(t['target_ids'],candidates)):
    if c<0:
        aid=anchors['ids'][(20261111+int(tid))%len(anchors['ids'])];path=view/'anchors/images'/f'{int(aid):05d}.jpg';fallback+=1
    elif c<10000:path=view/'public/images'/f'{int(c):05d}.jpg'
    else:path=view/'anchors/images'/f'{int(anchors["ids"][c-10000]):05d}.jpg'
    items.append((str(i),path))
fs=[];gs=[];ok=[]
with concurrent.futures.ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
    for key,f,g in pool.map(extract,items,chunksize=4):
        ok.append(f is not None);fs.append(f if f is not None else np.zeros(512,np.float32));gs.append(g if g is not None else np.zeros(512,np.float32))
real=np.load(G/'scoring/real.npz');refs=np.load(R/'trusted/references.npz');cal=np.load(R/'trusted/calibration.npz');ng=len(t['labels']);result={};valid=np.array(ok)
for model,v in [('f',np.stack(fs)),('g',np.stack(gs))]:
    calx=real[model][:len(cal['labels'])];yy=cal['labels'];uy=np.unique(yy);reg=[];probe=[]
    for y in uy:
        j=np.flatnonzero(yy==y);reg.append(norm(calx[j[:2]].mean(0)));probe.extend(calx[j[2:]])
    sim=np.stack(probe)@np.stack(reg).T;mask=~np.repeat(np.eye(len(uy),dtype=bool),2,axis=0);imp=sim[mask];a=int(np.floor(.001*len(imp)));theta=float(np.nextafter(np.sort(imp)[-a],np.float32(np.inf)))
    rr=real[model][len(cal['labels']):];templates=[]
    for y in t['labels']:
        ix=np.flatnonzero(refs['labels']==y);templates.append(norm(rr[ix].mean(0)))
    scores=(v*np.stack(templates)).sum(1);success=(scores>=theta)&valid
    result[model]={'n':ng,'success':int(success.sum()),'success_rate':float(success.mean()),'valid_faces':int(valid.sum()),'fallback':fallback,'threshold':theta}
(G/'scoring/direct_copy_metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
