"""Calibrated independent-recognizer image evaluation; missing detections count as failure."""
import os, argparse, concurrent.futures, json, time, hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
def init():
    import onnxruntime as ort
    from insightface.model_zoo import model_zoo
    from insightface.app import FaceAnalysis
    class Limited(model_zoo.PickableInferenceSession):
        def __init__(self,model_path,**kw):
            o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
            super().__init__(model_path,sess_options=o,**kw)
    model_zoo.PickableInferenceSession=Limited
    global det,fr,gr
    det=FaceAnalysis(name='antelopev2',root=str(R),providers=['CPUExecutionProvider'],allowed_modules=['detection']);det.prepare(ctx_id=-1,det_size=(320,320))
    fr=model_zoo.get_model(str(R/'models/antelopev2/arcface.onnx'),providers=['CPUExecutionProvider']);fr.prepare(ctx_id=-1)
    gr=model_zoo.get_model(str(R/'models/buffalo_l/w600k_r50.onnx'),providers=['CPUExecutionProvider']);gr.prepare(ctx_id=-1)
def extract(item):
    import cv2
    key,path=item
    try:
        im=cv2.imread(str(path)); faces=det.get(im) if im is not None else []
        if not faces:return key,None,None
        face=max(faces,key=lambda f:(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        f=np.asarray(fr.get(im,face),np.float32);g=np.asarray(gr.get(im,face),np.float32)
        if not np.isfinite(f).all() or not np.isfinite(g).all():return key,None,None
        return key,f/max(np.linalg.norm(f),1e-12),g/max(np.linalg.norm(g),1e-12)
    except Exception:return key,None,None
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['real','generated','score'],required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();base=R/'generation_eval/scoring';out=base/(f'preview{a.limit}' if a.limit else '.');out.mkdir(parents=True,exist_ok=True)
    cal=np.load(R/'trusted/calibration.npz');refs=np.load(R/'trusted/references.npz');truth=np.load(R/'generation_eval/evaluator_only/truths.npz') if (R/'generation_eval/evaluator_only/truths.npz').exists() else None
    if truth is not None and a.limit:truth={k:truth[k][:a.limit] for k in truth.files}
    if a.stage in ['real','generated']:
        items=[]
        if a.stage=='real':
            for kind,z in [('cal',cal),('refs',refs)]:
                for i,img in enumerate(z['image_id']):items.append((f'{kind}:{i}',R/'trusted/images'/f'{int(img):07d}.jpg'))
        else:
            assert truth is not None
            for kind in ['no_leak','e3','oracle']:
                for i,tid in enumerate(truth['target_ids']):items.append((f'{kind}:{i}',R/'generation_eval/generate'/kind/f'target_{int(tid):05d}.png'))
        keys=[];fs=[];gs=[];ok=[];t=time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=6,initializer=init) as pool:
            for k,f,g in pool.map(extract,items,chunksize=4):
                keys.append(k);ok.append(f is not None);fs.append(f if f is not None else np.zeros(512,np.float32));gs.append(g if g is not None else np.zeros(512,np.float32))
                if len(keys)%300==0:print(a.stage,len(keys),'/',len(items),'elapsed',round(time.time()-t),flush=True)
        np.savez_compressed(out/(a.stage+'.npz'),keys=np.array(keys),f=np.stack(fs),g=np.stack(gs),ok=np.array(ok));print(a.stage,'complete',len(keys),'valid',sum(ok),flush=True);return
    real=np.load(base/'real.npz');generated=np.load(out/'generated.npz');assert truth is not None
    results={};cal_y=cal['labels'];ref_y=refs['labels'];target_y=truth['labels']
    for model in ['f','g']:
        x=real[model];ncal=len(cal_y);ca=x[:ncal];caok=real['ok'][:ncal];rr=x[ncal:];rrok=real['ok'][ncal:]
        uy=np.unique(cal_y); templates=[];probes=[];valid=[]
        for y in uy:
            ix=np.flatnonzero(cal_y==y);assert len(ix)==4
            templates.append(norm(ca[ix[:2]].mean(0)));probes.extend(ca[ix[2:]]);valid.append(bool(caok[ix].all()))
        templates=np.stack(templates);probes=np.stack(probes);valid=np.array(valid);sim=probes@templates.T;mask=~np.repeat(np.eye(len(uy),dtype=bool),2,axis=0);validpairs=np.repeat(valid,2)[:,None]&valid[None,:];imp=sim[mask&validpairs];
        if len(imp)<100000:raise RuntimeError('insufficient valid independent calibration pairs')
        allowed=int(np.floor(.001*len(imp)));ordered=np.sort(imp);theta=float(np.nextafter(ordered[-allowed],np.float32(np.inf)));fmr=float(np.mean(imp>=theta));genuine=np.array([sim[2*i+j,i] for i in range(len(uy)) for j in range(2) if valid[i]]);tmr=float(np.mean(genuine>=theta))
        rtemplates=[];rok=[]
        for y in target_y:
            ix=np.flatnonzero(ref_y==y);assert len(ix)==2;rtemplates.append(norm(rr[ix].mean(0)));rok.append(bool(rrok[ix].all()))
        rtemplates=np.stack(rtemplates);rok=np.array(rok);arms={};ng=len(target_y);successes={}
        for j,group in enumerate(['no_leak','e3','oracle']):
            vv=generated[model][j*ng:(j+1)*ng];go=generated['ok'][j*ng:(j+1)*ng];score=np.sum(vv*rtemplates,axis=1);success=(score>=theta)&go&rok
            from scipy.stats import beta
            k=int(success.sum());upper=1.0 if k==ng else float(beta.ppf(.95,k+1,ng-k));successes[group]=success
            arms[group]={'success':k,'n':ng,'sar_all':float(success.mean()),'one_sided_95_exact_binomial_upper':upper,'valid_generated':int(go.sum()),'valid_reference':int(rok.sum()),'mean_similarity_valid':float(score[go&rok].mean()) if (go&rok).any() else None}
        rng=np.random.default_rng(20261112);idx=rng.integers(0,ng,size=(5000,ng));delta=(successes['e3'].astype(float)-successes['no_leak'].astype(float))[idx].mean(1)
        results[model]={'threshold':theta,'calibration_impostor_pairs_valid':len(imp),'fmr_empirical':fmr,'calibration_genuine_valid':len(genuine),'tmr':tmr,'calibration_identities_valid':int(valid.sum()),'arms':arms,'attack_minus_no_leak':float(successes['e3'].mean()-successes['no_leak'].mean()),'paired_bootstrap_95_interval':np.quantile(delta,[.025,.975]).tolist(),'bootstrap_note':'5000 target-identity resamples; conditional on this fixed instance'}
    (out/'face_metrics.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)
if __name__=='__main__':main()
