"""Collect measured results and provenance; exclude secret and individual truth files."""
from pathlib import Path
import csv,hashlib,json,shutil,subprocess,sys
R=Path(__file__).resolve().parent;P=R.parent;D=R/'deliverables/final';D.mkdir(parents=True,exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
shutil.copy2(R/'deliverables/preview/identity_vector_metrics.csv',D/'identity_vector_metrics.csv')
for name in ['retrieval_metrics.json','leakage_coverage.csv','offline_build.json'] :shutil.copy2(R/'results'/name,D/name)
for name in ['attack_selection.json','attack_selection.sha256']:shutil.copy2(R/name,D/name)
shutil.copy2(P/'results/data_preparation.json',D/'data_preparation.json');shutil.copy2(P/'results/public_preparation.json',D/'public_preparation.json');shutil.copy2(P/'trusted/cross_source_dedup_audit.json',D/'cross_source_dedup_audit.json')
shutil.copy2(R/'generation_eval/scoring/face_metrics.json',D/'face_metrics.json')
shutil.copy2(R/'generation_eval/scoring/direct_copy_metrics.json',D/'direct_copy_metrics.json')
shutil.copy2(R/'generation_eval/generate/generation_audit.json',D/'generation_audit.json')
shutil.copy2(R/'work/lfw/logs/negative_access_checks.json',D/'negative_access_checks.json')
shutil.copy2(R/'deliverables/preview/fixed_first_5_generation_examples.png',D/'fixed_first_5_generation_examples.png')
pair=[]
for T in [0,10,50,200,1000]:
    for row in json.loads((R/f'results/pairs_T{T}.json').read_text()):row['T']=T;pair.append(row)
with (D/'linkability_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=['T','method','positive_pairs','negative_pairs','auc','tpr_at_fpr_le_0.001']);w.writeheader();w.writerows(pair)
face=json.loads((D/'face_metrics.json').read_text());images=[]
for model,z in face.items():
    for arm,x in z['arms'].items():images.append({'recognizer':model,'arm':arm,'attack_actual':'e4' if arm=='e3' else arm,**x,'threshold':z['threshold'],'calibration_fmr':z['fmr_empirical'],'calibration_tmr':z['tmr']})
with (D/'image_verification.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=images[0].keys());w.writeheader();w.writerows(images)
files={'feature_model':R/'models/antelopev2/arcface.onnx','verification_model':R/'models/buffalo_l/w600k_r50.onnx','public_vectors':R/'public/train_vectors.npy','private_db_vectors':R/'inputs/db.npy','selection':R/'attack_selection.json','native_binary':R/'src/native.so','attack_main':R/'attack_cross.py','attack_public':R/'attack_public_cross.py','generator':R/'gen/generate_faces.py','face_scoring':R/'score_faces_cross.py'}
hashes={name:{'sha256':sha(p),'bytes':p.stat().st_size} for name,p in files.items()}
plan=json.loads((R/'work/lfw/trusted/query_plan_301.json').read_text()); run=json.loads((R/'work/lfw/trusted/traces/server_run.json').read_text());trace_count=len(run['queries']);audit={'n_queries':trace_count,'one_round_query_plan_seconds':plan['seconds'],'first_10_center_candidate_score_verified':all(x['center_distance_exact'] and x['candidate_ids_exact'] and x['candidate_score_exact'] for x in plan['verification']),'same_parameter_candidates_verified_all_1000':json.loads((D/'retrieval_metrics.json').read_text())['same_parameter_plaintext_candidate_matches'],'mask_range':plan['pool_range'],'attack_view_isolation':'white-listed hard-link exports and CPython audit-hook checks; not OS process isolation','cross_source_dedup':'no exact byte duplicates; same identity / transformed duplicates unverified','prior_exploratory_run':'yes; same DB images reused; final key/targets/anchors freshly sampled after shadow selection','gpu':'GPU-fe247aa8-caba-8a8f-4d37-90ff8568d77a','hashes':hashes}
(D/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False));(D/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True));print('DELIVERY_COMPLETE',D,flush=True)
