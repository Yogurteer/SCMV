"""Summarize observed record and cell coverage from bounded attacker views."""
from pathlib import Path
import csv,json
import numpy as np
from scipy import sparse
R=Path(__file__).resolve().parent;out=[]
meta=json.loads((R/'work/lfw/trusted/traces/server_run.json').read_text())['queries']
for T in [0,10,50,200,1000]:
    b=R/f'work/lfw/attacks/random_rho0_T{T}/basic';L=np.load(b/'anonymous_labels.npy');C=sparse.load_npz(b/'candidate_incidence.npz');counts=(L>=0).sum(1);q=meta[:T]
    out.append({'T':T,'N':len(L),'opened_any_record_fraction':float(np.mean(counts>0)),'mean_opened_subspaces_per_record':float(counts.mean()),'all_eight_subspaces_fraction':float(np.mean(counts==8)),'candidate_any_record_fraction':float(np.mean(np.asarray(C.getnnz(axis=1))>0)),'mean_postings_per_query':float(np.mean([x['opened_postings'] for x in q])) if T else None,'mean_candidates_per_query':float(np.mean([x['candidates'] for x in q])) if T else None,'server_open_vote_ms_mean':float(1000*np.mean([x['open_vote_s'] for x in q])) if T else None,'server_eval_ms_mean':float(1000*np.mean([x['eval_s'] for x in q])) if T else None})
with (R/'results/leakage_coverage.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
print(json.dumps(out),flush=True)
