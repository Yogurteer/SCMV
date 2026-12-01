"""Sanity-check audit-hook role separation; this is not an OS boundary."""
from pathlib import Path
import json
R=Path(__file__).resolve().parent;view=R/'work/lfw/views/random_rho0.01_T10'
checks={
'secret_key':R/'client/master.key',
'private_codebook':R/'audit/private_codebook.npz',
'private_database':R/'inputs/db.npy',
'query_plan':R/'work/lfw/trusted/query_plan_301.json',
'evaluation_truth':R/'work/lfw/evaluator_only/truths.npz',
'other_rho_anchors':R/'work/lfw/views/random_rho0.05_T10/anchors/anchors.npz',
'future_trace':R/'work/lfw/views/random_rho0.01_T1000/traces/trace_301/leak_q0010.npz'}
res={}
for name,p in checks.items():
    try:
        with open(p,'rb') as f:f.read(1)
    except PermissionError:res[name]='denied'
    else:res[name]='UNEXPECTEDLY_ALLOWED'
print(json.dumps(res),flush=True)
if any(v!='denied' for v in res.values()):raise SystemExit(1)
