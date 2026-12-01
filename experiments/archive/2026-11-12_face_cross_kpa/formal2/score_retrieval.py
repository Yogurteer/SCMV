"""Trusted same-parameter candidate recall and retrieval validation."""
import sys,json,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));from common import normalize,quantize,plain_ctr_dist,probes_from_dist,choose_candidates
plan=json.loads((R/'work/lfw/trusted/query_plan_301.json').read_text());q=np.load(R/'inputs/lfw_original.npz')['x_test'][plan['query_source_test_ids']];perm=np.load(R/'public/pixel_permutation.npy');q=quantize(normalize(q,perm));db=np.load(R/'inputs/db_quantized.npy').astype(np.float64);cells=np.load(R/'audit/private_db_cells.npy');cent=np.load(R/'audit/private_codebook.npz')['quantized'];trace=R/'work/lfw/trusted/traces/trace_301'; recall=[];same=[];t=time.time()
for lo in range(0,len(q),40):
    sims=q[lo:lo+40].astype(np.float64)@db.T
    for j,scores in enumerate(sims):
        i=lo+j;z=np.load(trace/f'leak_q{i:04d}.npz');candidate=z['candidate_ids'].astype(np.int64);top=np.argpartition(-scores,9)[:10];recall.append(len(np.intersect1d(top,candidate))/10)
        probes=probes_from_dist(plain_ctr_dist(q[i],cent));votes=np.zeros(len(db),np.uint16)
        for u in range(8):votes+=np.isin(cells[:,u],probes[u]).astype(np.uint16)
        expected=choose_candidates(votes);same.append(bool(np.array_equal(candidate,expected)))
obj={'queries':len(q),'mean_candidate_recall_at_10_against_quantized_exhaustive':float(np.mean(recall)),'candidate_recall_at_10_median':float(np.median(recall)),'fraction_queries_with_all_10_candidates':float(np.mean(np.array(recall)==1)),'same_parameter_plaintext_candidate_matches':int(sum(same)),'same_parameter_plaintext_queries':len(same),'precision':'all integer dot products exactly represented in float64 for these bounds','elapsed_s':time.time()-t,'note':'exhaustive top-10 is ground truth for recall only; comparison ANN uses same codebook/probes/votes/B'}
(R/'results/retrieval_metrics.json').write_text(json.dumps(obj,indent=2));print(json.dumps(obj),flush=True)
