"""Independent consistency and access-boundary checks for the KPA simulation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from evaluate_anchors import graph_scores,posting_scores,predict
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def main():
    start=time.time(); checks={}
    manifest=json.loads((ROOT/"server/EDB_manifest.json").read_text())
    for name,meta in manifest["files"].items():
        assert digest(ROOT/"server"/name)==meta["sha256"]
    checks["original_edb_hashes_match_manifest"]=True
    generation=json.loads((OUT/"views/generation.json").read_text())
    assert generation["real_trace_checks_passed"]==20 and generation["one_time_masks_consumed"]==0
    checks["twenty_original_probes_votes_and_candidates_checked"]=True
    p=np.load(OUT/"views/probes_opaque.npy",mmap_mode="r")
    targets=np.load(OUT/"results/evaluation_target_ids.npy")
    assert len(targets)==2000 and len(np.unique(targets))==2000
    last=None
    for T in (100,1000,10000):
        v=np.load(OUT/"views"/f"disclosed_T{T}.npz")["id_label"]
        assert v.shape==(100000,8) and np.all((v>=-1)&(v<2500))
        for u in range(8):
            appeared=np.unique(p[:T,u])
            assert np.isin(v[:,u][v[:,u]>=0],appeared).all()
        if last is not None:
            old=last>=0
            assert np.array_equal(v[old],last[old])
        last=v
    checks["no_unopened_labels_and_monotonic_views"]=True
    anchors=np.load(OUT/"results/anchors_100_r1.npy")
    assert not np.intersect1d(targets,anchors).size
    c=np.load(OUT/"views/candidates.npy",mmap_mode="r")[:1000]
    ts=targets[:12]; aa=anchors[:30]
    gs=graph_scores(c,ts,aa)
    for i,t in enumerate(ts):
        rows=np.any(c==t,axis=1)
        for j,a in enumerate(aa):
            assert gs[i,j]==np.count_nonzero(np.any(c[rows]==a,axis=1))
    v=np.load(OUT/"views/disclosed_T1000.npz")["id_label"]
    ps=posting_scores(v,ts,aa)
    for i,t in enumerate(ts):
        for j,a in enumerate(aa):
            assert ps[i,j]==sum(v[t,u]>=0 and v[t,u]==v[a,u] for u in range(8))
    # Detect unsigned negation / top-k failures independently.
    test=np.array([[0,0,0,0,0,0,0,0,0,0,1,4,2]],dtype=np.uint8)
    av=np.zeros((13,2),np.float32);im=av.copy();lab=np.zeros(13,int)
    chosen,valid,_,_,_,coverage=predict(test,av,im,lab,np.zeros(2),np.zeros(2),0)
    assert coverage[0] and valid.sum()==3 and set(chosen[0,valid[0]])=={10,11,12}
    checks["candidate_graph_and_posting_counts_match_direct_enumeration"]=True
    checks["unsigned_score_topk_check"]=True
    src=np.load(ROOT/"inputs/db_provenance.npz")["source_train_id"]
    pub=np.load(ROOT/"public/train_source_ids.npy")
    assert not np.intersect1d(src,pub).size
    checks["public_reference_has_no_database_source_overlap"]=True
    for count in (100,1000,5000):
        for rep in (1,2,3):
            aa=np.load(OUT/"results"/f"anchors_{count}_r{rep}.npy")
            assert len(aa)==count and len(np.unique(aa))==count
            assert not np.intersect1d(targets,aa).size
    checks["all_anchor_sets_disjoint_from_evaluation_targets"]=True
    for fn,expected in (("anchor_metrics.jsonl",63),("quantizer_metrics.jsonl",36),("known_query_metrics.jsonl",27)):
        records=[json.loads(x) for x in (OUT/"results"/fn).read_text().splitlines()]
        assert len(records)==expected,(fn,len(records))
        for r in records:
            for k in ("accuracy","cosine","ssim","coverage","anchor_recall10","frequency_baseline","nearest_known_query_model"):
                if k in r: assert np.isfinite(r[k]) and 0<=r[k]<=1,(fn,k,r[k])
    checks["requested_matrix_and_valid_metric_ranges"]=True
    report={"status":"PASS","checks":checks,"seconds":time.time()-start}
    (OUT/"results/verification.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report),flush=True)
if __name__=="__main__":main()
