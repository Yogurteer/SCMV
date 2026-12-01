"""Trusted evaluator (never available to the attacker process).

identity     per method: identity Top-1 over all targets and over targets whose identity
             appears among the anchors ("covered"), mean cosine to the true vector, gain over
             the prior, fallback rate                                   -> metrics.csv
linkability  same-identity linkage of anonymous records (fixed 10k positive / 100k negative
             pairs): ROC-AUC and TPR at FPR <= 1e-3                      -> linkability.json
coverage     how much of the DB the server has observed after T queries -> leakage_coverage.csv
retrieval    candidate recall@k vs exhaustive quantised Top-k, and exact equality of the
             traced candidates with the plaintext same-flow             -> retrieval_metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.metrics import roc_auc_score, roc_curve

from .common import normalize, read_json, write_json


def identity(work: Path, view: Path, basic: Path, public: Path | None, out: Path):
    truth = np.load(work / "evaluator_only/truths.npz")
    ids, y = truth["target_ids"], truth["labels"]
    gt = normalize(truth["vectors"])
    anc = np.load(view / "anchors/anchors.npz")
    av, ay = normalize(anc["vectors"]), anc["labels"]
    covered = np.isin(y, ay)
    cfg = read_json(view / "manifest.json")
    N = int(cfg["N"])
    z = np.load(basic / "predictions.npz")
    lookup = np.full(N, -1, dtype=np.int32)
    lookup[z["record_ids"]] = np.arange(len(z["record_ids"]))
    ii = lookup[ids]
    if np.any(ii < 0):
        raise RuntimeError("a target is not in the attacker's unknown set")
    base = np.tile(z["prior"], (len(ids), 1))
    basecos = np.sum(normalize(base) * gt, axis=1)
    rows = []

    def add(name, vec, label=None, fallback=None):
        vec = normalize(vec)
        cos = np.sum(vec * gt, axis=1)
        if label is None and len(ay):
            label = ay[np.argmax(vec @ av.T, axis=1)]          # nearest anchor's identity
        ok = (label == y) if label is not None else np.zeros(len(y), bool)
        rows.append(dict(rho=cfg["rho"], T=cfg["T"], method=name, n=len(y), anchor_coverage=float(covered.mean()),
                         identity_top1_all=float(ok.mean()) if label is not None else None,
                         identity_top1_covered=float(ok[covered].mean()) if label is not None and covered.any() else None,
                         mean_cosine=float(cos.mean()), mean_cosine_gain_over_prior=float((cos - basecos).mean()),
                         fallback_rate=float(np.mean(fallback)) if fallback is not None else None))

    if len(ay):
        labels, counts = np.unique(ay, return_counts=True)
        add("P0", base, np.full(len(y), labels[np.argmax(counts)]))
    else:
        add("P0", base)
    for p in ("e0_knn", "e0_ridge", "e2", "e3", "e3w"):
        if p + "_vector" in z:
            add(p, z[p + "_vector"][ii], z[p + "_label"][ii] if p + "_label" in z else None,
                z[p + "_fallback"][ii] if p + "_fallback" in z else None)
    if public is not None and (public / "public_predictions.npz").exists():
        q = np.load(public / "public_predictions.npz")
        lut = np.full(N, -1, dtype=np.int32)
        lut[q["record_ids"]] = np.arange(len(q["record_ids"]))
        jj = lut[ids]
        for p in ("e4", "e5"):
            if p + "_vector" in q:
                add(p, q[p + "_vector"][jj], None, q[p + "_fallback"][jj])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False), flush=True)
    return rows


def linkability(work: Path, basic: Path, out: Path, exclude_anchors: str = "rho0.05_draw0.npz"):
    lab = np.load(work / "trusted/records_labels.npy")
    excluded = np.load(work / "trusted/anchors" / exclude_anchors)["ids"]
    pool = np.setdiff1d(np.arange(len(lab)), excluded)
    rng = np.random.default_rng(20261112)
    positive = []
    for y in np.unique(lab[pool]):
        grp = pool[lab[pool] == y]
        for _ in range(10):
            if len(grp) >= 2:
                positive.append(rng.choice(grp, 2, replace=False))
    positive = np.array(positive)
    a0, a1 = rng.choice(pool, 110000), rng.choice(pool, 110000)
    take = lab[a0] != lab[a1]
    negative = np.stack([a0[take][:100000], a1[take][:100000]], axis=1)
    pairs = np.concatenate([positive, negative])
    truth = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    L = np.load(basic / "anonymous_labels.npy")
    C = sparse.load_npz(basic / "candidate_incidence.npz")
    u, v = pairs.T
    raw = np.zeros(len(u), dtype=np.float32)
    weighted = raw.copy()
    for col in range(L.shape[1]):
        x = L[u, col]
        hit = (x >= 0) & (x == L[v, col])
        raw += hit
        allx = L[:, col]
        ids, cnt = np.unique(allx[allx >= 0], return_counts=True)
        ix = np.minimum(np.searchsorted(ids, np.maximum(x, 0)), max(len(ids) - 1, 0))
        wts = np.zeros(len(x), np.float32)
        if len(ids):
            wts[hit] = np.log((len(lab) + 1) / (cnt[ix[hit]] + 1))
        weighted += wts
    dot = np.asarray(C[u].multiply(C[v]).sum(axis=1)).ravel()
    n = np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).ravel())
    cos = dot / np.maximum(n[u] * n[v], 1e-12)
    res = []
    for name, s in (("candidate_cosine", cos), ("opened_shared", raw), ("opened_weighted", weighted)):
        fpr, tpr, _ = roc_curve(truth, s)
        res.append({"method": name, "positive_pairs": len(positive), "negative_pairs": len(negative),
                    "auc": float(roc_auc_score(truth, s)), "tpr_at_fpr_le_0.001": float(tpr[fpr <= .001].max())})
    write_json(out, res)
    print(json.dumps(res), flush=True)
    return res


def coverage(work: Path, Ts, out: Path):
    meta = read_json(work / "trusted/traces/server_run.json")["queries"]
    rows = []
    for T in Ts:
        b = work / f"attacks/random_rho0_T{T}/basic"
        L = np.load(b / "anonymous_labels.npy")
        C = sparse.load_npz(b / "candidate_incidence.npz")
        counts = (L >= 0).sum(1)
        q = meta[:T]
        rows.append({"T": T, "N": len(L), "opened_any_record_fraction": float(np.mean(counts > 0)),
                     "mean_opened_subspaces_per_record": float(counts.mean()),
                     "all_segments_fraction": float(np.mean(counts == L.shape[1])),
                     "candidate_any_record_fraction": float(np.mean(np.asarray(C.getnnz(axis=1)) > 0)),
                     "mean_postings_per_query": float(np.mean([x["opened_postings"] for x in q])) if T else None,
                     "mean_candidates_per_query": float(np.mean([x["candidates"] for x in q])) if T else None,
                     "server_open_vote_ms_mean": float(1000 * np.mean([x["open_vote_s"] for x in q])) if T else None,
                     "server_eval_ms_mean": float(1000 * np.mean([x["eval_s"] for x in q])) if T else None})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(rows), flush=True)
    return rows


def retrieval(work: Path, instance: Path, queries: Path, seed: int, out: Path, prepared: bool = False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scmv import codebook as cbk
    from scmv.edb import Instance
    from scmv.reference import SameFlow
    inst = Instance(instance)
    p = inst.params
    plan = read_json(work / f"trusted/query_plan_{seed}.json")
    x = np.load(queries)["x"][plan["query_source_ids"]]
    perm_file = inst.root / "public/permutation.npy"
    qx = x if prepared else cbk.prepare_vectors(x, np.load(perm_file) if perm_file.exists() else None)
    q = cbk.quantize(qx, p.Delta)
    db = np.load(inst.root / "audit/db_quantized.npy").astype(np.float64)
    ref = SameFlow(inst)
    trace = work / f"trusted/traces/trace_{seed}"
    recall, same, t0 = [], [], time.time()
    for lo in range(0, len(q), 40):
        sims = q[lo:lo + 40].astype(np.float64) @ db.T
        for j, scores in enumerate(sims):
            i = lo + j
            cand = np.load(trace / f"leak_q{i:04d}.npz")["candidate_ids"].astype(np.int64)
            top = np.argpartition(-scores, p.k - 1)[:p.k]
            recall.append(len(np.intersect1d(top, cand)) / p.k)
            same.append(bool(np.array_equal(cand, ref.search(q[i])["candidate_ids"])))
    obj = {"queries": len(q), "mean_candidate_recall_at_k_vs_quantized_exhaustive": float(np.mean(recall)),
           "candidate_recall_median": float(np.median(recall)),
           "fraction_queries_with_all_k_in_candidates": float(np.mean(np.array(recall) == 1)),
           "same_parameter_plaintext_candidate_matches": int(sum(same)), "elapsed_s": time.time() - t0}
    write_json(out, obj)
    print(json.dumps(obj), flush=True)
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("identity")
    i.add_argument("--work", required=True)
    i.add_argument("--view", required=True)
    i.add_argument("--basic", required=True)
    i.add_argument("--public")
    i.add_argument("--out", required=True)
    lk = sub.add_parser("linkability")
    lk.add_argument("--work", required=True)
    lk.add_argument("--basic", required=True)
    lk.add_argument("--out", required=True)
    c = sub.add_parser("coverage")
    c.add_argument("--work", required=True)
    c.add_argument("--Ts", default="0,10,50,200,1000")
    c.add_argument("--out", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("--work", required=True)
    r.add_argument("--instance", required=True)
    r.add_argument("--queries", required=True)
    r.add_argument("--seed", type=int, default=301)
    r.add_argument("--prepared", action="store_true")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "identity":
        identity(Path(a.work), Path(a.view), Path(a.basic), Path(a.public) if a.public else None, Path(a.out))
    elif a.cmd == "linkability":
        linkability(Path(a.work), Path(a.basic), Path(a.out))
    elif a.cmd == "coverage":
        coverage(Path(a.work), [int(x) for x in a.Ts.split(",")], Path(a.out))
    else:
        retrieval(Path(a.work), Path(a.instance), Path(a.queries), a.seed, Path(a.out), a.prepared)


if __name__ == "__main__":
    main()
