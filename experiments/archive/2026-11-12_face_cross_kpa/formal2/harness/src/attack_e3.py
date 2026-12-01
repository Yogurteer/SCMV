"""Attacker process (sandboxed): E3 opened-postings reconstruction of the 16 targets.

Reads ONLY attacker_inputs/ (anchors, leakage, EDB).  Never touches trusted/, evaluator_only/,
inputs/, the codebook or any target truth.  Emits pred_e3.npz / pred_e3.csv, which is written
and frozen BEFORE any generation or scoring, as required by the experiment plan.

E3 score between anchor a and target t = number of PRF groups u in which the anonymous
opened-list label of a equals that of t (max 8), from the legitimate opened postings of the
first T queries.  The 10 best-scoring anchors are blended with weights proportional to that
score, then L2-normalised.  Targets with no relation fall back to the fixed anchor prior and
are flagged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import attack_main as am


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--anchors", default=None, help="anchor npz filenames (default: all)")
    ap.add_argument("--topm", type=int, default=10)
    args = ap.parse_args()

    inputs = Path(args.inputs)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    man = json.loads((inputs / "manifest.json").read_text())
    N, G, TB = int(man["N"]), int(man["g"]), int(man["t"])
    targets = np.load(inputs / "target_ids.npy").astype(np.int64)
    T = int(args.T)
    files = ([args.anchors] if isinstance(args.anchors, str) else args.anchors) \
        or sorted(p.name for p in (inputs / "anchors").glob("*.npz"))
    assert len(files) == 1, "this mini experiment uses exactly one anchor set"

    if T == 0:
        L = np.full((N, G), -1, dtype=np.int32)
        from scipy import sparse
        V = sparse.csr_matrix((N, 1), dtype=np.float32)
        C = sparse.csr_matrix((N, 1), dtype=np.float32)
    else:
        L, V, C = am.load_leakage(inputs, args.trace, T, N, G, TB)

    z = np.load(inputs / "anchors" / files[0])
    anchors = {"ids": z["ids"].astype(np.int64), "vectors": z["vectors"].astype(np.float64)}
    S2, S3 = am.kpa_similarity(L, V, C, anchors, targets, G)
    ids, w, ev, fallback = am.pick_top(S3, args.topm)

    # fixed anchor prior (fallback only): the mean anchor vector, unrelated to any target
    prior = anchors["vectors"].mean(axis=0)
    prior = prior / max(float(np.linalg.norm(prior)), 1e-12)
    p_hat = np.einsum("tm,tmd->td", w, anchors["vectors"][ids])
    norms = np.linalg.norm(p_hat, axis=1)
    p_hat = np.divide(p_hat, norms[:, None], out=np.tile(prior, (len(targets), 1)),
                      where=norms[:, None] > 0)
    p_hat[fallback, :] = prior

    np.savez(outdir / "pred_e3.npz", target_ids=targets, p_hat=p_hat.astype(np.float64),
             anchor_ids=anchors["ids"][ids].astype(np.int64), anchor_weights=w.astype(np.float32),
             evidence=ev.astype(np.float32), fallback=fallback.astype(np.uint8),
             T=T, trace=args.trace, topm=args.topm,
             method="E3 opened-postings, shared anonymous-label count, top-10 weighted mean, L2-normalised")
    with open(outdir / "pred_e3.csv", "w") as f:
        f.write("target_id,relations_max_8,fallback,top1_anchor_id,top1_weight,n_anchors_used\n")
        for i, t in enumerate(targets):
            f.write(f"{int(t)},{int(round(float(ev[i])))},{int(fallback[i])},"
                    f"{int(anchors['ids'][ids[i, 0]])},{float(w[i, 0]):.4f},{int(len(ids[i]))}\n")
    coverage = 1.0 - float(fallback.mean())
    (outdir / "coverage.json").write_text(json.dumps({
        "T": T, "trace": args.trace, "n_targets": int(len(targets)),
        "coverage_with_relation": coverage,
        "targets_with_relation": int((~fallback).sum()),
        "fallback_targets": int(fallback.sum()),
        "mean_relations_over_8_groups": float(ev.mean()),
        "max_relations": int(ev.max()) if len(ev) else 0,
        "note": "relations come only from the legitimate opened postings of the first T queries",
    }, indent=2))
    print(f"E3: {len(targets)} targets, coverage {coverage:.3f}, mean relations {ev.mean():.2f}")


if __name__ == "__main__":
    main()
