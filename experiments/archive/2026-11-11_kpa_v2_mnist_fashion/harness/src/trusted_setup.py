"""Trusted setup: targets, anchor sets, evaluation truths (never exported to the attacker).

Targets are drawn at the *source image* level so that no anchor shares a source image
with any target; this is the source-group disjointness required by the v2 spec.
"""
import argparse
import json

import numpy as np

from instances import load_instance, log, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    inst = load_instance(args.instance)
    w, root = inst["w"], inst["root"]
    out = w / "evaluator_only" / "truths.npz"
    if out.exists() and not args.force:
        raise SystemExit("truths exist")

    prov = np.load(root / "inputs/db_provenance.npz")
    src = prov["source_train_id"].astype(np.int64)
    labels = prov["label"].astype(np.int64)
    N = inst["N"]
    rng = np.random.default_rng(20261110 + 7)

    # one record per source image; targets are source-disjoint by construction
    uniq_src = np.unique(src)
    target_src = rng.choice(uniq_src, size=inst["n_targets"], replace=False)
    target_ids = np.empty(len(target_src), dtype=np.int64)
    for k, s in enumerate(target_src):
        cand = np.flatnonzero(src == s)
        target_ids[k] = cand[rng.integers(len(cand))]
    target_ids = np.sort(target_ids)
    target_sources = set(src[target_ids].tolist())

    anchor_pool = np.flatnonzero(~np.isin(src, list(target_sources)))
    anchor_pool = anchor_pool[rng.permutation(len(anchor_pool))]
    log(f"[{args.instance}] targets {len(target_ids)} over {len(target_sources)} sources; "
        f"anchor pool {len(anchor_pool)} records")

    db = np.load(root / "inputs/db.npy", mmap_mode="r")
    dbq = np.load(root / "inputs/db_quantized.npy", mmap_mode="r")
    images = np.load(root / "inputs/db_images.npy", mmap_mode="r")
    tv = np.asarray(db[target_ids], dtype=np.float64)
    ti = np.asarray(images[target_ids])
    tl = labels[target_ids]
    tq = np.asarray(dbq[target_ids], dtype=np.int16)

    # exact plaintext top-10 over the whole database (evaluator only)
    top10 = np.zeros((len(target_ids), 10), dtype=np.int64)
    chunk = 200
    for lo in range(0, len(target_ids), chunk):
        hi = min(lo + chunk, len(target_ids))
        X = tv[lo:hi]
        S = np.empty((N, hi - lo), dtype=np.float32)
        for d0 in range(0, N, 8192):
            d1 = min(d0 + 8192, N)
            S[d0:d1] = np.asarray(db[d0:d1], dtype=np.float64) @ X.T
        for k in range(hi - lo):
            s = S[:, k].copy()
            s[target_ids[lo + k]] = -np.inf
            top10[lo + k] = np.argsort(-s, kind="stable")[:10]
        log(f"  top-10 {hi}/{len(target_ids)}")

    np.savez(w / "evaluator_only" / "truths.npz", target_ids=target_ids,
             vectors=tv, images=ti, labels=tl, source_train_id=src[target_ids],
             quantized=tq, top10=top10, n_targets=len(target_ids))

    meta = {"instance": args.instance, "n_targets": int(len(target_ids)),
            "n_target_sources": int(len(target_sources)), "anchors": {}}
    for rho in inst["rhos"]:
        n_anchor = max(10, int(round(rho * N)))
        for draw in range(inst["anchor_draws"]):
            r = np.random.default_rng(20261110 + int(rho * 1e6) + draw * 97)
            ids = np.sort(r.choice(anchor_pool, size=n_anchor, replace=False))
            vec = np.asarray(db[ids], dtype=np.float64)
            name = f"rho{rho}_draw{draw}"
            np.savez(w / "trusted" / "anchors" / f"{name}.npz",
                     ids=ids.astype(np.int64), vectors=vec,
                     true_labels=labels[ids], source_train_id=src[ids])
            meta["anchors"][name] = {
                "rho": rho, "draw": draw, "n_anchors": int(n_anchor),
                "source_overlap_with_targets": int(len(np.intersect1d(src[ids], list(target_sources)))),
                "id_overlap_with_targets": int(len(np.intersect1d(ids, target_ids))),
            }
            log(f"  anchors {name}: {n_anchor}")
    np.save(w / "trusted" / "targets.npy", target_ids)
    write_json(w / "trusted" / "anchor_meta.json", meta)
    log(f"[{args.instance}] trusted setup done")


if __name__ == "__main__":
    main()
