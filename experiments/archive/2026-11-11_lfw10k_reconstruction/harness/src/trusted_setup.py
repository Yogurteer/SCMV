"""Trusted setup for the LFW-10K instance: 16 fixed unknown targets + rho=1% anchors.

Targets are drawn (a) before any attack, (b) from *distinct identities*, (c) disjoint from
all anchor IDs and from every anchor source image.  The target list and the anchor list are
frozen here and only then exported; nothing downstream re-selects them.
"""
import argparse

import numpy as np

from instances import load_instance, log, write_json

SEED = 20261111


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
    labels = prov["label"].astype(np.int64)
    src = prov["source_image_id"].astype(np.int64)
    image_path = prov["image_path"]
    N = inst["N"]
    n_targets = int(inst["n_targets"])
    rng = np.random.default_rng(SEED + 7)

    # ---- 16 targets, one image per distinct identity ----------------------------
    ids_present = np.unique(labels)
    assert len(ids_present) >= 50 * n_targets, len(ids_present)
    picked_ids = rng.choice(ids_present, size=8 * n_targets, replace=False)
    target_ids = []
    for c in picked_ids:
        cand = np.flatnonzero(labels == c)
        target_ids.append(int(cand[rng.integers(len(cand))]))
        if len(target_ids) == n_targets:
            break
    target_ids = np.sort(np.array(target_ids, dtype=np.int64))
    assert len(target_ids) == n_targets
    target_sources = set(src[target_ids].tolist())

    # ---- rho = 1% anchors, source- and id-disjoint from the targets -------------
    db = np.load(root / "inputs/db.npy", mmap_mode="r")
    meta = {"instance": args.instance, "n_targets": n_targets, "seed": SEED, "anchors": {}}
    anchor_pool = np.setdiff1d(np.arange(N, dtype=np.int64), target_ids)
    anchor_pool = anchor_pool[~np.isin(src[anchor_pool], list(target_sources))]
    for rho in [float(r) for r in inst["rhos"]]:
        n_anchor = max(10, int(round(rho * N)))
        for draw in range(int(inst["anchor_draws"])):
            r = np.random.default_rng(SEED + int(rho * 1e6) + draw * 97)
            ids = np.sort(r.choice(anchor_pool, size=n_anchor, replace=False))
            vec = np.asarray(db[ids], dtype=np.float64)
            name = f"rho{rho:g}_draw{draw}"
            np.savez(w / "trusted" / "anchors" / f"{name}.npz",
                     ids=ids.astype(np.int64), vectors=vec,
                     true_labels=labels[ids], source_train_id=src[ids])
            meta["anchors"][name] = {
                "rho": rho, "draw": draw, "n_anchors": int(n_anchor),
                "id_overlap_with_targets": int(len(np.intersect1d(ids, target_ids))),
                "source_overlap_with_targets": int(len(np.intersect1d(src[ids], list(target_sources)))),
            }
            log(f"[{args.instance}] anchors {name}: {n_anchor} ids, overlap 0")

    tv = np.asarray(db[target_ids], dtype=np.float64)
    tsrc = src[target_ids]
    tpaths = image_path[target_ids]
    np.savez(w / "evaluator_only" / "truths.npz",
             target_ids=target_ids, vectors=tv, image_path=tpaths,
             labels=labels[target_ids], source_train_id=tsrc,
             det_score=prov["det_score"][target_ids],
             n_targets=n_targets,
             selection="seed 20261118, distinct identities, pre-registered before the attack")
    np.save(w / "trusted" / "targets.npy", target_ids)
    np.save(w / "trusted" / "target_identities.npy", labels[target_ids])
    meta["targets"] = {
        "ids": target_ids.tolist(),
        "identities": labels[target_ids].tolist(),
        "n_identities": int(len(np.unique(labels[target_ids]))),
        "selection": "fixed before the attack; not filtered on reconstruction quality",
    }
    write_json(w / "trusted" / "anchor_meta.json", meta)
    log(f"[{args.instance}] trusted setup done: {n_targets} targets, {n_anchor} anchors")


if __name__ == "__main__":
    main()
