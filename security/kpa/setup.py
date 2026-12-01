"""Trusted setup: freeze evaluation targets and nested known-plaintext anchor sets.

* one target record per identity/label (records of that label otherwise stay in the DB);
* for each rho, anchors = the first round(rho*N) records of ONE secret permutation of the
  non-target pool, so anchor sets are nested (rho=0.1% subset of 1% subset of 5%);
* optional "pressure" set: one non-target record of every identity (worst-case coverage).

Everything is derived from ``trusted/selection_seed.bin`` (16 random bytes, created once).

    python -m security.kpa.setup --work W --instance runs/face --provenance records.npz \
        --rhos 0,0.001,0.01,0.05 --pressure
"""
from __future__ import annotations

import argparse
import hashlib
import secrets
from pathlib import Path

import numpy as np

from .common import write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--instance", required=True, help="scmv instance root (uses audit/db.npy)")
    ap.add_argument("--provenance", required=True, help=".npz with 'label' [N] (+ optional image_path, source_image_id)")
    ap.add_argument("--rhos", default="0,0.001,0.01,0.05")
    ap.add_argument("--pressure", action="store_true", help="also write rho0.05_pressure anchors")
    args = ap.parse_args(argv)
    w = Path(args.work)
    for d in ("trusted/anchors", "evaluator_only", "trusted/traces"):
        (w / d).mkdir(parents=True, exist_ok=True)
    out = w / "evaluator_only" / "truths.npz"
    if out.exists():
        raise SystemExit("refusing to overwrite frozen targets")
    prov = np.load(args.provenance, allow_pickle=False)
    labels = prov["label"].astype(np.int64)
    N = len(labels)
    paths = prov["image_path"] if "image_path" in prov.files else np.array([""] * N)
    sources = prov["source_image_id"] if "source_image_id" in prov.files else np.arange(N)
    vectors = np.load(Path(args.instance) / "audit" / "db.npy", mmap_mode="r")
    if len(vectors) != N:
        raise SystemExit(f"provenance has {N} records but the instance DB has {len(vectors)}")
    seed_path = w / "trusted" / "selection_seed.bin"
    if not seed_path.exists():
        seed_path.write_bytes(secrets.token_bytes(16))
        seed_path.chmod(0o600)
    seed = hashlib.sha256(seed_path.read_bytes() + b"targets-and-anchors").digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], "big"))

    identities = np.unique(labels)
    targets = np.sort(np.array([rng.choice(np.flatnonzero(labels == y)) for y in identities], dtype=np.int64))
    pool = np.setdiff1d(np.arange(N, dtype=np.int64), targets)
    order = rng.permutation(pool)
    counts = {}
    for rho in [float(r) for r in args.rhos.split(",")]:
        n = int(round(rho * N))
        ids = np.sort(order[:n])
        np.savez(w / "trusted" / "anchors" / f"rho{rho:g}_draw0.npz", ids=ids,
                 vectors=np.asarray(vectors[ids], dtype=np.float64), true_labels=labels[ids],
                 image_path=paths[ids], source_train_id=sources[ids])
        counts[f"{rho:g}"] = n
    if args.pressure:
        targetset = set(targets.tolist())
        chosen = []
        for y in identities:
            cand = np.array([i for i in np.flatnonzero(labels == y) if int(i) not in targetset])
            if len(cand):
                chosen.append(int(rng.choice(cand)))
        ids = np.sort(np.array(chosen, dtype=np.int64))
        np.savez(w / "trusted" / "anchors" / "rho0.05_pressure.npz", ids=ids,
                 vectors=np.asarray(vectors[ids], dtype=np.float64), true_labels=labels[ids],
                 image_path=paths[ids], source_train_id=sources[ids])
        counts["pressure"] = len(ids)
    np.savez(out, target_ids=targets, vectors=np.asarray(vectors[targets], dtype=np.float64),
             image_path=paths[targets], labels=labels[targets], source_train_id=sources[targets])
    np.save(w / "trusted" / "records_labels.npy", labels)
    info = {"N": N, "targets": len(targets), "unique_target_identities": int(len(np.unique(labels[targets]))),
            "anchor_counts": counts, "record_identities_are_numeric": True}
    write_json(w / "trusted" / "setup_audit.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
