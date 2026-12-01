"""Freeze the attack used for expensive downstream steps (e.g. image generation) on a SHADOW
instance only: the method with the highest identity-averaged cosine on shadow targets wins.

    python -m security.kpa.select_attack --shadow-work S --tag random_rho0.01_T200 --out attack_selection.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shadow-work", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="e3w,e4,e5")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit("selection already frozen")
    S = Path(args.shadow_work)
    t = np.load(S / "evaluator_only/truths.npz")
    ids, y = t["target_ids"], t["labels"]
    gt = t["vectors"] / np.linalg.norm(t["vectors"], axis=1, keepdims=True)
    b = np.load(S / "attacks" / args.tag / "basic/predictions.npz")
    p = np.load(S / "attacks" / args.tag / "public/public_predictions.npz")
    assert np.array_equal(b["record_ids"], p["record_ids"])
    index = np.full(int(b["record_ids"].max()) + 1, -1)
    index[b["record_ids"]] = np.arange(len(b["record_ids"]))
    ix = index[ids]
    assert np.all(ix >= 0)
    names = args.methods.split(",")
    scores = {}
    for name in names:
        z = b if name + "_vector" in b else p
        x = z[name + "_vector"][ix]
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        cs = (x * gt).sum(1)
        scores[name] = float(np.mean([cs[y == k].mean() for k in np.unique(y)]))
    winner = max(names, key=lambda k: scores[k])
    obj = {"method": winner, "shadow_identity_mean_cosine": scores, "shadow_targets": len(ids),
           "shadow_identities": int(len(np.unique(y))), "tag": args.tag, "tie_break": names,
           "selection_data": "independent shadow identities only"}
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode()
    out.write_bytes(raw)
    out.with_suffix(".sha256").write_text(hashlib.sha256(raw).hexdigest() + f"  {out.name}\n")
    print(raw.decode(), flush=True)


if __name__ == "__main__":
    main()
