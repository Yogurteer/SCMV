"""Single egress point for the LFW mini experiment: export ONLY whitelisted attacker inputs.

Deliberately absent (validated below): LFW images or identity names, target vectors/labels,
true IMI cells, codebook, keys, query plaintext, anchor true labels, plaintext neighbours.
There is no public reference corpus and no E4 stage in this experiment.
"""
import argparse
import json
import os
import shutil

import numpy as np

from instances import instance_manifest, load_instance, log, sha256_file, write_json

ALLOWED_NPZ_KEYS = {
    "anchors": {"ids", "vectors"},
    "leak": {"labels", "positions", "byte_lengths", "opened_ids", "vote_idx", "vote_val", "candidate_ids"},
    "targets": {"target_ids"},
}


def link_or_copy(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    inst = load_instance(args.instance)
    root, w = inst["root"], inst["w"]
    ai = w / "attacker_inputs"
    if ai.exists() and args.force:
        shutil.rmtree(ai)
    for sub in ["public", "encrypted", "anchors", "traces"]:
        (ai / sub).mkdir(parents=True, exist_ok=True)

    write_json(ai / "manifest.json", instance_manifest(inst))
    write_json(ai / "public" / "pp.json", dict(inst["cfg"]))
    shutil.copy2(root / "public/pixel_permutation.npy", ai / "public/permutation.npy")
    shutil.copy2(root / "server/EDB_manifest.json", ai / "encrypted/EDB_manifest.json")
    link_or_copy(root / "server/Phat.npy", ai / "encrypted/Phat.npy")

    n_anchor_files = 0
    for f in sorted((w / "trusted" / "anchors").glob("*.npz")):
        with np.load(f) as z:
            np.savez(ai / "anchors" / f.name, ids=z["ids"].astype(np.int64),
                     vectors=z["vectors"].astype(np.float64))
        n_anchor_files += 1

    n_trace_files = 0
    for tdir in sorted((w / "trusted" / "traces").glob("trace_*")):
        dst = ai / "traces" / tdir.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(tdir.glob("leak_q*.npz")):
            link_or_copy(f, dst / f.name)
            n_trace_files += 1
    np.save(ai / "target_ids.npy", np.load(w / "trusted" / "targets.npy").astype(np.int64))

    problems = []
    for p in ai.rglob("*.npz"):
        keys = set(np.load(p).files)
        kind = ("anchors" if "anchors" in p.parts else
                "leak" if "leak_q" in p.name else
                "targets" if p.name == "target_ids.npy" else None)
        allowed = ALLOWED_NPZ_KEYS.get(kind, set())
        if not keys <= allowed:
            problems.append(f"{p}: unexpected keys {sorted(keys - allowed)}")
    anchor_files = sorted((ai / "anchors").glob("*.npz"))
    if not anchor_files:
        problems.append("no anchor set exported")
    else:
        first = np.load(anchor_files[0])
        if "true_labels" in first.files or "source_train_id" in first.files:
            problems.append("anchors leak true labels / source ids")
        if len(np.intersect1d(np.load(ai / "target_ids.npy"), first["ids"])) > 0:
            problems.append("anchors overlap targets")
    leaked = [str(p) for p in ai.rglob("*")
              if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".csv"}]
    if leaked:
        problems.append(f"image/label files inside attacker_inputs: {leaked[:3]}")
    if problems:
        raise SystemExit("WHITELIST VALIDATION FAILED:\n" + "\n".join(problems))

    write_json(ai / "EXPORT_AUDIT.json", {
        "instance": args.instance,
        "anchor_files": n_anchor_files,
        "leak_files": n_trace_files,
        "allowed_npz_keys": {k: sorted(v) for k, v in ALLOWED_NPZ_KEYS.items()},
        "explicitly_absent": ["LFW images / identity names", "private codebook",
                              "master key / mask key / token key", "plaintext IMI cells per id",
                              "(u,c) token<->cell mapping", "anchor true labels",
                              "target vectors / labels / images", "true nearest neighbours",
                              "query plaintext / query image ids", "client decoded scores / Top-k"],
        "validation": "passed",
        "edb_sha256": sha256_file(ai / "encrypted/Phat.npy"),
    })
    log(f"[{args.instance}] exported {n_anchor_files} anchor set(s), {n_trace_files} leakage records")


if __name__ == "__main__":
    main()
