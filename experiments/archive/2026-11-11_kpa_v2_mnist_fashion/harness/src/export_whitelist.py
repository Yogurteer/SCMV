"""Single data egress point: export ONLY whitelisted attacker inputs, then validate them.

Forbidden by construction: private codebook / keys / cells, plaintext IMI, query plaintext,
target truth (vectors, labels, images, true neighbours), anchor true labels, source-image IDs.
"""
import argparse
import json
import os
import shutil

import numpy as np

from instances import (display_scale, instance_manifest, load_instance, log, public_permutation,
                       public_reference, sha256_file, write_json)

FORBIDDEN_KEY_TOKENS = [
    "label", "truth", "source", "cell", "codebook", "key", "centroid", "plaintext",
    "top10", "top_k", "provenance", "query", "secret",
]
ALLOWED_NPZ_KEYS = {
    "anchors": {"ids", "vectors"},
    "leak": {"labels", "positions", "byte_lengths", "opened_ids", "vote_idx", "vote_val", "candidate_ids"},
    "reference": {"images", "vectors"},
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

    # ---- public parameters and public corpus -----------------------------------
    write_json(ai / "manifest.json", instance_manifest(inst))
    cfg = dict(inst["cfg"])
    write_json(ai / "public" / "pp.json", cfg)
    shutil.copy2(root / "public/pixel_permutation.npy", ai / "public/permutation.npy")
    imgs, labels = public_reference(inst)
    np.save(ai / "public/reference_images.npy", imgs)
    np.save(ai / "public/reference_labels.npy", labels.astype(np.int64))
    write_json(ai / "public/display_scale.json",
               {"mean_image_l2_norm": display_scale(inst),
                "note": "public mean L2 norm of the public reference images; used only to rescale a "
                        "reconstructed unit vector into a displayable [0,255] image"})

    # ---- encrypted storage -----------------------------------------------------
    link_or_copy(root / "server/Phat.npy", ai / "encrypted/Phat.npy")
    shutil.copy2(root / "server/EDB_manifest.json", ai / "encrypted/EDB_manifest.json")

    # ---- anchors: (aligned id, public plaintext vector) only -------------------
    n_anchor_files = 0
    for f in sorted((w / "trusted" / "anchors").glob("*.npz")):
        z = np.load(f)
        with np.load(f) as zz:
            np.savez(ai / "anchors" / f.name, ids=zz["ids"].astype(np.int64),
                     vectors=zz["vectors"].astype(np.float64))
        n_anchor_files += 1
    # ---- traces: server-visible leakage only -----------------------------------
    n_trace_files = 0
    for tdir in sorted((w / "trusted" / "traces").glob("trace_*")):
        dst = ai / "traces" / tdir.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(tdir.glob("leak_q*.npz")):
            link_or_copy(f, dst / f.name)
            n_trace_files += 1
    np.save(ai / "target_ids.npy", np.load(w / "trusted" / "targets.npy").astype(np.int64))

    # ---- validation -------------------------------------------------------------
    problems = []
    for p in ai.rglob("*.npz"):
        keys = set(np.load(p).files)
        kind = ("anchors" if "anchors" in p.parts else
                "leak" if "leak_q" in p.name else
                "targets" if p.name == "target_ids.npy" else "reference")
        allowed = ALLOWED_NPZ_KEYS.get(kind, set())
        if not keys <= allowed:
            problems.append(f"{p}: unexpected keys {sorted(keys - allowed)}")
    # structural checks
    z = np.load(ai / "anchors" / sorted(os.listdir(ai / "anchors"))[0])
    if "true_labels" in z.files:
        problems.append("anchors leak true labels")
    if len(np.intersect1d(np.load(ai / "target_ids.npy"),
                          np.load(w / "trusted" / "anchors" / sorted(os.listdir(ai / "anchors"))[0])["ids"])) > 0:
        problems.append("anchors overlap targets")
    if problems:
        raise SystemExit("WHITELIST VALIDATION FAILED:\n" + "\n".join(problems))
    write_json(ai / "EXPORT_AUDIT.json", {
        "instance": args.instance,
        "anchor_files": n_anchor_files,
        "leak_files": n_trace_files,
        "allowed_npz_keys": {k: sorted(v) for k, v in ALLOWED_NPZ_KEYS.items()},
        "explicitly_absent": ["private codebook Q_e", "master key / mask key / token key",
                              "plaintext IMI cells per id", "(u,c) token mapping",
                              "anchor true labels", "target vectors/labels/images",
                              "true nearest neighbours", "query plaintext / source ids",
                              "client decoded scores / final Top-k"],
        "validation": "passed",
        "edb_sha256": sha256_file(ai / "encrypted/Phat.npy"),
    })
    log(f"[{args.instance}] exported {n_anchor_files} anchor sets, {n_trace_files} leakage records -> {ai}")


if __name__ == "__main__":
    main()
