"""Materialise one strictly bounded attacker view for a (rho, T) condition.

The view contains exactly the adversary's knowledge Z in the KPA game (scheme doc §5,
PPT Def. 1): the EDB, the public corpus (vectors, labels, optional images and proxy
codebooks), the known-plaintext anchors (ids, vectors, labels, optional images) and the
first T server views. It never contains targets, query plaintexts, keys or the codebook.

    python -m security.kpa.views --work W --instance runs/face --rho 0.01 --T 1000 [--pressure]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import link, read_json, view_tag, write_json

PUBLIC_FILES = ("train_vectors.npy", "train_labels.npy", "permutation.npy", "proxy_codebooks.npz")
SAFE_KEYS = ("N", "d", "g", "h", "a", "H", "t", "B", "k", "p", "Delta", "ell", "kappa", "n", "b", "s", "e")


def export(work: Path, instance: Path, rho: str, T: int, pressure: bool = False, trace: int = 301,
           image_root: Path | None = None) -> Path:
    tag = view_tag(rho, T, pressure)
    out = work / "views" / tag
    if out.exists():
        raise RuntimeError(f"view already exists: {out}")
    for sub in ("public", "encrypted", "anchors", f"traces/trace_{trace}"):
        (out / sub).mkdir(parents=True)
    for name in ("Phat.npy", "Tab.npz", "buf.bin", "EDB_manifest.json"):
        link(instance / "server" / name, out / "encrypted" / name)
    for name in PUBLIC_FILES:
        if (work / "public" / name).exists():
            link(work / "public" / name, out / "public" / name)
    pub_images = work / "public" / "images"
    if pub_images.is_dir():
        for f in sorted(pub_images.iterdir()):
            link(f, out / "public" / "images" / f.name)
    source = "rho0.05_pressure.npz" if pressure else f"rho{rho}_draw0.npz"
    z = np.load(work / "trusted" / "anchors" / source, allow_pickle=False)
    ids = z["ids"].astype(np.int64)
    np.savez(out / "anchors" / "anchors.npz", ids=ids, vectors=z["vectors"], labels=z["true_labels"])
    if image_root is not None:
        for i, path in zip(ids, z["image_path"]):
            if str(path):
                link(image_root / str(path), out / "anchors" / "images" / f"{int(i):05d}.jpg")
    cfg = json.loads((instance / "config.json").read_text())["scheme"]
    N = int(cfg["N"])
    np.save(out / "target_ids.npy", np.setdiff1d(np.arange(N, dtype=np.int64), ids))
    for t in range(T):
        link(work / "trusted" / "traces" / f"trace_{trace}" / f"leak_q{t:04d}.npz",
             out / "traces" / f"trace_{trace}" / f"leak_q{t:04d}.npz")
    if T:
        history = read_json(work / "trusted" / "traces" / "server_run.json")["queries"]
        if len(history) < T:
            raise RuntimeError("server history is shorter than the requested prefix")
        write_json(out / "traces" / f"trace_{trace}" / "server_metadata.json", history[:T])
    manifest = {k: cfg[k] for k in SAFE_KEYS}
    manifest.update(T=T, rho=float(rho), anchor_count=int(len(ids)), pressure=pressure,
                    center_rows=int(cfg["H"]), trace=f"trace_{trace}")
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"view": tag, "anchors": int(len(ids)), "traces": T, "unknown_records": N - len(ids)}), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--rho", required=True, help="string as in the anchor file name, e.g. 0, 0.001, 0.01, 0.05")
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--pressure", action="store_true")
    ap.add_argument("--trace", type=int, default=301)
    ap.add_argument("--image-root", help="root of record image paths (face: link anchor images into the view)")
    args = ap.parse_args(argv)
    export(Path(args.work), Path(args.instance), args.rho, args.T, args.pressure, args.trace,
           Path(args.image_root) if args.image_root else None)


if __name__ == "__main__":
    main()
