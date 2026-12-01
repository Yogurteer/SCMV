"""Shared helpers for the KPA evaluation pipeline.

Work directory layout (``--work W``); the trusted/attacker split is enforced by
``sandbox.py`` when attacks run through ``run_grid.py``:

    W/trusted/            records.npz (labels, provenance), anchors/, traces/, query_plan_*.json
    W/evaluator_only/     truths.npz (targets: ids, vectors, labels)   -- scoring only
    W/public/             train_vectors.npy, train_labels.npy, proxy_codebooks.npz, [images/]
    W/views/<tag>/        bounded attacker view for one (rho, T)       -- attacker input
    W/attacks/<tag>/      attacker outputs (basic/, public/)
    W/metrics/<tag>/      evaluator outputs
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def link(src: Path, dst: Path):
    """Hard-link (same inode) so that views never duplicate the EDB; refuses mismatches."""
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if os.stat(src).st_ino != os.stat(dst).st_ino:
            raise RuntimeError(f"existing mismatched file {dst}")
        return
    try:
        os.link(src, dst)
    except OSError:                       # cross-device: fall back to a symlink
        dst.symlink_to(src.resolve())


def view_tag(rho: str, T: int, pressure: bool = False) -> str:
    return ("pressure" if pressure else "random") + f"_rho{rho}_T{T}"


def load_leakage(view: Path, trace: str, T: int, N: int, G: int, TB: int):
    """Parse the first T server views.

    Returns
      L [N, G] int32 : stable anonymous label id of the opened list containing record i in
                       segment u (-1 if never opened);
      V [N, T] csr   : collision votes;  C [N, T] csr : candidate incidence.
    """
    L = np.full((N, G), -1, dtype=np.int32)
    lmap, vr, vc, vv, cr, cc = {}, [], [], [], [], []
    tdir = view / "traces" / trace
    for qi in range(T):
        z = np.load(tdir / f"leak_q{qi:04d}.npz")
        labs = z["labels"]
        cnts = z["byte_lengths"].astype(np.int64) // 4
        seg = np.repeat(np.arange(labs.shape[0]), cnts)
        lids = np.empty(labs.shape[0], dtype=np.int32)
        for j in range(labs.shape[0]):
            b = labs[j].tobytes()
            v = lmap.get(b)
            if v is None:
                v = len(lmap)
                lmap[b] = v
            lids[j] = v
        L[z["opened_ids"], seg // TB] = lids[seg]
        vr.append(z["vote_idx"].astype(np.int64))
        vc.append(np.full(len(z["vote_idx"]), qi, dtype=np.int64))
        vv.append(z["vote_val"].astype(np.float32))
        cr.append(z["candidate_ids"].astype(np.int64))
        cc.append(np.full(len(z["candidate_ids"]), qi, dtype=np.int64))
    if T == 0:
        z0 = sparse.csr_matrix((N, 1), dtype=np.float32)
        return L, z0, z0
    V = sparse.csr_matrix((np.concatenate(vv), (np.concatenate(vr), np.concatenate(vc))), shape=(N, T))
    C = sparse.csr_matrix((np.ones(sum(len(x) for x in cr), np.float32),
                           (np.concatenate(cr), np.concatenate(cc))), shape=(N, T))
    return L, V, C
