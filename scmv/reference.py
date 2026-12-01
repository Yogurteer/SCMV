"""Plaintext references used for verification and recall (never used by the protocol).

* ``SameFlow``  : the SCMV retrieval rule in plaintext with the SAME quantised codebook,
                  cells, t, B and tie rules; the encrypted protocol must match it exactly.
* ``exact_topk``: exhaustive ground truth (float cosine or quantised integer inner product).
"""
from __future__ import annotations

import numpy as np

from . import codebook as cbk
from .edb import Instance
from .index import choose_candidates


class SameFlow:
    def __init__(self, inst: Instance):
        self.params = inst.params
        self.cbar = inst.audit("private_codebook.npz")["quantized"]
        self.cells = inst.audit("private_db_cells.npy")
        self.xbar = np.load(inst.root / "audit" / "db_quantized.npy", mmap_mode="r")

    def search(self, qbar) -> dict:
        p = self.params
        dist = cbk.plain_center_distances(qbar, self.cbar, p)
        probes = cbk.probes_from_distances(dist, p)
        votes = np.zeros(p.N, dtype=np.uint16)
        for u in range(p.g):
            votes += np.isin(self.cells[:, u], probes[u]).astype(np.uint16)
        ids = choose_candidates(votes, p.B)
        scores = np.asarray(self.xbar[ids.astype(np.int64)], dtype=np.int64) @ np.asarray(qbar, dtype=np.int64)
        order = np.lexsort((ids, -scores))[:p.k]
        return {"center_distances": dist, "probes": probes, "votes": votes, "candidate_ids": ids,
                "candidate_scores": scores, "topk": ids[order]}


def exact_topk(db, queries, k: int, batch: int = 256) -> np.ndarray:
    """Exhaustive Top-k by inner product (cosine for unit vectors), ties by lower id."""
    db = np.asarray(db)
    queries = np.atleast_2d(np.asarray(queries))
    exact_int = np.issubdtype(db.dtype, np.integer)
    out = np.empty((len(queries), k), dtype=np.int64)
    for lo in range(0, len(queries), batch):
        q = queries[lo:lo + batch]
        if exact_int:
            sims = q.astype(np.int64) @ db.astype(np.int64).T
        else:
            sims = q.astype(np.float64) @ db.astype(np.float64).T
        for j, row in enumerate(sims):
            kth = np.partition(row, len(row) - k)[len(row) - k]          # k-th largest value
            cand = np.flatnonzero(row >= kth)
            order = np.lexsort((cand, -row[cand]))[:k]
            out[lo + j] = cand[order]
    return out


def recall_at_k(found, truth) -> np.ndarray:
    found = np.atleast_2d(found)
    truth = np.atleast_2d(truth)
    return np.array([len(np.intersect1d(f, t)) / len(t) for f, t in zip(found, truth)])
