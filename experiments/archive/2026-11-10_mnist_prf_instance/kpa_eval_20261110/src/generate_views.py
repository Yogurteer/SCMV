"""Synthesize server-visible views of the existing EDB, without replaying masks.

The owner oracle in this file may use the private codebook and assignments only
to emulate the protocol.  Saved views contain opaque labels, opened postings,
and candidate IDs, i.e. information available to the server; they do not
contain the secret codebook or unopened ID/label links.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from common import plain_ctr_dist, probes_from_dist, choose_candidates

def main():
    start = time.time()
    (OUT / "views").mkdir(exist_ok=True)
    src = np.load(ROOT / "inputs/mnist_original.npz")
    original_q = np.load(ROOT / "inputs/q_provenance.npz")["source_test_id"]
    rng = np.random.default_rng(2026111001)
    rest = np.setdiff1d(np.arange(len(src["x_test"])), original_q)
    order = np.r_[original_q, rng.permutation(rest)]
    assert len(order) == 10000 and len(np.unique(order)) == 10000
    pix = np.load(ROOT / "public/pixel_permutation.npy")
    q = src["x_test"][order].reshape(-1, 784)[:, pix].astype(np.float64)
    q /= np.linalg.norm(q, axis=1)[:, None]
    qbar = np.rint(q * 8192).astype(np.int16)
    assert np.array_equal(qbar[:20], np.load(ROOT / "inputs/q_quantized.npy"))
    np.save(OUT / "views/query_test_order.npy", order)

    cbar = np.load(ROOT / "audit/private_codebook.npz")["quantized"]
    cells = np.load(ROOT / "audit/private_db_cells.npy")
    maps = np.stack([rng.permutation(2500) for _ in range(8)]).astype(np.uint16)
    opaque = np.stack([maps[u, cells[:, u]] for u in range(8)], axis=1)
    probes = np.empty((10000, 8, 75), np.uint16)
    candidates = np.empty((10000, 300), np.uint32)
    hit_count = np.empty(10000, np.int32)
    observed = np.zeros((8, 2500), bool)
    votes = np.empty(100000, np.uint8)
    lut = np.zeros(2500, np.uint8)
    verified = 0
    online = json.loads((ROOT / "results/online_run.json").read_text())["queries"]
    for i, v in enumerate(qbar):
        pp = probes_from_dist(plain_ctr_dist(v, cbar))
        probes[i] = maps[np.arange(8)[:, None], pp]
        votes.fill(0)
        for u in range(8):
            lut.fill(0)
            lut[pp[u]] = 1
            votes += lut[cells[:, u]]
            observed[u, probes[i, u]] = True
        hit_count[i] = np.count_nonzero(votes)
        # Same order as lexsort((-votes, ID)); stop before scanning lower votes.
        parts = []
        remaining = 300
        for n in range(8, 0, -1):
            ids = np.flatnonzero(votes == n)[:remaining]
            parts.append(ids)
            remaining -= len(ids)
            if remaining == 0:
                break
        assert remaining == 0
        selected = np.concatenate(parts).astype(np.uint32)
        candidates[i] = selected
        if i < 20:
            original = np.load(ROOT / "results" / f"q{i:03d}" / "decoded.npz")
            view = np.load(ROOT / "server" / ("view_" + online[i]["sid"] + ".npz"))
            assert np.array_equal(pp, original["probe_cells"])
            assert np.array_equal(votes, view["votes"])
            assert np.array_equal(selected, original["candidate_ids"])
            assert np.array_equal(selected, choose_candidates(votes))
            verified += 1
        if i + 1 in (100, 1000, 10000):
            # Equivalent to collecting the opened ID lists; never expose a cell
            # label for an ID whose posting was not actually opened.
            opened_for_id = np.stack([observed[u, opaque[:, u]] for u in range(8)], axis=1)
            disclosed = np.where(opened_for_id, opaque.astype(np.int16), -1)
            np.savez_compressed(OUT / "views" / f"disclosed_T{i+1}.npz", id_label=disclosed)
            print(json.dumps({"completed": i + 1, "elapsed_s": round(time.time()-start, 2),
                              "visible_id_segment_fraction": float(opened_for_id.mean()),
                              "visible_all_8_fraction": float(opened_for_id.all(axis=1).mean())}), flush=True)
    np.save(OUT / "views/probes_opaque.npy", probes)
    np.save(OUT / "views/candidates.npy", candidates)
    np.save(OUT / "views/hit_counts.npy", hit_count)
    (OUT / "views/generation.json").write_text(json.dumps({
        "queries": 10000, "selection": "20 recorded queries followed by a seeded permutation of remaining MNIST test images",
        "seed": 2026111001, "real_trace_checks_passed": verified,
        "checks": ["plaintext probe cells", "all 100000 per-ID votes", "ordered 300 candidate IDs"],
        "synthetic": True, "encrypted_qhat_generated": False,
        "one_time_masks_consumed": 0, "seconds": time.time()-start,
    }, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
