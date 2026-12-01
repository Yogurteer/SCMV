"""Ciphertext arithmetic audit for the new 512-D instance (trusted side).

Checks, on the frozen EDB:
  1. the public code satisfies D C^T = 0 mod p and C has full row rank;
  2. every sampled Phat row prefix equals mask + [x mod p | x D^T] for the stored vector;
  3. a real two-round client simulation decrypts EXACTLY to the plaintext integer scores
     (db rows and centroid rows), so the ciphertext is functionally exact -- no silent wrap;
  4. the no-wrap margin: max |plaintext score| < p/2.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from instances import load_instance, log, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--queries", type=int, default=8)
    ap.add_argument("--ids", type=int, default=64)
    args = ap.parse_args()
    inst = load_instance(args.instance)
    root = inst["root"]
    sys.path.insert(0, str(root / "src"))
    from common import (CFG, P, Native, Stream, alphas, assemble, ctr_dist_from_gamma, decode, kdf,
                        mask_rows, modmm, partition, plain_ctr_dist, precompute_pair, quantize,
                        sample_codes)

    native = Native()
    msk = (root / "client/master.key").read_bytes()
    dp, w, _ = sample_codes(msk, native)
    phat = np.load(root / "server/Phat.npy", mmap_mode="r")
    H, N, n = inst["H"], inst["N"], inst["n"]
    dbq = np.load(root / "inputs/db_quantized.npy", mmap_mode="r")
    cbar = np.load(root / "audit/private_codebook.npz")["quantized"]
    codes = np.load(root / "audit/private_random_codes.npz")
    out = {"instance": args.instance, "Phat_shape": list(phat.shape),
           "Delta": inst["Delta"], "d": inst["D"], "n": n, "ell": inst["ell"],
           "kappa": inst["cfg"]["kappa"], "h": inst["cfg"]["h"], "g": inst["G"]}

    orth = modmm(codes["D"], codes["C"].T)
    out["orthogonality_zero_entries"] = int(np.count_nonzero(orth))
    out["rank_C"] = int(native.rank(codes["C"]))
    out["rank_ok"] = out["rank_C"] == inst["ell"]

    # ---- 2. row-prefix reconstruction (data rows + centroid rows) --------------
    rng = np.random.default_rng(7)
    rows = np.r_[rng.integers(0, H, 8), H + rng.integers(0, N, 24)]
    p = np.zeros((len(rows), inst["ell"]), dtype=np.int64)
    pctr = np.zeros((H, inst["ell"]), dtype=np.int64)
    cb = np.load(root / "audit/private_codebook.npz")["quantized"]
    for u in range(inst["G"]):
        for j in range(2):
            lo, r = (2 * u + j) * inst["cfg"]["h"], (2 * u + j) * inst["cfg"]["a"]
            z = cb[u, j].astype(np.int64)
            pctr[r:r + inst["cfg"]["a"], lo:lo + inst["cfg"]["h"]] = 2 * z
            pctr[r:r + inst["cfg"]["a"], -1] = -np.sum(z * z, axis=1)
    for j, row in enumerate(rows):
        p[j] = pctr[row] if row < H else np.r_[dbq[row - H], 0]
    ref = np.concatenate([(p % P).astype(np.uint32), modmm(p, dp)], axis=1)
    got = (phat[rows].astype(np.int64) - mask_rows(msk, rows).astype(np.int64)) % P
    out["row_prefix_exact"] = bool(np.array_equal(got, ref))
    out["rows_checked"] = int(len(rows))

    # ---- 3./4. real two-round decryption vs plaintext --------------------------
    qpool = np.load(root / "inputs/query_pool.npz")["permuted_unit"]
    qi = rng.choice(len(qpool), size=min(args.queries, len(qpool)), replace=False)
    max_abs = 0.0
    checks = []
    for k, idx in enumerate(qi):
        qbar = quantize(qpool[idx:idx + 1])[0]
        ids = np.sort(rng.choice(N, size=args.ids, replace=False)).astype(np.int64)
        r, cc = precompute_pair(msk, dp, w, 9100000 + k, native)
        sid = f"audit-{k}"
        alpha = alphas(msk, sid)
        blocks = partition(bytes(rng.integers(0, 256, 32, dtype=np.uint8)))
        qt, qhat = assemble(qbar, cc, alpha, blocks)
        gamma = decode(msk, np.arange(H), native.blocks(phat, np.arange(H, dtype=np.int64), blocks, qhat),
                       qt, alpha, native)
        # decode() returns 2<q_seg,z>-|z|^2 per centroid row; the client turns it into
        # |q_seg-z|^2 by subtracting ||q_seg||^2 (same convention as gen_trace.py).
        qnorm = np.sum(qbar.astype(np.int64).reshape(inst["G"], 2, inst["cfg"]["h"]) ** 2, axis=2)
        got_ctr = (qnorm[:, :, None] - gamma.reshape(inst["G"], 2, inst["cfg"]["a"])).reshape(-1)
        plain_ctr = plain_ctr_dist(qbar, cbar).reshape(-1)
        y = native.blocks(phat, ids + H, blocks, qhat)
        got_scores = decode(msk, ids + H, y, qt, alpha, native)
        want_scores = (dbq[ids].astype(np.int64) @ qbar.astype(np.int64))
        ok_ctr = bool(np.array_equal(got_ctr, plain_ctr))
        ok_score = bool(np.array_equal(got_scores, want_scores))
        max_abs = max(max_abs, float(np.abs(want_scores).max()), float(np.abs(plain_ctr).max()))
        checks.append({"query": int(idx), "center_distance_exact": ok_ctr,
                       "candidate_score_exact": ok_score,
                       "max_abs_plain_score": float(np.abs(want_scores).max())})
        log(f"  audit query {k+1}/{len(qi)} ctr={ok_ctr} score={ok_score}")
    out["roundtrip_checks"] = checks
    out["roundtrip_all_exact"] = all(c["center_distance_exact"] and c["candidate_score_exact"]
                                     for c in checks)
    out["max_abs_plaintext_score"] = max_abs
    out["no_wrap_margin_P_over_2"] = P // 2
    out["no_wrap_ok"] = max_abs < P // 2
    out["passed"] = bool(out["orthogonality_zero_entries"] == 0 and out["rank_ok"]
                         and out["row_prefix_exact"] and out["roundtrip_all_exact"] and out["no_wrap_ok"])
    write_json(inst["w"] / "results" / "edb_arithmetic_audit.json", out)
    log(json.dumps({k: out[k] for k in ["orthogonality_zero_entries", "rank_ok", "row_prefix_exact",
                                        "roundtrip_all_exact", "max_abs_plaintext_score",
                                        "no_wrap_ok", "passed"]}, indent=1))
    if not out["passed"]:
        raise SystemExit("EDB ARITHMETIC AUDIT FAILED")


if __name__ == "__main__":
    main()
