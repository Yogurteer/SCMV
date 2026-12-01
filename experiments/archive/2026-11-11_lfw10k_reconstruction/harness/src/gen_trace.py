"""Trusted trace generator: run real two-round SCMV queries and record server-visible leakage.

Produces, per trace seed:
  <work>/trusted/traces/trace_<seed>/leak_q%04d.npz   (server-visible leakage, see kpa_server.py)
  <work>/trusted/traces/trace_<seed>/tokens_q%04d.npy (client request, kept for audit only)
  <work>/trusted/query_plan_<seed>.json               (PRIVATE: query plaintext provenance)
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-queries", type=int, required=True)
    ap.add_argument("--pool-base", type=int, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from instances import load_instance, log
    inst = load_instance(args.instance)
    root = inst["root"]
    sys.path.insert(0, str(root / "src"))
    from common import (CFG, Native, Stream, alphas, assemble, ctr_dist_from_gamma, decode,
                        kdf, normalize, partition, plain_ctr_dist, precompute_pair,
                        probes_from_dist, quantize, receive, sample_codes, send, pack, token, topk)

    trace_dir = inst["w"] / "trusted" / "traces" / f"trace_{args.seed}"
    run_dir = inst["w"] / "trusted" / "run" / f"trace_{args.seed}"
    if trace_dir.exists() and not args.overwrite:
        raise SystemExit(f"trace exists: {trace_dir}")
    trace_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261110 + args.seed)
    src = np.load(root / inst["query_pool_file"])
    x_test, y_test = src["x_test"], src["y_test"]
    perm = np.load(root / "public/pixel_permutation.npy")
    pool = np.arange(len(x_test))
    blacklist = root / "trusted/target_identities.npy"
    if blacklist.exists():
        bad = set(np.load(blacklist).tolist())
        pool = pool[~np.isin(y_test[pool], list(bad))]
    qids = pool[rng.permutation(len(pool))[: args.n_queries]]
    qbars = quantize(normalize(x_test[qids], perm))
    log(f"[{args.instance}] trace {args.seed}: {len(qids)} queries")

    native = Native()
    msk = (root / "client/master.key").read_bytes()
    dp, w, _ = sample_codes(msk, native)
    cbar = np.load(root / "audit/private_codebook.npz")["quantized"]

    server_log = open(inst["w"] / "logs" / f"server_trace_{args.seed}.log", "wb")
    cmd = [sys.executable, "-u", str(Path(__file__).resolve().parent / "kpa_server.py"),
           "--instance", args.instance, "--raw-dir", str(trace_dir), "--run-dir", str(run_dir)]
    proc = subprocess.Popen(cmd, cwd=str(Path(__file__).resolve().parent), stdout=server_log,
                            stderr=subprocess.STDOUT)
    ready = run_dir / "ready.json"
    for _ in range(1200):
        if ready.exists():
            break
        if proc.poll() is not None:
            raise RuntimeError("server failed; see logs")
        time.sleep(0.05)
    port = json.loads(ready.read_text())["port"]
    sock = socket.create_connection(("127.0.0.1", port), timeout=120)

    records, probes_all = [], []
    verify = []
    try:
        for qi, qbar in enumerate(qbars):
            sid = os.urandom(16).hex()
            seed = os.urandom(32)
            pool_id = args.pool_base + qi
            r, cc = precompute_pair(msk, dp, w, pool_id, native)
            alpha = alphas(msk, sid)
            blocks = partition(seed)
            qt, qhat = assemble(qbar, cc, alpha, blocks)
            send(sock, pack({"kind": "req1", "sid": sid, "e": 1}, qhat=qhat,
                            partition_seed=np.frombuffer(seed, dtype=np.uint8)))
            m1, a1 = __import__("common").unpack(receive(sock))
            gamma = decode(msk, np.arange(inst["H"]), a1["Yctr"], qt, alpha, native)
            dist = ctr_dist_from_gamma(qbar, gamma)
            probes = probes_from_dist(dist)
            shuffle = Stream(kdf(msk, "token/shuffle/" + sid))
            tokens = np.empty((inst["G"], inst["T_BUDGET"], 32), dtype=np.uint8)
            for u in range(inst["G"]):
                order = shuffle.permutation(inst["T_BUDGET"])
                tokens[u] = np.array([np.frombuffer(token(msk, u, int(probes[u, j])), dtype=np.uint8)
                                      for j in order])
            send(sock, pack({"kind": "req2", "sid": sid, "e": 1}, tokens=tokens))
            m2, a2 = __import__("common").unpack(receive(sock))
            ids = a2["candidate_ids"]
            scores = decode(msk, ids.astype(np.int64) + inst["H"], a2["Ydata"], qt, alpha, native)
            top = topk(ids, scores)
            np.save(trace_dir / f"tokens_q{qi:04d}.npy", tokens)
            probes_all.append(probes)
            if qi < 3:
                ok_ctr = bool(np.array_equal(plain_ctr_dist(qbar, cbar), dist))
                true_scores = np.load(root / "inputs/db_quantized.npy", mmap_mode="r")[ids].astype(np.int64) @ qbar.astype(np.int64)
                verify.append({"query_index": qi, "center_distance_exact": ok_ctr,
                               "candidate_score_exact": bool(np.array_equal(true_scores, scores)),
                               "candidates": int(len(ids)), "top10": top.tolist()})
            records.append({"query_index": qi, "sid": sid, "pool_id": pool_id,
                            "source_test_id": int(qids[qi]), "label": int(y_test[qids[qi]]),
                            "candidates": int(len(ids))})
            if qi % 200 == 0:
                log(f"  query {qi}/{len(qbars)}")
            del cc, qt, alpha
        send(sock, pack({"kind": "stop"}))
        receive(sock)
    finally:
        sock.close()
        proc.wait(timeout=60)
        server_log.close()

    np.save(trace_dir / "probes.npy", np.stack(probes_all))
    plan = {"instance": args.instance, "trace_seed": args.seed, "n_queries": len(qbars),
            "pool_range": [args.pool_base, args.pool_base + len(qbars) - 1],
            "query_source_test_ids": qids.tolist(), "query_labels": y_test[qids].tolist(),
            "query_policy": "random_test_permutation",
            "verification": verify,
            "seconds": time.perf_counter() - t0}
    (inst["w"] / "trusted" / f"query_plan_{args.seed}.json").write_text(json.dumps(plan))
    log(f"[{args.instance}] trace {args.seed} done in {plan['seconds']:.0f}s "
        f"(center exact={verify[0]['center_distance_exact']}, score exact={verify[0]['candidate_score_exact']})")


if __name__ == "__main__":
    main()
