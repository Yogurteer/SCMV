"""Experiment B step 1: run T real two-round legal queries on the SAME key version.

The client is the authorised owner (holds msk).  The server process is the unchanged
protocol logic; it records only what a semi-honest server actually sees:
  - anonymous token labels opened this round (600 per query)
  - the full inverted-list ID sets behind those tokens
  - collision votes derived from them and the Top-B candidate list

Nothing here touches the original instance's results/, and each query consumes a
fresh one-time (r,c) pair from a reserved namespace.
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

from leak_common import (D, G, OUT, RAW, REF, REPO, RES, T_BUDGET, log, write_json)
from common import (CFG, P, Native, alphas, assemble, ctr_dist_from_gamma, decode,
                    partition, plain_ctr_dist, precompute_pair, probes_from_dist,
                    quantize, receive, sample_codes, send, pack, token, topk, normalize,
                    Stream, kdf)


def build_queries(n_total, rng):
    q_orig = np.load(REPO / "inputs/q_quantized.npy").astype(np.int16)
    qprov = np.load(REPO / "inputs/q_provenance.npz")
    labels = list(qprov["label"].tolist())
    src_ids = list(qprov["source_test_id"].tolist())
    origin = ["original_instance"] * len(q_orig)
    if n_total <= len(q_orig):
        return q_orig[:n_total], np.array(labels[:n_total]), np.array(src_ids[:n_total], dtype=np.int64), origin[:n_total]
    data = np.load(REPO / "inputs/mnist_original.npz")
    perm = np.load(REPO / "public/pixel_permutation.npy")
    excluded = set(src_ids)
    pool = np.array([j for j in range(len(data["x_test"])) if j not in excluded], dtype=np.int64)
    pool = pool[rng.permutation(len(pool))]
    extra = pool[: n_total - len(q_orig)]
    vec = normalize(data["x_test"][extra], perm)
    q_extra = quantize(vec).astype(np.int16)
    q = np.concatenate([q_orig, q_extra], axis=0)
    labels = labels + data["y_test"][extra].tolist()
    src_ids = src_ids + extra.tolist()
    origin = origin + ["mnist_test_reference"] * len(extra)
    return q, np.array(labels, dtype=np.int64), np.array(src_ids, dtype=np.int64), origin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--pool-base", type=int, default=7000000)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--verify-first", type=int, default=5)
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if args.raw_dir else RAW
    run_dir = Path(args.run_dir) if args.run_dir else (OUT / "run")
    raw_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    # A stale ready.json from an earlier attempt must not be mistaken for this server.
    stale = run_dir / "ready.json"
    if stale.exists():
        stale.unlink()

    t_start = time.perf_counter()
    rng = np.random.default_rng(20261110)
    qbars, qlabels, qsrc, qorigin = build_queries(args.n_queries, rng)
    np.savez(REF / f"query_set_{args.tag}.npz", qbars=qbars, labels=qlabels,
             source_test_id=qsrc, origin=np.array(qorigin))
    log(f"query set: {qbars.shape}, labels {np.bincount(qlabels, minlength=10).tolist()}")

    native = Native()
    msk = (REPO / "client/master.key").read_bytes()
    dp, w, _ = sample_codes(msk, native)
    cbar = np.load(REPO / "audit/private_codebook.npz")["quantized"]
    log("client: keys/codes ready, private codebook loaded for verification only")

    write_json(OUT / "results" / f"pool_reservation_{args.tag}.json",
               {"pool_ids": [args.pool_base, args.pool_base + len(qbars) - 1],
                "status": "fresh namespace, one-time pairs, disjoint from 0-19 / 2000000s / 3000000s / 10000000s",
                "tag": args.tag})

    server_log = open(OUT / f"logs_server_{args.tag}.log", "wb")
    cmd = [sys.executable, "-u", str(OUT / "src/leak_server.py"),
           "--raw-dir", str(raw_dir), "--run-dir", str(run_dir), "--tag", args.tag]
    proc = subprocess.Popen(cmd, cwd=str(OUT), stdout=server_log, stderr=subprocess.STDOUT)
    ready = run_dir / "ready.json"
    for _ in range(600):
        if ready.exists():
            break
        if proc.poll() is not None:
            raise RuntimeError("server failed; see logs_server_%s.log" % args.tag)
        time.sleep(0.05)
    else:
        raise RuntimeError("server startup timeout")
    port = json.loads(ready.read_text())["port"]
    sock = socket.create_connection(("127.0.0.1", port), timeout=120)

    probes_all = np.zeros((len(qbars), G, T_BUDGET), dtype=np.uint16)
    top10_all = np.zeros((len(qbars), 10), dtype=np.uint32)
    cand_scores_all = np.zeros((len(qbars), 300), dtype=np.int64)
    cand_ids_all = np.zeros((len(qbars), 300), dtype=np.uint32)
    records = []
    verif = []
    try:
        for qi, qbar in enumerate(qbars):
            sid = os.urandom(16).hex()
            seed = os.urandom(32)
            pool_id = args.pool_base + qi
            r, cc = precompute_pair(msk, dp, w, pool_id, native)
            alpha = alphas(msk, sid)
            blocks = partition(seed)
            qt, qhat = assemble(qbar, cc, alpha, blocks)
            req1 = pack({"kind": "req1", "sid": sid, "e": 1}, qhat=qhat,
                        partition_seed=np.frombuffer(seed, dtype=np.uint8))
            t0 = time.perf_counter()
            send(sock, req1)
            res1 = receive(sock)
            m1, a1 = __import__("common").unpack(res1)
            assert m1["sid"] == sid and m1["kind"] == "res1"
            gamma = decode(msk, np.arange(800), a1["Yctr"], qt, alpha, native)
            dist = ctr_dist_from_gamma(qbar, gamma)
            probes = probes_from_dist(dist)
            shuffle = Stream(kdf(msk, "token/shuffle/" + sid))
            tokens = np.empty((8, T_BUDGET, 32), dtype=np.uint8)
            for u in range(8):
                order = shuffle.permutation(T_BUDGET)
                tokens[u] = np.array([np.frombuffer(token(msk, u, int(probes[u, j])), dtype=np.uint8)
                                      for j in order])
            req2 = pack({"kind": "req2", "sid": sid, "e": 1}, tokens=tokens)
            send(sock, req2)
            res2 = receive(sock)
            m2, a2 = __import__("common").unpack(res2)
            assert m2["sid"] == sid and m2["kind"] == "res2"
            ids = a2["candidate_ids"]
            scores = decode(msk, ids.astype(np.int64) + 800, a2["Ydata"], qt, alpha, native)
            top = topk(ids, scores)
            elapsed = time.perf_counter() - t0
            probes_all[qi] = probes
            top10_all[qi] = top
            cand_scores_all[qi, :len(ids)] = scores
            cand_ids_all[qi, :len(ids)] = ids
            records.append(dict(query_index=qi, sid=sid, pool_id=pool_id,
                                candidate_count=int(len(ids)),
                                opened_postings=int(m2["opened_postings"]),
                                hit_count=int(m2["hit_count"]),
                                server_open_vote_s=float(m2["open_vote_s"]),
                                server_center_eval_s=float(m1["eval_s"]),
                                server_candidate_eval_s=float(m2["eval_s"]),
                                online_loopback_s=float(elapsed)))
            if qi < args.verify_first:
                true_ctr = plain_ctr_dist(qbar, cbar)
                ok_ctr = np.array_equal(true_ctr, dist)
                true_scores = np.load(REPO / "inputs/db_quantized.npy", mmap_mode="r")[ids].astype(np.int64) @ qbar.astype(np.int64)
                ok_scores = np.array_equal(true_scores, scores)
                verif.append(dict(query_index=qi, center_distance_exact=bool(ok_ctr),
                                  candidate_score_exact=bool(ok_scores),
                                  max_abs_score=int(np.abs(scores).max()),
                                  top10=top.tolist()))
                log(f"verify q{qi}: center_exact={ok_ctr} score_exact={ok_scores} max|score|={np.abs(scores).max()}")
            if qi % 100 == 0:
                log(f"query {qi}/{len(qbars)} done, {len(ids)} candidates, {elapsed*1000:.1f} ms")
            del cc, qt, alpha, r
        send(sock, pack({"kind": "stop"}))
        receive(sock)
    finally:
        sock.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
        server_log.close()
    assert proc.returncode == 0, "server exited nonzero"

    np.savez_compressed(REF / f"client_reference_{args.tag}.npz",
                        probes=probes_all, top10=top10_all,
                        candidate_ids=cand_ids_all, candidate_scores=cand_scores_all)
    # Cross-check the first 20 queries against the archived real run of the instance.
    crossok = None
    try:
        m = min(20, len(qbars))
        old = np.stack([np.load(REPO / "results" / f"q{i:03d}" / "decoded.npz")["probe_cells"] for i in range(m)])
        crossok = bool(np.array_equal(old, probes_all[:m]))
        log(f"cross-check: replayed first {m} queries reproduce the archived probe cells exactly: {crossok}")
    except Exception as e:  # pragma: no cover
        log(f"cross-check skipped: {e!r}")

    summary = dict(tag=args.tag, n_queries=len(qbars), pool_range=[args.pool_base, args.pool_base + len(qbars) - 1],
                   key_version=int(CFG["e"]), query_origin_counts={o: qorigin.count(o) for o in set(qorigin)},
                   verification=verif,
                   archived_20_probe_cells_reproduced=crossok,
                   timings=dict(total_s=time.perf_counter() - t_start,
                                mean_online_loopback_ms=float(np.mean([r["online_loopback_s"] for r in records]) * 1000),
                                p95_online_loopback_ms=float(np.percentile([r["online_loopback_s"] for r in records], 95) * 1000)),
                   queries=records)
    write_json(OUT / "results" / f"query_campaign_{args.tag}.json", summary)
    log(f"campaign done: {len(qbars)} real queries in {summary['timings']['total_s']:.1f}s "
        f"(mean {summary['timings']['mean_online_loopback_ms']:.2f} ms/query)")


if __name__ == "__main__":
    main()
