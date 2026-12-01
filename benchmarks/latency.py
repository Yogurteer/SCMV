"""End-to-end latency benchmark for the two-round and one-round variants.

Method (ported from the 2026-11-10 two-round MVP, generalised to any parameters):
* The server runs in its own process; client and server each use ``--threads`` native threads.
* Query-independent client work is prepared before timing (scheme doc §2.1 step 5, Algorithm 0):
  one-time pair c, alpha / alpha^{-1}, public partition, token shuffle order, and for the
  two-round variant <R_r, c> and the mask heads R_r[:ell] of the H center rows.
* Online timing starts from the quantised query vector and ends with the client's Top-k.
  It includes encoding, both protocol rounds, decoding and local TCP; it excludes embedding,
  offline build, preparation and verification. Candidate row masks are evaluated while the
  server computes EMVP (2) (ids are streamed first) — module times are therefore not additive.
* Network emulation: the server sleeps one RTT per request plus payload/bandwidth for each
  direction. This is a link model, not a field 5G/Wi-Fi measurement.
* Every query is checked (outside the timer) against the plaintext same-flow reference.

    python benchmarks/latency.py --instance runs/text100k --queries data/synth100k/queries.npy \
        --threads 8 --count 200 --out results/latency_text100k.json
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scmv import codebook as cbk  # noqa: E402
from scmv import emvp, index, native, wire  # noqa: E402
from scmv.client import topk  # noqa: E402
from scmv.client import PoolLedger  # noqa: E402
from scmv.edb import Instance  # noqa: E402
from scmv.primitives import Stream, inv, kdf  # noqa: E402
from scmv.reference import SameFlow  # noqa: E402
from scmv.server import Server  # noqa: E402

NETWORKS = {"local": (0, 0, 0), "rtt10": (10, 0, 0), "rtt10_100M_1G": (10, 100e6, 1e9)}


# ----------------------------------------------------------------------------- server process
def serve(args):
    inst = Instance(args.instance)
    server = Server(inst, native.require(args.threads))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    Path(args.ready).write_text(json.dumps({"port": sock.getsockname()[1], "pid": os.getpid()}))
    conn, _ = sock.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            raw = wire.receive(conn)
            if raw[0] == wire.STOP:
                wire.send(conn, b"\0")
                break
            if args.rtt_ms:
                time.sleep(args.rtt_ms / 1000)
            if args.up_bps:
                time.sleep(len(raw) * 8 / args.up_bps)
            for reply in server.respond(raw):
                if args.down_bps:
                    time.sleep(len(reply) * 8 / args.down_bps)
                wire.send(conn, reply)
    finally:
        conn.close()
        sock.close()
        server.write_history(args.history)
        server.close()


# ----------------------------------------------------------------------------- client side
class Prepared:
    __slots__ = ("sid", "seed", "pool_id", "c", "alpha", "inv", "blocks", "order", "rc")


def prepare(inst: Instance, nat, count: int, two_round: bool, purpose: str):
    p = inst.params
    msk = inst.master_key()
    t0 = time.perf_counter()
    dprime, w, _ = emvp.sample_codes(msk, p, nat)
    static = {"codes_s": time.perf_counter() - t0}
    t0 = time.perf_counter()
    table = index.token_table(msk, p)
    static["token_table_s"] = time.perf_counter() - t0
    head = rfull = None
    if two_round:
        t0 = time.perf_counter()
        rfull = emvp.mask_rows(msk, np.arange(p.H), p, nat)
        head = np.ascontiguousarray(rfull[:, :p.ell])
        static["center_mask_heads_s"] = time.perf_counter() - t0
    ids = PoolLedger(inst.root / "client").reserve(count, purpose)
    entries = []
    t0 = time.perf_counter()
    for pool_id in ids:
        e = Prepared()
        e.sid, e.seed, e.pool_id = os.urandom(16), os.urandom(32), pool_id
        _, e.c = emvp.precompute_pair(msk, dprime, w, pool_id, p, nat)
        e.alpha = emvp.alphas(msk, e.sid.hex(), p)
        e.inv = inv(e.alpha)
        e.blocks = emvp.partition(e.seed, p, nat)
        shuffle = Stream(kdf(msk, "token/shuffle/" + e.sid.hex(), p.e))
        e.order = np.stack([shuffle.permutation(p.t) for _ in range(p.g)])
        e.rc = nat.mv(rfull, e.c) if two_round else None
        entries.append(e)
    prep = {"entries": count, "pool_range": [ids.start, ids.stop - 1],
            "ms_per_entry": (time.perf_counter() - t0) * 1000 / max(count, 1),
            "static_s": static, "static_bytes": int(table.nbytes + (head.nbytes if head is not None else 0)),
            "bytes_per_entry": int(entries[0].c.nbytes + entries[0].alpha.nbytes + entries[0].inv.nbytes
                                   + entries[0].blocks.nbytes + entries[0].order.nbytes
                                   + (entries[0].rc.nbytes if two_round else 0) + 48)}
    return entries, table, head, emvp.mask_key(msk, p), prep


def one_query(conn, p, nat, qbar, e: Prepared, table, head, mkey, cbar):
    """Timed online path. Returns (record, result)."""
    prof = {}
    start = time.perf_counter()
    qt, qh = nat.query(qbar, e.c, e.alpha, e.blocks)
    two_round = head is not None
    if two_round:
        req1 = wire.req1(e.sid, p.e, e.seed, qh)
        wire.send(conn, req1)
        t = time.perf_counter()
        rho_c = nat.center_rho(head, qbar, e.rc)                   # overlaps the server's EMVP (1)
        prof["center_rho_s"] = time.perf_counter() - t
        raw1 = wire.receive(conn)
        y1 = np.frombuffer(raw1[17:], dtype="<u4").reshape(p.H, p.n_blocks)
        t = time.perf_counter()
        gamma = nat.decode(y1, e.inv, rho_c)
        prof["center_decode_s"] = time.perf_counter() - t
        up, down = len(req1), len(raw1)
    else:
        t = time.perf_counter()
        dist = cbk.plain_center_distances(qbar, cbar, p)
        qn = np.sum(qbar.astype(np.int64).reshape(p.g, 2, p.h) ** 2, axis=2)
        gamma = (qn[:, :, None] - dist.reshape(p.g, 2, p.a)).reshape(-1)
        prof["local_centers_s"] = time.perf_counter() - t
        up = down = 0
    t = time.perf_counter()
    probes = nat.probes(qbar, gamma, p.g, p.h, p.a, p.t)
    tokens = table[np.arange(p.g)[:, None], probes[np.arange(p.g)[:, None], e.order]]
    prof["probes_tokens_s"] = time.perf_counter() - t
    prof["round1_path_s"] = time.perf_counter() - start
    req = wire.req2(e.sid, p.e, tokens) if two_round else wire.req_one(e.sid, p.e, e.seed, qh, tokens)
    wire.send(conn, req)
    raw_ids = wire.receive(conn)
    ids = np.frombuffer(raw_ids[21:], dtype="<u4")
    t = time.perf_counter()
    rho_d = nat.mask_dot(mkey, p.e, ids.astype(np.int64) + p.H, qt)   # overlaps the server's EMVP (2)
    prof["candidate_rho_s"] = time.perf_counter() - t
    raw_y = wire.receive(conn)
    y2 = np.frombuffer(raw_y[17:], dtype="<u4").reshape(len(ids), p.n_blocks)
    t = time.perf_counter()
    scores = nat.decode(y2, e.inv, rho_d)
    top = topk(ids, scores, p.k)
    prof["candidate_decode_topk_s"] = time.perf_counter() - t
    total = time.perf_counter() - start
    rec = {"total_s": total, "profile": prof, "up_bytes": up + len(req),
           "down_bytes": down + len(raw_ids) + len(raw_y), "messages": 4 if two_round else 2}
    return rec, {"candidate_ids": ids.copy(), "candidate_scores": scores, "topk": top, "probes": probes}


def stats(x):
    x = np.asarray(x)
    return {"mean": float(x.mean()), "p50": float(np.percentile(x, 50)), "p95": float(np.percentile(x, 95)),
            "max": float(x.max())}


def trial(args, inst, nat, qbar, variant, network, ref, outdir):
    p = inst.params
    two_round = variant == "two-round"
    rtt, up_bps, down_bps = NETWORKS[network]
    total = args.warmup + len(qbar)
    entries, table, head, mkey, prep = prepare(inst, nat, total, two_round, f"latency {variant} {network}")
    cbar = inst.cached_codebook() if not two_round else None
    tag = f"{variant}_{network}"
    ready, history = outdir / f"{tag}.ready.json", outdir / f"{tag}.server.json"
    ready.unlink(missing_ok=True)
    cmd = [sys.executable, "-u", __file__, "--serve", "--instance", args.instance, "--threads", str(args.threads),
           "--ready", str(ready), "--history", str(history), "--rtt-ms", str(rtt),
           "--up-bps", str(up_bps), "--down-bps", str(down_bps)]
    proc = subprocess.Popen(cmd, stdout=open(outdir / f"{tag}.server.log", "wb"), stderr=subprocess.STDOUT)
    for _ in range(3000):
        if ready.exists():
            break
        if proc.poll() is not None:
            raise RuntimeError(f"server failed, see {outdir / (tag + '.server.log')}")
        time.sleep(0.05)
    conn = socket.create_connection(("127.0.0.1", json.loads(ready.read_text())["port"]), timeout=300)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    schedule = list(range(min(args.warmup, len(qbar)))) + list(range(len(qbar)))
    records, mismatches = [], 0
    try:
        for serial, qi in enumerate(schedule):
            rec, res = one_query(conn, p, nat, qbar[qi], entries[serial], table, head, mkey, cbar)
            if ref is not None:                                      # verification, outside the timer
                want = ref.search(qbar[qi])
                ok = all(np.array_equal(res[k], want[k]) for k in ("candidate_ids", "candidate_scores", "topk"))
                mismatches += 0 if ok else 1
            if serial >= args.warmup:
                rec["query_index"] = int(qi)
                records.append(rec)
        wire.send(conn, b"\0")
        wire.receive(conn)
    finally:
        conn.close()
        proc.wait(timeout=60)
    server = json.loads(history.read_text())["queries"][args.warmup:]
    server_ms = {k: float(np.mean([r[k] for r in server if k in r]) * 1000)
                 for k in ("center_eval_s", "open_vote_s", "eval_s") if any(k in r for r in server)}
    out = {"variant": variant, "network": network, "rtt_ms_per_round": rtt, "uplink_bps": up_bps,
           "downlink_bps": down_bps, "threads_per_role": args.threads, "queries": len(records),
           "warmup": args.warmup, "latency_ms": stats([r["total_s"] * 1000 for r in records]),
           "client_stage_mean_ms": {k: float(np.mean([r["profile"][k] for r in records]) * 1000)
                                    for k in records[0]["profile"]},
           "server_stage_mean_ms": server_ms,
           "mean_up_bytes": float(np.mean([r["up_bytes"] for r in records])),
           "mean_down_bytes": float(np.mean([r["down_bytes"] for r in records])),
           "framing_bytes": wire.FRAMING_BYTES * records[0]["messages"],
           "verified_against_same_flow": ref is not None, "mismatches": mismatches, "preparation": prep}
    print(f"[latency] {tag}: mean {out['latency_ms']['mean']:.2f} ms  p50 {out['latency_ms']['p50']:.2f}  "
          f"p95 {out['latency_ms']['p95']:.2f}  up {out['mean_up_bytes']/1e3:.1f} KB  "
          f"down {out['mean_down_bytes']/1e3:.1f} KB  mismatches {mismatches}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--queries", help="query vectors .npy (raw; permutation/normalisation applied like the DB)")
    ap.add_argument("--prepared", action="store_true", help="queries are already permuted + normalised")
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--variants", default="two-round,one-round")
    ap.add_argument("--networks", default="local,rtt10,rtt10_100M_1G")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--out", default="results/latency.json")
    # server-process arguments
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--ready", help=argparse.SUPPRESS)
    ap.add_argument("--history", help=argparse.SUPPRESS)
    ap.add_argument("--rtt-ms", type=float, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--up-bps", type=float, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--down-bps", type=float, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.serve:
        return serve(args)

    inst = Instance(args.instance)
    p = inst.params
    nat = native.require(args.threads)
    q = np.load(args.queries)[: args.count]
    perm_file = inst.root / "public" / "permutation.npy"
    qx = q if args.prepared else cbk.prepare_vectors(q, np.load(perm_file) if perm_file.exists() else None)
    qbar = np.ascontiguousarray(cbk.quantize(qx, p.Delta))
    ref = None if args.no_verify else SameFlow(inst)
    outdir = Path(args.out).with_suffix("")
    outdir.mkdir(parents=True, exist_ok=True)
    results = [trial(args, inst, nat, qbar, v, n, ref, outdir)
               for v in args.variants.split(",") for n in args.networks.split(",")]
    summary = {"instance": str(inst.root), "params": p.to_dict(), "cpu": _cpu(), "results": results,
               "scope": "query-dependent online work only; preparation/verification outside the timer; "
                        "network = injected RTT + payload/bandwidth on local TCP"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"[latency] wrote {args.out}")


def _cpu():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


if __name__ == "__main__":
    main()
