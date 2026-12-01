"""Command line entry point: ``python -m scmv <command>`` (or ``scmv`` after ``pip install -e .``).

    build   Algorithm 2: build an instance directory from a config and .npy vectors
    query   run queries in-process, verify against the plaintext same-flow and report recall
    serve   expose an instance over TCP (single client connection)
    info    print public parameters and EDB sizes of an instance
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import codebook as cbk
from . import native as native_mod
from .client import ONE_ROUND, TWO_ROUND, Client, LocalTransport, TcpTransport
from .edb import Instance, build_instance, edb_bytes
from .params import load_config
from .reference import SameFlow, exact_topk, recall_at_k
from .server import Server, serve_forever


def _native(args):
    nat = None if args.no_native else native_mod.load(args.threads)
    if nat is None and not args.no_native:
        print("[scmv] native kernels not found, using the pure-Python reference (run `make native`)", file=sys.stderr)
    return nat


def cmd_build(args):
    params, cfg = load_config(args.config)
    if args.N:
        params = params.with_(N=args.N)
    train = np.load(args.train, mmap_mode="r")
    db = np.load(args.db, mmap_mode="r")[: params.N]
    perm = np.load(args.perm) if args.perm else None
    pp_cb = json.loads(Path(args.pp_cb).read_text()) if args.pp_cb else None
    msk = Path(args.master_key).read_bytes() if args.master_key else None
    build_instance(args.out, params, train, db, perm=perm, permutation_name=Path(args.perm).name if args.perm else "none",
                   prepared=args.prepared, msk=msk, pp_cb=pp_cb, audit=not args.no_audit,
                   verify_codebook=args.verify_codebook, native=_native(args))


def cmd_query(args):
    inst = Instance(args.instance)
    p = inst.params
    nat = _native(args)
    q = np.load(args.queries)[: args.limit]
    perm_file = inst.root / "public" / "permutation.npy"
    qx = q if args.prepared else cbk.prepare_vectors(q, np.load(perm_file) if perm_file.exists() else None)
    qbar = cbk.quantize(qx, p.Delta)
    client = Client(inst, args.variant, nat)
    client.reserve(len(qbar), "cli query")
    if args.tcp:
        host, port = args.tcp.split(":")
        transport = TcpTransport(host, int(port))
    else:
        server = Server(inst, nat)
        transport = LocalTransport(server)
    ref = SameFlow(inst) if (inst.root / "audit" / "private_db_cells.npy").exists() else None
    found, same, lat = [], [], []
    for i, qb in enumerate(qbar):
        r = client.search(transport, qb)
        found.append(r.topk)
        lat.append(r.timing["total_s"] * 1000)
        if ref is not None and args.verify:
            want = ref.search(qb)
            same.append(bool(np.array_equal(r.candidate_ids, want["candidate_ids"])
                             and np.array_equal(r.candidate_scores, want["candidate_scores"])
                             and np.array_equal(r.topk, want["topk"])))
    if args.tcp:
        transport.close()
    out = {"queries": len(qbar), "variant": args.variant, "mean_ms_in_process": float(np.mean(lat)),
           "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))}
    if same:
        out["same_flow_exact_match"] = f"{sum(same)}/{len(same)}"
    if (inst.root / "audit" / "db.npy").exists():
        db = np.load(inst.root / "audit" / "db.npy", mmap_mode="r")
        truth = exact_topk(db, qx, p.k)
        out["recall_at_k_float"] = float(recall_at_k(np.array(found), truth).mean())
        truth_q = exact_topk(np.load(inst.root / "audit" / "db_quantized.npy", mmap_mode="r"), qbar, p.k)
        out["recall_at_k_quantized"] = float(recall_at_k(np.array(found), truth_q).mean())
    print(json.dumps(out, indent=2))


def cmd_serve(args):
    inst = Instance(args.instance)
    server = Server(inst, _native(args), view_dir=args.view_dir)
    print(f"[scmv] serving {inst.root} on {args.host}:{args.port}", flush=True)
    try:
        serve_forever(server, args.host, args.port)
    finally:
        if args.view_dir:
            server.write_history(Path(args.view_dir) / "server_run.json")
        server.close()


def cmd_info(args):
    inst = Instance(args.instance)
    info = {"params": inst.params.to_dict(), "edb_bytes": edb_bytes(inst),
            "manifest": json.loads((inst.server_dir() / "EDB_manifest.json").read_text())}
    print(json.dumps(info, indent=2, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scmv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=None, help="native OpenMP threads (default $SCMV_THREADS or 4)")
    ap.add_argument("--no-native", action="store_true", help="force the pure-Python reference implementation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Algorithm 2: build an instance")
    b.add_argument("--config", required=True)
    b.add_argument("--train", required=True, help="public training corpus .npy [M, d]")
    b.add_argument("--db", required=True, help="private database .npy [N, d]")
    b.add_argument("--out", required=True)
    b.add_argument("--N", type=int, help="override N (use the first N rows of --db)")
    b.add_argument("--perm", help="public coordinate permutation .npy (applied before normalisation)")
    b.add_argument("--prepared", action="store_true", help="inputs are already permuted and L2-normalised")
    b.add_argument("--pp-cb", help="use this pp_cb JSON (reproducing an existing instance)")
    b.add_argument("--master-key", help="use this 32-byte msk (reproducing an existing instance)")
    b.add_argument("--no-audit", action="store_true", help="do not write private verification material")
    b.add_argument("--verify-codebook", action="store_true", help="train twice and require bit-identical codebooks")
    b.set_defaults(fn=cmd_build)

    q = sub.add_parser("query", help="run and verify queries in-process or against `scmv serve`")
    q.add_argument("--instance", required=True)
    q.add_argument("--queries", required=True, help="query vectors .npy [Q, d]")
    q.add_argument("--variant", choices=[TWO_ROUND, ONE_ROUND], default=TWO_ROUND)
    q.add_argument("--limit", type=int, default=100)
    q.add_argument("--prepared", action="store_true")
    q.add_argument("--verify", action="store_true", help="compare with the plaintext same-flow (needs audit/)")
    q.add_argument("--tcp", help="host:port of a running `scmv serve`")
    q.set_defaults(fn=cmd_query)

    s = sub.add_parser("serve", help="TCP server for one client connection")
    s.add_argument("--instance", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7700)
    s.add_argument("--view-dir", help="record the server view per query (security evaluation)")
    s.set_defaults(fn=cmd_serve)

    i = sub.add_parser("info", help="print instance parameters")
    i.add_argument("--instance", required=True)
    i.set_defaults(fn=cmd_info)

    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    args.fn(args)
    print(f"[scmv] {args.cmd} finished in {time.perf_counter() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
