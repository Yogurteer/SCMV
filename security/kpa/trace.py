"""Trusted trace generation: run real SCMV queries and record the semi-honest server view.

One query per distinct query label (identity), in a seeded random order — the attacker
never receives the query plaintext. Outputs:

    W/trusted/traces/trace_<seed>/leak_q%04d.npz   server view per query (see scmv.server)
    W/trusted/traces/server_run.json               server-side metadata/timing per query
    W/trusted/query_plan_<seed>.json               PRIVATE query provenance + correctness checks

    python -m security.kpa.trace --work W --instance runs/face --queries q.npz --seed 301 \
        --n-queries 1000 --variant one-round
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scmv import codebook as cbk  # noqa: E402
from scmv import native  # noqa: E402
from scmv.client import ONE_ROUND, TWO_ROUND, Client, LocalTransport  # noqa: E402
from scmv.edb import Instance  # noqa: E402
from scmv.reference import SameFlow  # noqa: E402
from scmv.server import Server  # noqa: E402

from .common import write_json  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--queries", required=True, help=".npz with x [Q,d] raw query vectors and y [Q] labels")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n-queries", type=int, required=True)
    ap.add_argument("--variant", choices=[TWO_ROUND, ONE_ROUND], default=TWO_ROUND)
    ap.add_argument("--prepared", action="store_true", help="query vectors already permuted + normalised")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    w = Path(args.work)
    inst = Instance(args.instance)
    p = inst.params
    trace_dir = w / "trusted" / "traces" / f"trace_{args.seed}"
    if trace_dir.exists():
        raise SystemExit(f"trace exists: {trace_dir}")
    t0 = time.perf_counter()
    src = np.load(args.queries)
    x, y = src["x"], src["y"]
    rng = np.random.default_rng(20261110 + args.seed)
    pool = np.arange(len(x))
    unique = np.unique(y[pool])
    if args.n_queries > len(unique):
        raise SystemExit("the trace uses one query per distinct label; not enough labels")
    selected = np.array([rng.choice(pool[y[pool] == lab]) for lab in unique], dtype=np.int64)
    qids = selected[rng.permutation(len(selected))[:args.n_queries]]
    perm_file = inst.root / "public" / "permutation.npy"
    qx = x[qids] if args.prepared else cbk.prepare_vectors(x[qids], np.load(perm_file) if perm_file.exists() else None)
    qbars = cbk.quantize(qx, p.Delta)

    nat = native.load(args.threads)
    server = Server(inst, nat, view_dir=trace_dir)
    client = Client(inst, args.variant, nat)
    client.reserve(len(qbars), f"KPA trace {args.seed}")
    pool_ids = list(client._pool)
    ref = SameFlow(inst)
    checks = []
    for qi, qb in enumerate(qbars):
        r = client.search(LocalTransport(server), qb)
        if qi < 10:
            want = ref.search(qb)
            ok = {k: bool(np.array_equal(getattr(r, a), want[k])) for k, a in
                  (("center_distances", "center_distances"), ("candidate_ids", "candidate_ids"),
                   ("candidate_scores", "candidate_scores"), ("topk", "topk"))}
            if not all(ok.values()):
                raise SystemExit(f"correctness check failed on query {qi}: {ok}")
            checks.append({"query_index": qi, **ok, "candidates": int(len(r.candidate_ids))})
        if qi % 200 == 0:
            print(f"trace {args.seed}: query {qi}/{len(qbars)}", flush=True)
    server.write_history(w / "trusted" / "traces" / "server_run.json")
    server.close()
    write_json(w / "trusted" / f"query_plan_{args.seed}.json", {
        "trace_seed": args.seed, "variant": args.variant, "n_queries": len(qbars),
        "pool_range": [pool_ids[0], pool_ids[-1]], "query_source_ids": qids.tolist(),
        "query_labels": y[qids].tolist(), "query_policy": "one per distinct label, seeded random order",
        "verification": checks, "seconds": time.perf_counter() - t0})
    print(f"trace {args.seed} done: {len(qbars)} queries in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
