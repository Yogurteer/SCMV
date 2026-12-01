"""Server role for trace generation on either instance (behaviour == src/server.py).

Records only what a semi-honest server observes: opened anonymous labels, the full
opened inverted-list ID sets, the derived collision votes and the Top-B candidates.
"""
import argparse
import json
import os
import socket
import struct
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from instances import load_instance, log
    inst = load_instance(args.instance)
    root = inst["root"]
    sys_path = str(root / "src")
    import sys
    sys.path.insert(0, sys_path)
    from common import (CFG, P, Native, choose_candidates, label, pack, pad, partition,
                        receive, send, unpack, xor)

    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in [run_dir / "ready.json"]:
        if stale.exists():
            stale.unlink()

    native = Native()
    phat = np.load(root / "server/Phat.npy", mmap_mode="r")
    manifest = json.loads((root / "server/EDB_manifest.json").read_text())
    assert list(phat.shape) == manifest["shape"], (phat.shape, manifest["shape"])
    tables = np.load(root / "server/Tab.npz")
    tab = {a.tobytes(): b.tobytes() for a, b in zip(tables["labels"], tables["encrypted_headers"])}
    buf = (root / "server/buf.bin").read_bytes()
    log(f"[{args.instance}] server: Phat {phat.shape}, tables {len(tab)}, buf {len(buf)}B")

    sessions, history = {}, []
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    (run_dir / "ready.json").write_text(json.dumps({"port": sock.getsockname()[1], "pid": os.getpid()}))
    conn, _ = sock.accept()
    try:
        while True:
            meta, a = unpack(receive(conn))
            kind = meta["kind"]
            if kind == "stop":
                send(conn, pack({"kind": "stopped"}))
                break
            sid = meta["sid"]
            assert meta["e"] == CFG["e"]
            if kind == "req1":
                q, seed = a["qhat"], a["partition_seed"]
                idx = partition(seed.tobytes())
                t = time.perf_counter()
                y = native.blocks(phat, np.arange(inst["H"], dtype=np.int64), idx, q)
                sessions[sid] = (q, idx)
                send(conn, pack({"kind": "res1", "sid": sid, "e": 1, "eval_s": time.perf_counter() - t}, Yctr=y))
            elif kind == "single":
                q, seed = a["qhat"], a["partition_seed"]
                idx = partition(seed.tobytes())
                tokens = a["tokens"]
                t = time.perf_counter()
                votes = np.zeros(inst["N"], dtype=np.uint16)
                labels, positions, lengths, opened = [], [], [], []
                for u in range(inst["G"]):
                    assert len({z.tobytes() for z in tokens[u]}) == inst["T_BUDGET"]
                    for z in tokens[u]:
                        tok = z.tobytes()
                        lab = label(tok)
                        pos, size = struct.unpack("<QQ", xor(tab[lab], pad(tok, 16, b"header")))
                        assert pos + size <= len(buf) and size % 4 == 0
                        ids = np.frombuffer(xor(buf[pos:pos + size], pad(tok, size, b"body")), dtype="<u4")
                        assert np.all(ids < inst["N"])
                        votes[ids] += 1
                        labels.append(np.frombuffer(lab, dtype=np.uint8))
                        positions.append(pos); lengths.append(size); opened.append(ids)
                ids_out = choose_candidates(votes)
                open_s = time.perf_counter() - t
                recomputed = np.zeros(inst["N"], dtype=np.uint16)
                for v in opened:
                    recomputed[v] += 1
                assert np.array_equal(recomputed, votes)
                assert np.array_equal(ids_out, choose_candidates(recomputed))
                t = time.perf_counter()
                y = native.blocks(phat, ids_out.astype(np.int64) + inst["H"], idx, q)
                eval_s = time.perf_counter() - t
                qi = len(history)
                np.savez_compressed(
                    raw_dir / f"leak_q{qi:04d}.npz",
                    qhat=q, partition_seed=seed, tokens=tokens, Ydata=y,
                    labels=np.array(labels, dtype=np.uint8),
                    positions=np.array(positions, dtype=np.uint64),
                    byte_lengths=np.array(lengths, dtype=np.uint64),
                    opened_ids=np.concatenate(opened).astype(np.uint32),
                    vote_idx=np.flatnonzero(votes).astype(np.uint32),
                    vote_val=votes[votes > 0].astype(np.uint8),
                    candidate_ids=ids_out.astype(np.uint32),
                )
                send(conn, pack({"kind": "res2", "sid": sid, "e": 1, "open_vote_s": open_s,
                                 "eval_s": eval_s, "opened_postings": int(sum(len(v) for v in opened)),
                                 "hit_count": int(np.count_nonzero(votes))},
                                candidate_ids=ids_out, Ydata=y))
                history.append({"query_index": qi, "sid": sid, "candidates": int(len(ids_out)),
                                "opened_postings": int(sum(len(v) for v in opened)),
                                "hit_count": int(np.count_nonzero(votes)), "open_vote_s": open_s, "eval_s": eval_s, "timestamp": time.time()})
                if qi % 100 == 0:
                    log(f"[{args.instance}] server: query {qi} done")
            else:
                raise ValueError("bad message")
    finally:
        conn.close()
        sock.close()
        (run_dir / "ready.json").unlink(missing_ok=True)
        (Path(args.raw_dir).parent / f"server_run{args.tag}.json").write_text(
            json.dumps({"queries": history}, indent=2))
        log(f"[{args.instance}] server: stopped after {len(history)} queries")


if __name__ == "__main__":
    main()
