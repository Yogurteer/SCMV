"""Server role for the leakage campaign.

Behaviourally identical to src/server.py (same EDB files, same open/vote/candidate
logic, same responses), but additionally persists exactly what the *server* sees:
the opened anonymous labels, opened posting ID lists, derived collision votes and
the Top-B candidate list. Nothing plaintext, no keys, no query vectors.
"""
import argparse
import json
import os
import socket
import struct
import time
import traceback
from pathlib import Path

import numpy as np

from leak_common import OUT, RAW, REF, REPO, log, write_json
from common import (CFG, P, Native, choose_candidates, label, pack, pad, partition,
                    receive, send, unpack, xor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(RAW))
    ap.add_argument("--run-dir", default=str(OUT / "run"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--keep-views", type=int, default=1)
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    native = Native()
    phat = np.load(REPO / "server/Phat.npy", mmap_mode="r")
    manifest = json.loads((REPO / "server/EDB_manifest.json").read_text())
    assert list(phat.shape) == manifest["shape"], (phat.shape, manifest["shape"])
    tables = np.load(REPO / "server/Tab.npz")
    tab = {a.tobytes(): b.tobytes() for a, b in zip(tables["labels"], tables["encrypted_headers"])}
    assert len(tab) == 20000 and len(tables["labels"]) == 20000
    buf = (REPO / "server/buf.bin").read_bytes()
    log(f"server: EDB loaded, Phat {phat.shape}, tables {len(tab)}, buf {len(buf)} bytes")

    sessions = {}
    history = []
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    write_json(run_dir / "ready.json", {"port": sock.getsockname()[1], "pid": os.getpid(),
                                        "tag": args.tag})
    log(f"server: listening on {sock.getsockname()[1]}")
    conn, _ = sock.accept()
    try:
        while True:
            raw = receive(conn)
            meta, a = unpack(raw)
            kind = meta["kind"]
            if kind == "stop":
                send(conn, pack({"kind": "stopped"}))
                break
            sid = meta["sid"]
            assert meta["e"] == CFG["e"]
            if kind == "req1":
                assert sid not in sessions
                q = a["qhat"]
                seed = a["partition_seed"]
                assert q.shape == (1599,) and q.dtype == np.uint32 and np.all(q < P)
                assert seed.shape == (32,) and seed.dtype == np.uint8
                idx = partition(seed.tobytes())
                t = time.perf_counter()
                y = native.blocks(phat, np.arange(800, dtype=np.int64), idx, q)
                elapsed = time.perf_counter() - t
                sessions[sid] = (q, idx)
                send(conn, pack({"kind": "res1", "sid": sid, "e": 1, "eval_s": elapsed}, Yctr=y))
            elif kind == "req2":
                q, idx = sessions.pop(sid)
                tokens = a["tokens"]
                assert tokens.shape == (8, 75, 32) and tokens.dtype == np.uint8
                t = time.perf_counter()
                votes = np.zeros(100000, dtype=np.uint16)
                labels = []
                positions = []
                lengths = []
                opened = []
                for u in range(8):
                    assert len({z.tobytes() for z in tokens[u]}) == 75
                    for z in tokens[u]:
                        tok = z.tobytes()
                        lab = label(tok)
                        pos, size = struct.unpack("<QQ", xor(tab[lab], pad(tok, 16, b"header")))
                        assert pos + size <= len(buf) and size % 4 == 0
                        body = xor(buf[pos:pos + size], pad(tok, size, b"body"))
                        ids = np.frombuffer(body, dtype="<u4")
                        assert np.all(ids < 100000) and (len(ids) < 2 or np.all(ids[1:] > ids[:-1]))
                        votes[ids] += 1
                        labels.append(np.frombuffer(lab, dtype=np.uint8))
                        positions.append(pos)
                        lengths.append(size)
                        opened.append(ids)
                ids = choose_candidates(votes)
                open_s = time.perf_counter() - t
                # Server-side self-check: candidates/votes are fully implied by the opened lists.
                recomputed = np.zeros(100000, dtype=np.uint16)
                for v in opened:
                    recomputed[v] += 1
                assert np.array_equal(recomputed, votes)
                assert np.array_equal(ids, choose_candidates(recomputed))
                t = time.perf_counter()
                y = native.blocks(phat, ids.astype(np.int64) + 800, idx, q)
                eval_s = time.perf_counter() - t
                qi = len(history)
                np.savez_compressed(
                    raw_dir / f"leak_q{qi:04d}.npz",
                    labels=np.array(labels, dtype=np.uint8),
                    positions=np.array(positions, dtype=np.uint64),
                    byte_lengths=np.array(lengths, dtype=np.uint64),
                    opened_ids=np.concatenate(opened).astype(np.uint32),
                    vote_idx=np.flatnonzero(votes).astype(np.uint32),
                    vote_val=votes[votes > 0].astype(np.uint8),
                    candidate_ids=ids.astype(np.uint32),
                )
                send(conn, pack({"kind": "res2", "sid": sid, "e": 1, "open_vote_s": open_s,
                                 "eval_s": eval_s, "opened_postings": sum(len(v) for v in opened),
                                 "hit_count": int(np.count_nonzero(votes))},
                                candidate_ids=ids, Ydata=y))
                history.append({"query_index": qi, "sid": sid, "open_vote_s": open_s,
                                "candidate_eval_s": eval_s, "candidate_count": int(len(ids)),
                                "opened_postings": int(sum(len(v) for v in opened)),
                                "hit_count": int(np.count_nonzero(votes))})
                if qi % 100 == 0:
                    log(f"server: query {qi} handled (opened {history[-1]['opened_postings']} ids)")
            else:
                raise ValueError("invalid message kind")
    except Exception:
        traceback.print_exc()
        raise
    finally:
        conn.close()
        sock.close()
        try:
            (run_dir / "ready.json").unlink()
        except FileNotFoundError:
            pass
        write_json(OUT / "results" / f"server_run_{args.tag}.json",
                   {"queries": history, "remaining_sessions": len(sessions),
                    "edb": manifest["shape"], "behaviour": "identical to src/server.py plus view logging"})
        log(f"server: stopped after {len(history)} queries")


if __name__ == "__main__":
    main()
