"""Server S (scheme doc §3.4–§3.7, Algorithm 3 steps 4–6, Algorithm 4 steps 2–7).

The server only ever opens ``<root>/server/*`` (the EDB). With ``view_dir`` set it
also writes, per query, exactly what a semi-honest server observes — used by
``security/`` to build attacker views:

    leak_q%04d.npz : qhat, partition_seed, tokens, labels, positions, byte_lengths,
                     opened_ids, vote_idx, vote_val, candidate_ids, Ydata
"""
from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import numpy as np

from . import emvp, wire
from .edb import Instance
from .index import IndexReader, choose_candidates


class Server:
    def __init__(self, inst: Instance, native=None, view_dir: str | Path | None = None, mmap: bool = True):
        self.params = inst.params
        self.phat, labels, headers, buf = inst.load_edb(mmap=mmap)
        if native is not None and not self.phat.flags.c_contiguous:
            self.phat = np.ascontiguousarray(self.phat)
        self.native = native
        self.reader = IndexReader(labels, headers, buf)
        self.handle_native = native.index_create(labels, headers, buf) if native is not None else None
        self.sessions: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}
        self.view_dir = Path(view_dir) if view_dir else None
        if self.view_dir:
            self.view_dir.mkdir(parents=True, exist_ok=True)
        self.history: list[dict] = []

    def close(self):
        if self.handle_native is not None:
            self.native.index_free(self.handle_native)
            self.handle_native = None

    # ------------------------------------------------------------ protocol steps
    def _check(self, e: int, qhat=None, tokens=None):
        p = self.params
        if e != p.e:
            raise ValueError(f"EDB version mismatch: {e} != {p.e}")
        if qhat is not None and (qhat.shape != (p.n,) or np.any(qhat >= p.p)):
            raise ValueError("malformed encrypted query")
        if tokens is not None:
            if tokens.shape != (p.g, p.t, 32):
                raise ValueError("malformed token set")
            for u in range(p.g):
                if len({z.tobytes() for z in tokens[u]}) != p.t:
                    raise ValueError("duplicate tokens within a segment")

    def round1(self, sid: bytes, e: int, seed: bytes, qhat) -> np.ndarray:
        """EMVP (1) on all H center rows; keeps (qhat, B) for round 2 of the same session."""
        self._check(e, qhat=qhat)
        if sid in self.sessions:
            raise ValueError("session id reuse")
        blocks = emvp.partition(seed, self.params, self.native)
        t0 = time.perf_counter()
        y = emvp.evaluate(self.phat, np.arange(self.params.H, dtype=np.int64), blocks, qhat, self.native)
        self.sessions[sid] = (qhat, blocks, seed)
        self._last = {"center_eval_s": time.perf_counter() - t0}
        return y

    def _open_and_vote(self, tokens):
        """Token access to PRF-IMI + collision votes + Sort (2)."""
        p = self.params
        if self.native is not None and self.view_dir is None:
            ids, votes, postings = self.native.index_search(self.handle_native, tokens, p.g, p.N, p.B)
            return ids.astype(np.uint32), votes, postings, None
        votes = np.zeros(p.N, dtype=np.uint16)
        labels, positions, lengths, opened = [], [], [], []
        for u in range(p.g):
            for z in tokens[u]:
                lab, pos, size, ids = self.reader.open(z.tobytes())
                if len(ids) and ids.max() >= p.N:
                    raise ValueError("corrupt posting")
                votes[ids] += 1
                labels.append(np.frombuffer(lab, dtype=np.uint8))
                positions.append(pos)
                lengths.append(size)
                opened.append(ids)
        view = {"labels": np.array(labels, dtype=np.uint8), "positions": np.array(positions, dtype=np.uint64),
                "byte_lengths": np.array(lengths, dtype=np.uint64),
                "opened_ids": np.concatenate(opened).astype(np.uint32) if opened else np.zeros(0, np.uint32)}
        return choose_candidates(votes, p.B), votes, int(sum(len(v) for v in opened)), view

    def _candidates(self, sid, qhat, blocks, seed, tokens, kind):
        """Generator: yields the candidate ids first, then the EMVP (2) rows (lets the client
        start its row-selective mask evaluation while the server is still computing)."""
        p = self.params
        t0 = time.perf_counter()
        ids, votes, postings, view = self._open_and_vote(tokens)
        t1 = time.perf_counter()
        yield ids
        t1b = time.perf_counter()
        y = emvp.evaluate(self.phat, ids.astype(np.int64) + p.H, blocks, qhat, self.native)
        t2 = time.perf_counter()
        yield y
        rec = {"query_index": len(self.history), "sid": sid.hex(), "kind": kind, "candidates": int(len(ids)),
               "opened_postings": postings, "hit_count": int(np.count_nonzero(votes)),
               "open_vote_s": t1 - t0, "eval_s": t2 - t1b, "timestamp": time.time()}
        rec.update(getattr(self, "_last", {}))
        self._last = {}
        self.history.append(rec)
        if self.view_dir is not None:
            np.savez_compressed(self.view_dir / f"leak_q{rec['query_index']:04d}.npz", qhat=qhat,
                                partition_seed=np.frombuffer(seed, dtype=np.uint8), tokens=tokens, Ydata=y,
                                vote_idx=np.flatnonzero(votes).astype(np.uint32),
                                vote_val=votes[votes > 0].astype(np.uint8),
                                candidate_ids=ids.astype(np.uint32), **view)

    def round2(self, sid: bytes, e: int, tokens):
        """Algorithm 4 steps 2-7: returns (candidate ids, Ydata)."""
        return tuple(self.round2_stream(sid, e, tokens))

    def round2_stream(self, sid: bytes, e: int, tokens):
        self._check(e, tokens=tokens)
        qhat, blocks, seed = self.sessions.pop(sid)
        return self._candidates(sid, qhat, blocks, seed, tokens, "two-round")

    def one_round(self, sid: bytes, e: int, seed: bytes, qhat, tokens):
        """One-round variant (scheme doc §7): returns (candidate ids, Ydata)."""
        return tuple(self.one_round_stream(sid, e, seed, qhat, tokens))

    def one_round_stream(self, sid: bytes, e: int, seed: bytes, qhat, tokens):
        self._check(e, qhat=qhat, tokens=tokens)
        blocks = emvp.partition(seed, self.params, self.native)
        return self._candidates(sid, qhat, blocks, seed, tokens, "one-round")

    # ------------------------------------------------------------------ wire level
    def respond(self, raw: bytes):
        """Generator over the reply messages for one request, produced as soon as each is ready."""
        p = self.params
        m = wire.parse(raw, n=p.n, s=p.n_blocks, g=p.g, t=p.t)
        if m.kind == wire.STOP:
            yield b"\0"
            return
        if m.kind == wire.REQ1:
            yield wire.res1(m.sid, self.round1(m.sid, m.e, m.seed, m.qhat))
            return
        if m.kind == wire.REQ2:
            stream = self.round2_stream(m.sid, m.e, m.tokens)
        elif m.kind == wire.REQ_ONE:
            stream = self.one_round_stream(m.sid, m.e, m.seed, m.qhat, m.tokens)
        else:
            raise ValueError("unexpected message")
        yield wire.res_ids(m.sid, next(stream))
        yield wire.res_y(m.sid, next(stream))
        for _ in stream:                 # finish bookkeeping (history, view)
            pass

    def handle(self, raw: bytes) -> list[bytes]:
        return list(self.respond(raw))

    def write_history(self, path):
        Path(path).write_text(json.dumps({"queries": self.history}, indent=2))


def serve_forever(server: Server, host: str = "127.0.0.1", port: int = 0, ready_file=None):
    """Single-connection TCP loop (one client session stream), used by benchmarks and CLI."""
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(1)
    if ready_file:
        Path(ready_file).write_text(json.dumps({"port": sock.getsockname()[1]}))
    conn, _ = sock.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            raw = wire.receive(conn)
            for reply in server.respond(raw):
                wire.send(conn, reply)
            if raw[0] == wire.STOP:
                break
    finally:
        conn.close()
        sock.close()
