"""Query client U (scheme doc §3.4–§3.7, Algorithms 0, 3, 4; one-round variant §7).

Two-round (default): the client stores only msk, e and the public parameters.
One-round variant:   the client additionally keeps the secret quantised codebook
                     (``client/codebook.npz``) and computes center distances locally.
Both variants yield identical probes, candidates, scores and Top-k for the same Q_e.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import codebook as cbk
from . import emvp, index, wire
from .edb import Instance
from .primitives import Stream, canonical, kdf

TWO_ROUND, ONE_ROUND = "two-round", "one-round"


@dataclass
class QueryState:
    """Per-session secrets; destroyed after the session (never sent or persisted)."""
    sid: bytes
    seed: bytes
    pool_id: int
    qbar: np.ndarray
    c: np.ndarray
    alpha: np.ndarray
    blocks: np.ndarray
    qt: np.ndarray
    qhat: np.ndarray
    timing: dict = field(default_factory=dict)


@dataclass
class QueryResult:
    topk: np.ndarray
    candidate_ids: np.ndarray
    candidate_scores: np.ndarray
    probes: np.ndarray
    center_distances: np.ndarray
    up_bytes: int = 0
    down_bytes: int = 0
    timing: dict = field(default_factory=dict)


class PoolLedger:
    """One-time pair bookkeeping: every pool id is reserved exactly once (state.json + jsonl ledger)."""

    def __init__(self, client_dir: Path):
        self.state = client_dir / "state.json"
        self.ledger = client_dir / "consumed_pairs.jsonl"

    def reserve(self, count: int, purpose: str = "") -> range:
        state = json.loads(self.state.read_text()) if self.state.exists() else {"next_pool_id": 0}
        lo = int(state["next_pool_id"])
        state["next_pool_id"] = lo + count
        self.state.write_text(json.dumps(state))
        with open(self.ledger, "ab") as f:
            f.write(canonical({"reserved": [lo, lo + count - 1], "purpose": purpose, "time": time.time()}) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        return range(lo, lo + count)


class Client:
    def __init__(self, inst: Instance, variant: str = TWO_ROUND, native=None):
        if variant not in (TWO_ROUND, ONE_ROUND):
            raise ValueError(variant)
        self.inst, self.params, self.variant, self.native = inst, inst.params, variant, native
        self.msk = inst.master_key()
        self.dprime, self.w, _ = emvp.sample_codes(self.msk, self.params, native)
        self.tkey = index.token_key(self.msk, self.params)
        self.cbar = inst.cached_codebook() if variant == ONE_ROUND else None
        self.ledger = PoolLedger(inst.root / "client")
        self._pool: list[int] = []

    # ------------------------------------------------------- Algorithm 0 (idle time)
    def reserve(self, count: int, purpose: str = "queries"):
        self._pool.extend(self.ledger.reserve(count, purpose))

    def _next_pool_id(self) -> int:
        if not self._pool:
            self.reserve(1, "on-demand")
        return self._pool.pop(0)

    # --------------------------------------------------------- query preparation
    def prepare(self, qbar, sid: bytes | None = None, seed: bytes | None = None) -> QueryState:
        p = self.params
        t0 = time.perf_counter()
        sid = sid or os.urandom(16)
        seed = seed or os.urandom(32)
        pool_id = self._next_pool_id()
        _, c = emvp.precompute_pair(self.msk, self.dprime, self.w, pool_id, p, self.native)
        t1 = time.perf_counter()
        alpha = emvp.alphas(self.msk, sid.hex(), p)
        blocks = emvp.partition(seed, p, self.native)
        qt, qhat = emvp.assemble(qbar, c, alpha, blocks, p, self.native)
        st = QueryState(sid, seed, pool_id, np.asarray(qbar, dtype=np.int16), c, alpha, blocks, qt, qhat)
        st.timing.update(precompute_pair_s=t1 - t0, assemble_s=time.perf_counter() - t1)
        return st

    def decode_centers(self, st: QueryState, y_ctr) -> tuple[np.ndarray, np.ndarray]:
        """Two-round: decode the H center rows -> gamma -> squared distances (client sort (1) input)."""
        rows = np.arange(self.params.H, dtype=np.int64)
        rho = emvp.mask_dot(self.msk, rows, st.qt, self.params, self.native)
        gamma = emvp.decode(y_ctr, rho, st.alpha, self.native)
        return gamma, cbk.center_distances_from_gamma(st.qbar, gamma, self.params)

    def local_centers(self, st: QueryState) -> np.ndarray:
        """One-round: distances from the cached secret codebook."""
        return cbk.plain_center_distances(st.qbar, self.cbar, self.params)

    def tokens(self, st: QueryState, probes) -> np.ndarray:
        """Tokens for A_u(q), shuffled within each segment by a per-session PRF stream."""
        p = self.params
        shuffle = Stream(kdf(self.msk, "token/shuffle/" + st.sid.hex(), p.e))
        out = np.empty((p.g, p.t, 32), dtype=np.uint8)
        for u in range(p.g):
            order = shuffle.permutation(p.t)
            for j, o in enumerate(order):
                out[u, j] = np.frombuffer(index.token(self.tkey, p.e, u, int(probes[u, o])), dtype=np.uint8)
        return out

    def decode_candidates(self, st: QueryState, ids, y) -> tuple[np.ndarray, np.ndarray]:
        """Sort (3): decode candidate scores sigma_i and keep Top-k by (-sigma, id)."""
        rows = np.asarray(ids, dtype=np.int64) + self.params.H
        rho = emvp.mask_dot(self.msk, rows, st.qt, self.params, self.native)
        scores = emvp.decode(y, rho, st.alpha, self.native)
        return scores, topk(ids, scores, self.params.k)

    # ----------------------------------------------------------------- end-to-end
    def search(self, transport, qbar) -> QueryResult:
        """Run one full query over ``transport`` (LocalTransport or TcpTransport)."""
        p = self.params
        t_start = time.perf_counter()
        st = self.prepare(qbar)
        up = down = 0
        if self.variant == TWO_ROUND:
            msg = wire.req1(st.sid, p.e, st.seed, st.qhat)
            up += len(msg)
            (r1,) = transport.request(msg, replies=1)
            down += len(r1)
            m1 = wire.parse(r1, n=p.n, s=p.n_blocks, g=p.g, t=p.t)
            _, dist = self.decode_centers(st, m1.y)
            probes = cbk.probes_from_distances(dist, p)
            msg = wire.req2(st.sid, p.e, self.tokens(st, probes))
        else:
            dist = self.local_centers(st)
            probes = cbk.probes_from_distances(dist, p)
            msg = wire.req_one(st.sid, p.e, st.seed, st.qhat, self.tokens(st, probes))
        up += len(msg)
        r_ids, r_y = transport.request(msg, replies=2)
        down += len(r_ids) + len(r_y)
        ids = wire.parse(r_ids, n=p.n, s=p.n_blocks, g=p.g, t=p.t).ids
        y = wire.parse(r_y, n=p.n, s=p.n_blocks, g=p.g, t=p.t).y
        scores, top = self.decode_candidates(st, ids, y)
        res = QueryResult(top, ids, scores, probes, dist, up, down)
        res.timing = {"total_s": time.perf_counter() - t_start, **st.timing}
        del st                                                     # session secrets are discarded
        return res


def topk(ids, scores, k: int) -> np.ndarray:
    ids = np.asarray(ids)
    return ids[np.lexsort((ids, -np.asarray(scores)))[:k]].astype(np.uint32)


# ------------------------------------------------------------------- transports


class LocalTransport:
    """In-process transport: hands raw messages to a Server object."""

    def __init__(self, server):
        self.server = server

    def request(self, raw: bytes, replies: int):
        out = self.server.handle(raw)
        assert len(out) == replies
        return out


class TcpTransport:
    def __init__(self, host: str, port: int, timeout: float = 120):
        import socket
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def request(self, raw: bytes, replies: int):
        wire.send(self.sock, raw)
        return [wire.receive(self.sock) for _ in range(replies)]

    def close(self):
        try:
            wire.send(self.sock, b"\0")
            wire.receive(self.sock)
        finally:
            self.sock.close()
