"""PRF-IMI encrypted inverted index with hidden list boundaries (scheme doc §3.3, §3.5, §3.6).

    tau_{u,c}  = HMAC-SHA256(KDF(msk,"token"), <QII e,u,c>)
    label      = SHA256("SCMV/label/v1\\0"  || tau)
    ct         = W_{u,c} XOR SHAKE256("SCMV/body/v1\\0"   || tau)[:|W|]
    Tab[label] = <QQ pos,len> XOR SHAKE256("SCMV/header/v1\\0" || tau)[:16]
    buf        = concatenation of all ct in a secret random order (empty lists included)

W_{u,c} is the ascending list of uint32 little-endian ids in cell c of segment u.
"""
from __future__ import annotations

import hashlib
import hmac
import struct

import numpy as np

from .params import TOKEN_BYTES, SchemeParams
from .primitives import Stream, kdf, xor_bytes


def token_key(msk: bytes, params: SchemeParams) -> bytes:
    return kdf(msk, "token", params.e)


def token(tkey: bytes, e: int, u: int, cell: int) -> bytes:
    return hmac.new(tkey, struct.pack("<QII", e, u, cell), hashlib.sha256).digest()


def token_table(msk: bytes, params: SchemeParams) -> np.ndarray:
    """All g*a^2 tokens (client-side static table, uint8 [g, a^2, 32])."""
    tk = token_key(msk, params)
    out = np.empty((params.g, params.cells, TOKEN_BYTES), dtype=np.uint8)
    for u in range(params.g):
        for c in range(params.cells):
            out[u, c] = np.frombuffer(token(tk, params.e, u, c), dtype=np.uint8)
    return out


def label(tok: bytes) -> bytes:
    return hashlib.sha256(b"SCMV/label/v1\0" + tok).digest()


def pad(tok: bytes, n: int, kind: bytes) -> bytes:
    return hashlib.shake_256(b"SCMV/" + kind + b"/v1\0" + tok).digest(n)


def build_index(cells: np.ndarray, msk: bytes, params: SchemeParams):
    """Encrypt every list L_{u,c}; returns (labels [g a^2, 32], headers [g a^2, 16], buf bytes)."""
    g, A = params.g, params.cells
    tk = token_key(msk, params)
    stream = Stream(kdf(msk, "index/layout", params.e))
    orders = [np.argsort(cells[:, u], kind="stable") for u in range(g)]
    starts = [np.r_[0, np.cumsum(np.bincount(cells[:, u], minlength=A))] for u in range(g)]
    pieces, offsets, pos = [], {}, 0
    for entry in stream.permutation(g * A):                       # secret body order
        u, cell = divmod(int(entry), A)
        ids = orders[u][starts[u][cell]:starts[u][cell + 1]].astype("<u4")
        tok = token(tk, params.e, u, cell)
        body = ids.tobytes()
        ct = xor_bytes(body, pad(tok, len(body), b"body"))
        pieces.append(ct)
        offsets[(u, cell)] = (pos, len(ct))
        pos += len(ct)
    buf = b"".join(pieces)
    assert pos == 4 * len(cells) * g
    labels, headers = [], []
    for entry in stream.permutation(g * A):                       # secret table order
        u, cell = divmod(int(entry), A)
        tok = token(tk, params.e, u, cell)
        labels.append(np.frombuffer(label(tok), dtype=np.uint8))
        headers.append(np.frombuffer(xor_bytes(struct.pack("<QQ", *offsets[(u, cell)]),
                                               pad(tok, 16, b"header")), dtype=np.uint8))
    labels = np.array(labels)
    if len({x.tobytes() for x in labels}) != g * A:
        raise RuntimeError("label collision (negligible-probability bad event)")
    return labels, np.array(headers), buf


class IndexReader:
    """Server-side access to (Tab, buf); pure-Python reference of scmv_index_search."""

    def __init__(self, labels, headers, buf: bytes):
        self.tab = {a.tobytes(): b.tobytes() for a, b in zip(labels, headers)}
        self.buf = buf

    def open(self, tok: bytes):
        """Returns (label, pos, len, ids) for one token; raises on invalid input."""
        lab = label(tok)
        hdr = self.tab.get(lab)
        if hdr is None:
            raise ValueError("unknown search token")
        pos, size = struct.unpack("<QQ", xor_bytes(hdr, pad(tok, 16, b"header")))
        if pos + size > len(self.buf) or size % 4:
            raise ValueError("corrupt index header")
        body = xor_bytes(self.buf[pos:pos + size], pad(tok, size, b"body"))
        return lab, pos, size, np.frombuffer(body, dtype="<u4")


def choose_candidates(votes: np.ndarray, B: int) -> np.ndarray:
    """Sort (2): hits ordered by (-votes, id), truncated to B."""
    hit = np.flatnonzero(votes > 0)
    return hit[np.lexsort((hit, -votes[hit].astype(np.int64)))[:B]].astype(np.uint32)
