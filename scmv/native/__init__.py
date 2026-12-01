"""ctypes binding for ``libscmv_native.so`` (build with ``make native``).

``load()`` returns ``None`` when the library is missing, in which case callers
fall back to the pure-Python reference implementations (slower, same output).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

LIB_PATH = Path(__file__).resolve().parent / "libscmv_native.so"
_P, _I, _I64, _U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint64

_SIGNATURES = {
    "scmv_set_threads": ([_I], None),
    "scmv_mv": ([_P, _P, _P, _I64, _I64], None),
    "scmv_blocks": ([_P, _I64, _P, _I64, _P, _I, _I, _P, _P], None),
    "scmv_rank": ([_P, _I, _I], _I),
    "scmv_mask_rows": ([_P, _U64, _P, _I64, _I, _P], None),
    "scmv_mask_dot": ([_P, _U64, _P, _I64, _I, _P, _P], None),
    "scmv_partition": ([_P, _I, _P], None),
    "scmv_query": ([_P, _I, _I, _P, _P, _P, _I, _I, _P, _P], None),
    "scmv_decode": ([_P, _P, _P, _I64, _I, _P], None),
    "scmv_center_rho": ([_P, _I64, _I, _P, _P, _P], None),
    "scmv_probes": ([_P, _P, _I, _I, _I, _I, _P], None),
    "scmv_index_create": ([_P, _P, _I64, _P, _U64], _P),
    "scmv_index_free": ([_P], None),
    "scmv_index_search": ([_P, _P, _I64, _I, _I64, _I64, _P, _P, _P], _I64),
}


def _c(a, dtype):
    return np.ascontiguousarray(a, dtype=dtype)


class Native:
    """Thin, typed wrapper. All arrays are validated and made C-contiguous."""

    def __init__(self, threads: int | None = None, path: Path = LIB_PATH):
        self.lib = ctypes.CDLL(str(path))
        for name, (args, res) in _SIGNATURES.items():
            fn = getattr(self.lib, name)
            fn.argtypes, fn.restype = args, res
        self.set_threads(threads or int(os.environ.get("SCMV_THREADS", "4")))

    def set_threads(self, n: int):
        self.threads = int(n)
        self.lib.scmv_set_threads(self.threads)

    # ----- field linear algebra
    def mv(self, a, v):
        a, v = _c(a, np.uint32), _c(v, np.uint32)
        assert a.ndim == 2 and a.shape[1] == len(v)
        out = np.empty(a.shape[0], dtype=np.uint32)
        self.lib.scmv_mv(a.ctypes.data, v.ctypes.data, out.ctypes.data, a.shape[0], a.shape[1])
        return out

    def blocks(self, phat, ids, blocks, qhat):
        """EMVP.Eval over rows ``ids`` of ``phat`` (may be a read-only memmap)."""
        if not (phat.flags.c_contiguous and phat.dtype == np.uint32):
            raise ValueError("phat must be C-contiguous uint32")
        ids, idx, q = _c(ids, np.int64), _c(blocks, np.int64), _c(qhat, np.uint32)
        s, b = idx.shape
        out = np.empty((len(ids), s), dtype=np.uint32)
        self.lib.scmv_blocks(phat.ctypes.data, phat.shape[1], ids.ctypes.data, len(ids),
                             idx.ctypes.data, s, b, q.ctypes.data, out.ctypes.data)
        return out

    def rank(self, a):
        a = _c(a, np.uint32)
        return int(self.lib.scmv_rank(a.ctypes.data, *a.shape))

    # ----- PRF masks
    def mask_rows(self, rootkey: bytes, e: int, rows, n: int):
        rows = _c(rows, np.int64)
        key = np.frombuffer(rootkey, dtype=np.uint8).copy()
        out = np.empty((len(rows), n), dtype=np.uint32)
        self.lib.scmv_mask_rows(key.ctypes.data, e, rows.ctypes.data, len(rows), n, out.ctypes.data)
        return out

    def mask_dot(self, rootkey: bytes, e: int, rows, qt):
        rows, qt = _c(rows, np.int64), _c(qt, np.uint32)
        key = np.frombuffer(rootkey, dtype=np.uint8).copy()
        out = np.empty(len(rows), dtype=np.uint32)
        self.lib.scmv_mask_dot(key.ctypes.data, e, rows.ctypes.data, len(rows), len(qt),
                               qt.ctypes.data, out.ctypes.data)
        return out

    # ----- query side
    def partition(self, seed: bytes, n: int, s: int, b: int):
        key = np.frombuffer(seed, dtype=np.uint8).copy()
        out = np.empty(n, dtype=np.int64)
        self.lib.scmv_partition(key.ctypes.data, n, out.ctypes.data)
        return out.reshape(s, b)

    def query(self, qbar, c, alpha, blocks):
        q, c, al, idx = _c(qbar, np.int16), _c(c, np.uint32), _c(alpha, np.uint32), _c(blocks, np.int64)
        n = len(c)
        qt, qh = np.empty(n, dtype=np.uint32), np.empty(n, dtype=np.uint32)
        self.lib.scmv_query(q.ctypes.data, len(q), n, c.ctypes.data, al.ctypes.data, idx.ctypes.data,
                            idx.shape[0], idx.shape[1], qt.ctypes.data, qh.ctypes.data)
        return qt, qh

    def decode(self, y, inv_alpha, rho):
        y, iv, rho = _c(y, np.uint32), _c(inv_alpha, np.uint32), _c(rho, np.uint32)
        out = np.empty(y.shape[0], dtype=np.int64)
        self.lib.scmv_decode(y.ctypes.data, iv.ctypes.data, rho.ctypes.data, y.shape[0], y.shape[1],
                             out.ctypes.data)
        return out

    def center_rho(self, head, qbar, rc):
        head, q, rc = _c(head, np.uint32), _c(qbar, np.int16), _c(rc, np.uint32)
        out = np.empty(head.shape[0], dtype=np.uint32)
        self.lib.scmv_center_rho(head.ctypes.data, head.shape[0], head.shape[1], q.ctypes.data,
                                 rc.ctypes.data, out.ctypes.data)
        return out

    def probes(self, qbar, gamma, g: int, h: int, a: int, t: int):
        q, gm = _c(qbar, np.int16), _c(gamma, np.int64)
        out = np.empty((g, t), dtype=np.uint16)
        self.lib.scmv_probes(q.ctypes.data, gm.ctypes.data, g, h, a, t, out.ctypes.data)
        return out

    # ----- encrypted inverted index (server side)
    def index_create(self, labels, headers, buf: bytes):
        labels, headers = _c(labels, np.uint8), _c(headers, np.uint8)
        raw = np.frombuffer(buf, dtype=np.uint8)
        return self.lib.scmv_index_create(labels.ctypes.data, headers.ctypes.data, len(labels),
                                          raw.ctypes.data, len(raw))

    def index_free(self, handle):
        self.lib.scmv_index_free(handle)

    def index_search(self, handle, tokens, g: int, N: int, B: int):
        tok = _c(tokens, np.uint8).reshape(-1, 32)
        out = np.empty(B, dtype=np.int64)
        votes = np.empty(N, dtype=np.uint16)
        hits = ctypes.c_uint64()
        count = self.lib.scmv_index_search(handle, tok.ctypes.data, len(tok), g, N, B, out.ctypes.data,
                                           votes.ctypes.data, ctypes.addressof(hits))
        if count < 0:
            raise ValueError("invalid search token, header or posting")
        return out[:count], votes, int(hits.value)


def load(threads: int | None = None) -> Native | None:
    """Return a Native instance, or None if the shared library has not been built."""
    if os.environ.get("SCMV_NO_NATIVE") == "1" or not LIB_PATH.exists():
        return None
    return Native(threads)


def require(threads: int | None = None) -> Native:
    nat = load(threads)
    if nat is None:
        raise RuntimeError(f"native kernels not built: run `make native` (expected {LIB_PATH})")
    return nat
