"""EMVP encrypted inner products with row-wise PRF masks (scheme doc §3.2).

    D = [I_ell | D']  (ell x n),  C = [-W D'^T | W]  (kappa x n),  D C^T = 0
    Phat_r = P_r D + R_r,   R_r = PRG(PRF(K_mask, e || r))
    qtilde = (qbar, 1, 0^{n-ell}) + c,   c = C^T r  (one-time precomputed pair)
    qhat[B_j] = alpha_j * qtilde[B_j]   over a public random partition of [n] into s blocks of b
    Y_{r,j} = sum_{v in B_j} Phat_{r,v} qhat_v                         (server)
    DecodeRow(r) = Center_p( sum_j alpha_j^{-1} Y_{r,j} - <R_r, qtilde> )  (client, selected rows only)

Every function takes an optional ``native`` (scmv.native.Native) and otherwise
uses the pure-Python reference; both produce identical bits.
"""
from __future__ import annotations

import hashlib
import hmac

import numpy as np

from .params import P, SchemeParams
from .primitives import Stream, centered, inv, kdf, le_qq, modmm, mv_py


def _mv(native, a, v):
    return native.mv(a, v) if native is not None else mv_py(a, v)


def _rank(native, a) -> int:
    if native is not None:
        return native.rank(a)
    m = np.array(a, dtype=np.int64) % P
    r = 0
    rows, cols = m.shape
    for c in range(cols):
        if r == rows:
            break
        piv = np.flatnonzero(m[r:, c])
        if not len(piv):
            continue
        k = r + piv[0]
        m[[r, k]] = m[[k, r]]
        m[r] = m[r] * pow(int(m[r, c]), P - 2, P) % P
        f = m[r + 1:, c:c + 1]
        m[r + 1:] = (m[r + 1:] - f * m[r]) % P
        r += 1
    return r


# ------------------------------------------------------------------ secret codes


def sample_codes(msk: bytes, params: SchemeParams, native=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Uniform D' (ell x m) and uniform full-row-rank W (kappa x m), m = n - ell.

    For each full-rank W, D' -> C_head is a surjection with p^{ell(m-kappa)} preimages,
    so (C, D) follows the random-code law of EMVP conditioned on full-rank C_tail.
    """
    ell, kappa, m = params.ell, params.kappa, params.n - params.ell
    dprime = Stream(kdf(msk, "code/Dprime", params.e)).field((ell, m))
    stream = Stream(kdf(msk, "code/W-full-random", params.e))
    for attempt in range(16):
        w = stream.field((kappa, m))
        if _rank(native, w) == kappa:
            return dprime, w, attempt + 1
    raise RuntimeError("full-rank random code sampling failed")


def full_codes(dprime, w, params: SchemeParams) -> tuple[np.ndarray, np.ndarray]:
    """Materialise C (kappa x n) and D (ell x n); only needed for audits and tests."""
    c_head = (-modmm(dprime, w.T).T.astype(np.int64) % P).astype(np.uint32)
    C = np.concatenate([c_head, w], axis=1)
    D = np.concatenate([np.eye(params.ell, dtype=np.uint32), dprime], axis=1)
    return C, D


# ------------------------------------------------------------------- PRF masks


def mask_key(msk: bytes, params: SchemeParams) -> bytes:
    return kdf(msk, "mask", params.e)


def mask_rows(msk: bytes, rows, params: SchemeParams, native=None) -> np.ndarray:
    """R_r for each requested row r (rows x n)."""
    root = mask_key(msk, params)
    rows = np.asarray(rows, dtype=np.int64)
    if native is not None:
        return native.mask_rows(root, params.e, rows, params.n)
    out = np.empty((len(rows), params.n), dtype=np.uint32)
    for i, r in enumerate(rows):
        key = hmac.new(root, le_qq(params.e, int(r)), hashlib.sha256).digest()
        out[i] = Stream(key).field(params.n)
    return out


def mask_dot(msk: bytes, rows, qt, params: SchemeParams, native=None) -> np.ndarray:
    """rho_r = <R_r, qtilde> for the selected rows only (row-selective evaluation)."""
    if native is not None:
        return native.mask_dot(mask_key(msk, params), params.e, rows, qt)
    return mv_py(mask_rows(msk, rows, params), qt)


# ---------------------------------------------------------------- offline encode


def encode_rows(plain_rows: np.ndarray, row_ids, dprime, msk: bytes, params: SchemeParams, native=None):
    """Phat rows = [P | P D'] + R  (mod p) for a block of plaintext rows (int64, rows x ell)."""
    p = np.asarray(plain_rows, dtype=np.int64)
    encoded = np.concatenate([(p % P).astype(np.uint32), modmm(p, dprime)], axis=1)
    masks = mask_rows(msk, row_ids, params, native)
    return ((encoded.astype(np.uint64) + masks) % P).astype(np.uint32)


# -------------------------------------------------------------- query encoding


def precompute_pair(msk: bytes, dprime, w, pool_id: int, params: SchemeParams, native=None):
    """Algorithm 0: r <- F_p^kappa from PRF(pool_id); c = C^T r = [-D'(W^T r) | W^T r]."""
    r = Stream(kdf(msk, f"pool/{pool_id}", params.e)).field(params.kappa)
    u = _mv(native, w.T, r)
    c = np.concatenate([(-_mv(native, dprime, u).astype(np.int64) % P).astype(np.uint32), u])
    return r, c


def partition(seed: bytes, params: SchemeParams, native=None) -> np.ndarray:
    """Public random partition B of [n] into s blocks of size b, from a 32-byte public seed."""
    if native is not None:
        return native.partition(seed, params.n, params.n_blocks, params.b)
    return Stream(bytes(seed)).permutation(params.n).reshape(params.n_blocks, params.b)


def alphas(msk: bytes, sid_hex: str, params: SchemeParams) -> np.ndarray:
    """Per-query block scalars alpha_j in F_p^*, derived from the session id."""
    return Stream(kdf(msk, "alpha/" + sid_hex, params.e)).field(params.n_blocks, True)


def assemble(qbar, c, alpha, blocks, params: SchemeParams, native=None):
    """qtilde = (qbar,1,0..) + c ; qhat[B_j] = alpha_j * qtilde[B_j]."""
    if native is not None:
        return native.query(qbar, c, alpha, blocks)
    v = np.r_[np.asarray(qbar, dtype=np.int64), 1, np.zeros(params.n - params.ell, dtype=np.int64)]
    qt = ((v + np.asarray(c, dtype=np.int64)) % P).astype(np.uint32)
    qh = np.empty(params.n, dtype=np.uint32)
    qh[blocks] = ((qt[blocks].astype(np.uint64) * np.asarray(alpha, dtype=np.uint64)[:, None]) % P).astype(np.uint32)
    return qt, qh


# ------------------------------------------------------------ server evaluation


def evaluate(phat, row_ids, blocks, qhat, native=None) -> np.ndarray:
    """EMVP.Eval: Y[i, j] = sum_{v in B_j} Phat[row_ids[i], v] * qhat[v]  (mod p)."""
    if native is not None:
        return native.blocks(phat, row_ids, blocks, qhat)
    rows = np.asarray(phat[np.asarray(row_ids, dtype=np.int64)], dtype=np.uint64)
    q = np.asarray(qhat, dtype=np.uint64)
    out = np.empty((len(rows), blocks.shape[0]), dtype=np.uint32)
    for j, blk in enumerate(blocks):
        out[:, j] = (((rows[:, blk] * q[blk]) % P).sum(axis=1) % P).astype(np.uint32)
    return out


# ------------------------------------------------------------------ client decode


def decode(y, rho, alpha, native=None) -> np.ndarray:
    """DecodeRow for every row of y given its rho: Center_p(sum_j alpha_j^{-1} Y_j - rho)."""
    iv = inv(alpha)
    if native is not None:
        return native.decode(y, iv, rho)
    acc = mv_py(np.asarray(y, dtype=np.uint32), iv).astype(np.int64)
    return centered((acc - np.asarray(rho, dtype=np.int64)) % P)
