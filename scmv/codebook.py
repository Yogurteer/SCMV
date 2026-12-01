"""Codebook Q_e, IMI cell assignment and probe selection (scheme doc §3.1, §3.4).

Q_e = Perturb_{K_cb}( GenCodebook(D_train, pp_cb; xi_cb) )

* GenCodebook: k-means++ initialisation + Lloyd iterations (float64), run
  independently on each of the 2g half-segments in the order (u=0,j=0),(0,1),
  (1,0),...; all random choices come from ONE stream xi_cb, consumed sequentially.
* xi_cb = PRG(KDF(msk, "codebook/train/" || H(pp_cb)))           (seed="keyed")
        = PRG(SHA256("SCMV/public-codebook/v1\\0" || H(pp_cb)))   (seed="public", ablation)
* Perturb: omega'_{u,j,r} = omega_{u,j,r} + lambda * sigma_{u,j} * z,
  z ~ N(0, I_h) from PRG(KDF(msk, "codebook/perturb/" || H(pp_cb))),
  sigma_{u,j} = per-coordinate RMS residual of the public training set on half (u,j).
  lambda = 0 skips the step and reproduces the 2026-11 experiment instances bit-for-bit.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .params import SchemeParams
from .primitives import Stream, canonical, kdf

# ------------------------------------------------------------- input processing


def prepare_vectors(x, perm=None) -> np.ndarray:
    """Optional public coordinate permutation, then L2 normalisation (zero vectors rejected)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if perm is not None:
        x = x[:, np.asarray(perm)]
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms == 0):
        raise ValueError("zero input vector")
    return x / norms[:, None]


def quantize(x, Delta: int) -> np.ndarray:
    """xbar = Round(Delta * x), numpy.rint = round-half-to-even, stored as int16."""
    return np.rint(np.asarray(x) * Delta).astype(np.int16)


def half_slice(params: SchemeParams, u: int, j: int) -> slice:
    lo = (2 * u + j) * params.h
    return slice(lo, lo + params.h)


# ------------------------------------------------------------------ generation


def kmeans(x: np.ndarray, k: int, stream: Stream, max_iter: int) -> tuple[np.ndarray, int]:
    """k-means++ init + Lloyd; empty clusters are refilled with the worst-fit points."""
    n, d = x.shape
    centers = np.empty((k, d), dtype=np.float64)
    centers[0] = x[stream.below(n)]
    nearest = np.full(n, np.inf)
    for j in range(1, k):
        z = x - centers[j - 1]
        nearest = np.minimum(nearest, np.sum(z * z, axis=1))
        total = nearest.sum()
        if total > 0:
            pick = min(n - 1, int(np.searchsorted(np.cumsum(nearest), stream.uniform() * total, side="right")))
        else:
            pick = stream.below(n)
        centers[j] = x[pick]
    old = None
    iteration = 0
    for iteration in range(max_iter):
        dd = (x * x).sum(1)[:, None] + (centers * centers).sum(1)[None, :] - 2 * x @ centers.T
        labels = np.argmin(dd, axis=1)
        if old is not None and np.array_equal(labels, old):
            break
        updated = np.zeros_like(centers)
        np.add.at(updated, labels, x)
        counts = np.bincount(labels, minlength=k)
        good = counts > 0
        updated[good] /= counts[good, None]
        residual = dd[np.arange(n), labels].copy()
        for c in np.flatnonzero(~good):
            pick = int(np.argmax(residual))
            updated[c] = x[pick]
            residual[pick] = -np.inf
        centers = updated
        old = labels
    return centers, iteration + 1


def default_pp_cb(params: SchemeParams, train: np.ndarray, permutation: str = "none") -> dict:
    """Public codebook description pp_cb (scheme doc §3.1). Its digest seeds xi_cb."""
    cb = params.codebook
    return {
        "d": params.d, "g": params.g, "h": params.h, "a": params.a,
        "training": cb.algorithm, "train_size": int(len(train)),
        "train_max_iter": cb.max_iter, "train_n_init": cb.n_init,
        "train_sha256": hashlib.sha256(np.ascontiguousarray(train, dtype="<f8").tobytes()).hexdigest(),
        "numpy_version": np.__version__, "rounding": "numpy.rint/ties-to-even",
        "permutation": permutation, "seed": cb.seed, "noise": cb.noise,
    }


def pp_cb_digest(pp_cb: dict) -> str:
    return hashlib.sha256(canonical(pp_cb)).hexdigest()


@dataclass
class Codebook:
    centers: np.ndarray       # float64 [g, 2, a, h]  (after perturbation)
    quantized: np.ndarray     # int16   [g, 2, a, h]  = Round(Delta * centers)
    pp_cb: dict
    iterations: list
    sigma: np.ndarray         # float64 [g, 2] residual RMS per coordinate (0 if noise == 0)

    @property
    def digest(self) -> str:
        return pp_cb_digest(self.pp_cb)


def generate_codebook(train: np.ndarray, params: SchemeParams, msk: bytes, pp_cb: dict) -> Codebook:
    """GenCodebook + keyed perturbation. ``train`` must already be prepared (normalised)."""
    cb = params.codebook
    digest = pp_cb_digest(pp_cb)
    if cb.seed == "keyed":
        stream = Stream(kdf(msk, "codebook/train/" + digest, params.e))
    else:
        stream = Stream(hashlib.sha256(b"SCMV/public-codebook/v1\0" + digest.encode()).digest())
    g, a, h = params.g, params.a, params.h
    centers = np.empty((g, 2, a, h), dtype=np.float64)
    iterations = []
    for u in range(g):
        for j in range(2):
            centers[u, j], it = kmeans(train[:, half_slice(params, u, j)], a, stream, cb.max_iter)
            iterations.append(it)
    sigma = np.zeros((g, 2), dtype=np.float64)
    if cb.noise > 0:
        noise_stream = Stream(kdf(msk, "codebook/perturb/" + digest, params.e))
        for u in range(g):
            for j in range(2):
                x = train[:, half_slice(params, u, j)]
                c = centers[u, j]
                dd = (x * x).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2 * x @ c.T
                sigma[u, j] = np.sqrt(max(float(np.maximum(dd.min(axis=1), 0).mean()), 0.0) / h)
                z = noise_stream.normal(a * h).reshape(a, h)
                centers[u, j] = c + cb.noise * sigma[u, j] * z
    return Codebook(centers, quantize(centers, params.Delta), pp_cb, iterations, sigma)


# ------------------------------------------------------- plaintext IMI geometry


def squared_distances(x, centers) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    c = np.asarray(centers, dtype=np.int64)
    return (x * x).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2 * (x @ c.T)


def assign_cells(xbar, cbar, params: SchemeParams) -> np.ndarray:
    """c_u(x) = a*r0 + r1 with r_j = argmin_r ||xbar_{u,j} - wbar_{u,j,r}||^2 (ties -> lowest r)."""
    out = np.empty((len(xbar), params.g), dtype=np.uint16)
    for lo in range(0, len(xbar), 65536):
        chunk = np.asarray(xbar[lo:lo + 65536])
        for u in range(params.g):
            r = [np.argmin(squared_distances(chunk[:, half_slice(params, u, j)], cbar[u, j]), axis=1)
                 for j in range(2)]
            out[lo:lo + len(chunk), u] = r[0] * params.a + r[1]
    return out


def center_rows(cbar, params: SchemeParams) -> np.ndarray:
    """Rows eta(u,j,r) = (2u+j)a + r of P: (2*Embed_{u,j}(wbar), -||wbar||^2)  (scheme doc §3.3)."""
    out = np.zeros((params.H, params.ell), dtype=np.int64)
    for u in range(params.g):
        for j in range(2):
            z = np.asarray(cbar[u, j], dtype=np.int64)
            r = (2 * u + j) * params.a
            out[r:r + params.a, half_slice(params, u, j)] = 2 * z
            out[r:r + params.a, -1] = -np.sum(z * z, axis=1)
    return out


def plain_center_distances(qbar, cbar, params: SchemeParams) -> np.ndarray:
    """One-round variant: ||qbar_{u,j} - wbar_{u,j,r}||^2 computed locally, flattened [H]."""
    q = np.asarray(qbar, dtype=np.int64).reshape(params.g, 2, 1, params.h)
    return np.sum((q - np.asarray(cbar, dtype=np.int64)) ** 2, axis=3).reshape(-1)


def center_distances_from_gamma(qbar, gamma, params: SchemeParams) -> np.ndarray:
    """Two-round variant: d_{u,j,r} = ||qbar_{u,j}||^2 - gamma_{u,j,r}."""
    qn = np.sum(np.asarray(qbar, dtype=np.int64).reshape(params.g, 2, params.h) ** 2, axis=2)
    return (qn[:, :, None] - np.asarray(gamma, dtype=np.int64).reshape(params.g, 2, params.a)).reshape(-1)


def probes_from_distances(dist, params: SchemeParams) -> np.ndarray:
    """Sort (1): A_u(q) = the t cells with the smallest d0[r0]+d1[r1]; ties by cell id."""
    ds = np.asarray(dist, dtype=np.int64).reshape(params.g, 2, params.a)
    out = np.empty((params.g, params.t), dtype=np.uint16)
    for u in range(params.g):
        cost = (ds[u, 0, :, None] + ds[u, 1, None, :]).reshape(-1)
        out[u] = np.argsort(cost, kind="stable")[:params.t]
    return out
