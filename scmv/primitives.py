"""Field arithmetic, key derivation and pseudo-random streams (scheme doc §3, §4).

Every label and byte layout here is part of the on-disk format: changing any of
them changes all derived keys, codes, masks, tokens and EDB files.

    KDF(msk, label)  = HMAC-SHA256(msk, "SCMV-PRF/v1.1/e=<e>/" || label)
    PRG(key)         = AES-256-CTR(key, IV=0) keystream
    field sampling   = 4-byte little-endian words, & p, reject == p (rejection to F_p)
    permutation      = Fisher-Yates driven by 8-byte rejection-sampled integers
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct

import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from .params import P

# --------------------------------------------------------------------------- field


def centered(v) -> np.ndarray:
    """Center_p: map F_p elements to (-(p-1)/2, (p-1)/2]."""
    v = np.asarray(v, dtype=np.int64)
    return np.where(v > P // 2, v - P, v)


def to_field(v) -> np.ndarray:
    """Signed integers -> canonical F_p representatives (uint32)."""
    return (np.asarray(v, dtype=np.int64) % P).astype(np.uint32)


def inv(values) -> np.ndarray:
    """Element-wise field inverse (Fermat)."""
    return np.array([pow(int(x), P - 2, P) for x in np.ravel(values)], dtype=np.uint32)


def modmm(a, b) -> np.ndarray:
    """Exact (a @ b) mod p for signed int64 ``a`` and uint32 ``b``.

    ``b`` is split into limbs so that every float64 partial sum stays below 2^52;
    BLAS therefore never rounds. Used offline for P*D' and D*C^T.
    """
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.uint32)
    bound = max(1, int(np.abs(a).max()))
    bits = min(31, 52 - bound.bit_length() - int(a.shape[1]).bit_length())
    if bits <= 0:
        raise ValueError("modmm operands too large for exact float64 limbs")
    assert a.shape[1] * bound * ((1 << bits) - 1) < (1 << 52)
    af = a.astype(np.float64)
    bi = b.astype(np.int64)
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.int64)
    for shift in range(0, 31, bits):
        limb = ((bi >> shift) & ((1 << bits) - 1)).astype(np.float64)
        part = np.rint(af @ limb).astype(np.int64) % P
        out = (out + part * pow(2, shift, P)) % P
    return out.astype(np.uint32)


def mv_py(a, v) -> np.ndarray:
    """Reference (a @ v) mod p for uint32 inputs; pure NumPy, chunked to bound memory."""
    a = np.asarray(a, dtype=np.uint32)
    v = np.asarray(v, dtype=np.uint64)
    out = np.empty(a.shape[0], dtype=np.uint32)
    step = max(1, (1 << 22) // max(1, a.shape[1]))
    for lo in range(0, a.shape[0], step):
        prod = (a[lo:lo + step].astype(np.uint64) * v) % P      # each < 2^31
        out[lo:lo + step] = (prod.sum(axis=1, dtype=np.uint64) % P).astype(np.uint32)
    return out


# ------------------------------------------------------------------ KDF and streams


def kdf(msk: bytes, label: str, e: int = 1) -> bytes:
    return hmac.new(msk, f"SCMV-PRF/v1.1/e={e}/{label}".encode(), hashlib.sha256).digest()


class Stream:
    """AES-256-CTR keystream with the sampling helpers used throughout the scheme."""

    def __init__(self, key: bytes):
        self._enc = Cipher(algorithms.AES(key), modes.CTR(bytes(16))).encryptor()

    def read(self, n: int) -> bytes:
        return self._enc.update(bytes(n))

    def field(self, shape, nonzero: bool = False) -> np.ndarray:
        count = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        out = np.empty(count, dtype=np.uint32)
        pos = 0
        while pos < count:
            words = np.frombuffer(self.read((count - pos) * 4), dtype="<u4") & np.uint32(P)
            words = words[words < P]
            if nonzero:
                words = words[words > 0]
            take = min(len(words), count - pos)
            out[pos:pos + take] = words[:take]
            pos += take
        return out.reshape(shape) if isinstance(shape, tuple) else out

    def below(self, n: int) -> int:
        lim = (1 << 64) // n * n
        while True:
            x = int.from_bytes(self.read(8), "little")
            if x < lim:
                return x % n

    def uniform(self) -> float:
        return (int.from_bytes(self.read(8), "little") >> 11) / float(1 << 53)

    def normal(self, count: int) -> np.ndarray:
        """Standard normal samples (Box-Muller on ``uniform``); used for the codebook perturbation."""
        out = np.empty(count, dtype=np.float64)
        for i in range(0, count, 2):
            u1 = 1.0 - self.uniform()                 # (0, 1]
            u2 = self.uniform()
            r = math.sqrt(-2.0 * math.log(u1))
            out[i] = r * math.cos(2 * math.pi * u2)
            if i + 1 < count:
                out[i + 1] = r * math.sin(2 * math.pi * u2)
        return out

    def permutation(self, n: int) -> np.ndarray:
        a = np.arange(n, dtype=np.int64)
        for i in range(n - 1, 0, -1):
            j = self.below(i + 1)
            a[i], a[j] = a[j], a[i]
        return a


# ------------------------------------------------------------------- misc helpers


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def xor_bytes(a: bytes, b: bytes) -> bytes:
    return (np.frombuffer(a, dtype=np.uint8) ^ np.frombuffer(b, dtype=np.uint8)).tobytes()


def sha256_file(path, block: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def le_qq(x: int, y: int) -> bytes:
    return struct.pack("<QQ", x, y)
