"""Offline build of an SCMV instance (scheme doc §2.1, Algorithm 2 ``Build``).

Instance directory layout (who may read what):

    <root>/config.json                public pp (scheme parameters, row mapping, formats)
    <root>/public/codebook_parameters.json   public pp_cb (no center coordinates)
    <root>/server/Phat.npy Tab.npz buf.bin EDB_manifest.json   outsourced EDB = (e, Phat, Tab, buf)
    <root>/client/master.key          secret msk (mode 0600)
    <root>/client/codebook.npz        secret quantised codebook cache, one-round variant only
    <root>/client/state.json, consumed_pairs.jsonl   one-time pair bookkeeping
    <root>/audit/*                    optional private verification material (never uploaded)
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import codebook as cbk
from . import emvp, index
from .params import P, SchemeParams
from .primitives import modmm, sha256_file

SERVER_FILES = ("Phat.npy", "Tab.npz", "buf.bin")


def _write_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


class Instance:
    """Paths and public metadata of a built instance."""

    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root / "config.json").read_text(encoding="utf8"))
        self.params = SchemeParams.from_dict(self.config["scheme"])

    # ---- server side (EDB only)
    def server_dir(self) -> Path:
        return self.root / "server"

    def load_edb(self, mmap: bool = True):
        s = self.server_dir()
        phat = np.load(s / "Phat.npy", mmap_mode="r" if mmap else None)
        tab = np.load(s / "Tab.npz")
        buf = (s / "buf.bin").read_bytes()
        if phat.shape != (self.params.rows, self.params.n):
            raise ValueError(f"Phat shape {phat.shape} != {(self.params.rows, self.params.n)}")
        return phat, tab["labels"], tab["encrypted_headers"], buf

    # ---- client side
    def master_key(self) -> bytes:
        return (self.root / "client" / "master.key").read_bytes()

    def cached_codebook(self) -> np.ndarray:
        """Quantised codebook for the one-round variant (secret client state)."""
        return np.load(self.root / "client" / "codebook.npz")["quantized"]

    # ---- audit
    def audit(self, name: str):
        return np.load(self.root / "audit" / name)


def build_instance(root, params: SchemeParams, train, db, *, perm=None, permutation_name: str = "none",
                   prepared: bool = False, msk: bytes | None = None, pp_cb: dict | None = None,
                   cache_codebook: bool = True, audit: bool = True, verify_codebook: bool = False,
                   native=None, log=print) -> Instance:
    """Algorithm 2. ``train``/``db`` are raw float vectors unless ``prepared`` (already
    permuted + L2-normalised, as stored by the 2026-11 instances)."""
    params.validate()
    root = Path(root)
    if (root / "client" / "master.key").exists():
        raise FileExistsError(f"refusing to overwrite an existing key/EDB version in {root}")
    for sub in ("public", "server", "client", "audit"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    os.chmod(root / "client", 0o700)
    timing, t_all = {}, time.perf_counter()

    def tick(name, t0):
        timing[name] = round(time.perf_counter() - t0, 3)
        log(f"[build] {name}: {timing[name]:.2f}s")

    # Step 0: inputs (public preprocessing: optional permutation, L2 normalise, quantise)
    t0 = time.perf_counter()
    if prepared:
        train = np.asarray(train, dtype=np.float64)
        db = np.asarray(db, dtype=np.float64)
        for name, x in (("train", train), ("db", db)):
            if not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-9):
                raise ValueError(f"--prepared {name} vectors are not unit-norm")
    else:
        train = cbk.prepare_vectors(train, perm)
        db = cbk.prepare_vectors(db, perm)
    if db.shape != (params.N, params.d) or train.shape[1] != params.d:
        raise ValueError(f"shapes train {train.shape}, db {db.shape} do not match N={params.N}, d={params.d}")
    xbar = cbk.quantize(db, params.Delta)
    tick("prepare_inputs_s", t0)

    # Step 0': keys
    msk = msk if msk is not None else os.urandom(32)
    key_path = root / "client" / "master.key"
    key_path.write_bytes(msk)
    key_path.chmod(0o600)

    # Secret random codes C, D (only D' and W are kept; C, D are implied)
    t0 = time.perf_counter()
    dprime, w, attempts = emvp.sample_codes(msk, params, native)
    C, D = emvp.full_codes(dprime, w, params)
    orth_nonzeros = int(np.count_nonzero(modmm(D.astype(np.int64), C.T)))
    if orth_nonzeros:
        raise AssertionError("D C^T != 0")
    tick("sample_and_check_codes_s", t0)

    # Step 1: codebook Q_e
    t0 = time.perf_counter()
    pp_cb = pp_cb if pp_cb is not None else cbk.default_pp_cb(params, train, permutation_name)
    cb = cbk.generate_codebook(train, params, msk, pp_cb)
    tick("codebook_s", t0)
    if verify_codebook:
        t0 = time.perf_counter()
        again = cbk.generate_codebook(train, params, msk, pp_cb)
        if not (np.array_equal(cb.centers, again.centers) and np.array_equal(cb.quantized, again.quantized)):
            raise AssertionError("codebook reconstruction is not bit-identical")
        tick("codebook_reconstruct_verify_s", t0)
    cbar = cb.quantized
    max_center_norm = float(np.sqrt((cbar.astype(np.int64) ** 2).sum(-1)).max())
    center_bound = params.center_score_bound(max(max_center_norm, params.coord_bound))
    if center_bound >= P // 2:
        raise ValueError("center score could wrap around: reduce Delta or codebook.noise")

    # Step 1': IMI cells
    t0 = time.perf_counter()
    cells = cbk.assign_cells(xbar, cbar, params)
    tick("assign_cells_s", t0)

    # Step 4: encrypted inverted index
    t0 = time.perf_counter()
    labels, headers, buf = index.build_index(cells, msk, params)
    (root / "server" / "buf.bin").write_bytes(buf)
    np.savez(root / "server" / "Tab.npz", labels=labels, encrypted_headers=headers)
    tick("encrypted_index_s", t0)

    # Step 3: Phat = P D + R, block-wise, never materialising P or R
    t0 = time.perf_counter()
    pctr = cbk.center_rows(cbar, params)
    phat = np.lib.format.open_memmap(root / "server" / "Phat.npy", mode="w+", dtype=np.uint32,
                                     shape=(params.rows, params.n))
    chunk = 2048
    for lo in range(0, params.rows, chunk):
        hi = min(lo + chunk, params.rows)
        rows = np.arange(lo, hi, dtype=np.int64)
        prow = np.zeros((hi - lo, params.ell), dtype=np.int64)
        ctr = rows < params.H
        if ctr.any():
            prow[ctr] = pctr[rows[ctr]]
        if (~ctr).any():
            prow[~ctr, :params.d] = xbar[rows[~ctr] - params.H]
        phat[lo:hi] = emvp.encode_rows(prow, rows, dprime, msk, params, native)
    phat.flush()
    # spot check: unmasking reproduces [P | P D'] on boundary rows
    check = np.array(sorted({0, params.H - 1, params.H, params.H + 1, params.rows - 1}), dtype=np.int64)
    ref = np.zeros((len(check), params.ell), dtype=np.int64)
    for j, r in enumerate(check):
        ref[j] = pctr[r] if r < params.H else np.r_[xbar[r - params.H], 0]
    want = np.concatenate([(ref % P).astype(np.uint32), modmm(ref, dprime)], axis=1)
    got = (np.asarray(phat[check], dtype=np.int64) - emvp.mask_rows(msk, check, params, native)) % P
    if not np.array_equal(got, want):
        raise AssertionError("Phat spot check failed")
    del phat
    tick("matrix_encode_s", t0)

    # Public metadata, manifest, client state
    manifest = {"e": params.e, "scheme": "SCMV-PRF v1.1", "shape": [params.rows, params.n],
                "center_rows": params.H, "table_count": params.g * params.cells, "buf_bytes": len(buf),
                "files": {}}
    for name in SERVER_FILES:
        f = root / "server" / name
        manifest["files"][name] = {"bytes": f.stat().st_size, "sha256": sha256_file(f)}
    _write_json(root / "server" / "EDB_manifest.json", manifest)
    _write_json(root / "public" / "codebook_parameters.json", pp_cb)
    config = {"scheme": params.to_dict(), "pp_cb_sha256": cb.digest,
              "row_mapping": "center (u,j,r) -> (2u+j)*a + r; record i -> H + i",
              "formats": {"field": "little-endian uint32 in F_p", "ids": "little-endian uint32",
                          "rounding": "numpy.rint/ties-to-even", "permutation": permutation_name}}
    _write_json(root / "config.json", config)
    _write_json(root / "client" / "state.json", {"next_pool_id": 0})
    if cache_codebook:
        np.savez(root / "client" / "codebook.npz", quantized=cbar, e=params.e, pp_cb_sha256=cb.digest)
    if perm is not None:
        np.save(root / "public" / "permutation.npy", np.asarray(perm, dtype=np.int64))
    if audit:
        np.savez(root / "audit" / "private_codebook.npz", centers=cb.centers, quantized=cbar, sigma=cb.sigma)
        np.save(root / "audit" / "private_db_cells.npy", cells)
        np.save(root / "audit" / "db_quantized.npy", xbar)
        np.save(root / "audit" / "db.npy", db.astype(np.float32))
    report = {"timings_s": timing, "total_s": round(time.perf_counter() - t_all, 3),
              "code_sampling_attempts": attempts, "DC_transpose_nonzeros": orth_nonzeros,
              "kmeans_iterations": cb.iterations, "codebook_noise": params.codebook.noise,
              "codebook_seed": params.codebook.seed, "perturbation_sigma": cb.sigma.tolist(),
              "max_center_norm": max_center_norm, "center_score_bound": center_bound,
              "data_score_bound": params.data_score_bound, "centered_limit": P // 2,
              "no_wrap_margin": round((P // 2) / max(center_bound, params.data_score_bound), 2),
              "manifest": manifest}
    _write_json(root / "audit" / "offline_build.json", report)
    log(f"[build] done in {report['total_s']:.1f}s; EDB {sum(v['bytes'] for v in manifest['files'].values())/2**20:.1f} MiB")
    return Instance(root)


def edb_bytes(inst: Instance) -> int:
    return sum(v["bytes"] for v in json.loads((inst.server_dir() / "EDB_manifest.json").read_text())["files"].values())


def no_wrap_report(params: SchemeParams) -> dict:
    return {"data_bound": params.data_score_bound, "center_bound": params.center_score_bound(),
            "limit": P // 2, "margin": math.floor((P // 2) / params.center_score_bound())}
