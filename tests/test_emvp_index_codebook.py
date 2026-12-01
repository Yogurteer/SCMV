import numpy as np
import pytest

from conftest import SMALL
from scmv import P, CodebookParams
from scmv import codebook as cbk
from scmv import emvp, index
from scmv.primitives import modmm

MSK = bytes(range(32))


def test_dual_code_orthogonality(backend):
    dp, w, _ = emvp.sample_codes(MSK, SMALL, backend)
    C, D = emvp.full_codes(dp, w, SMALL)
    assert C.shape == (SMALL.kappa, SMALL.n) and D.shape == (SMALL.ell, SMALL.n)
    assert not np.any(modmm(D.astype(np.int64), C.T))
    _, c = emvp.precompute_pair(MSK, dp, w, 3, SMALL, backend)
    assert not np.any(modmm(D.astype(np.int64), c[:, None].astype(np.uint32)))   # D c = 0 -> D qtilde = v_q


def test_encrypted_inner_products_are_exact(backend):
    """sum_j alpha_j^-1 Y_rj - rho_r = <P_r, (qbar,1)> for centre-like and data rows."""
    rng = np.random.default_rng(3)
    dp, w, _ = emvp.sample_codes(MSK, SMALL, backend)
    rows = np.array([0, 5, SMALL.H, SMALL.H + 17], dtype=np.int64)
    plain = rng.integers(-8300, 8300, size=(len(rows), SMALL.ell))
    plain[:, -1] = rng.integers(-2 ** 26, 0, size=len(rows))
    phat = np.zeros((SMALL.rows, SMALL.n), dtype=np.uint32)
    phat[rows] = emvp.encode_rows(plain, rows, dp, MSK, SMALL, backend)
    qbar = rng.integers(-8200, 8200, size=SMALL.d).astype(np.int16)
    _, c = emvp.precompute_pair(MSK, dp, w, 11, SMALL, backend)
    alpha = emvp.alphas(MSK, "ab" * 16, SMALL)
    blocks = emvp.partition(b"\x07" * 32, SMALL, backend)
    qt, qh = emvp.assemble(qbar, c, alpha, blocks, SMALL, backend)
    y = emvp.evaluate(phat, rows, blocks, qh, backend)
    got = emvp.decode(y, emvp.mask_dot(MSK, rows, qt, SMALL, backend), alpha, backend)
    want = plain @ np.r_[qbar.astype(np.int64), 1]
    assert np.array_equal(got, want)
    # row-selective rho equals the corresponding entries of the full-column product
    full = emvp.mask_rows(MSK, np.arange(SMALL.H + 20), SMALL, backend)
    from scmv.primitives import mv_py
    assert np.array_equal(mv_py(full, qt)[rows], emvp.mask_dot(MSK, rows, qt, SMALL, backend))


def test_partition_is_a_partition(backend):
    blocks = emvp.partition(bytes(32), SMALL, backend)
    assert blocks.shape == (SMALL.n_blocks, SMALL.b)
    assert sorted(blocks.ravel().tolist()) == list(range(SMALL.n))


def test_codebook_determinism_and_variants(data):
    train = cbk.prepare_vectors(data["train"])
    pp = cbk.default_pp_cb(SMALL, train)
    a = cbk.generate_codebook(train, SMALL, MSK, pp)
    b = cbk.generate_codebook(train, SMALL, MSK, pp)
    assert np.array_equal(a.centers, b.centers)                         # deterministic recovery
    other = cbk.generate_codebook(train, SMALL, bytes(32), pp)
    assert not np.array_equal(a.quantized, other.quantized)             # depends on msk
    plain_params = SMALL.with_(codebook=CodebookParams(seed="keyed", noise=0.0, max_iter=25))
    pp0 = cbk.default_pp_cb(plain_params, train)
    base = cbk.generate_codebook(train, plain_params, MSK, pp0)
    assert np.all(base.sigma == 0)
    pub = SMALL.with_(codebook=CodebookParams(seed="public", noise=0.0, max_iter=25))
    ppp = cbk.default_pp_cb(pub, train)
    assert np.array_equal(cbk.generate_codebook(train, pub, MSK, ppp).centers,
                          cbk.generate_codebook(train, pub, bytes(32), ppp).centers)   # public: no msk
    # perturbation size is about lambda * sigma per coordinate
    assert np.all(a.sigma > 0)


def test_probe_paths_agree(data, backend):
    train = cbk.prepare_vectors(data["train"])
    cb = cbk.generate_codebook(train, SMALL, MSK, cbk.default_pp_cb(SMALL, train))
    q = cbk.quantize(cbk.prepare_vectors(data["queries"][:5]), SMALL.Delta)
    rows = cbk.center_rows(cb.quantized, SMALL)
    for qb in q:
        gamma = rows @ np.r_[qb.astype(np.int64), 1]
        via_gamma = cbk.center_distances_from_gamma(qb, gamma, SMALL)
        local = cbk.plain_center_distances(qb, cb.quantized, SMALL)
        assert np.array_equal(via_gamma, local)
        want = cbk.probes_from_distances(local, SMALL)
        if backend is not None:
            assert np.array_equal(backend.probes(qb, gamma, SMALL.g, SMALL.h, SMALL.a, SMALL.t), want)


def test_index_opens_exact_lists(instance):
    cells = instance.audit("private_db_cells.npy")
    _, labels, headers, buf = instance.load_edb()
    reader = index.IndexReader(labels, headers, buf)
    tk = index.token_key(instance.master_key(), SMALL)
    total = 0
    for u in range(SMALL.g):
        for c in range(SMALL.cells):
            _, _, size, ids = reader.open(index.token(tk, SMALL.e, u, c))
            assert np.array_equal(ids, np.flatnonzero(cells[:, u] == c))
            total += size
    assert total == len(buf) == 4 * SMALL.N * SMALL.g
    with pytest.raises(ValueError):
        reader.open(bytes(32))


def test_no_wrap_margin_recorded(instance):
    import json
    rep = json.loads((instance.root / "audit" / "offline_build.json").read_text())
    assert rep["DC_transpose_nonzeros"] == 0
    assert rep["center_score_bound"] < P // 2 and rep["no_wrap_margin"] > 1
