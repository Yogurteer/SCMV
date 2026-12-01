"""Native kernels must be bit-identical to the pure-Python reference."""
import numpy as np
import pytest

from conftest import SMALL
from scmv import emvp, index
from scmv.primitives import Stream, mv_py

MSK = bytes(range(32))


@pytest.fixture
def nat(native):
    if native is None:
        pytest.skip("native kernels not built (make native)")
    return native


def test_masks_partition_query(nat):
    rows = np.array([0, 1, SMALL.H - 1, SMALL.H, SMALL.rows - 1], dtype=np.int64)
    assert np.array_equal(emvp.mask_rows(MSK, rows, SMALL, nat), emvp.mask_rows(MSK, rows, SMALL, None))
    q = Stream(b"q" * 32).field(SMALL.n)
    assert np.array_equal(emvp.mask_dot(MSK, rows, q, SMALL, nat), emvp.mask_dot(MSK, rows, q, SMALL, None))
    for seed in (bytes(32), b"\xff" * 32, b"abc".ljust(32, b"\0")):
        assert np.array_equal(emvp.partition(seed, SMALL, nat), emvp.partition(seed, SMALL, None))
    dp, w, _ = emvp.sample_codes(MSK, SMALL, None)
    _, c = emvp.precompute_pair(MSK, dp, w, 5, SMALL, None)
    _, c2 = emvp.precompute_pair(MSK, dp, w, 5, SMALL, nat)
    assert np.array_equal(c, c2)
    qbar = np.random.default_rng(0).integers(-8000, 8000, SMALL.d).astype(np.int16)
    alpha = emvp.alphas(MSK, "00" * 16, SMALL)
    blocks = emvp.partition(bytes(32), SMALL, None)
    a = emvp.assemble(qbar, c, alpha, blocks, SMALL, nat)
    b = emvp.assemble(qbar, c, alpha, blocks, SMALL, None)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_linear_algebra_and_decode(nat):
    s = Stream(b"m" * 32)
    a = s.field((9, SMALL.n))
    v = s.field(SMALL.n)
    assert np.array_equal(nat.mv(a, v), mv_py(a, v))
    blocks = emvp.partition(bytes(32), SMALL, None)
    ids = np.array([0, 3, 8])
    assert np.array_equal(emvp.evaluate(a, ids, blocks, v, nat), emvp.evaluate(a, ids, blocks, v, None))
    y, rho, alpha = s.field((7, SMALL.n_blocks)), s.field(7), emvp.alphas(MSK, "11" * 16, SMALL)
    assert np.array_equal(emvp.decode(y, rho, alpha, nat), emvp.decode(y, rho, alpha, None))
    assert nat.rank(s.field((20, 30))) == 20


def test_center_rho_identity(nat):
    """<R_i,(qbar,1,0..)+c> computed from prepared heads equals full row-selective rho."""
    dp, w, _ = emvp.sample_codes(MSK, SMALL, None)
    _, c = emvp.precompute_pair(MSK, dp, w, 9, SMALL, None)
    qbar = np.random.default_rng(1).integers(-8000, 8000, SMALL.d).astype(np.int16)
    blocks = emvp.partition(bytes(32), SMALL, None)
    qt, _ = emvp.assemble(qbar, c, emvp.alphas(MSK, "22" * 16, SMALL), blocks, SMALL, None)
    rows = np.arange(SMALL.H, dtype=np.int64)
    full = emvp.mask_rows(MSK, rows, SMALL, nat)
    head, rc = np.ascontiguousarray(full[:, :SMALL.ell]), nat.mv(full, c)
    assert np.array_equal(nat.center_rho(head, qbar, rc), emvp.mask_dot(MSK, rows, qt, SMALL, None))


def test_index_search_matches_python(instance, nat):
    _, labels, headers, buf = instance.load_edb()
    handle = nat.index_create(labels, headers, buf)
    reader = index.IndexReader(labels, headers, buf)
    tk = index.token_key(instance.master_key(), SMALL)
    rng = np.random.default_rng(2)
    tokens = np.empty((SMALL.g, SMALL.t, 32), dtype=np.uint8)
    votes = np.zeros(SMALL.N, dtype=np.uint16)
    for u in range(SMALL.g):
        for j, c in enumerate(rng.choice(SMALL.cells, SMALL.t, replace=False)):
            tok = index.token(tk, SMALL.e, u, int(c))
            tokens[u, j] = np.frombuffer(tok, dtype=np.uint8)
            votes[reader.open(tok)[3]] += 1
    ids, nv, postings = nat.index_search(handle, tokens, SMALL.g, SMALL.N, SMALL.B)
    assert np.array_equal(nv, votes) and postings == int(votes.sum())
    assert np.array_equal(ids, index.choose_candidates(votes, SMALL.B))
    bad = tokens.copy()
    bad[0, 0] ^= 1
    with pytest.raises(ValueError):
        nat.index_search(handle, bad, SMALL.g, SMALL.N, SMALL.B)
    nat.index_free(handle)
