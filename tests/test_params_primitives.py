import math
from pathlib import Path

import numpy as np
import pytest

from scmv import P, SchemeParams, load_config
from scmv.primitives import Stream, centered, kdf, modmm, mv_py

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name,n,s,b", [("text_100k_d768", 1558, 38, 41),
                                        ("mnist_100k_d784", 1599, 39, 41),
                                        ("face_celeba_20k_d512", 1120, 20, 56)])
def test_config_derivations(name, n, s, b):
    params, _ = load_config(CONFIGS / f"{name}.json")
    assert (params.n, params.n_blocks, params.b) == (n, s, b)
    assert params.H == 2 * params.g * params.a == 800
    assert params.n - params.kappa - params.ell >= math.ceil(128 / math.log2(P))
    assert params.center_score_bound() < P // 2


def test_validation_rejects_bad_parameters():
    with pytest.raises(ValueError):
        SchemeParams(N=100, d=10, g=4).validate()             # 2g does not divide d
    with pytest.raises(ValueError):
        SchemeParams(N=100, d=64, g=4, a=8, B=500).validate()  # B > N
    with pytest.raises(ValueError):
        SchemeParams(N=1000, d=64, g=4, a=8, B=100, Delta=40000).validate()


def test_stream_is_deterministic_and_in_range():
    key = kdf(b"k" * 32, "test")
    a = Stream(key).field(10000)
    b = Stream(key).field(10000)
    assert np.array_equal(a, b) and a.max() < P
    assert np.all(Stream(key).field(500, nonzero=True) > 0)
    perm = Stream(key).permutation(1000)
    assert sorted(perm.tolist()) == list(range(1000))
    z = Stream(key).normal(20000)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05


def test_kdf_binds_version():
    assert kdf(b"k" * 32, "mask", e=1) != kdf(b"k" * 32, "mask", e=2)


def test_modmm_and_mv_exact():
    rng = np.random.default_rng(1)
    a = rng.integers(-2 ** 26, 2 ** 26, size=(7, 33))
    b = rng.integers(0, P, size=(33, 5), dtype=np.int64).astype(np.uint32)
    want = np.array([[sum(int(a[i, k]) * int(b[k, j]) for k in range(33)) % P for j in range(5)] for i in range(7)])
    assert np.array_equal(modmm(a, b), want)
    m = rng.integers(0, P, size=(6, 40), dtype=np.int64).astype(np.uint32)
    v = rng.integers(0, P, size=40, dtype=np.int64).astype(np.uint32)
    want = [sum(int(x) * int(y) for x, y in zip(row, v)) % P for row in m]
    assert mv_py(m, v).tolist() == want
    assert centered(np.array([0, 1, P - 1, P // 2, P // 2 + 1])).tolist() == [0, 1, -1, P // 2, -(P // 2)]
