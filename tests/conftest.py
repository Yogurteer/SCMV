"""Shared fixtures: a tiny instance (N=3000, d=64) built once per test session."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scmv import CodebookParams, SchemeParams  # noqa: E402
from scmv import native as native_mod  # noqa: E402
from scmv.edb import build_instance  # noqa: E402

SMALL = SchemeParams(N=3000, d=64, k=10, g=4, a=8, t=6, B=150, Delta=8192, b=13, e=1,
                     codebook=CodebookParams(seed="keyed", noise=0.1, max_iter=25))


def clustered(rng, centers, count, sigma=0.08):
    lab = rng.integers(0, len(centers), size=count)
    x = centers[lab] + sigma * rng.standard_normal((count, centers.shape[1]))
    return x, lab


@pytest.fixture(scope="session")
def data():
    rng = np.random.default_rng(7)
    centers = rng.standard_normal((40, SMALL.d))
    train, train_labels = clustered(rng, centers, 1500)
    db, db_labels = clustered(rng, centers, SMALL.N)
    queries, query_labels = clustered(rng, centers, 30)
    return {"train": train, "train_labels": train_labels, "db": db, "db_labels": db_labels,
            "queries": queries, "query_labels": query_labels}


@pytest.fixture(scope="session")
def native():
    return native_mod.load(threads=2)


@pytest.fixture(scope="session", params=["python", "native"])
def backend(request, native):
    if request.param == "native":
        if native is None:
            pytest.skip("native kernels not built (make native)")
        return native
    return None


@pytest.fixture(scope="session")
def instance(tmp_path_factory, data, native):
    root = tmp_path_factory.mktemp("inst") / "small"
    msk = bytes(range(32))
    return build_instance(root, SMALL, data["train"], data["db"], msk=msk, native=native,
                          verify_codebook=True, log=lambda *_: None)


def pytest_report_header(config):
    lib = native_mod.LIB_PATH
    state = "built" if lib.exists() and os.environ.get("SCMV_NO_NATIVE") != "1" else "NOT used"
    return f"scmv native kernels: {state} ({lib})"
