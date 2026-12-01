"""End-to-end smoke test of the KPA pipeline on the tiny instance (setup -> trace -> views -> attacks -> metrics)."""
import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

from scmv import codebook as cbk  # noqa: E402
from security.kpa import attacks, metrics, setup, trace, views  # noqa: E402


def test_kpa_pipeline_runs(instance, data, tmp_path):
    w = tmp_path / "work"
    prov = tmp_path / "records.npz"
    np.savez(prov, label=data["db_labels"])
    setup.main(["--work", str(w), "--instance", str(instance.root), "--provenance", str(prov),
                "--rhos", "0,0.01,0.05"])
    (w / "public").mkdir()
    np.save(w / "public" / "train_vectors.npy", cbk.prepare_vectors(data["train"]))
    np.save(w / "public" / "train_labels.npy", data["train_labels"])
    q = tmp_path / "queries.npz"
    np.savez(q, x=data["queries"], y=data["query_labels"])
    trace.main(["--work", str(w), "--instance", str(instance.root), "--queries", str(q), "--seed", "301",
                "--n-queries", "10", "--variant", "two-round", "--threads", "2"])
    names = {}
    for rho, T in (("0", 0), ("0.01", 0), ("0.01", 10), ("0", 10)):
        view = views.export(w, instance.root, rho, T)
        out = w / "attacks" / view.name
        attacks.run_basic(view, out / "basic")
        if float(rho) > 0 and T > 0:
            attacks.run_public(view, out / "basic", out / "public")
        rows = metrics.identity(w, view, out / "basic", out / "public", w / "metrics" / view.name)
        assert rows and all(np.isfinite(r["mean_cosine"]) for r in rows)
        names[(rho, T)] = {r["method"] for r in rows}
    assert {"P0", "e0_knn", "e0_ridge"} <= names[("0.01", 0)]
    assert {"P0", "e2", "e3", "e3w", "e4"} <= names[("0.01", 10)]
    cov = metrics.coverage(w, [0, 10], w / "results" / "coverage.csv")
    assert cov[1]["opened_any_record_fraction"] > 0
    ret = metrics.retrieval(w, instance.root, q, 301, w / "results" / "retrieval.json")
    assert ret["same_parameter_plaintext_candidate_matches"] == 10
