import json
import threading

import numpy as np
import pytest

from conftest import SMALL
from scmv import codebook as cbk
from scmv.client import ONE_ROUND, TWO_ROUND, Client, LocalTransport, TcpTransport
from scmv.reference import SameFlow, exact_topk, recall_at_k
from scmv.server import Server, serve_forever


def _queries(data):
    return cbk.quantize(cbk.prepare_vectors(data["queries"]), SMALL.Delta)


@pytest.mark.parametrize("variant", [TWO_ROUND, ONE_ROUND])
def test_encrypted_search_equals_plaintext_same_flow(instance, data, backend, variant):
    server = Server(instance, backend)
    client = Client(instance, variant, backend)
    ref = SameFlow(instance)
    qbar = _queries(data)[:12]
    client.reserve(len(qbar), "test")
    found = []
    for qb in qbar:
        r = client.search(LocalTransport(server), qb)
        want = ref.search(qb)
        assert np.array_equal(r.center_distances, want["center_distances"])
        assert np.array_equal(r.probes, want["probes"])
        assert np.array_equal(r.candidate_ids, want["candidate_ids"])
        assert np.array_equal(r.candidate_scores, want["candidate_scores"])   # exact quantised inner products
        assert np.array_equal(r.topk, want["topk"])
        found.append(r.topk)
    server.close()
    truth = exact_topk(np.load(instance.root / "audit" / "db.npy"), cbk.prepare_vectors(data["queries"][:12]), SMALL.k)
    assert recall_at_k(np.array(found), truth).mean() > 0.5


def test_two_round_and_one_round_agree(instance, data, backend):
    server = Server(instance, backend)
    two, one = Client(instance, TWO_ROUND, backend), Client(instance, ONE_ROUND, backend)
    for qb in _queries(data)[:4]:
        a, b = two.search(LocalTransport(server), qb), one.search(LocalTransport(server), qb)
        assert np.array_equal(a.topk, b.topk) and np.array_equal(a.candidate_scores, b.candidate_scores)
        assert a.down_bytes > b.down_bytes                       # two-round downloads the H center rows
    server.close()


def test_server_view_and_pool_ledger(instance, data, tmp_path):
    server = Server(instance, None, view_dir=tmp_path / "view")
    client = Client(instance, TWO_ROUND, None)
    qbar = _queries(data)[:3]
    client.reserve(3, "view test")
    used = [client._pool[i] for i in range(3)]
    for qb in qbar:
        client.search(LocalTransport(server), qb)
    z = np.load(tmp_path / "view" / "leak_q0002.npz")
    assert z["labels"].shape == (SMALL.g * SMALL.t, 32)
    assert int(z["byte_lengths"].sum()) // 4 == len(z["opened_ids"])
    assert len(z["candidate_ids"]) <= SMALL.B
    # pool ids are never reused across clients of the same instance
    other = Client(instance, TWO_ROUND, None)
    other.reserve(2, "second client")
    assert not set(other._pool) & set(used)
    ledger = (instance.root / "client" / "consumed_pairs.jsonl").read_text().strip().splitlines()
    assert all("reserved" in json.loads(x) for x in ledger)


def test_server_rejects_malformed_requests(instance):
    server = Server(instance, None)
    with pytest.raises(ValueError):
        server.round1(b"x" * 16, SMALL.e + 1, bytes(32), np.zeros(SMALL.n, dtype=np.uint32))
    tokens = np.zeros((SMALL.g, SMALL.t, 32), dtype=np.uint8)
    with pytest.raises(ValueError):                                # duplicate tokens in a segment
        server.one_round(b"y" * 16, SMALL.e, bytes(32), np.zeros(SMALL.n, dtype=np.uint32), tokens)


def test_tcp_transport(instance, data, backend, tmp_path):
    server = Server(instance, backend)
    ready = tmp_path / "ready.json"
    th = threading.Thread(target=serve_forever, args=(server, "127.0.0.1", 0, ready), daemon=True)
    th.start()
    for _ in range(200):
        if ready.exists():
            break
        threading.Event().wait(0.02)
    port = json.loads(ready.read_text())["port"]
    tr = TcpTransport("127.0.0.1", port)
    client = Client(instance, TWO_ROUND, backend)
    ref = SameFlow(instance)
    for qb in _queries(data)[:3]:
        assert np.array_equal(client.search(tr, qb).topk, ref.search(qb)["topk"])
    tr.close()
    th.join(timeout=10)
    server.close()
