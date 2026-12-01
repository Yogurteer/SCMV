"""Audit / isolation tests required by the v2 spec (section 8.1).

1. group disjointness        : anchors share no source image and no ID with targets
2. no target truth           : attacker_inputs contains only whitelisted fields
3. runtime isolation         : a negative test inside the sandbox must be denied
4. prefix monotonicity       : leakage grows monotonically with T
5. real server equivalence   : replaying the recorded client tokens through Tab/buf
                               reproduces the recorded opened lists / votes / candidates
"""
import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from instances import load_instance, log, write_json

SRC = Path(__file__).resolve().parent
PY = sys.executable


def test_group_disjointness(inst):
    w = inst["w"]
    truth = np.load(w / "evaluator_only" / "truths.npz")
    tgt = set(truth["target_ids"].tolist())
    tsrc = set(truth["source_train_id"].tolist())
    bad = []
    for f in sorted((w / "trusted" / "anchors").glob("*.npz")):
        z = np.load(f)
        o1 = len(tgt & set(z["ids"].tolist()))
        o2 = len(tsrc & set(z["source_train_id"].tolist()))
        if o1 or o2:
            bad.append({"anchor": f.name, "id_overlap": o1, "source_overlap": o2})
    return {"passed": not bad, "violations": bad, "n_anchor_sets": len(list((w / "trusted" / "anchors").glob("*.npz")))}


def test_no_target_truth(inst):
    ai = inst["w"] / "attacker_inputs"
    allowed = {"ids", "vectors", "labels", "positions", "byte_lengths", "opened_ids",
               "vote_idx", "vote_val", "candidate_ids", "target_ids"}
    bad = []
    for p in ai.rglob("*.npz"):
        keys = set(np.load(p).files)
        if not keys <= allowed:
            bad.append({"file": str(p.relative_to(ai)), "unexpected": sorted(keys - allowed)})
    truth = np.load(inst["w"] / "evaluator_only" / "truths.npz")
    tgt_export = np.load(ai / "target_ids.npy")
    if not np.array_equal(np.sort(tgt_export), np.sort(truth["target_ids"])):
        bad.append({"file": "target_ids.npy", "issue": "does not match the fixed target list"})
    # anchor files must not carry labels
    for p in (ai / "anchors").glob("*.npz"):
        if "true_labels" in np.load(p).files:
            bad.append({"file": str(p), "unexpected": "true_labels"})
    return {"passed": not bad, "violations": bad}


def test_runtime_isolation(inst):
    w = inst["w"]
    probe = w / "logs" / "_negative_probe.py"
    probe.write_text(
        "import sys\n"
        "targets = sys.argv[1:]\n"
        "for t in targets:\n"
        "    try:\n"
        "        open(t, 'rb').read(8)\n"
        "        print('LEAK', t)\n"
        "    except PermissionError:\n"
        "        print('DENIED', t)\n"
    )
    forbidden = [str(w / "evaluator_only" / "truths.npz"),
                 str(next((w / "trusted" / "anchors").glob("*.npz"))),
                 str(inst["root"] / "audit" / "private_codebook.npz"),
                 str(inst["root"] / "client" / "master.key")]
    logf = w / "logs" / "sandbox_negative_test.json"
    cmd = [PY, str(SRC / "sandbox_runner.py"),
           "--allow", str(w / "attacker_inputs"), "--allow", str(w / "logs"),
           "--deny", str(w / "trusted"), "--deny", str(w / "evaluator_only"),
           "--deny", str(inst["root"] / "audit"), "--deny", str(inst["root"] / "client"),
           "--log", str(logf), "--script", str(probe), "--"] + forbidden
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(SRC))
    out = p.stdout
    denied = out.count("DENIED")
    leaked = out.count("LEAK")
    return {"passed": leaked == 0 and denied == len(forbidden),
            "denied": denied, "leaked": leaked, "expected": len(forbidden),
            "stdout": out.strip().splitlines()[-6:]}


def test_prefix_monotonicity(inst):
    w = inst["w"]
    bad = []
    for tdir in sorted((w / "trusted" / "traces").glob("trace_*")):
        seen = set()
        prev = -1
        rel_prev = -1.0
        N, G = inst["N"], inst["G"]
        L = np.full((N, G), -1, dtype=np.int32)
        lmap = {}
        for qi, f in enumerate(sorted(tdir.glob("leak_q*.npz"))):
            z = np.load(f)
            cnts = (z["byte_lengths"].astype(np.int64) // 4)
            seg = np.repeat(np.arange(len(z["labels"])), cnts)
            lids = np.empty(len(z["labels"]), dtype=np.int32)
            for j in range(len(z["labels"])):
                b = z["labels"][j].tobytes()
                v = lmap.get(b)
                if v is None:
                    v = len(lmap)
                    lmap[b] = v
                lids[j] = v
            L[z["opened_ids"], seg // inst["T_BUDGET"]] = lids[seg]
            if qi + 1 in inst["T_grid"] and qi + 1 > 0:
                cur = int((L >= 0).sum())
                if cur < prev:
                    bad.append({"trace": tdir.name, "T": qi + 1, "issue": "relations decreased"})
                prev = cur
    return {"passed": not bad, "violations": bad}


def test_server_equivalence(inst, max_checks=60):
    w, root = inst["w"], inst["root"]
    sys.path.insert(0, str(root / "src"))
    from common import choose_candidates, label, pad, xor
    tables = np.load(root / "server/Tab.npz")
    tab = {a.tobytes(): b.tobytes() for a, b in zip(tables["labels"], tables["encrypted_headers"])}
    buf = (root / "server/buf.bin").read_bytes()
    checked, bad = 0, []
    for tdir in sorted((w / "trusted" / "traces").glob("trace_*")):
        files = sorted(tdir.glob("leak_q*.npz"))
        step = max(1, len(files) // max_checks)
        for qi in range(0, len(files), step):
            z = np.load(files[qi])
            toks = np.load(tdir / f"tokens_q{qi:04d}.npy")
            labels, opened, votes = [], [], np.zeros(inst["N"], dtype=np.uint16)
            for u in range(inst["G"]):
                for t in toks[u]:
                    tok = t.tobytes()
                    lab = label(tok)
                    pos, size = struct.unpack("<QQ", xor(tab[lab], pad(tok, 16, b"header")))
                    ids = np.frombuffer(xor(buf[pos:pos + size], pad(tok, size, b"body")), dtype="<u4")
                    labels.append(np.frombuffer(lab, dtype=np.uint8))
                    opened.append(ids)
                    votes[ids] += 1
            ok_lab = np.array_equal(np.array(labels), z["labels"])
            ok_ids = np.array_equal(np.concatenate(opened).astype(np.uint32), z["opened_ids"])
            vi = np.flatnonzero(votes)
            ok_votes = np.array_equal(vi.astype(np.uint32), z["vote_idx"]) and \
                np.array_equal(votes[vi].astype(np.uint8), z["vote_val"])
            ok_cand = np.array_equal(choose_candidates(votes), z["candidate_ids"])
            checked += 1
            if not (ok_lab and ok_ids and ok_votes and ok_cand):
                bad.append({"trace": tdir.name, "query": qi})
    return {"passed": not bad, "checked_queries": checked, "mismatches": bad,
            "note": "tokens are replayed through Tab/buf exactly as the server does"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    args = ap.parse_args()
    inst = load_instance(args.instance)
    res = {
        "instance": args.instance,
        "group_disjointness": test_group_disjointness(inst),
        "no_target_truth_in_attacker_inputs": test_no_target_truth(inst),
        "runtime_isolation_negative_test": test_runtime_isolation(inst),
        "prefix_monotonicity": test_prefix_monotonicity(inst),
        "real_server_equivalence": test_server_equivalence(inst),
    }
    res["all_passed"] = all(v.get("passed", False) for k, v in res.items() if isinstance(v, dict))
    write_json(inst["w"] / "results" / "audit_verification.json", res)
    log(json.dumps({k: (v.get("passed") if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
