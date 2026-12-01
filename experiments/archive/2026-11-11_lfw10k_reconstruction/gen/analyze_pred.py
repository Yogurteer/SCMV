"""Evaluator-side vector analysis: how much of the target identity does E3 actually recover?

For every arm (rho=1%, rho=10%) and for the no-leak control, report the cosine between the
512-D input used by Arc2Face and the true target embedding, plus whether the top-weighted
anchor belongs to the same LFW identity (identity recovery, not just cosine).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def cos(a, b):
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return np.sum(a * b, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    args = ap.parse_args()
    w = Path(args.work)

    truth = np.load(w / "evaluator_only/truths.npz", allow_pickle=True)
    targets = truth["target_ids"].astype(np.int64)
    p_true = truth["vectors"].astype(np.float64)
    t_lab = truth["labels"].astype(np.int64)
    anchors = np.load(w / "trusted/anchors/rho0.01_draw0.npz")
    a_lab = anchors["true_labels"].astype(np.int64)
    aid = anchors["ids"].astype(np.int64)

    gen = json.loads((w / "generate/generation_audit.json").read_text()) \
        if (w / "generate/generation_audit.json").exists() else {}
    nl_ids = np.array(gen.get("no_leak_anchor_ids", []), dtype=np.int64)
    nl_cos = None
    if nl_ids.size == len(targets):
        nl_vec = anchors["vectors"][np.searchsorted(aid, nl_ids)]
        nl_cos = cos(nl_vec, p_true)

    arms = [("e3_rho1", w / "attack_out/pred_e3.npz"),
            ("e3_rho10", w / "attack_out/T50_rho0.1_draw0/pred_e3.npz")]
    rows = []
    summary = {"n_targets": int(len(targets)),
               "oracle_cosine": 1.0,
               "no_leak_cosine_mean": float(nl_cos.mean()) if nl_cos is not None else None,
               "no_leak_same_identity": int(np.sum(a_lab[np.searchsorted(aid, nl_ids)] == t_lab)) if nl_ids.size else None}
    for name, path in arms:
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=True)
        ph = z["p_hat"].astype(np.float64)
        ev = z["evidence"].astype(np.float32)
        fb = z["fallback"].astype(np.uint8)
        c = cos(ph, p_true)
        top1 = z["anchor_ids"][:, 0]
        top1_lab = a_lab[np.searchsorted(aid, top1)]
        same = (top1_lab == t_lab) & (fb == 0)
        # cosine of the single strongest anchor (ignoring the zero-weight blend)
        a_vec = anchors["vectors"][np.searchsorted(aid, top1)]
        c_top = cos(a_vec, p_true)
        summary[name] = {
            "p_hat_cosine_mean": float(c.mean()),
            "p_hat_cosine_median": float(np.median(c)),
            "p_hat_cosine_max": float(c.max()),
            "top1_anchor_cosine_mean": float(c_top.mean()),
            "same_identity_top1_rate": float(same.mean()),
            "coverage_with_relation": float(1.0 - fb.mean()),
            "targets_with_cos_gt_0.3": int((c > 0.3).sum()),
            "by_relation_count": {
                str(k): {"n": int((ev.astype(int) == k).sum()),
                         "cos_mean": float(c[ev.astype(int) == k].mean()) if (ev.astype(int) == k).any() else None,
                         "cos_max": float(c[ev.astype(int) == k].max()) if (ev.astype(int) == k).any() else None}
                for k in sorted(set(ev.astype(int).tolist())) if k > 0},
        }
        for i, t in enumerate(targets):
            rows.append({"arm": name, "target_id": int(t), "fallback": int(fb[i]),
                         "relations": float(ev[i]), "p_hat_cosine": float(c[i]),
                         "top1_anchor_id": int(top1[i]), "top1_cosine": float(c_top[i]),
                         "same_identity_top1": int(same[i])})

    out = w / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vector_identity_analysis.json").write_text(json.dumps(summary, indent=2))
    with open(out / "vector_identity_analysis.csv", "w") as f:
        keys = ["arm", "target_id", "fallback", "relations", "p_hat_cosine", "top1_anchor_id",
                "top1_cosine", "same_identity_top1"]
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
