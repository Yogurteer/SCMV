"""Evaluator: turn attacker predictions into metrics. Needs target truth (reads evaluator_only/).

One frozen public classifier is used everywhere for label recovery.  Image/vector metrics
are computed once per (group, method); only the class label differs between the strict
label source (attacker's own recognition) and the supplementary oracle-anchor-label source.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from skimage.metrics import structural_similarity

from instances import display_scale, load_instance, log, public_permutation, vector_to_image

K_NN = 5


class FrozenKNN:
    def __init__(self, images, labels, k=K_NN):
        x = np.asarray(images, dtype=np.float64).reshape(len(images), 784)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        self.X = x
        self.y = np.asarray(labels, dtype=np.int64)
        self.k = k

    def predict_images(self, imgs):
        x = np.asarray(imgs, dtype=np.float64).reshape(len(imgs), 784)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        S = x @ self.X.T
        out = np.empty(len(x), dtype=np.int64)
        for i in range(len(x)):
            idx = np.argpartition(-S[i], self.k)[:self.k]
            out[i] = np.bincount(self.y[idx], minlength=10).argmax()
        return out


def ssim_pair(a, b):
    return float(structural_similarity(a.astype(np.float64) / 255.0, b.astype(np.float64) / 255.0,
                                       data_range=1.0))


def vote(ids, w, labels):
    out = np.empty(len(ids), dtype=np.int64)
    for i in range(len(ids)):
        acc = np.zeros(10)
        for j, a in enumerate(ids[i]):
            if a >= 0:
                acc[int(labels[a])] += float(w[i, j])
        out[i] = int(acc.argmax())
    return out


def normalise(V):
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--trace", type=int, required=True)
    ap.add_argument("--anchor-set", required=True)
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--e1", default="")
    ap.add_argument("--rows-out", required=True)
    ap.add_argument("--metric-out", required=True)
    ap.add_argument("--grid-out", default="")
    ap.add_argument("--n-grid", type=int, default=16)
    args = ap.parse_args()

    inst = load_instance(args.instance)
    w = inst["w"]
    truth = np.load(w / "evaluator_only" / "truths.npz")
    targets, tv, ti, tl = truth["target_ids"], truth["vectors"], truth["images"], truth["labels"].astype(np.int64)
    top10 = truth["top10"]
    perm = public_permutation(inst)
    scale = display_scale(inst)
    ref_img = np.load(w / "attacker_inputs/public/reference_images.npy")
    ref_lab = np.load(w / "attacker_inputs/public/reference_labels.npy")
    clf = FrozenKNN(ref_img, ref_lab)
    ref_flat = np.asarray(ref_img, dtype=np.float64).reshape(len(ref_img), 784)
    ref_vec = normalise(ref_flat[:, perm])

    anch = np.load(w / "trusted" / "anchors" / f"{args.anchor_set}.npz")
    a_ids, a_vec, a_lab = anch["ids"], anch["vectors"], anch["true_labels"]
    rec = np.load(w / "attacker_out" / "labels" / f"{args.anchor_set}.npz")
    assert np.array_equal(rec["ids"], a_ids)
    rec_lab = rec["recognized_labels"]
    prior_cls = int(np.bincount(rec_lab, minlength=10).argmax())
    mean_vec = normalise(a_vec.mean(axis=0, keepdims=True))[0]

    pred = np.load(args.pred)
    P = {k: pred[k] for k in pred.files if k != "spec"}
    rows, metrics, grid = [], [], {}

    def add(group, method, vec, classes, coverage=None, fallback=None, extra=None):
        img = np.stack([vector_to_image(v, perm, scale) for v in vec])
        cos = np.sum(normalise(vec) * tv, axis=1)
        ss = np.array([ssim_pair(img[i], ti[i]) for i in range(len(img))])
        grid[f"{group}:{method}"] = img[: args.n_grid]
        for src, cls in classes.items():
            row = dict(instance=args.instance, trace=args.trace, anchor_set=args.anchor_set,
                       T=args.T, group=group, method=method, label_source=src,
                       n_targets=len(targets), acc=float(np.mean(cls == tl)),
                       macro_f1=float(f1_score(tl, cls, average="macro")),
                       cosine=float(cos.mean()), ssim=float(ss.mean()),
                       coverage=float(coverage) if coverage is not None else np.nan,
                       fallback_rate=float(fallback) if fallback is not None else np.nan)
            if extra:
                row.update(extra)
            metrics.append(row)
        for i in range(len(targets)):
            rows.append(dict(instance=args.instance, trace=args.trace, anchor_set=args.anchor_set,
                             T=args.T, group=group, method=method, target_id=int(targets[i]),
                             true_class=int(tl[i]),
                             pred_class_strict=int(classes["frozen_knn"][i]) if "frozen_knn" in classes
                             else int(list(classes.values())[0][i]),
                             cosine=float(cos[i]), ssim=float(ss[i])))

    # ---------- E1 -----------------------------------------------------------
    if args.e1:
        e1 = np.load(args.e1)
        t10 = e1["e1_top10"]
        hit = sum(len(set(t10[i].tolist()) & set(top10[i].tolist())) for i in range(len(targets)))
        cov = float(np.mean(e1["e1_evidence"] > 0))
        metrics.append(dict(instance=args.instance, trace=args.trace, anchor_set="-", T=args.T,
                            group="E1", method="leakage_only", label_source="-",
                            n_targets=len(targets), acc=np.nan, macro_f1=np.nan, cosine=np.nan,
                            ssim=np.nan, recall10=hit / (10.0 * len(targets)), coverage=cov,
                            fallback_rate=1 - cov))

    # ---------- anchor-based groups -----------------------------------------
    def anchor_group(key, group, method):
        ids, wts = P[f"{key}_anchor"], P[f"{key}_w"]
        fb = P.get(f"{key}_fallback", np.zeros(len(targets), dtype=bool))
        vec = normalise(np.einsum("ij,ijk->ik", wts, a_vec[ids]))
        if fb.any():
            vec[fb] = mean_vec
        cls_rec, cls_ora = vote(ids, wts, rec_lab), vote(ids, wts, a_lab)
        cls_rec[fb] = prior_cls
        cls_ora[fb] = prior_cls
        add(group, method, vec, {"frozen_knn": cls_rec, "oracle_anchor_label": cls_ora},
            coverage=float(np.mean(~fb)), fallback=float(np.mean(fb)))

    if "e2_anchor" in P:
        anchor_group("e2", "E2", "candidate_cooccurrence")
    if "e3_anchor" in P:
        anchor_group("e3", "E3", "opened_postings")
    if "e0_knn_anchor" in P:
        anchor_group("e0_knn", "E0", "ciphertext_knn")

    # ---------- dense-vector E0 variants ------------------------------------
    if "e0_mean" in P:
        v = normalise(np.repeat(P["e0_mean"][None, :], len(targets), axis=0))
        img = np.stack([vector_to_image(x, perm, scale) for x in v])
        add("E0", "anchor_mean_prior", v, {"frozen_knn": clf.predict_images(img)}, coverage=0.0, fallback=1.0)
    if "e0_ridge" in P:
        v = normalise(P["e0_ridge"])
        img = np.stack([vector_to_image(x, perm, scale) for x in v])
        add("E0", "ciphertext_ridge", v, {"frozen_knn": clf.predict_images(img)}, coverage=0.0,
            fallback=1.0, extra={"ridge_lambda_rel": float(P["e0_ridge_lambda_rel"])})

    # ---------- E4 -----------------------------------------------------------
    if "e4_public" in P:
        pid, fb = P["e4_public"], P["e4_fallback"]
        v = ref_vec[pid].copy()
        cls = P["e4_public_label"].astype(np.int64).copy()
        v[fb] = mean_vec
        cls[fb] = prior_cls
        add("E4", "public_corpus_match", v, {"public_label": cls},
            coverage=float(np.mean(~fb)), fallback=float(np.mean(fb)))

    Path(args.rows_out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.rows_out, index=False)
    pd.DataFrame(metrics).to_csv(args.metric_out, index=False)
    if args.grid_out:
        grid["targets"] = targets[: args.n_grid]
        grid["truth_images"] = ti[: args.n_grid]
        Path(args.grid_out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.grid_out, **grid)
    log(f"scored {args.instance} trace={args.trace} {args.anchor_set} T={args.T}: {len(metrics)} rows")


if __name__ == "__main__":
    main()
