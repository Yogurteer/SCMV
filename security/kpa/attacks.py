"""KPA attacks. They read ONLY one bounded view (``views.py``) and never see target truth.

basic   P0  prior: mean anchor vector, most frequent anchor label
        E0  static ciphertext attacks (T=0 only): kNN on centred Phat rows; identity-grouped
            CV kernel Ridge regression Phat-row -> plaintext vector
        E2  candidate co-occurrence: cosine of candidate-incidence rows (unknown vs anchors)
        E3  number of segments where an unknown record shares an opened anonymous list with an anchor
        E3w E3 weighted by log((N+1)/(list size+1))
public  E4  per segment, anchor means of each observed anonymous list act as subspace
            representatives; the public corpus / anchor vector minimising the summed distance
            to the unknown record's representatives is returned
        E5  4 substitute codebooks trained on public data; anonymous lists are mapped to
            substitute cells through the anchors, then public vectors are matched (--e5)

For each method: estimated vector, anchor-derived label, top anchor, evidence and fallback flag.

    python -m security.kpa.attacks basic  --view V --out O/basic
    python -m security.kpa.attacks public --view V --basic-out O/basic --out O/public [--e5]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from .common import load_leakage, normalize


# ------------------------------------------------------------------ basic attacks
def outputs_from_scores(scores, anchor_ids, anchor_vec, anchor_y, prior):
    """Rows: unknown records; columns: anchors. Weighted mean of the top-10 anchors."""
    n, na = scores.shape
    k = min(10, na)
    if not na:
        return {"vector": np.tile(prior, (n, 1)), "label": np.full(n, -1), "top_anchor": np.full(n, -1),
                "evidence": np.zeros(n), "fallback": np.ones(n, dtype=np.uint8)}
    best = np.argmax(scores, axis=1)
    ev = scores[np.arange(n), best]
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    vals = np.maximum(np.take_along_axis(scores, idx, axis=1), 0)
    weights = vals / np.maximum(vals.sum(axis=1, keepdims=True), 1e-12)
    v = np.einsum("nk,nkd->nd", weights, anchor_vec[idx], optimize=True)
    fallback = ev <= 0
    v[fallback] = prior
    v = normalize(v)
    y = anchor_y[best].astype(np.int64)
    if len(anchor_y):
        labels, counts = np.unique(anchor_y, return_counts=True)
        y[fallback] = labels[np.argmax(counts)]
    top = anchor_ids[best].astype(np.int64)
    top[fallback] = -1
    return {"vector": v, "label": y, "top_anchor": top, "evidence": ev, "fallback": fallback.astype(np.uint8)}


def ridge_static(x, y, groups, x_test_loader, n_test):
    """Kernel Ridge (dual form) with identity-grouped 3-fold CV; validation rows never fitted."""
    from scipy.linalg import eigh
    from sklearn.model_selection import GroupKFold
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    candidates = [0.001, 0.01, 0.1, 1.0]
    losses = np.zeros(len(candidates))
    folds = 0
    if len(np.unique(groups)) >= 3:
        for tr, va in GroupKFold(n_splits=3).split(x, groups=groups):
            mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-8
            z, zv = (x[tr] - mu) / sd, (x[va] - mu) / sd
            ym = y[tr].mean(0)
            eig, U = eigh(z @ z.T, check_finite=False)
            uy = U.T @ (y[tr] - ym)
            cross = zv @ z.T
            for j, rel in enumerate(candidates):
                pred = cross @ (U @ (uy / (eig[:, None] + rel * len(tr)))) + ym
                losses[j] += np.mean((pred - y[va]) ** 2)
            folds += 1
    best = candidates[int(np.argmin(losses))] if folds else 0.1
    mu, sd = x.mean(0), x.std(0) + 1e-8
    z = (x - mu) / sd
    ym = y.mean(0)
    eig, U = eigh(z @ z.T, check_finite=False)
    dual = U @ ((U.T @ (y - ym)) / (eig[:, None] + best * len(x)))
    pred = np.empty((n_test, y.shape[1]), dtype=np.float32)
    for lo in range(0, n_test, 512):
        hi = min(n_test, lo + 512)
        test = (x_test_loader(lo, hi).astype(np.float64) - mu) / sd
        pred[lo:hi] = ((test @ z.T) @ dual + ym).astype(np.float32)
    return normalize(pred), best, losses / max(folds, 1), folds


def run_basic(view: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((view / "manifest.json").read_text())
    N, G, T, t = int(cfg["N"]), int(cfg["g"]), int(cfg["T"]), int(cfg["t"])
    a = np.load(view / "anchors/anchors.npz")
    aid, avec, ay = a["ids"].astype(np.int64), a["vectors"].astype(np.float32), a["labels"].astype(np.int64)
    unknown = np.load(view / "target_ids.npy").astype(np.int64)
    pub = np.load(view / "public/train_vectors.npy", mmap_mode="r")
    prior = normalize(avec.mean(axis=0) if len(aid) else np.asarray(pub).mean(axis=0))
    (out / "manifest.json").write_text(json.dumps({
        "N": N, "T": T, "rho": cfg["rho"], "anchors": len(aid), "unknown": len(unknown), "input_view": view.name,
        "methods": ["P0", "E0_knn", "E0_ridge", "E2", "E3", "E3w"]}, indent=2))
    result = {"record_ids": unknown, "prior": prior}
    if T:
        L, V, C = load_leakage(view, cfg.get("trace", "trace_301"), T, N, G, t)
    else:
        L = np.full((N, G), -1, dtype=np.int32)
        C = sparse.csr_matrix((N, 1), dtype=np.float32)
    np.save(out / "anonymous_labels.npy", L)
    sparse.save_npz(out / "candidate_incidence.npz", C)
    if len(aid):
        if T == 0:                                                       # E0: static ciphertext only
            phat = np.load(view / "encrypted/Phat.npy", mmap_mode="r")
            p, H = int(cfg["p"]), int(cfg["H"])

            def row(ids):
                x = np.asarray(phat[H + ids], dtype=np.float64)
                return np.where(x > p // 2, x - p, x).astype(np.float32)
            xa_raw = row(aid)
            xa = normalize(xa_raw)
            scores = np.zeros((len(unknown), len(aid)), dtype=np.float32)
            for lo in range(0, len(unknown), 512):
                hi = min(lo + 512, len(unknown))
                scores[lo:hi] = normalize(row(unknown[lo:hi])) @ xa.T
            for k, v in outputs_from_scores(np.maximum(scores, 0), aid, avec, ay, prior).items():
                result["e0_knn_" + k] = v
            rv, alpha, cv, folds = ridge_static(xa_raw, avec, ay, lambda lo, hi: row(unknown[lo:hi]), len(unknown))
            result.update(e0_ridge_vector=rv, e0_ridge_alpha_relative=np.array(alpha),
                          e0_ridge_cv_mse=np.asarray(cv), e0_ridge_cv_folds=np.array(folds))
        if T:
            e2 = (C[unknown] @ C[aid].T).toarray().astype(np.float32)        # E2
            norm = np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).reshape(-1))
            e2 /= np.maximum(norm[unknown, None] * norm[aid][None, :], 1e-12)
            for k, v in outputs_from_scores(e2, aid, avec, ay, prior).items():
                result["e2_" + k] = v
            del e2
            s3 = np.zeros((len(unknown), len(aid)), dtype=np.float32)          # E3 / E3w
            s3w = np.zeros_like(s3)
            for u in range(G):
                la, lu = L[aid, u], L[unknown, u]
                match = (lu[:, None] == la[None, :]) & (lu[:, None] >= 0) & (la[None, :] >= 0)
                s3 += match
                valid = L[:, u]
                uniq, counts = np.unique(valid[valid >= 0], return_counts=True)
                table = dict(zip(uniq.tolist(), counts.tolist()))
                weight = np.array([np.log((N + 1) / (table.get(int(x), N) + 1)) if x >= 0 else 0 for x in la],
                                  dtype=np.float32)
                s3w += match * weight[None, :]
            for prefix, S in (("e3", s3), ("e3w", s3w)):
                for k, v in outputs_from_scores(S, aid, avec, ay, prior).items():
                    result[prefix + "_" + k] = v
    np.savez_compressed(out / "predictions.npz", **result)
    print(json.dumps({"T": T, "rho": cfg["rho"], "unknown": len(unknown), "anchors": len(aid),
                      "outputs": sorted(result)}), flush=True)


# ----------------------------------------------------------------- public-corpus attacks
def proxy_cells(x, centers, g, h):
    """IMI cells of x under a substitute codebook centers [g, 2, a, h]."""
    a = centers.shape[2]
    out = np.empty((len(x), g), dtype=np.int32)
    for u in range(g):
        halves = []
        for side in range(2):
            z = x[:, (2 * u + side) * h:(2 * u + side + 1) * h]
            c = centers[u, side]
            d = (z * z).sum(1)[:, None] + (c * c).sum(1)[None, :] - 2 * z @ c.T
            halves.append(np.argmin(d, axis=1))
        out[:, u] = a * halves[0] + halves[1]
    return out


def proxy_mapping(proxy, obs, use, g, cells):
    maps = np.full((g, cells), -1, dtype=np.int32)
    for u in range(g):
        for cell in np.unique(proxy[use, u]):
            j = use[(proxy[use, u] == cell) & (obs[use, u] >= 0)]
            if len(j):
                labs, n = np.unique(obs[j, u], return_counts=True)
                maps[u, cell] = labs[np.argmax(n)]
    return maps


def run_public(view: Path, basic_out: Path, out: Path, e5: bool = False):
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((view / "manifest.json").read_text())
    g, h, a_ = int(cfg["g"]), int(cfg["h"]), int(cfg["a"])
    a = np.load(view / "anchors/anchors.npz")
    aid, av, ay = a["ids"].astype(np.int64), a["vectors"].astype(np.float32), a["labels"].astype(np.int64)
    unknown = np.load(view / "target_ids.npy").astype(np.int64)
    if not len(aid):
        (out / "not_applicable.txt").write_text("E4/E5 require known anchors")
        return
    L = np.load(basic_out / "anonymous_labels.npy")
    pub = np.load(view / "public/train_vectors.npy").astype(np.float32)
    ref = np.concatenate([pub, av])                    # reference rows: public corpus, then anchors
    prior = normalize(av.mean(0))
    N = len(L)
    result = {"record_ids": unknown}
    # E4
    centers, labsets = [], []
    for u in range(g):
        observed = L[aid, u]
        labs = np.unique(observed[observed >= 0])
        labsets.append(labs)
        if not len(labs):
            centers.append(None)
            continue
        lo = u * 2 * h
        z = av[:, lo:lo + 2 * h]
        mu = np.stack([z[observed == lab].mean(0) for lab in labs])
        rr = ref[:, lo:lo + 2 * h]
        centers.append(np.maximum((rr * rr).sum(1)[:, None] + (mu * mu).sum(1)[None, :] - 2 * rr @ mu.T, 0))
    best = np.full(len(unknown), -1, dtype=np.int32)
    evidence = np.zeros(len(unknown), dtype=np.int8)
    for lo in range(0, len(unknown), 256):
        hi = min(lo + 256, len(unknown))
        score = np.zeros((len(ref), hi - lo), dtype=np.float32)
        support = np.zeros(hi - lo, dtype=np.int8)
        for u in range(g):
            labs = labsets[u]
            if not len(labs):
                continue
            obs = L[unknown[lo:hi], u]
            j = np.searchsorted(labs, obs)
            valid = (obs >= 0) & (j < len(labs))
            valid &= labs[np.minimum(j, len(labs) - 1)] == obs
            if valid.any():
                score[:, valid] += centers[u][:, j[valid]]
                support[valid] += 1
        good = support > 0
        if good.any():
            best[lo:hi][good] = np.argmin(score[:, good], axis=0)
        evidence[lo:hi] = support
    v = np.tile(prior, (len(unknown), 1))
    valid = best >= 0
    v[valid] = ref[best[valid]]
    result.update(e4_vector=normalize(v), e4_candidate=best, e4_evidence=evidence,
                  e4_fallback=(~valid).astype(np.uint8))
    # E5
    if e5:
        Z = np.load(view / "public/proxy_codebooks.npz")["centers"].astype(np.float32)
        if Z.shape[1:] != (g, 2, a_, h):
            raise RuntimeError(f"proxy codebook shape {Z.shape} != (K,{g},2,{a_},{h})")
        anchor_cells = [proxy_cells(av, z, g, h) for z in Z]
        ids = np.unique(ay)
        val_ids = ids[::5]
        val = np.flatnonzero(np.isin(ay, val_ids))
        train = np.flatnonzero(~np.isin(ay, val_ids))
        quality = []
        for ac in anchor_cells:
            m = proxy_mapping(ac, L[aid], train, g, a_ * a_)
            correct = total = 0
            for u in range(g):
                actual, pred = L[aid[val], u], m[u, ac[val, u]]
                ok = (actual >= 0) & (pred >= 0)
                total += int(ok.sum())
                correct += int((actual[ok] == pred[ok]).sum())
            quality.append(correct / total if total else 0.0)
        which = int(np.argmax(quality))
        mp = proxy_mapping(anchor_cells[which], L[aid], np.arange(len(aid)), g, a_ * a_)
        rc = proxy_cells(ref, Z[which], g, h)
        pred = np.stack([mp[u, rc[:, u]] for u in range(g)], axis=1)
        score = np.zeros((len(unknown), len(ref)), dtype=np.float32)
        for u in range(g):
            obs = L[unknown, u]
            alllabs = L[:, u]
            labs, cnt = np.unique(alllabs[alllabs >= 0], return_counts=True)
            for lab, count in zip(labs, cnt):
                ti, ri = np.flatnonzero(obs == lab), np.flatnonzero(pred[:, u] == lab)
                if len(ti) and len(ri):
                    score[np.ix_(ti, ri)] += np.log((N + 1) / (count + 1))
        ix = np.argmax(score, axis=1)
        ev = score[np.arange(len(unknown)), ix]
        fallback = ev <= 0
        v = ref[ix].copy()
        v[fallback] = prior
        ix[fallback] = -1
        result.update(e5_vector=normalize(v), e5_candidate=ix.astype(np.int32), e5_evidence=ev,
                      e5_fallback=fallback.astype(np.uint8), e5_proxy=np.array(which),
                      e5_validation=np.array(quality))
    np.savez_compressed(out / "public_predictions.npz", **result)
    print("PUBLIC_ATTACK_COMPLETE", len(unknown), "E5", e5, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("basic")
    b.add_argument("--view", required=True)
    b.add_argument("--out", required=True)
    p = sub.add_parser("public")
    p.add_argument("--view", required=True)
    p.add_argument("--basic-out", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--e5", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "basic":
        run_basic(Path(args.view), Path(args.out))
    else:
        run_public(Path(args.view), Path(args.basic_out), Path(args.out), args.e5)


if __name__ == "__main__":
    main()
