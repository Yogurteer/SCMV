"""Attacker process (runs inside the sandbox). Reads ONLY attacker_inputs/.

Implements E1 (no anchors), E2 (candidates only), E3 (opened postings), E4 (public corpus)
and E0 (static ciphertext KPA). The attacker never sees target truth, anchor labels,
query plaintext or any private index structure.

One process handles one (trace, T) and loops over the requested anchor sets, so the
leakage prefix is parsed once; each anchor set still gets its own output file.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse


def load_leakage(inputs, trace, T, N, G, TB):
    L = np.full((N, G), -1, dtype=np.int32)
    lmap, vr, vc, vv, cr, cc = {}, [], [], [], [], []
    tdir = inputs / "traces" / trace
    for qi in range(T):
        z = np.load(tdir / f"leak_q{qi:04d}.npz")
        labs = z["labels"]
        cnts = (z["byte_lengths"].astype(np.int64) // 4)
        seg = np.repeat(np.arange(labs.shape[0]), cnts)
        lids = np.empty(labs.shape[0], dtype=np.int32)
        for j in range(labs.shape[0]):
            b = labs[j].tobytes()
            v = lmap.get(b)
            if v is None:
                v = len(lmap)
                lmap[b] = v
            lids[j] = v
        L[z["opened_ids"], seg // TB] = lids[seg]
        vr.append(z["vote_idx"].astype(np.int64))
        vc.append(np.full(len(z["vote_idx"]), qi, dtype=np.int64))
        vv.append(z["vote_val"].astype(np.float32))
        cr.append(z["candidate_ids"].astype(np.int64))
        cc.append(np.full(len(z["candidate_ids"]), qi, dtype=np.int64))
    if T == 0:
        z0 = sparse.csr_matrix((N, 1), dtype=np.float32)
        return L, z0, z0
    V = sparse.csr_matrix((np.concatenate(vv), (np.concatenate(vr), np.concatenate(vc))), shape=(N, T))
    C = sparse.csr_matrix((np.ones(sum(len(x) for x in cr), np.float32),
                           (np.concatenate(cr), np.concatenate(cc))), shape=(N, T))
    return L, V, C


def norm01(M):
    m = float(M.max()) if M.size else 0.0
    return (M / m) if m > 0 else M


def cosine_rows(X, targets):
    if X.shape[1] <= 1:
        return np.zeros((X.shape[0], len(targets)), dtype=np.float32)
    Xt = X[targets]
    n = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    nt = np.sqrt(np.asarray(Xt.multiply(Xt).sum(axis=1)).ravel())
    M = np.asarray((X @ Xt.T).todense(), dtype=np.float32)
    den = np.outer(n, nt)
    return np.divide(M, den, out=np.zeros_like(M), where=den > 0)


def label_similarity_all(L, targets, N, G):
    S = np.zeros((N, len(targets)), dtype=np.int8)
    for u in range(G):
        lab = L[:, u]
        known = np.flatnonzero(lab >= 0)
        if known.size == 0:
            continue
        order = known[np.argsort(lab[known], kind="stable")]
        sl = lab[order]
        uniq, start = np.unique(sl, return_index=True)
        start = np.r_[start, len(order)]
        for ti, tid in enumerate(targets):
            lb = lab[tid]
            if lb < 0:
                continue
            k = int(np.searchsorted(uniq, lb))
            if k < len(uniq) and uniq[k] == lb:
                S[order[start[k]:start[k + 1]], ti] += 1
    return S


def topk_per_column(S, k, exclude=None):
    n = S.shape[1]
    out = np.empty((k, n), dtype=np.int64)
    for j in range(n):
        col = S[:, j]
        idx = np.argpartition(-col, min(k, len(col) - 1))[:k]
        out[:, j] = idx[np.argsort(-col[idx], kind="stable")]
    if exclude is not None:
        for j in range(n):
            hit = np.flatnonzero(out[:, j] == exclude[j])
            if hit.size:
                out[hit[0]:, j] = np.r_[out[hit[0] + 1:, j], -1]
    return out


def e1_view(L, V, targets, N, G):
    S_lab = label_similarity_all(L, targets, N, G)
    S_v = cosine_rows(V, targets)
    S_ord = S_lab.astype(np.float32) + 0.01 * norm01(S_v)
    top10 = topk_per_column(S_ord, 10, exclude=targets)
    out = {"e1_top10": top10.astype(np.int32).T,
           "e1_evidence": S_lab.max(axis=0).astype(np.float32),
           "e1_has_label": (S_lab.max(axis=0) > 0).astype(np.uint8),
           "e1_has_vote": (np.asarray(S_v.max(axis=0)) > 0).astype(np.uint8)}
    return out


def kpa_similarity(L, V, C, anchors, targets, G):
    a_ids = anchors["ids"]
    S2 = np.asarray((C[a_ids] @ C[targets].T).todense(), dtype=np.float32) if C.shape[1] > 0 else None
    S3 = np.zeros((len(a_ids), len(targets)), dtype=np.float32)
    for u in range(G):
        la, lt = L[a_ids, u], L[targets, u]
        ma, mt = la >= 0, lt >= 0
        if not (ma.any() and mt.any()):
            continue
        S3 += ((la[:, None] == lt[None, :]) & ma[:, None] & mt[None, :]).astype(np.float32)
    return S2, S3


def pick_top(S, m):
    n = S.shape[1]
    ids = np.empty((n, m), dtype=np.int32)
    w = np.empty((n, m), dtype=np.float32)
    ev = np.empty(n, dtype=np.float32)
    for i in range(n):
        col = S[:, i]
        idx = np.argpartition(-col, min(m, len(col) - 1))[:m]
        idx = idx[np.argsort(-col[idx], kind="stable")]
        vals = col[idx]
        ids[i] = idx
        ev[i] = float(vals[0])
        s = vals.sum()
        w[i] = vals / s if s > 0 else np.full(m, 1.0 / m, dtype=np.float32)
    return ids, w, ev, (ev <= 0)


def e4_public(inputs, L, anchors, targets, G, Delta, perm):
    ref_imgs = np.load(inputs / "public" / "reference_images.npy")
    ref_lab = np.load(inputs / "public" / "reference_labels.npy")
    x = np.asarray(ref_imgs, dtype=np.float64).reshape(len(ref_imgs), 784)[:, perm]
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    ref_q = np.rint(x * Delta).astype(np.int32)
    a_q = np.rint(anchors["vectors"] * Delta).astype(np.int32)
    a_ids = anchors["ids"]
    pred = np.full((len(ref_imgs), G), -1, dtype=np.int32)
    for u in range(G):
        la = L[a_ids, u]
        sel = np.flatnonzero(la >= 0)
        if sel.size == 0:
            continue
        lab = la[sel]
        q = a_q[sel, 2 * u * 49:(2 * u + 1) * 49].astype(np.float64)
        uniq, inv = np.unique(lab, return_inverse=True)
        cent = np.zeros((len(uniq), q.shape[1]))
        np.add.at(cent, inv, q)
        cent /= np.maximum(np.bincount(inv, minlength=len(uniq)), 1)[:, None]
        qref = ref_q[:, 2 * u * 49:(2 * u + 1) * 49].astype(np.float64)
        d = (qref * qref).sum(1)[:, None] + (cent * cent).sum(1)[None, :] - 2 * qref @ cent.T
        pred[:, u] = uniq[np.argmin(d, axis=1)]
    match = np.zeros((len(ref_imgs), len(targets)), dtype=np.int8)
    for u in range(G):
        lt = L[targets, u]
        if (lt >= 0).any():
            match += (pred[:, u][:, None] == lt[None, :]) & (lt[None, :] >= 0)
    best = np.argmax(match, axis=0)
    ev = match[best, np.arange(len(targets))]
    return best.astype(np.int32), ev.astype(np.float32), (ev <= 0), ref_lab


def e0_static(inputs, man, anchors, targets):
    P, H, d = int(man["p"]), int(man["center_rows"]), int(man["d"])
    phat = np.load(inputs / "encrypted" / "Phat.npy", mmap_mode="r")
    scale = 2.0 / (P - 1)

    def rows(ids):
        v = np.asarray(phat[H + ids.astype(np.int64)], dtype=np.float64)
        v = np.where(v > P // 2, v - P, v) * scale
        return v

    Xa, Xt = rows(anchors["ids"]), rows(targets)
    Ya = anchors["vectors"]
    out = {"e0_mean": Ya.mean(axis=0).astype(np.float32)}
    na, nt = np.linalg.norm(Xa, axis=1), np.linalg.norm(Xt, axis=1)
    S = (Xt @ Xa.T) / np.maximum(np.outer(nt, na), 1e-12)
    k = 10
    nn = np.empty((len(targets), k), dtype=np.int32)
    w = np.empty((len(targets), k), dtype=np.float32)
    for i in range(len(targets)):
        idx = np.argpartition(-S[i], k - 1)[:k]
        idx = idx[np.argsort(-S[i, idx], kind="stable")]
        nn[i] = idx
        ww = np.maximum(S[i, idx], 0) + 1e-9
        w[i] = ww / ww.sum()
    out.update({"e0_knn_anchor": nn, "e0_knn_w": w, "e0_knn_sim": S.max(axis=1).astype(np.float32)})

    mu, sd = Xa.mean(axis=0), Xa.std(axis=0) + 1e-12
    Xs = (Xa - mu) / sd
    Yc = Ya - Ya.mean(axis=0)
    n = len(Xs)
    rng = np.random.default_rng(7)
    perm = rng.permutation(n)
    n_val = max(1, n // 5)
    va = perm[:n_val]
    G = Xs.T @ Xs
    B = Xs.T @ Yc
    best = None
    for lam_rel in [1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
        W = np.linalg.solve(G + lam_rel * max(n, 1) * np.eye(G.shape[0]), B)
        mse = float(np.mean((Xs @ W - Yc)[va] ** 2))
        if best is None or mse < best[0]:
            best = (mse, lam_rel, W)
    mse, lam_rel, W = best
    out["e0_ridge"] = (((Xt - mu) / sd) @ W + Ya.mean(axis=0)).astype(np.float32)
    out["e0_ridge_val_mse"] = np.float32(mse)
    out["e0_ridge_lambda_rel"] = np.float32(lam_rel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    inputs = Path(args.inputs)
    spec = json.loads(Path(args.spec).read_text())
    man = json.loads((inputs / "manifest.json").read_text())
    N, G, TB = int(man["N"]), int(man["g"]), int(man["t"])
    targets = np.load(inputs / "target_ids.npy")
    perm = np.load(inputs / "public" / "permutation.npy")
    T = int(spec["T"])
    groups = set(spec["groups"])
    anchor_files = spec.get("anchors") or []
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if T == 0:
        L = np.full((N, G), -1, dtype=np.int32)
        V = sparse.csr_matrix((N, 1), dtype=np.float32)
        C = sparse.csr_matrix((N, 1), dtype=np.float32)
    else:
        L, V, C = load_leakage(inputs, spec["trace"], T, N, G, TB)

    if "E1" in groups:
        e1 = e1_view(L, V, targets, N, G)
        e1["target_ids"] = targets
        np.savez_compressed(outdir / "_e1.npz", **e1)

    for af in anchor_files:
        z = np.load(inputs / "anchors" / af)
        anchors = {"ids": z["ids"].astype(np.int64), "vectors": z["vectors"].astype(np.float64)}
        out = {"target_ids": targets}
        if {"E2", "E3"} & groups:
            S2, S3 = kpa_similarity(L, V, C, anchors, targets, G)
            if "E2" in groups and S2 is not None:
                ids, w, ev, fb = pick_top(S2, 10)
                out.update({"e2_anchor": ids, "e2_w": w, "e2_evidence": ev, "e2_fallback": fb})
            if "E3" in groups:
                ids, w, ev, fb = pick_top(S3, 10)
                out.update({"e3_anchor": ids, "e3_w": w, "e3_evidence": ev, "e3_fallback": fb})
            del S2, S3
        e4_draw = spec.get("e4_draw")
        do_e4 = ("E4" in groups) and (e4_draw is None or ("draw%d" % int(e4_draw)) in af)
        if do_e4:
            pub, ev, fb, ref_lab = e4_public(inputs, L, anchors, targets, G, int(man["Delta"]), perm)
            out.update({"e4_public": pub, "e4_evidence": ev, "e4_fallback": fb,
                        "e4_public_label": ref_lab[pub].astype(np.int64)})
        if "E0" in groups:
            out.update(e0_static(inputs, man, anchors, targets))
        np.savez_compressed(outdir / f"{Path(af).stem}.npz", **out)
    print(f"attacker: {len(anchor_files)} anchor sets done for T={T}")


if __name__ == "__main__":
    main()
