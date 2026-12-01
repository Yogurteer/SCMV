"""Experiment B - step 2a: rebuild the attacker's view from recorded server leakage.

Attacker-visible inputs only: the opened anonymous labels, the opened posting ID
lists, the derived collision votes and the Top-B candidate lists that the server
role recorded.  True labels/vectors/images are used for EVALUATION ONLY.

For each T in {0,100,200,1000} this produces the target-target similarity matrices
used by the Gromov-Wasserstein stage, plus coverage and neighbour Recall@10.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from leak_common import G, N, OUT, RAW, REPO, RES, SEED, VIEWS, log, write_json


def build_view(T, raw_dir, label_index):
    """Build L (labels), V (vote counts) and C (candidate membership) for a prefix."""
    L = np.full((N, G), -1, dtype=np.int32)
    vr, vc, vv, cr, cc = [], [], [], [], []
    per_query_openings = 0
    for qi in range(T):
        z = np.load(raw_dir / f"leak_q{qi:04d}.npz")
        labs = z["labels"]                                   # (600,32)
        cnts = (z["byte_lengths"].astype(np.int64) // 4)
        seg = np.repeat(np.arange(labs.shape[0]), cnts)
        lids = np.empty(labs.shape[0], dtype=np.int32)
        for j in range(labs.shape[0]):
            key = labs[j].tobytes()
            v = label_index.get(key)
            if v is None:
                v = len(label_index)
                label_index[key] = v
            lids[j] = v
        per_query_openings += int(np.unique(lids).size)
        ids = z["opened_ids"]
        L[ids, seg // 75] = lids[seg]
        vr.append(z["vote_idx"].astype(np.int64))
        vc.append(np.full(len(z["vote_idx"]), qi, dtype=np.int64))
        vv.append(z["vote_val"].astype(np.float32))
        cr.append(z["candidate_ids"].astype(np.int64))
        cc.append(np.full(len(z["candidate_ids"]), qi, dtype=np.int64))
    if T == 0:
        return L, sparse.csr_matrix((N, 1), dtype=np.float32), sparse.csr_matrix((N, 1), dtype=np.float32), 0, 0
    V = sparse.csr_matrix((np.concatenate(vv), (np.concatenate(vr), np.concatenate(vc))), shape=(N, T))
    C = sparse.csr_matrix((np.ones(sum(len(x) for x in cr), np.float32),
                           (np.concatenate(cr), np.concatenate(cc))), shape=(N, T))
    return L, V, C, per_query_openings, len(label_index)


def label_similarity_all(L, targets):
    """S[ids, j] = number of segments shared with target j (both labels observed)."""
    S = np.zeros((N, len(targets)), dtype=np.float32)
    for u in range(G):
        lab = L[:, u]
        known = np.flatnonzero(lab >= 0)
        if known.size == 0:
            continue
        order = known[np.argsort(lab[known], kind="stable")]
        sorted_lab = lab[order]
        uniq, start = np.unique(sorted_lab, return_index=True)
        start = np.r_[start, len(order)]
        for ti, tid in enumerate(targets):
            lb = lab[tid]
            if lb < 0:
                continue
            k = int(np.searchsorted(uniq, lb))
            if k < len(uniq) and uniq[k] == lb:
                S[order[start[k]:start[k + 1]], ti] += 1.0
    return S


def cosine_rows(X, targets):
    """Cosine similarity of every row of sparse X against rows of X[targets]."""
    if X.shape[1] <= 1:
        return np.zeros((N, len(targets)), dtype=np.float32)
    Xt = X[targets]
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms_t = np.sqrt(np.asarray(Xt.multiply(Xt).sum(axis=1)).ravel())
    M = np.asarray((X @ Xt.T).todense(), dtype=np.float64)
    denom = np.outer(norms, norms_t)
    M = np.divide(M, denom, out=np.zeros_like(M), where=denom > 0)
    return M.astype(np.float32)


def norm01(M):
    m = float(M.max())
    return (M / m).astype(np.float32) if m > 0 else M.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--ts", default="0,100,200,1000")
    ap.add_argument("--n-targets", type=int, default=300)
    ap.add_argument("--raw-dir", default=str(RAW))
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    Ts = [int(x) for x in args.ts.split(",")]

    prov = np.load(REPO / "inputs/db_provenance.npz")
    db_labels = prov["label"].astype(np.int64)
    rng = np.random.default_rng(SEED + 1)
    targets = np.sort(rng.choice(N, size=args.n_targets, replace=False))
    np.save(RES / f"target_ids_{args.tag}.npy", targets)
    log(f"targets: {len(targets)} fixed ids, label counts {np.bincount(db_labels[targets], minlength=10).tolist()}")

    db = np.load(REPO / "inputs/db.npy", mmap_mode="r")
    Xt = np.asarray(db[targets], dtype=np.float64)
    true_top = np.zeros((len(targets), 10), dtype=np.int64)
    sims = np.empty((N, len(targets)), dtype=np.float32)
    chunk = 8192
    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        sims[lo:hi] = np.asarray(db[lo:hi], dtype=np.float64) @ Xt.T
    for i in range(len(targets)):
        s = sims[:, i].copy()
        s[targets[i]] = -np.inf
        true_top[i] = np.argsort(-s, kind="stable")[:10]
    np.save(RES / f"true_top10_targets_{args.tag}.npy", true_top)
    del sims, Xt
    log("exact plaintext top-10 for the 300 targets computed (evaluation only)")

    label_index = {}
    coverage_rows, recall_rows = [], []
    row_ids = np.arange(N, dtype=np.int64)

    for T in Ts:
        L, V, C, per_query_openings, distinct_labels = build_view(T, raw_dir, label_index)
        known = L >= 0
        full8 = known.all(axis=1)
        coverage_rows.append(dict(
            T=int(T),
            queries=int(T),
            opened_labels_distinct=int(distinct_labels),
            opened_label_fraction=float(distinct_labels / 20000.0),
            label_openings_per_query_mean=float(per_query_openings / T) if T else 0.0,
            id_segment_relations_exposed=float(known.mean()),
            ids_with_all_8_segments=float(full8.mean()),
            ids_with_ge1_segment=float(known.any(axis=1).mean()),
            target_segment_coverage=float(known[targets].mean()),
            target_full8=float(full8[targets].mean()),
        ))
        log(f"T={T}: distinct opened labels {distinct_labels}/20000, "
            f"id-seg exposed {known.mean():.4f}, full8 {full8.mean():.4f}")

        S_label_all = label_similarity_all(L, targets)
        S_vote_all = cosine_rows(V, targets)
        S_cand_all = cosine_rows(C, targets)

        # consistency: the target target block must equal the directly computed block
        S_label_t = S_label_all[targets].copy()
        for i in range(len(targets)):
            S_label_t[i, i] = 0.0
        S_comb_all = 0.5 * norm01(S_label_all) + 0.3 * norm01(S_vote_all) + 0.2 * norm01(S_cand_all)
        S_comb_t = 0.5 * norm01(S_label_t) + 0.3 * norm01(S_vote_all[targets]) + 0.2 * norm01(S_cand_all[targets])
        np.fill_diagonal(S_comb_t, 0.0)

        views = [
            ("candidate_membership", S_cand_all, None, "none"),
            ("candidate_votes", S_vote_all, S_cand_all, "candidate_membership"),
            ("opened_labels", S_label_all, None, "none"),
            ("opened_labels", S_label_all, S_vote_all, "candidate_votes"),
            ("combined", S_comb_all, None, "none"),
        ]
        for vname, S, secondary, tb in views:
            sec_all = secondary if secondary is not None else np.zeros((N, 1), dtype=np.float32)
            hit = 0
            true_vals, rnd_vals = [], []
            purity, prior_match = [], []
            for i in range(len(targets)):
                col = S[:, i].copy()
                col[targets[i]] = -np.inf
                sec = sec_all[:, 0] if sec_all.shape[1] == 1 and secondary is None else sec_all[:, i]
                order = np.lexsort((row_ids, -sec, -col))[:10]
                hit += len(set(order.tolist()) & set(true_top[i].tolist()))
                true_vals.append(float(S[true_top[i], i].mean()))
                ri = rng.integers(0, N, size=200)
                rnd_vals.append(float(S[ri, i].mean()))
                # evaluation-side diagnostic: how much class information the leaked
                # neighbourhood itself carries, independently of GW
                purity.append(float(np.mean(db_labels[order] == db_labels[targets[i]])))
                prior_match.append(float(np.mean(db_labels == db_labels[targets[i]])))
            recall_rows.append(dict(
                T=int(T), view=vname, tie_break=tb,
                recall_at_10=float(hit / (10.0 * len(targets))),
                targets_with_nonzero_signal=float(np.mean(S[targets].max(axis=0) > 0)),
                neighbor_class_purity_at_10=float(np.mean(purity)),
                class_prior_match=float(np.mean(prior_match)),
                sim_true_nn_mean=float(np.mean(true_vals)),
                sim_random_pair_mean=float(np.mean(rnd_vals)),
                nn_lift=float(np.mean(true_vals) - np.mean(rnd_vals)),
            ))
            log(f"  T={T:>4} {vname:<21} tie={tb:<21} Recall@10={recall_rows[-1]['recall_at_10']:.4f} "
                f"purity@10={np.mean(purity):.4f}")

        np.savez_compressed(
            VIEWS / f"attack_T{T}_{args.tag}.npz",
            targets=targets,
            true_labels=db_labels[targets].astype(np.int16),
            S_opened_labels=S_label_t.astype(np.float32),
            S_candidate_votes=S_vote_all[targets].astype(np.float32),
            S_candidate_membership=S_cand_all[targets].astype(np.float32),
            S_combined=S_comb_t.astype(np.float32),
            L_targets=L[targets].astype(np.int32),
            label_coverage_T=float(known.mean()),
        )
        del L, V, C, S_label_all, S_vote_all, S_cand_all, S_comb_all

    cov = pd.DataFrame(coverage_rows)
    rec = pd.DataFrame(recall_rows)
    cov.to_csv(RES / "leakage_coverage.csv", index=False)
    rec.to_csv(RES / "neighbor_recall.csv", index=False)
    print(cov.to_string(index=False), flush=True)
    print(rec.to_string(index=False), flush=True)
    write_json(RES / f"attack_summary_{args.tag}.json",
               dict(n_targets=int(args.n_targets), Ts=Ts,
                    coverage=coverage_rows, recall=recall_rows,
                    note="true labels/vectors used for evaluation only; attacker used only recorded server leakage"))


if __name__ == "__main__":
    main()
