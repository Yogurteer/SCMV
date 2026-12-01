"""Evaluate anchor-only prior, candidate co-occurrence and opened-cell attacks."""
import json
import os
import time
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from scipy.sparse import csr_matrix
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1]
N, M, K = 100000, 2000, 10
TS = (100, 1000, 10000)
RHOS = (0.001, 0.01, 0.05)
REPS = (1, 2, 3)

def cosine(x, y):
    return (x*y).sum(axis=1) / np.maximum(np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1), 1e-12)

def score_summary(y, pred_class, pred_vec, pred_img, true_class, true_vec, true_img, recall, coverage, same):
    ss = np.array([structural_similarity(a.reshape(28,28), b.reshape(28,28), data_range=1.0)
                   for a, b in zip(pred_img, true_img)], dtype=np.float32)
    sim = cosine(pred_vec, true_vec)
    ok = pred_class == true_class
    d = dict(n=len(y), accuracy=float(ok.mean()), cosine=float(sim.mean()), ssim=float(ss.mean()),
             anchor_recall10=float(recall.mean()), coverage=float(coverage.mean()),
             same_source_fraction=float(same.mean()))
    for name, mask in [("same_source", same), ("different_source", ~same), ("covered", coverage), ("uncovered", ~coverage)]:
        d[name] = {"n":int(mask.sum()), "accuracy":float(ok[mask].mean()) if mask.any() else None,
                   "cosine":float(sim[mask].mean()) if mask.any() else None,
                   "ssim":float(ss[mask].mean()) if mask.any() else None}
    return d, np.stack([ok, sim, ss, recall, coverage], axis=1).astype(np.float32)

def predict(score, av, ai, al, pv, pi, pc):
    # Anchor columns are pre-shuffled; the seed controls tie order.
    # Unsigned scores must be widened before negation (uint8 would wrap).
    chosen = np.argpartition(-score.astype(np.int32), K-1, axis=1)[:, :K]
    value = np.take_along_axis(score, chosen, axis=1).astype(np.float32)
    valid = value > 0
    sums = value.sum(axis=1, keepdims=True)
    weights = value / np.maximum(sums, 1)
    vec = np.einsum("ij,ijk->ik", weights, av[chosen], optimize=True)
    img = np.einsum("ij,ijk->ik", weights, ai[chosen], optimize=True)
    classes = al[chosen]
    class_scores = np.zeros((len(score), 10), dtype=np.float32)
    for i in range(K):
        class_scores[np.arange(len(score)), classes[:, i]] += weights[:, i]
    pred_class = class_scores.argmax(axis=1)
    absent = sums[:, 0] == 0
    assert np.array_equal(~absent, np.any(score > 0, axis=1)), "top-k omitted positive matches"
    vec[absent], img[absent], pred_class[absent] = pv, pi, pc
    return chosen, valid, pred_class, vec, img, ~absent

def graph_scores(candidates, targets, anchors):
    tmap = np.full(N, -1, np.int32); tmap[targets] = np.arange(len(targets))
    amap = np.full(N, -1, np.int32); amap[anchors] = np.arange(len(anchors))
    flat = candidates.reshape(-1)
    target_idx, anchor_idx = tmap[flat], amap[flat]
    ti = np.flatnonzero(target_idx >= 0); ai = np.flatnonzero(anchor_idx >= 0)
    bt = csr_matrix((np.ones(len(ti), np.int32), (ti//300, target_idx[ti])), shape=(len(candidates), len(targets)))
    ba = csr_matrix((np.ones(len(ai), np.int32), (ai//300, anchor_idx[ai])), shape=(len(candidates), len(anchors)))
    return (bt.T @ ba).toarray()

def posting_scores(disclosed, targets, anchors):
    tv = disclosed[targets]; av = disclosed[anchors]
    out = np.zeros((len(targets), len(anchors)), np.uint8)
    for u in range(8):
        out += ((tv[:, u, None] == av[None, :, u]) & (tv[:, u, None] >= 0))
    return out

def main():
    start = time.time()
    (OUT/"results").mkdir(exist_ok=True); (OUT/"recon").mkdir(exist_ok=True)
    db = np.load(ROOT/"inputs/db.npy", mmap_mode="r")
    images = np.load(ROOT/"inputs/db_images.npy", mmap_mode="r")
    prov = np.load(ROOT/"inputs/db_provenance.npz")
    labels = prov["label"].astype(np.int16); source = prov["source_train_id"]
    candidates = np.load(OUT/"views/candidates.npy", mmap_mode="r")
    disclosures = {t:np.load(OUT/"views"/f"disclosed_T{t}.npz")["id_label"] for t in TS}
    rng = np.random.default_rng(2026111002)
    targets = rng.choice(N, M, replace=False).astype(np.int32)
    np.save(OUT/"results/evaluation_target_ids.npy", targets)
    pool = np.setdiff1d(np.arange(N), targets)
    tv = np.asarray(db[targets], dtype=np.float32)
    ti = np.asarray(images[targets], dtype=np.float32).reshape(M,784) / 255
    tl = labels[targets]
    np.savez_compressed(OUT/"recon/targets.npz", target_ids=targets[:128], images=np.rint(ti[:128]*255).astype(np.uint8))
    path = OUT/"results/anchor_metrics.jsonl"
    with path.open("w", encoding="utf8") as f:
        for rho in RHOS:
            count = round(N*rho)
            for rep in REPS:
                rr = np.random.default_rng(2026111000 + count*10 + rep)
                anchors = rr.choice(pool, count, replace=False).astype(np.int32)
                # Uniform random order is also the deterministic tie ordering.
                anchors = rr.permutation(anchors)
                np.save(OUT/"results"/f"anchors_{count}_r{rep}.npy", anchors)
                av = np.asarray(db[anchors], dtype=np.float32)
                ai = np.asarray(images[anchors], dtype=np.float32).reshape(count,784)/255
                al = labels[anchors]
                pv, pi = av.mean(axis=0), ai.mean(axis=0)
                pc = np.bincount(al, minlength=10).argmax()
                same = np.isin(source[targets], source[anchors])
                # Ideal reference uses the unknown target's true vector. It is
                # for evaluation only and is never an attack feature.
                oracle_sim = tv @ av.T
                ideal = np.argpartition(-oracle_sim, K-1, axis=1)[:, :K]
                random_choice = np.tile(np.arange(K), (M,1))
                random_recall = np.any(random_choice[:,:,None] == ideal[:,None,:], axis=2).sum(axis=1)/K
                prior_class = np.full(M, pc); prior_vec = np.broadcast_to(pv, (M,784)); prior_img = np.broadcast_to(pi, (M,784))
                base, raw = score_summary(targets, prior_class, prior_vec, prior_img, tl, tv, ti,
                                          random_recall, np.zeros(M, bool), same)
                prior_rec = dict(rho=rho, anchors=count, replicate=rep, T=0, method="prior", **base)
                f.write(json.dumps(prior_rec)+"\n"); f.flush()
                np.savez_compressed(OUT/"recon"/f"prior_a{count}_r{rep}.npz", images=np.rint(np.clip(prior_img[:128],0,1)*255).astype(np.uint8))
                for t in TS:
                    for method, scores in [("candidate_graph", graph_scores(candidates[:t],targets,anchors)),
                                           ("opened_postings", posting_scores(disclosures[t],targets,anchors))]:
                        chosen, valid, pred_class, pvect, pimg, coverage = predict(scores,av,ai,al,pv,pi,pc)
                        recall = (np.any(chosen[:,:,None] == ideal[:,None,:], axis=2) & valid).sum(axis=1)/K
                        metrics, raw = score_summary(targets,pred_class,pvect,pimg,tl,tv,ti,recall,coverage,same)
                        record = dict(rho=rho, anchors=count, replicate=rep, T=t, method=method, **metrics)
                        f.write(json.dumps(record)+"\n"); f.flush()
                        np.savez_compressed(OUT/"results"/f"individual_{method}_a{count}_r{rep}_t{t}.npz", target_ids=targets, metrics=raw)
                        np.savez_compressed(OUT/"recon"/f"{method}_a{count}_r{rep}_t{t}.npz", images=np.rint(np.clip(pimg[:128],0,1)*255).astype(np.uint8))
                        print(json.dumps({"rho":rho,"rep":rep,"T":t,"method":method,
                                          "acc":round(metrics["accuracy"],4),"cos":round(metrics["cosine"],4),
                                          "ssim":round(metrics["ssim"],4),"coverage":round(metrics["coverage"],4),
                                          "elapsed_s":round(time.time()-start,1)}), flush=True)
                del oracle_sim
    (OUT/"results/anchor_config.json").write_text(json.dumps({"N":N,"target_sample":M,"rho":RHOS,
        "T":TS,"repetitions":REPS,"anchor_k":K,"evaluation_seed":2026111002,
        "targets_excluded_from_anchor_sampling":True,"query_trace_reused_across_repetitions":True,
        "perceptual_sample_first_targets":128,"seconds":time.time()-start},indent=2),encoding="utf8")

if __name__ == "__main__":
    main()
