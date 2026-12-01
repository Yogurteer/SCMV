#!/usr/bin/env python3
"""LFW-10K trusted preparation for the SCMV reconstruction mini experiment.

Stage `extract` (embarrassingly parallel, --shard i/n): largest face via the official
Arc2Face detector (insightface antelopev2 SCRFD), 5-point aligned 112x112 crop, embedding
with Arc2Face's *paired* WebFace42M `arcface.onnx` (not glintr100, not buffalo_l).

Stage `finalize`: merge shards in global sorted-file order; the first 10,000 detected
faces form the encrypted database, the next 400 are the held-out query pool. Build the
public 512-D permutation (public AES-256 Fisher-Yates) and the quantised copy.

Nothing here is attacker-visible; identity names stay in trusted provenance only.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = 512
DELTA = 8192
SEED = 20261111
N_DB = 10000
N_QUERY_POOL = 400


def all_images():
    for pat in ("data/lfw_funneled/*/*.jpg", "data/lfw/*/*.jpg"):
        p = sorted(ROOT.glob(pat))
        if p:
            return p
    raise SystemExit("no LFW funneled JPEGs found under data/")


def stage_extract(shard, nshards):
    import cv2
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model

    det = FaceAnalysis(name="antelopev2", root=str(ROOT), providers=["CPUExecutionProvider"],
                       allowed_modules=["detection"])
    det.prepare(ctx_id=-1, det_size=(320, 320))
    rec = get_model(str(ROOT / "models/antelopev2/arcface.onnx"), providers=["CPUExecutionProvider"])
    rec.prepare(ctx_id=-1)
    assert rec.input_size[0] == 112, rec.input_size

    paths = all_images()
    idx = np.arange(shard, len(paths), nshards)
    emb = np.zeros((len(idx), D), dtype=np.float32)
    det_score = np.zeros(len(idx), dtype=np.float32)
    bbox = np.zeros((len(idx), 4), dtype=np.float32)
    ok = np.zeros(len(idx), dtype=np.uint8)
    t0 = time.time()
    for j, i in enumerate(idx):
        img = cv2.imread(str(paths[i]))
        if img is None:
            continue
        faces = det.get(img)
        if not faces:
            continue
        f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        if f.kps is None:
            continue
        e = np.asarray(rec.get(img, f), dtype=np.float32).ravel()
        if e.shape[0] != D:
            continue
        n = float(np.linalg.norm(e))
        if not np.isfinite(n) or n < 1e-6:
            continue
        emb[j] = e / n
        det_score[j] = float(f.det_score)
        bbox[j] = f.bbox
        ok[j] = 1
        if j % 200 == 0:
            print(f"shard {shard}: {j}/{len(idx)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(ROOT / f"data/_shard_{shard:02d}.npz", idx=idx, ok=ok, emb=emb,
             det_score=det_score, bbox=bbox)
    print(f"shard {shard} done: {int(ok.sum())}/{len(idx)} faces in {time.time()-t0:.0f}s", flush=True)


def stage_finalize():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from common import CFG, Stream, normalize, quantize, sha_file, json_write

    shards = sorted(ROOT.glob("data/_shard_*.npz"))
    assert shards, "no shards found"
    idx = np.concatenate([np.load(f)["idx"] for f in shards])
    ok = np.concatenate([np.load(f)["ok"] for f in shards])
    emb = np.concatenate([np.load(f)["emb"] for f in shards])
    det_score = np.concatenate([np.load(f)["det_score"] for f in shards])
    order = np.argsort(idx)
    idx, ok, emb, det_score = idx[order], ok[order], emb[order], det_score[order]
    assert len(idx) == len(all_images()), (len(idx), len(all_images()))

    paths = all_images()
    valid = np.flatnonzero(ok == 1)
    assert len(valid) >= N_DB + N_QUERY_POOL, len(valid)
    # spec: sorted file paths, then a fixed seed-42 shuffle; DB = first 10,000 valid faces,
    # query pool = the next 400.  Without the shuffle the alphabetical identity blocks would
    # make the query pool identity-disjoint from the database, which is not LFW-realistic.
    order = np.random.default_rng(42).permutation(len(paths))
    valid = order[np.isin(order, valid)]
    db_sel = valid[:N_DB]
    q_sel = valid[N_DB:N_DB + N_QUERY_POOL]

    def label_of(i):
        return paths[i].parts[-2]

    names = sorted({label_of(i) for i in range(len(paths))})
    name_to_id = {n: k for k, n in enumerate(names)}
    db_paths = [str(paths[i].relative_to(ROOT)) for i in db_sel]
    q_paths = [str(paths[i].relative_to(ROOT)) for i in q_sel]
    db_labels = np.array([name_to_id[label_of(i)] for i in db_sel], dtype=np.int32)
    q_labels = np.array([name_to_id[label_of(i)] for i in q_sel], dtype=np.int32)

    perm = Stream(hashlib.sha256(b"SCMV/LFW/public-pixel-permutation/20261110").digest()).permutation(D)
    np.save(ROOT / "public/pixel_permutation.npy", perm)
    x = emb[db_sel].astype(np.float64)
    v = normalize(x, perm)
    vq = quantize(v)
    assert vq.dtype == np.int16 and np.abs(vq).max() <= DELTA

    np.save(ROOT / "public/train_vectors.npy", v)
    np.save(ROOT / "public/train_source_ids.npy", db_sel.astype(np.int64))
    np.save(ROOT / "inputs/db.npy", v)
    np.save(ROOT / "inputs/db_quantized.npy", vq)
    np.savez(ROOT / "inputs/db_provenance.npz",
             source_image_id=db_sel.astype(np.int64),
             label=db_labels,
             image_path=np.array(db_paths),
             det_score=det_score[db_sel])
    qv = normalize(emb[q_sel].astype(np.float64), perm)
    np.savez(ROOT / "inputs/query_pool.npz",
             image_id=q_sel.astype(np.int64), x=emb[q_sel].astype(np.float32),
             permuted_unit=qv, label=q_labels, image_path=np.array(q_paths),
             det_score=det_score[q_sel])
    # query file in the shape the trace generator expects: raw embeddings + identity ids
    np.savez(ROOT / "inputs/lfw_original.npz",
             x_test=emb[q_sel].astype(np.float64), y_test=q_labels,
             image_id=q_sel.astype(np.int64))

    CFG["numpy_version"] = np.__version__
    CFG["train_sha256"] = sha_file(ROOT / "public/train_vectors.npy")
    CFG["training_fixed_threads"] = CFG["threads"]
    CFG["codebook_randomness"] = "AES256 stream from HMAC(msk,canonical pp_cb digest)"
    CFG["feature"] = "ArcFace 512-D, Arc2Face-paired WebFace42M arcface.onnx, L2-normalised"
    json_write(ROOT / "public/config.json", CFG)

    report = dict(
        dataset="LFW funneled (13,233 original colour JPEGs)",
        total_images=len(paths), faces_detected=int(ok.sum()),
        detection_failures=int(len(paths) - ok.sum()),
        db_size=N_DB, query_pool_size=N_QUERY_POOL,
        query_pool_identities=int(len(np.unique(q_labels))),
        db_identities=int(len(np.unique(db_labels))),
        db_identity_overlap_with_query_pool=int(len(np.intersect1d(db_labels, q_labels))),
        identity_names_stored="trusted provenance only (ints in public files)",
        feature_dim=D, permutation="public AES-256 Fisher-Yates, seed SCMV/LFW/.../20261110",
        selection="sorted paths -> default_rng(42) shuffle -> first 10,000 detected faces = DB, "
                  "next 400 = held-out query pool",
        quantisation=f"rint({DELTA} * x), int16, max_abs={int(np.abs(vq).max())}",
        db_norm_min=float(np.linalg.norm(v, axis=1).min()),
        db_norm_max=float(np.linalg.norm(v, axis=1).max()),
        det_size=[320, 320], detector="antelopev2 scrfd_10g_bnkps (detection only)",
        recogniser="models/antelopev2/arcface.onnx (Arc2Face WebFace42M)",
        db_vectors_sha256=sha_file(ROOT / "inputs/db.npy"),
        db_quantized_sha256=sha_file(ROOT / "inputs/db_quantized.npy"),
        lfw_archive_sha256=(ROOT / "data/lfw-funneled.tgz").exists() and sha_file(ROOT / "data/lfw-funneled.tgz"),
    )
    json_write(ROOT / "results/data_preparation.json", report)
    (ROOT / "work/lfw/results").mkdir(parents=True, exist_ok=True)
    json_write(ROOT / "work/lfw/results/data_preparation.json", report)
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["extract", "finalize"], required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    if args.stage == "extract":
        stage_extract(args.shard, args.nshards)
    else:
        stage_finalize()


if __name__ == "__main__":
    main()
