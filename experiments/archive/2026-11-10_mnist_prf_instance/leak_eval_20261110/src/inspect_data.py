import json
import numpy as np
from pathlib import Path

ROOT = Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110")
out = {}

prov = np.load(ROOT / "inputs/db_provenance.npz")
print("db_provenance keys:", prov.files)
for k in prov.files:
    a = prov[k]
    print(" ", k, a.shape, a.dtype, "min", a.min(), "max", a.max())
lab = prov["label"]
print("db label counts:", np.bincount(lab, minlength=10).tolist())
src = prov["source_train_id"]
print("db unique source ids:", len(np.unique(src)))

qprov = np.load(ROOT / "inputs/q_provenance.npz")
print("q_provenance:", {k: qprov[k].tolist() for k in qprov.files})

mn = np.load(ROOT / "inputs/mnist_original.npz")
print("mnist_original keys:", mn.files)
for k in mn.files:
    print(" ", k, mn[k].shape, mn[k].dtype)
print("test label counts:", np.bincount(mn["y_test"], minlength=10).tolist())
print("train label counts:", np.bincount(mn["y_train"], minlength=10).tolist())

tr_src = np.load(ROOT / "public/train_source_ids.npy")
print("train_source_ids", tr_src.shape, "unique", len(np.unique(tr_src)))
print("overlap train_src vs db_src:", len(np.intersect1d(tr_src, src)))
print("overlap train_src vs q test ids:", len(np.intersect1d(tr_src, qprov["source_test_id"])))

timg = np.load(ROOT / "public/train_images.npy")
print("train_images", timg.shape, timg.dtype)
trv = np.load(ROOT / "public/train_vectors.npy")
print("train_vectors", trv.shape, trv.dtype, "norms", np.linalg.norm(trv[:3], axis=1))
print("train_images label counts:", np.bincount(mn["y_train"][tr_src], minlength=10).tolist())

perm = np.load(ROOT / "public/pixel_permutation.npy")
print("perm", perm.shape, perm.dtype, "is permutation:", np.array_equal(np.sort(perm), np.arange(784)))

db = np.load(ROOT / "inputs/db.npy", mmap_mode="r")
print("db", db.shape, db.dtype, "first norms", np.linalg.norm(db[:3], axis=1))
qb = np.load(ROOT / "inputs/db_quantized.npy", mmap_mode="r")
print("db_quantized", qb.shape, qb.dtype, "absmax", int(np.abs(qb[:1000]).max()))

v = np.load(ROOT / "server/view_7b22616d8fe90f0f013f7163e43d2595.npz")
print("view keys:", v.files)
for k in v.files:
    a = v[k]
    print(" ", k, a.shape, a.dtype)
print("labels len", len(v["labels"]), "positions", v["positions"][:5], "lengths", v["byte_lengths"][:5])
print("opened_ids total", len(v["opened_ids"]), "hit_count", int((v["votes"] > 0).sum()), "candidates", len(v["candidate_ids"]))

res2 = np.load(ROOT / "results/q000/res2.npz")
print("res2 keys", res2.files, [res2[k].shape for k in res2.files])
req2 = np.load(ROOT / "results/q000/req2.npz")
print("req2 keys", req2.files, [req2[k].shape for k in req2.files])
print("meta", json.loads(req2["meta"].tobytes()))
dec = np.load(ROOT / "results/q000/decoded.npz")
print("decoded keys", dec.files, [dec[k].shape for k in dec.files])

phat_mm = np.load(ROOT / "server/Phat.npy", mmap_mode="r")
print("Phat", phat_mm.shape, phat_mm.dtype)
r = np.asarray(phat_mm[800:803])
print("Phat rows 800..802 stats: min", r.min(), "max", r.max(), "mean %.1f" % r.mean(), "P-1", 2**31 - 2)
row = np.asarray(phat_mm[800]).astype(np.int64)
print("row0 first 8:", row[:8].tolist())
