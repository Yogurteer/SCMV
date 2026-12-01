"""Prepare a smaller SCMV-PRF v1.1 instance on Fashion-MNIST.

Same scheme parameters as the MNIST instance (d=784, g=8, h=49, a=50, t=75, B=300,
n=1599, p=2^31-1, Delta=8192); only N and the corpus sizes are smaller so the
encrypted build and the KPA study stay cheap.

Splits (all disjoint at the *source image* level):
  codebook / public reference corpus : 5,000 train images (500 per class)
  database DB                        : 10,000 distinct train images + 10,000 augmented copies
  queries                            : 200 test images
"""
import gzip
import hashlib
import json
import os
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

RAWS = [
    "https://gh-proxy.com/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://ghproxy.net/https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
]
BASE = RAWS[0]
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

N = 20000
N_TRAIN_PUBLIC = 5000
N_QUERY = 200
SEED = 20261110


def log(msg):
    print(msg, flush=True)


def download(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for key, name in FILES.items():
        p = dst / name
        if p.exists() and p.stat().st_size > 1_000_000:
            continue
        for base in RAWS:
            try:
                log(f"downloading {name} from {base.split(chr(47))[2]}")
                tmp = dst / (name + ".part")
                urllib.request.urlretrieve(base + name, tmp)
                tmp.replace(p)
                break
            except Exception as e:
                log(f"  failed: {type(e).__name__}: {e}")
        else:
            raise RuntimeError(f"could not download {name}")
        log(f"  {name}: {p.stat().st_size} bytes")


def read_idx_images(path: Path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, magic
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)
    return data


def read_idx_labels(path: Path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, magic
        return np.frombuffer(f.read(), dtype=np.uint8).copy()


def main():
    raw = ROOT / "inputs" / "raw"
    download(raw)
    x_train = read_idx_images(raw / FILES["train_images"])
    y_train = read_idx_labels(raw / FILES["train_labels"])
    x_test = read_idx_images(raw / FILES["test_images"])
    y_test = read_idx_labels(raw / FILES["test_labels"])
    log(f"fashion-mnist: train {x_train.shape} test {x_test.shape}")
    np.savez(ROOT / "inputs" / "fashion_original.npz", x_train=x_train, y_train=y_train,
             x_test=x_test, y_test=y_test)

    from common import CFG, Stream, json_write, log as clog, normalize, quantize, sha_file
    import hashlib as _h

    rng = np.random.default_rng(SEED)
    # public codebook / reference corpus: 500 per class, disjoint from DB sources
    selected = np.concatenate([rng.permutation(np.flatnonzero(y_train == c))[:500] for c in range(10)])
    selected = selected[rng.permutation(len(selected))]
    available = np.setdiff1d(np.arange(60000), selected)
    available = available[rng.permutation(len(available))]

    perm = Stream(_h.sha256(b"SCMV/Fashion-MNIST/public-pixel-permutation/20261110").digest()).permutation(784)
    np.save(ROOT / "public" / "pixel_permutation.npy", perm)
    np.save(ROOT / "public" / "train_images.npy", x_train[selected])
    np.save(ROOT / "public" / "train_source_ids.npy", selected)
    np.save(ROOT / "public" / "train_vectors.npy", normalize(x_train[selected], perm))
    train_hash = sha_file(ROOT / "public" / "train_vectors.npy")

    CFG["N"] = N
    CFG["queries"] = N_QUERY
    CFG["dataset_seed"] = SEED
    CFG["train_size"] = N_TRAIN_PUBLIC
    CFG["train_sha256"] = train_hash
    CFG["numpy_version"] = np.__version__
    CFG["training_fixed_threads"] = CFG["threads"]
    CFG["codebook_randomness"] = "AES256 stream from HMAC(msk,canonical pp_cb digest)"
    CFG["dataset"] = "Fashion-MNIST"
    json_write(ROOT / "public" / "config.json", CFG)

    import prepare as prep  # reuse image_transform / dedup logic

    n = N
    images = np.lib.format.open_memmap(ROOT / "inputs/db_images.npy", mode="w+", dtype=np.uint8, shape=(n, 28, 28))
    db = np.lib.format.open_memmap(ROOT / "inputs/db.npy", mode="w+", dtype=np.float64, shape=(n, 784))
    qb = np.lib.format.open_memmap(ROOT / "inputs/db_quantized.npy", mode="w+", dtype=np.int16, shape=(n, 784))
    provenance = []
    seen = set()
    accepted = [0]
    rejected = [0]

    def accept(batch, source_ids, angles, dxs, dys):
        vectors = normalize(batch, perm)
        quant = quantize(vectors)
        for j in range(len(batch)):
            digest = _h.sha256(quant[j].tobytes()).digest()
            if digest in seen:
                rejected[0] += 1
                continue
            seen.add(digest)
            images[accepted[0]] = batch[j]
            db[accepted[0]] = vectors[j]
            qb[accepted[0]] = quant[j]
            provenance.append((int(source_ids[j]), int(y_train[source_ids[j]]),
                               int(angles[j]), int(dxs[j]), int(dys[j])))
            accepted[0] += 1
            if accepted[0] == n:
                return

    for lo in range(0, len(available), 2048):
        ids = available[lo:lo + 2048]
        zeros = np.zeros(len(ids), dtype=np.int16)
        accept(x_train[ids], ids, zeros, zeros, zeros)
        if accepted[0] >= 12000:
            break
    originals = accepted[0]
    log(f"data: retained {originals} distinct original DB samples")
    angle_choices = np.array([-7, -5, -3, 3, 5, 7], dtype=np.int16)
    generated = 0
    while accepted[0] < n:
        count = min(4096, n - accepted[0] + 128)
        ids = rng.choice(available, size=count, replace=True)
        angles = rng.choice(angle_choices, size=count)
        dxs = rng.integers(-1, 2, size=count, dtype=np.int16)
        dys = rng.integers(-1, 2, size=count, dtype=np.int16)
        batch = prep.image_transform(x_train[ids], angles, dxs, dys)
        accept(batch, ids, angles, dxs, dys)
        generated += count
    images.flush(); db.flush(); qb.flush()
    prov = np.array(provenance, dtype=np.int32)
    np.savez(ROOT / "inputs/db_provenance.npz", source_train_id=prov[:, 0], label=prov[:, 1],
             angle_deg=prov[:, 2], dx=prov[:, 3], dy=prov[:, 4])

    query_ids = rng.permutation(len(x_test))[:N_QUERY]
    qimages = x_test[query_ids]
    q = normalize(qimages, perm)
    np.save(ROOT / "inputs/q_images.npy", qimages)
    np.save(ROOT / "inputs/q.npy", q)
    np.save(ROOT / "inputs/q_quantized.npy", quantize(q))
    np.savez(ROOT / "inputs/q_provenance.npz", source_test_id=query_ids, label=y_test[query_ids])

    report = dict(dataset="Fashion-MNIST", N=n, d=784, query_count=N_QUERY,
                  original_db_count=int(originals), augmented_db_count=int(n - originals),
                  distinct_sources=int(len(np.unique(prov[:, 0]))),
                  public_corpus=N_TRAIN_PUBLIC, classes=CLASSES,
                  db_class_counts=np.bincount(prov[:, 1], minlength=10).tolist(),
                  query_class_counts=np.bincount(y_test[query_ids], minlength=10).tolist(),
                  train_class_counts=np.bincount(y_train[selected], minlength=10).tolist(),
                  train_db_source_overlap=int(len(np.intersect1d(selected, prov[:, 0]))),
                  duplicate_rejections=int(rejected[0]),
                  source_url=BASE, train_sha256=train_hash, seed=SEED,
                  files={k: dict(bytes=(ROOT / "inputs" / f).stat().st_size,
                                 sha256=sha_file(ROOT / "inputs" / f))
                         for k, f in [("db_images", "db_images.npy"), ("db", "db.npy"),
                                      ("db_quantized", "db_quantized.npy")]})
    json_write(ROOT / "results" / "data_preparation.json", report)
    log("prepare done: " + json.dumps({k: report[k] for k in
                                       ["N", "original_db_count", "augmented_db_count", "distinct_sources",
                                        "train_db_source_overlap"]}))


if __name__ == "__main__":
    main()
