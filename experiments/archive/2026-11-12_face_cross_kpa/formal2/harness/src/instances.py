"""Instance registry and shared helpers for the KPA v2 harness.

Two instances are supported:
  mnist   : the existing SCMV-PRF v1.1 instance (N=100,000, e=1), reused as-is
  fashion : a new, smaller SCMV-PRF v1.1 instance (N=20,000) built on Fashion-MNIST

Every number here is read from the instance's own public/config.json and
server/EDB_manifest.json; nothing is assumed from the scheme document.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

WORK_ROOT = Path("/home/zzp/code/cx_scmv_face_cross_kpa_gpu3h_20261112/formal2/work")
REGISTRY = {
    "mnist": {
        "root": Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110"),
        "dataset": "MNIST",
        "n_targets": 2000,
        "n_queries": 1000,
        "rhos": [0.001, 0.01, 0.05],
        "anchor_draws": 3,
        "T_grid": [0, 1, 5, 10, 25, 50, 100, 200, 1000],
        "traces": [101, 102, 501],
        "query_pool": "test",
    },
    "fashion": {
        "root": Path("/home/zzp/code/cx_scmv_prf_fashion_min_20261111"),
        "dataset": "Fashion-MNIST",
        "n_targets": 500,
        "n_queries": 200,
        "rhos": [0.01, 0.05],
        "anchor_draws": 2,
        "T_grid": [0, 10, 50, 200],
        "traces": [201],
        "query_pool": "test",
    },
    "lfw": {
        "root": Path("/home/zzp/code/cx_scmv_face_cross_kpa_gpu3h_20261112/formal2"),
        "dataset": "LFW",
        "n_targets": 1000,
        "n_queries": 1000,
        "rhos": [0.001, 0.01, 0.05],
        "anchor_draws": 1,
        "T_grid": [0, 10, 50, 200, 1000],
        "traces": [301],
        "query_pool": "LFW held-out funneled images",
        "query_pool_file": "inputs/lfw_original.npz",
    },
}

SEED = 20261111


def work(name):
    return WORK_ROOT / name


def log(msg):
    import time
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_instance(name):
    if name not in REGISTRY:
        raise KeyError(name)
    reg = dict(REGISTRY[name])
    root = reg["root"]
    cfg = json.loads((root / "public/config.json").read_text())
    manifest = json.loads((root / "server/EDB_manifest.json").read_text())
    reg.update({
        "cfg": cfg,
        "manifest": manifest,
        "N": int(cfg["N"]),
        "H": int(cfg["H"]),
        "D": int(cfg["d"]),
        "P": int(cfg["p"]),
        "Delta": int(cfg["Delta"]),
        "G": int(cfg["g"]),
        "A": int(cfg["a"]),
        "T_BUDGET": int(cfg["t"]),
        "B_CAND": int(cfg["B"]),
        "ell": int(cfg["ell"]),
        "n": int(cfg["n"]),
        "shape": tuple(manifest["shape"]),
        "w": work(name),
    })
    reg["w"].mkdir(parents=True, exist_ok=True)
    for sub in ["trusted", "trusted/anchors", "trusted/traces", "trusted/run",
                "attacker_inputs", "attacker", "attacker_out", "attacker_out/labels",
                "evaluator_only", "results", "results/raw_runs", "results/grid", "figures", "logs"]:
        (reg["w"] / sub).mkdir(parents=True, exist_ok=True)
    return reg


def instance_manifest(inst):
    """Public, attacker-visible description of the instance."""
    root = inst["root"]
    m = inst["manifest"]
    return {
        "instance_id": f"{inst['dataset'].lower().replace('-', '')}_scmv_prf_v1.1_e1",
        "dataset": inst["dataset"],
        "key_version": 1,
        "scheme": "SCMV-PRF v1.1 one-round",
        "N": inst["N"], "H": inst["H"], "d": inst["D"],
        "g": inst["G"], "h": inst["cfg"]["h"], "a": inst["A"],
        "t": inst["T_BUDGET"], "B": inst["B_CAND"], "k": inst["cfg"]["k"],
        "p": inst["P"], "Delta": inst["Delta"],
        "ell": inst["ell"], "kappa": inst["cfg"]["kappa"], "n": inst["n"],
        "b": inst["cfg"]["b"], "s": inst["cfg"]["s"],
        "ciphertext_shape": list(inst["shape"]),
        "center_rows": inst["H"], "table_count": inst["G"] * inst["A"] ** 2,
        "edb_sha256": {k: v["sha256"] for k, v in m["files"].items()},
        "preprocessing": {
            "order": ["ArcFace 512-D embedding", "public dimension permutation", "L2 normalise", "Round(Delta*x)"],
            "permutation_file": "public/permutation.npy",
            "permutation_seed": "SCMV/LFW/public-pixel-permutation/20261110",
            "rounding": "numpy.rint/ties-to-even",
            "dimension_note": "d=512 ArcFace (Arc2Face WebFace42M arcface.onnx) embedding, L2-normalised; re-encrypted instance, no 784-D MNIST ciphertext is reused",
        },
        "row_mapping": "centroid rows 0..H-1; database row for id i is H+i (public)",
        "field_storage": "little-endian uint32 in F_p",
        "security_note": "functional instance; no certified 128-bit 1D-SLSN claim",
    }


def sha256_file(path, blocksize=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(blocksize), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def public_permutation(inst):
    return np.load(inst["root"] / "public/pixel_permutation.npy")


def public_reference(inst):
    imgs = np.load(inst["root"] / "public/train_images.npy")
    src = np.load(inst["root"] / "public/train_source_ids.npy")
    data = np.load(inst["root"] / "inputs/fashion_original.npz" if inst["dataset"] != "MNIST"
                   else inst["root"] / "inputs/mnist_original.npz")
    labels = data["y_train"][src].astype(np.int64)
    return imgs, labels


def display_scale(inst):
    """Public scale to turn a unit-norm vector back into a displayable image.

    Images are L2-normalised before encryption, so the per-image magnitude is lost by
    construction; the attacker may use the mean norm of the *public* reference images
    (public knowledge) as the scale.  This is used for SSIM/visualisation only.
    """
    imgs = np.load(inst["root"] / "public/train_images.npy").reshape(len(np.load(inst["root"] / "public/train_images.npy")), -1)
    norms = np.linalg.norm(imgs.astype(np.float64), axis=1)
    return float(norms.mean())


def vector_to_image(vec, perm, scale):
    """(unit-norm permuted vector) -> 28x28 uint8 image via the PUBLIC inverse permutation."""
    x = np.asarray(vec, dtype=np.float64) * scale
    out = np.empty(784, dtype=np.float64)
    out[perm] = x          # inverse of x[perm]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8).reshape(28, 28)
