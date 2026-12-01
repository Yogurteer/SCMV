"""Attacker-side label recognition for anchors (inside the sandbox).

The attacker only has anchor *vectors* (public plaintext, unit norm) and the public
reference corpus.  It derives anchor images with the PUBLIC inverse permutation and
recognises their classes with a frozen k-NN over the public reference images.
True anchor labels are never used here.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def classify(vecs, ref_x, ref_y, perm, k=5):
    n = len(vecs)
    flat = np.empty((n, 784), dtype=np.float64)
    flat[:, perm] = vecs           # inverse of x[perm]
    flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
    S = flat @ ref_x.T
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        idx = np.argpartition(-S[i], k)[:k]
        out[i] = np.bincount(ref_y[idx], minlength=10).argmax()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    inputs = Path(args.inputs)
    man = json.loads((inputs / "manifest.json").read_text())
    perm = np.load(inputs / "public" / "permutation.npy")
    ref_img = np.load(inputs / "public" / "reference_images.npy")
    ref_lab = np.load(inputs / "public" / "reference_labels.npy")
    ref_x = np.asarray(ref_img, dtype=np.float64).reshape(len(ref_img), 784)
    ref_x /= np.maximum(np.linalg.norm(ref_x, axis=1, keepdims=True), 1e-12)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((inputs / "anchors").glob("*.npz")):
        z = np.load(f)
        lab = classify(z["vectors"], ref_x, ref_lab, perm)
        np.savez(out / f.name, recognized_labels=lab, ids=z["ids"])
    print(f"recognised labels for {len(list(out.glob('*.npz')))} anchor sets")


if __name__ == "__main__":
    main()
