"""Calibration ruler for SSIM on this exact data / metric configuration.

Computes SSIM between a target image and a set of deliberately-constructed references,
so that an SSIM value reported by the attack can be read against known landmarks.
Uses the *same* metric call as score.py: skimage structural_similarity(a/255, b/255,
data_range=1.0) on 28x28 grayscale (win_size=7, uniform window, K1=0.01, K2=0.03).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity
from scipy.ndimage import gaussian_filter, shift as nd_shift

from instances import load_instance, log, write_json


def ssim(a, b):
    return float(structural_similarity(np.asarray(a, dtype=np.float64) / 255.0,
                                       np.asarray(b, dtype=np.float64) / 255.0,
                                       data_range=1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    inst = load_instance(args.instance)
    w, root = inst["w"], inst["root"]
    truth = np.load(w / "evaluator_only" / "truths.npz")
    tid = truth["target_ids"][: args.n]
    tl = truth["labels"][: args.n]
    timg = np.asarray(np.load(root / "inputs/db_images.npy", mmap_mode="r")[tid])

    ref_img = np.load(w / "attacker_inputs" / "public" / "reference_images.npy")
    ref_lab = np.load(w / "attacker_inputs" / "public" / "reference_labels.npy")
    rng = np.random.default_rng(0)

    rows = {}

    def add(name, values):
        values = np.asarray(values, dtype=np.float64)
        rows[name] = dict(mean=float(np.nanmean(values)), p05=float(np.nanpercentile(values, 5)),
                          p95=float(np.nanpercentile(values, 95)))

    add("self (identical)", [1.0] * len(tid))

    # random unrelated database image
    other = rng.integers(0, inst["N"], size=len(tid))
    oimg = np.asarray(np.load(root / "inputs/db_images.npy", mmap_mode="r")[other])
    add("random database image", [ssim(timg[i], oimg[i]) for i in range(len(tid))])

    # random database image of the SAME class
    same = []
    for i in range(len(tid)):
        cand = np.flatnonzero(tl == tl[i])
        j = cand[rng.integers(len(cand))]
        same.append(ssim(timg[i], timg[j]))
    add("random image of the same class (different writing)", same)

    # class-mean image of the public corpus (no attack, just prior)
    means = {c: ref_img[ref_lab == c].mean(axis=0).astype(np.uint8) for c in range(10)}
    add("class-mean public image (prior)", [ssim(timg[i], means[int(tl[i])]) for i in range(len(tid))])

    # nearest same-class public image, chosen by SSIM (an upper bound for "best public match")
    best = []
    for i in range(len(tid)):
        pool = np.flatnonzero(ref_lab == tl[i])
        best.append(max(ssim(timg[i], ref_img[j]) for j in pool[:400]))
    add("best same-class public image (SSIM oracle over 400)", best)

    # same image degraded: blur, shift, downscale-upscale
    for sig in (0.7, 1.0, 1.5, 2.0):
        add(f"Gaussian blur sigma={sig}", [ssim(timg[i], np.clip(np.rint(gaussian_filter(timg[i].astype(float), sig)), 0, 255))
                                           for i in range(len(tid))])
    add("shift by 1 px", [ssim(timg[i], np.roll(timg[i], 1, axis=1)) for i in range(len(tid))])
    add("shift by 2 px", [ssim(timg[i], np.roll(timg[i], 2, axis=1)) for i in range(len(tid))])
    # random noise at a matched RMS level
    add("additive uniform noise (+-40)", [
        ssim(timg[i], np.clip(timg[i].astype(float) + rng.uniform(-40, 40, size=timg[i].shape), 0, 255))
        for i in range(len(tid))])

    out = {"instance": args.instance, "dataset": inst["dataset"], "n_targets": len(tid),
           "metric": "skimage structural_similarity, data_range=1.0, 28x28, win_size=7, uniform, K1=0.01, K2=0.03",
           "landmarks": rows}
    write_json(w / "results" / "ssim_calibration.json", out)
    log(json.dumps(out["landmarks"], indent=1))


if __name__ == "__main__":
    main()
