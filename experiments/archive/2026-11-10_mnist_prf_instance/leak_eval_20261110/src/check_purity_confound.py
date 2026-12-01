"""Check whether the 86% neighbour class purity is an artefact of same-source augmentation.

The DB contains 50,000 original MNIST train images plus 50,000 rotated/translated copies,
so a target and its leaked neighbours could share the same *source* image and therefore the
same label trivially.  This measures, inside the 300-target set, how much of the purity is
explained by same-source pairs.
"""
import json

import numpy as np

from leak_common import G, RES, VIEWS, log

z = np.load(VIEWS / "attack_T1000_main.npz")
targets = z["targets"]
L = z["L_targets"]                       # (300,8) anonymous label ids, -1 unknown
S = z["S_opened_labels"].astype(np.float64)
prov = np.load("/home/zzp/code/cx_scmv_prf_mnist_min_20261110/inputs/db_provenance.npz")
labels = prov["label"][targets]
src = prov["source_train_id"][targets]

n = len(targets)
same_class, same_source, same_class_excl_src = [], [], []
for i in range(n):
    col = S[:, i].copy()
    col[i] = -np.inf
    order = np.argsort(-col, kind="stable")[:10]
    sc = labels[order] == labels[i]
    ss = src[order] == src[i]
    same_class.append(float(sc.mean()))
    same_source.append(float(ss.mean()))
    keep = ~ss
    same_class_excl_src.append(float(sc[keep].mean()) if keep.any() else float("nan"))

out = dict(
    n_targets=int(n),
    leak_top10_same_class_mean=float(np.mean(same_class)),
    leak_top10_same_source_mean=float(np.mean(same_source)),
    leak_top10_same_class_excluding_same_source_mean=float(np.nanmean(same_class_excl_src)),
    targets_with_any_same_source_neighbour=float(np.mean(np.array(same_source) > 0)),
    note="similarity restricted to the 300-target block, T=1000 opened-label view",
)
(RES / "purity_confound_check.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
