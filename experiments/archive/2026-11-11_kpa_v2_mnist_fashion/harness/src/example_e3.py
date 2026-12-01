import numpy as np
from pathlib import Path

W = Path("/home/zzp/code/cx_scmv_kpa_v2_20261111/fashion")
pred = np.load(W / "attacker_out" / "trace_201" / "T200" / "rho0.01_draw0.npz")
truth = np.load(W / "evaluator_only" / "truths.npz")
anch = np.load(W / "trusted" / "anchors" / "rho0.01_draw0.npz")
names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
targets = pred["target_ids"][:16]
for k, tid in enumerate(targets):
    ids, w, ev = pred["e3_anchor"][k], pred["e3_w"][k], pred["e3_evidence"][k]
    labs = anch["true_labels"][ids]
    vrai = int(truth["labels"][k])
    print(f"row{k+1:2d} id={int(tid):5d} true={names[vrai]:9s} evidence={int(ev)} "
          f"top1_w={w[0]:.3f} anchors={anch['ids'][ids[:4]].tolist()} "
          f"anchor_labels={[names[int(x)] for x in labs]}")
