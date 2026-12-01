"""Paired per-target comparison of the generated groups (evaluator side).

Answers two questions the mean table cannot:
  * is the E3-vs-no-leak identity gain carried by targets that actually had opened-posting
    evidence, or just by the fallback prior (mean-anchor face)?
  * how large is the gain for the single target with >=2 shared cells?
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_arm(res_dir, pred_csv):
    m = pd.read_csv(Path(res_dir) / "metrics.csv", dtype={"target_id": int})
    wide = m.pivot(index="target_id", columns="group", values="id_cos")
    p = pd.read_csv(pred_csv, dtype={"target_id": int})
    p = p.set_index("target_id")
    j = wide.join(p[["relations_max_8", "fallback"]])
    return j


def summarise(j, label):
    d = j["e3"] - j["no_leak"]
    out = {"arm": label, "n": int(len(j)),
           "delta_id_cos_mean": float(d.mean()),
           "delta_id_cos_median": float(d.median()),
           "paired_wins": int((d > 0).sum()), "paired_losses": int((d < 0).sum()),
           "e3_mean": float(j["e3"].mean()), "no_leak_mean": float(j["no_leak"].mean()),
           "oracle_mean": float(j["oracle"].mean())}
    ev = j[j["relations_max_8"] > 0]
    fb = j[j["relations_max_8"] == 0]
    if len(ev):
        out["with_evidence"] = {"n": int(len(ev)),
                                "e3_mean": float(ev["e3"].mean()),
                                "no_leak_mean": float(ev["no_leak"].mean()),
                                "delta_mean": float((ev["e3"] - ev["no_leak"]).mean())}
    if len(fb):
        out["fallback_only"] = {"n": int(len(fb)),
                                "e3_mean": float(fb["e3"].mean()),
                                "no_leak_mean": float(fb["no_leak"].mean()),
                                "delta_mean": float((fb["e3"] - fb["no_leak"]).mean())}
    multi = j[j["relations_max_8"] >= 2]
    if len(multi):
        out["ge2_relations"] = {"n": int(len(multi)), "targets": multi.index.tolist(),
                                "e3_mean": float(multi["e3"].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    args = ap.parse_args()
    w = Path(args.work)
    res = w / "results"
    j1 = load_arm(res, w / "attack_out/T50_rho0.01_draw0/pred_e3.csv")
    out = {"rho1": summarise(j1, "rho=1% (100 anchors)")}
    p10 = w / "attack_out/T50_rho0.1_draw0/pred_e3.csv"
    if (w / "results_e3_rho10" / "metrics.csv").exists():
        j10 = load_arm(w / "results_e3_rho10", p10)
        out["rho10"] = summarise(j10, "rho=10% (1000 anchors)")
    (res / "paired_gain.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
