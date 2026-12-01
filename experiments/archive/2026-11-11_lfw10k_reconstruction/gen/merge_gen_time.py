"""Add the per-image generation time to metrics.csv (required by the experiment plan)."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/home/zzp/code/scmv_lfw10k_reconstruction_mini/work/lfw")
    ap.add_argument("--results", default="results")
    ap.add_argument("--map", default="{}", help='JSON group remap, e.g. {"e3": "e3_rho10"}')
    args = ap.parse_args()
    w = Path(args.work)
    m = pd.read_csv(w / args.results / "metrics.csv", dtype={"target_id": str})
    gen = json.loads((w / "generate/generation_audit.json").read_text())
    remap = json.loads(args.map)
    times = {(str(t["target_id"]), t["group"]): t["seconds"] for t in gen["targets"]}
    m["gen_seconds"] = [times.get((str(t), remap.get(g, g))) for t, g in zip(m["target_id"], m["group"])]
    m.to_csv(w / args.results / "metrics.csv", index=False)
    print(m.groupby("group")["gen_seconds"].mean().round(1).to_dict())


if __name__ == "__main__":
    main()
