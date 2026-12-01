"""Rewrite result_manifest*.csv paths as absolute paths (originals under ROOT, generated under WORK)."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path("/home/zzp/code/scmv_lfw10k_reconstruction_mini")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "work" / "lfw"))
    args = ap.parse_args()
    w = Path(args.work)
    for name in ["result_manifest.csv", "result_manifest_e3_rho10.csv"]:
        p = w / name
        if not p.exists():
            continue
        df = pd.read_csv(p, dtype={"target_id": str})
        for col in ["original_path", "no_leak_path", "e3_path", "oracle_path"]:
            def fix(v):
                v = str(v)
                return v if v.startswith("/") else str(ROOT / v if v.startswith("data/") else w / v)
            df[col] = df[col].map(fix)
        df.to_csv(p, index=False)
        print("fixed", p, len(df))


if __name__ == "__main__":
    main()
