"""Run the full KPA grid: for every (rho, T) export the view, run the sandboxed attacks,
score them, then compute coverage / linkability / retrieval and one combined CSV.

    python -m security.kpa.run_grid --work W --instance runs/face \
        --rhos 0,0.001,0.01,0.05 --Ts 0,10,50,200,1000 --e5-at 0.01:1000 --pressure-T 1000 \
        --queries W/trusted/queries.npz --image-root /path/with/record/images
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from . import metrics, views
from .common import view_tag

REPO = Path(__file__).resolve().parents[2]


def sandboxed(work: Path, view: Path, out: Path, log: Path, module_args: list[str]):
    cmd = [sys.executable, "-m", "security.kpa.sandbox", "--allow", str(view), "--allow", str(out.parent),
           "--deny", str(work / "trusted"), "--deny", str(work / "evaluator_only"),
           "--log", str(log), "--module", "security.kpa.attacks", "--", *module_args]
    env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(cmd, check=True, cwd=REPO, env=env)


def condition(args, work: Path, inst: Path, rho: str, T: int, pressure: bool = False):
    tag = view_tag(rho, T, pressure)
    view = work / "views" / tag
    if not view.exists():
        views.export(work, inst, rho, T, pressure, args.trace, Path(args.image_root) if args.image_root else None)
    out = work / "attacks" / tag
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "basic").exists():
        sandboxed(work, view, out / "basic", work / "logs" / f"basic_{tag}.json",
                  ["basic", "--view", str(view), "--out", str(out / "basic")])
    if float(rho) > 0 and T > 0 and not (out / "public").exists():
        extra = ["--e5"] if f"{rho}:{T}" in args.e5_at.split(",") else []
        sandboxed(work, view, out / "public", work / "logs" / f"public_{tag}.json",
                  ["public", "--view", str(view), "--basic-out", str(out / "basic"), "--out", str(out / "public"), *extra])
    return metrics.identity(work, view, out / "basic", out / "public", work / "metrics" / tag)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--instance", required=True)
    ap.add_argument("--rhos", default="0,0.001,0.01,0.05")
    ap.add_argument("--Ts", default="0,10,50,200,1000")
    ap.add_argument("--trace", type=int, default=301)
    ap.add_argument("--e5-at", default="0.01:1000", help="comma list of rho:T conditions that also run E5")
    ap.add_argument("--pressure-T", type=int, default=0, help="run the rho=5%% pressure anchors at this T (0=skip)")
    ap.add_argument("--queries", help="query .npz used by the trace (enables the retrieval check)")
    ap.add_argument("--image-root", help="root of record image paths (link anchor images into views)")
    args = ap.parse_args(argv)
    work, inst = Path(args.work).resolve(), Path(args.instance).resolve()
    (work / "logs").mkdir(parents=True, exist_ok=True)
    rows = []
    Ts = [int(x) for x in args.Ts.split(",")]
    for rho in args.rhos.split(","):
        for T in Ts:
            rows += condition(args, work, inst, rho, T)
    if args.pressure_T:
        rows += condition(args, work, inst, "0.05", args.pressure_T, pressure=True)
    results = work / "results"
    results.mkdir(exist_ok=True)
    with (results / "identity_vector_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    if "0" in args.rhos.split(","):
        metrics.coverage(work, Ts, results / "leakage_coverage.csv")
        metrics.linkability(work, work / "attacks" / view_tag("0", max(Ts)) / "basic", results / "linkability.json")
    if args.queries:
        metrics.retrieval(work, inst, Path(args.queries), args.trace, results / "retrieval_metrics.json")
    print(f"[kpa] wrote {results}", flush=True)


if __name__ == "__main__":
    main()
