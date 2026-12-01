"""Orchestrator for the KPA v2 study (both instances).

Stages (run with --stages a,b,c or --stages all):
  traces    real two-round query traces
  setup     trusted targets / anchors / truths
  export    whitelisted attacker_inputs + validation
  label     attacker-side anchor label recognition (sandboxed)
  attack    E1/E2/E3/E4 over the (trace, T, anchor) grid (sandboxed)
  e0        E0 static-ciphertext KPA (sandboxed)
  score     evaluator metrics
  aggregate summary tables, paired gains, leakage coverage
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from instances import REGISTRY, load_instance, log, write_json

SRC = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd, cwd=None, env=None):
    e = dict(**__import__("os").environ)
    e.update({"OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=str(cwd or SRC), env=e, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-4000:])
        print(p.stderr[-4000:])
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))}")
    return p.stdout


def sandboxed(inst, script, extra, outdir, tag):
    w = inst["w"]
    logf = w / "logs" / f"sandbox_{tag}.json"
    cmd = [PY, str(SRC / "sandbox_runner.py"),
           "--allow", str(SRC),
           "--allow", str(w / "attacker_inputs"),
           "--allow", str(outdir),
           "--deny", str(w / "trusted"),
           "--deny", str(w / "evaluator_only"),
           "--deny", str(inst["root"] / "audit"),
           "--deny", str(inst["root"] / "client"),
           "--deny", str(inst["root"] / "inputs"),
           "--deny", str(inst["root"] / "public"),
           "--deny", str(inst["root"] / "results"),
           "--deny", str(inst["root"] / "src"),
           "--deny", str(inst["root"] / "server"),
           "--log", str(logf),
           "--script", str(SRC / script), "--"] + extra
    return run(cmd)


def anchor_list(inst, only_draw=None):
    files = sorted(p.name for p in (inst["w"] / "trusted" / "anchors").glob("*.npz"))
    if only_draw is not None:
        files = [f for f in files if f"draw{only_draw}" in f]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--stages", default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    inst = load_instance(args.instance)
    w = inst["w"]
    stages = set(args.stages.split(",")) if args.stages != "all" else {
        "traces", "setup", "export", "label", "attack", "e0", "score", "aggregate"}

    if "traces" in stages:
        for k, seed in enumerate(inst["traces"]):
            d = w / "trusted" / "traces" / f"trace_{seed}"
            if d.exists() and any(d.glob("leak_q*.npz")) and not args.force:
                log(f"trace {seed} exists, skip")
                continue
            run([PY, str(SRC / "gen_trace.py"), "--instance", args.instance, "--seed", str(seed),
                 "--n-queries", str(int(inst["n_queries"])),
                 "--pool-base", str(7100000 + k * 10000)])
            log(f"trace {seed} generated")

    if "setup" in stages:
        if not (w / "evaluator_only" / "truths.npz").exists() or args.force:
            run([PY, str(SRC / "trusted_setup.py"), "--instance", args.instance] + (["--force"] if args.force else []))

    if "export" in stages:
        run([PY, str(SRC / "export_whitelist.py"), "--instance", args.instance] + (["--force"] if args.force else []))

    if "label" in stages:
        out = w / "attacker_out" / "labels"
        sandboxed(inst, "attack_label.py", ["--inputs", str(w / "attacker_inputs"), "--out", str(out)],
                  out, "label")

    T_grid = [t for t in inst["T_grid"] if t > 0]
    e4_Ts = set(inst.get("e4_Ts") or ([] if inst["dataset"] != "MNIST" else [5, 50, 1000]))
    if inst["dataset"] != "MNIST":
        e4_Ts = {10, 50, 200}

    if "attack" in stages:
        for seed in inst["traces"]:
            trace = f"trace_{seed}"
            for T in T_grid:
                outdir = w / "attacker_out" / trace / f"T{T}"
                if (outdir / "_e1.npz").exists() and not args.force and (outdir / "done.json").exists():
                    continue
                anchors = anchor_list(inst)
                groups = ["E1", "E2", "E3"] + (["E4"] if T in e4_Ts else [])
                spec = {"trace": trace, "T": T, "anchors": anchors, "groups": groups,
                        "e4_draw": 0 if T in e4_Ts else None}
                outdir.mkdir(parents=True, exist_ok=True)
                sp = outdir / "_spec.json"
                write_json(sp, spec)
                sandboxed(inst, "attack_main.py",
                          ["--inputs", str(w / "attacker_inputs"), "--spec", str(sp), "--outdir", str(outdir)],
                          outdir, f"attack_{args.instance}_{trace}_T{T}")
                write_json(outdir / "done.json", {"spec": spec})
                log(f"attack {trace} T={T} done")

    if "e0" in stages:
        outdir = w / "attacker_out" / "e0"
        anchors = anchor_list(inst)
        spec = {"trace": "", "T": 0, "anchors": anchors, "groups": ["E0"]}
        outdir.mkdir(parents=True, exist_ok=True)
        sp = outdir / "_spec.json"
        write_json(sp, spec)
        sandboxed(inst, "attack_main.py",
                  ["--inputs", str(w / "attacker_inputs"), "--spec", str(sp), "--outdir", str(outdir)],
                  outdir, f"e0_{args.instance}")
        log("E0 done")

    if "score" in stages:
        runs, metrics = [], []
        primary_anchor = Path(anchor_list(inst)[0]).stem
        for seed in inst["traces"]:
            trace = f"trace_{seed}"
            for T in T_grid:
                outdir = w / "attacker_out" / trace / f"T{T}"
                if not outdir.exists():
                    continue
                for f in sorted(outdir.glob("*.npz")):
                    if f.name.startswith("_"):
                        continue
                    anchor = f.stem
                    rows = w / "results" / "raw_runs" / args.instance / trace / f"{anchor}_T{T}_rows.csv"
                    met = w / "results" / "raw_runs" / args.instance / trace / f"{anchor}_T{T}_metrics.csv"
                    grid = w / "results" / "grid" / args.instance / trace / f"{anchor}_T{T}.npz"
                    run([PY, str(SRC / "score.py"), "--instance", args.instance, "--trace", str(seed),
                         "--anchor-set", anchor, "--T", str(T), "--pred", str(f),
                         "--e1", (str(outdir / "_e1.npz") if anchor == primary_anchor else ""),
                         "--rows-out", str(rows),
                         "--metric-out", str(met), "--grid-out", str(grid)])
                    metrics.append(met)
        for f in sorted((w / "attacker_out" / "e0").glob("*.npz")):
            anchor = f.stem
            rows = w / "results" / "raw_runs" / args.instance / "e0" / f"{anchor}_rows.csv"
            met = w / "results" / "raw_runs" / args.instance / "e0" / f"{anchor}_metrics.csv"
            grid = w / "results" / "grid" / args.instance / "e0" / f"{anchor}.npz"
            run([PY, str(SRC / "score.py"), "--instance", args.instance, "--trace", "0",
                 "--anchor-set", anchor, "--T", "0", "--pred", str(f), "--e1", "",
                 "--rows-out", str(rows), "--metric-out", str(met), "--grid-out", str(grid)])
            metrics.append(met)
        allm = pd.concat([pd.read_csv(m) for m in metrics], ignore_index=True)
        allm.to_csv(w / "results" / "metric_summary.csv", index=False)
        log(f"scored {len(metrics)} runs -> metric_summary.csv")

    if "aggregate" in stages:
        aggregate(inst)


def aggregate(inst):
    w = inst["w"]
    df = pd.read_csv(w / "results" / "metric_summary.csv")
    df["T"] = df["T"].astype(int)
    # E0 is T independent: broadcast it to every T for paired comparisons
    e0 = df[df.group == "E0"][["instance", "anchor_set", "method", "label_source", "acc", "cosine", "ssim"]]
    e0 = e0.rename(columns={"acc": "acc_e0", "cosine": "cos_e0", "ssim": "ssim_e0"})
    gains = []
    for (inst_name, trace, anchor, T), g in df[df.group.isin(["E2", "E3", "E4"])].groupby(
            ["instance", "trace", "anchor_set", "T"]):
        base = e0[(e0.instance == inst_name) & (e0.anchor_set == anchor) &
                  (e0.method == "anchor_mean_prior")]
        if base.empty:
            continue
        b = base.iloc[0]
        for _, r in g.iterrows():
            if r.group == "E4" and r.label_source != "public_label":
                continue
            gains.append(dict(instance=inst_name, trace=trace, anchor_set=anchor, T=T,
                              group=r.group, method=r.method, label_source=r.label_source,
                              acc=r.acc, acc_e0=b.acc_e0, gain_acc=r.acc - b.acc_e0,
                              ssim=r.ssim, ssim_e0=b.ssim_e0, gain_ssim=r.ssim - b.ssim_e0,
                              cosine=r.cosine, cosine_e0=b.cos_e0, gain_cosine=r.cosine - b.cos_e0,
                              coverage=r.coverage, fallback_rate=r.fallback_rate))
    pg = pd.DataFrame(gains)
    pg.to_csv(w / "results" / "attack_gain_paired.csv", index=False)

    # aggregate over traces x anchor draws
    grp = pg.groupby(["instance", "group", "method", "label_source", "T"]).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"), acc_min=("acc", "min"), acc_max=("acc", "max"),
        gain_acc_mean=("gain_acc", "mean"), gain_acc_std=("gain_acc", "std"),
        ssim_mean=("ssim", "mean"), gain_ssim_mean=("gain_ssim", "mean"),
        cosine_mean=("cosine", "mean"), gain_cosine_mean=("gain_cosine", "mean"),
        coverage_mean=("coverage", "mean")).reset_index()
    grp.to_csv(w / "results" / "attack_gain_summary.csv", index=False)

    # E1 scored directly from the attacker output (anchors are irrelevant for E1)
    truth = np.load(w / "evaluator_only" / "truths.npz")
    targets, top10 = truth["target_ids"], truth["top10"]
    e1rows = []
    for seed in inst["traces"]:
        for T in [t for t in inst["T_grid"] if t > 0]:
            f = w / "attacker_out" / f"trace_{seed}" / f"T{T}" / "_e1.npz"
            if not f.exists():
                continue
            z = np.load(f)
            t10 = z["e1_top10"]
            hit = sum(len(set(t10[i].tolist()) & set(top10[i].tolist())) for i in range(len(targets)))
            e1rows.append(dict(instance=inst["dataset"], trace=seed, T=T,
                               recall10=hit / (10.0 * len(targets)),
                               coverage=float(np.mean(z["e1_evidence"] > 0)),
                               has_label=float(np.mean(z["e1_has_label"] > 0))))
    if e1rows:
        pd.DataFrame(e1rows).to_csv(w / "results" / "e1_neighbors.csv", index=False)

    # leakage coverage from the trusted traces
    rows = []
    for seed in inst["traces"]:
        tdir = w / "trusted" / "traces" / f"trace_{seed}"
        files = sorted(tdir.glob("leak_q*.npz"))
        L = np.full((inst["N"], inst["G"]), -1, dtype=np.int32)
        lmap, seen = {}, set()
        for qi, f in enumerate(files):
            z = np.load(f)
            cnts = (z["byte_lengths"].astype(np.int64) // 4)
            seg = np.repeat(np.arange(len(z["labels"])), cnts)
            lids = np.empty(len(z["labels"]), dtype=np.int32)
            for j in range(len(z["labels"])):
                b = z["labels"][j].tobytes()
                v = lmap.get(b)
                if v is None:
                    v = len(lmap)
                    lmap[b] = v
                lids[j] = v
            L[z["opened_ids"], seg // inst["T_BUDGET"]] = lids[seg]
            T = qi + 1
            if T in inst["T_grid"] and T > 0:
                known = L >= 0
                rows.append(dict(instance=inst["dataset"], trace=seed, T=T,
                                 opened_labels=len(lmap),
                                 opened_label_ratio=len(lmap) / (inst["G"] * inst["A"] ** 2),
                                 revealed_record_segment_ratio=float(known.mean()),
                                 fully_exposed_id_ratio=float(known.all(axis=1).mean())))
    pd.DataFrame(rows).to_csv(w / "results" / "leakage_coverage.csv", index=False)
    log("aggregate done")


if __name__ == "__main__":
    main()
