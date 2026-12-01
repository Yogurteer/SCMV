"""Orchestrator for the SCMV x LFW-10K reconstruction mini experiment.

Stages:
  extract  parallel ArcFace extraction over the LFW funneled archive (trusted)
  finalize merge shards -> 10,000 DB + 400 held-out queries, permutation, quantisation
  build    new 512-D SCMV-PRF v1.1 instance (EDB, codebook, tables)
  verify   exact ciphertext arithmetic audit (decrypt == plaintext, no wrap)
  setup    freeze 16 unknown targets and rho=1% anchors
  trace    real two-round protocol, T=50, record the legitimate server view
  export   whitelist-only attacker_inputs + content validation
  attack   sandboxed E3 reconstruction -> attack_out/pred_e3.npz (then frozen)
  tests    audit suite (disjointness, no target truth, runtime isolation, replay)
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from instances import load_instance, log, write_json

SRC = Path(__file__).resolve().parent
ROOT = SRC.parents[1]
PY = sys.executable
ALL = ["extract", "finalize", "build", "verify", "setup", "trace", "export", "attack", "tests"]


def run(cmd, cwd=None, env=None, logname=None):
    e = dict(os.environ)
    e.update({"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"})
    e.pop("http_proxy", None)
    e.pop("https_proxy", None)
    if env:
        e.update(env)
    p = subprocess.run([str(c) for c in cmd], cwd=str(cwd or SRC), env=e,
                       capture_output=True, text=True)
    if logname:
        (ROOT / "logs" / logname).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    if p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:])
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
           "--deny", str(inst["root"] / "data"),
           "--log", str(logf),
           "--script", str(SRC / script), "--"] + extra
    return run(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="lfw")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    stages = ALL if args.stages == "all" else args.stages.split(",")

    # building the instance must happen before load_instance(): config.json/EDB_manifest
    # do not exist yet on a fresh checkout.
    if "build" in stages:
        if (ROOT / "client" / "master.key").exists() and not args.force:
            log("instance already built (master.key present), skip build")
        else:
            run([PY, str(ROOT / "src/build.py")], cwd=ROOT / "src", logname="build.log")
            log("instance built")

    inst = load_instance(args.instance)
    w = inst["w"]

    if "extract" in stages:
        if list((ROOT / "data").glob("_shard_*.npz")) and not args.force:
            log("shards exist, skip extraction")
        else:
            procs = []
            for s in range(args.nshards):
                lp = open(ROOT / "logs" / f"extract_shard_{s:02d}.log", "wb")
                procs.append((subprocess.Popen(
                    [PY, str(ROOT / "src/prepare_lfw.py"), "--stage", "extract",
                     "--shard", str(s), "--nshards", str(args.nshards)],
                    stdout=lp, stderr=subprocess.STDOUT, cwd=str(ROOT),
                    env={**os.environ, "OMP_NUM_THREADS": "8", "ORT_NUM_THREADS": "8"}), lp))
            for p, lp in procs:
                if p.wait() != 0:
                    raise RuntimeError("extraction shard failed; see logs/extract_shard_*.log")
                lp.close()
            log("extraction complete")

    if "finalize" in stages:
        run([PY, str(ROOT / "src/prepare_lfw.py"), "--stage", "finalize"], cwd=ROOT,
            logname="finalize.log")
        log("finalize complete")

    if "build" in stages:
        pass  # already done above, before load_instance()

    if "verify" in stages:
        run([PY, str(SRC / "verify_edb.py"), "--instance", args.instance], logname="verify.log")
        log("arithmetic audit passed")

    if "setup" in stages:
        if not (w / "evaluator_only" / "truths.npz").exists() or args.force:
            run([PY, str(SRC / "trusted_setup.py"), "--instance", args.instance]
                + (["--force"] if args.force else []), logname="setup.log")
            log("targets/anchors frozen")

    if "trace" in stages:
        for k, seed in enumerate(inst["traces"]):
            d = w / "trusted" / "traces" / f"trace_{seed}"
            if d.exists() and any(d.glob("leak_q*.npz")) and not args.force:
                log(f"trace {seed} exists, skip")
                continue
            run([PY, str(SRC / "gen_trace.py"), "--instance", args.instance,
                 "--seed", str(seed), "--n-queries", str(int(inst["n_queries"])),
                 "--pool-base", str(9400000 + k * 10000)],
                logname=f"trace_{seed}.log")
            log(f"trace {seed} generated")

    if "export" in stages:
        run([PY, str(SRC / "export_whitelist.py"), "--instance", args.instance, "--force"],
            logname="export.log")
        log("attacker_inputs exported and validated")

    if "attack" in stages:
        # one E3 run per (anchor set, T); rho=1% is the main arm, rho=10% the sensitivity arm
        for af in sorted(p.name for p in (w / "trusted" / "anchors").glob("*.npz")):
            tag = af[:-4]
            for T in [t for t in inst["T_grid"] if t > 0]:
                outdir = w / "attack_out" / f"T{T}_{tag}"
                sandboxed(inst, "attack_e3.py",
                          ["--inputs", str(w / "attacker_inputs"), "--outdir", str(outdir),
                           "--trace", f"trace_{inst['traces'][0]}", "--T", str(T),
                           "--anchors", af],
                          outdir, f"attack_T{T}_{tag}")
                log(f"E3 attack done for T={T}, anchors={tag}")
        main = w / "attack_out" / f"T{max(inst['T_grid'])}_rho0.01_draw0" / "pred_e3.npz"
        final = w / "attack_out" / "pred_e3.npz"
        if main.exists() and not final.exists():
            os.link(main, final)
            log("main pred_e3.npz (rho=1%) frozen")

    if "tests" in stages:
        run([PY, str(SRC / "tests.py"), "--instance", args.instance], logname="tests.log")
        log("audit tests complete")

    log(f"stages done: {stages}")


if __name__ == "__main__":
    main()
