"""Run an attack script under a CPython audit hook (PEP 578) with a file allow/deny list.

Every ``open`` outside the allow-list fails with PermissionError and the trail is logged.
This prevents accidental reads of trusted material (targets, keys, codebook, plaintext DB);
it is NOT an operating-system isolation boundary against a malicious process.

    python -m security.kpa.sandbox --allow V --allow O --deny W/trusted --deny W/evaluator_only \
        --log O/sandbox.json --module security.kpa.attacks -- basic --view V --out O/basic
"""
import argparse
import json
import os
import runpy
import sys

STATE = {"opened": [], "denied": []}


def install(allows, denies, log_path):
    import site
    auto = {sys.prefix, sys.base_prefix, os.path.dirname(os.path.realpath(sys.executable))}
    try:
        auto.update(site.getsitepackages())
        auto.add(site.getusersitepackages())
    except Exception:
        pass
    code_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    allows = list(allows) + [p for p in auto if p and os.path.isdir(p)] + [code_root]
    allows.append(os.path.dirname(os.path.realpath(log_path)))
    allow = [os.path.realpath(p) for p in allows]
    deny = [os.path.realpath(p) for p in denies]
    sys_ok = ("/usr/", "/lib/", "/lib64/", "/etc/", "/proc/", "/sys/", "/dev/", "/opt/conda",
              os.path.expanduser("~/miniconda3"), os.path.expanduser("~/.local/lib"))

    def under(p, roots):
        return any(p == r or p.startswith(r + os.sep) for r in roots)

    def hook(event, args):
        if event != "open":
            return
        path = args[0]
        if isinstance(path, int):
            return
        try:
            p = os.path.realpath(str(path))
        except Exception:
            return
        if under(p, deny):
            STATE["denied"].append(p)
            raise PermissionError(f"[sandbox] read denied: {p}")
        if under(p, allow):
            STATE["opened"].append(p)
            return
        if p.startswith(sys_ok):
            return
        STATE["denied"].append(p)
        raise PermissionError(f"[sandbox] path outside allow-list: {p}")

    sys.addaudithook(hook)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow", action="append", default=[])
    ap.add_argument("--deny", action="append", default=[])
    ap.add_argument("--log", required=True)
    ap.add_argument("--module", required=True, help="python module to run, e.g. security.kpa.attacks")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.realpath(args.log)), exist_ok=True)
    install(args.allow, args.deny, args.log)
    sys.argv = [args.module] + [a for a in args.rest if a != "--"]
    try:
        runpy.run_module(args.module, run_name="__main__", alter_sys=True)
    finally:
        with open(args.log, "w") as f:
            json.dump({"opened_unique": sorted(set(STATE["opened"]))[:5000],
                       "n_opened": len(set(STATE["opened"])), "denied": sorted(set(STATE["denied"]))}, f, indent=1)


if __name__ == "__main__":
    main()
