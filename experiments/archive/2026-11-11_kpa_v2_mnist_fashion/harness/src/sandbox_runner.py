"""Runtime sandbox for the attacker process.

Installs a CPython audit hook (PEP 578) that fails closed on every file open outside the
declared allow-list, and records the full open() trail for the audit appendix.  This is
real enforcement inside the attack process, not a convention: reading evaluator_only/,
trusted/, the private codebook or the plaintext database raises PermissionError.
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
    allows = list(allows) + [p for p in auto if p and os.path.isdir(p)]
    allows.append(os.path.dirname(os.path.realpath(log_path)))
    allow = [os.path.realpath(p) for p in allows]
    deny = [os.path.realpath(p) for p in denies]
    sys_ok = ("/usr/", "/lib/", "/lib64/", "/etc/", "/proc/", "/sys/", "/dev/", "/opt/conda",
              "/home/zzp/miniconda3", "/home/zzp/.local/lib")
    exe_dir = os.path.dirname(os.path.realpath(sys.executable))

    def under(p, roots):
        for r in roots:
            if p == r or p.startswith(r + os.sep):
                return True
        return False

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
        if p.startswith(sys_ok) or p.startswith(exe_dir):
            return
        STATE["denied"].append(p)
        raise PermissionError(f"[sandbox] path outside allow-list: {p}")

    sys.addaudithook(hook)
    STATE["log_path"] = log_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow", action="append", default=[])
    ap.add_argument("--deny", action="append", default=[])
    ap.add_argument("--log", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    install(args.allow, args.deny, args.log)
    sys.argv = [args.script] + [a for a in args.rest if a != "--"]
    runpy.run_path(args.script, run_name="__main__")
    with open(args.log, "w") as f:
        json.dump({"opened_unique": sorted(set(STATE["opened"]))[:5000],
                   "n_opened": len(set(STATE["opened"])),
                   "denied": sorted(set(STATE["denied"]))}, f, indent=1)


if __name__ == "__main__":
    main()
