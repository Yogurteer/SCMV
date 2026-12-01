import glob, json, os, subprocess, sys
venv = "/home/zzp/code/cx_scmv_prf_mnist_min_20261110/kpa_eval_20261110/.venv/bin/python"
print("venv exists:", os.path.exists(venv))
if os.path.exists(venv):
    code = (
        "import json,sys\n"
        "mods=['numpy','scipy','sklearn','umap','ot','matplotlib','pandas','numba','torch','lpips','clip']\n"
        "o={}\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod=__import__(m); o[m]=getattr(mod,'__version__','ok')\n"
        "    except Exception as e:\n"
        "        o[m]='MISSING'\n"
        "print(sys.version); print(json.dumps(o,indent=1))\n"
    )
    p = subprocess.run([venv, "-c", code], capture_output=True, text=True)
    print(p.stdout, p.stderr)
print("--- model_deps ---")
for d in sorted(glob.glob("/home/zzp/code/cx_scmv_prf_mnist_min_20261110/kpa_eval_20261110/model_deps/*")):
    print(d)
print("--- model_cache ---")
for d in sorted(glob.glob("/home/zzp/code/cx_scmv_prf_mnist_min_20261110/kpa_eval_20261110/model_cache/**/*", recursive=True))[:30]:
    print(d)
print("--- pip config ---")
for p in ["/home/zzp/.pip/pip.conf", "/home/zzp/.config/pip/pip.conf", "/etc/pip.conf"]:
    if os.path.exists(p):
        print(p); print(open(p).read())
