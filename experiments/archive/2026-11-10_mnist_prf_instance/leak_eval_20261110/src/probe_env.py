import json, shutil, subprocess, sys
print("python", sys.version)
mods = ["numpy", "scipy", "sklearn", "umap", "ot", "matplotlib", "pandas", "numba", "torch", "PIL"]
out = {}
for m in mods:
    try:
        mod = __import__(m)
        out[m] = getattr(mod, "__version__", "ok")
    except Exception as e:
        out[m] = "MISSING: %s" % type(e).__name__
print(json.dumps(out, indent=2))
print("conda/venv:", sys.prefix)
print("pip:", shutil.which("pip3"), shutil.which("conda"), shutil.which("uv"))
for p in [sys.executable]:
    print("exe", p)
