import json, os, shutil, subprocess, sys, urllib.request
from pathlib import Path

print("python", sys.version.split()[0])
for p in ["/home/zzp/code", "/home/zzp/data", "/home/zzp/datasets", "/home/zzp/.keras"]:
    print("exists", p, os.path.isdir(p))

home = Path("/home/zzp")
hits = []
for pat in ["**/fashion*", "**/Fashion*"]:
    for root in [home / "code", home / "data", home / "datasets"]:
        if root.exists():
            try:
                hits += [str(p) for p in root.glob(pat)][:10]
            except Exception:
                pass
print("fashion-ish paths:", hits[:20])

print("--- network test ---")
for url in [
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/fashion-mnist.npz",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
    "https://pypi.tuna.tsinghua.edu.cn/simple/",
]:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=20) as r:
            print(url, r.status, r.headers.get("Content-Length"))
    except Exception as e:
        print(url, "ERR", type(e).__name__, e)

print("--- disk ---")
print(subprocess.run(["df", "-h", "/home/zzp"], capture_output=True, text=True).stdout)
