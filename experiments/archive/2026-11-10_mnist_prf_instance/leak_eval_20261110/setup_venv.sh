#!/usr/bin/env bash
set -euo pipefail
BASE=/home/zzp/code/cx_scmv_prf_mnist_min_20261110/leak_eval_20261110
rm -rf "$BASE/.venv"
python3 -m venv "$BASE/.venv"
. "$BASE/.venv/bin/activate"
export PIP_DEFAULT_TIMEOUT=60
python -m pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn --upgrade pip setuptools wheel
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn \
  "numpy==2.2.6" "scipy" "scikit-learn" "umap-learn" "POT" "matplotlib" "pandas"
python - <<'PY'
import json, sys
mods = ["numpy", "scipy", "sklearn", "umap", "ot", "matplotlib", "pandas", "numba"]
o = {}
for m in mods:
    try:
        mod = __import__(m)
        o[m] = getattr(mod, "__version__", "ok")
    except Exception as e:
        o[m] = "MISSING:%s" % type(e).__name__
print(sys.version)
print(json.dumps(o, indent=1))
PY
