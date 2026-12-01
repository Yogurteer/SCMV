"""Shared paths/utilities for the leakage evaluation (experiments A/B)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110")
OUT = Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110/leak_eval_20261110")
SRC = Path(__file__).resolve().parent
RAW = OUT / "raw"
REF = OUT / "reference"
FIG = OUT / "figures"
RES = OUT / "results"
VIEWS = OUT / "views"
for d in (RAW, REF, FIG, RES, VIEWS):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "src"))

SEED = 20261110
G = 8
A = 50
T_BUDGET = 75
B_CAND = 300
N = 100000
H = 800
D = 784


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def write_json(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
