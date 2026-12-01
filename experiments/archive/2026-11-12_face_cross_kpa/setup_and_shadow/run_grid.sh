#!/usr/bin/env bash
set -euo pipefail
cd /home/zzp/code/cx_scmv_face_cross_kpa_gpu3h_20261112
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=./venv/bin/python
for rho in 0 0.001 0.01 0.05; do
  for T in 0 10 50 200 1000; do
    if [[ "$rho" == 0.01 && "$T" == 1000 ]]; then continue; fi
    tag=random_rho${rho}_T${T}; view=work/lfw/views/$tag; out=work/lfw/attacks/$tag
    $PY export_cross_view.py --rho "$rho" --T "$T"
    $PY harness/src/sandbox_runner.py --allow attack_cross.py --allow harness/src --allow "$view" --allow "$out/basic" --deny trusted --deny inputs --deny client --deny audit --deny work/lfw/trusted --deny work/lfw/evaluator_only --log "work/lfw/logs/basic_${rho}_${T}.json" --script attack_cross.py -- --view "$view" --out "$out/basic"
    if [[ "$rho" != 0 && "$T" != 0 ]]; then
      $PY harness/src/sandbox_runner.py --allow attack_public_cross.py --allow "$view" --allow "$out" --deny trusted --deny inputs --deny client --deny audit --deny work/lfw/trusted --deny work/lfw/evaluator_only --log "work/lfw/logs/public_${rho}_${T}.json" --script attack_public_cross.py -- --view "$view" --basic-out "$out/basic" --out "$out/public"
    fi
    $PY score_cross.py --view "$view" --basic "$out/basic" --public "$out/public" --out "work/lfw/metrics/$tag"
  done
done
