#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=<DEPS_DIR>
P=<PYTHON_ENV>/bin/python
V="default_1e-9 static_reg_1e-7"
$P ub_diag.py --case results/main/v3_d15_s098.json --population population_main.npz --frame 3 --h-surface 1 --F 1.24 1.30 --variants $V
for cf in v3_d12_s015:4 v3_d13_s015:3 v3_d14_s036:2 v3_d02_s117:3 v3_d15_s099:4; do
  $P ub_diag.py --case results/main/${cf%%:*}.json --population population_main.npz --frame ${cf##*:} --h-surface 2 --F 1.25 1.30 1.35 --variants $V
done
