#!/bin/bash
# Refine undecided v3 cases (1 m graded mesh, one adaptive pass) from saved groundwater fields.
# LIST = file of case JSON paths (one per line); POP = population used by those cases.
# submit with: sbatch --array=0-<lines-1>%48 --export=ALL,LIST=<file>,POP=<npz>,OUT=<dir> hpc/refine_v3.sbatch
#SBATCH --job-name=mg-v3-audit
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/audit-%A_%a.out
#SBATCH --error=logs/audit-%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH=<DEPS_DIR>:${PYTHONPATH:-}
<PYTHON_ENV>/bin/python refine_v3.py --list "$LIST" --population "$POP" --out "$OUT" \
  --h-surface 2 --grading .5 --h-max 12 --tol .02 --max-adapt 0 --order ub
