#!/bin/bash
# Simplified Bishop on the stored groundwater fields of the v3 main study.
# One task per design (0-23). Submit from bishop_20261212/:
#   sbatch --array=0-23 bishop_v3.sbatch
# Smoke test (login node, d00 s000): 4.5 s per case, 105 MB.
#SBATCH --job-name=mg-v3-bishop
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/bishop-%A_%a.out
#SBATCH --error=logs/bishop-%A_%a.err
#SBATCH --chdir=<RUN_DIR>/bishop_20261212
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<RUN_DIR>
export PYTHONPATH=$R/bishop_20261212:$R:<DEPS_DIR>
<PYTHON_ENV>/bin/python bishop_shard_v3.py \
  --shard "$SLURM_ARRAY_TASK_ID" --nshards 1 \
  --design "$SLURM_ARRAY_TASK_ID" --results "$R/results/main" \
  --population "$R/population_main.npz" --out out
