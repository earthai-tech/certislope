#!/bin/bash
# v3 main study, one block of the sequential design. Task list (one "design scenario" per line)
# made by make_tasks_v3.py; submit with: sbatch --array=0-<lines-1>%96 --export=ALL,LIST=<file> hpc/main_v3.sbatch
# 128-scenario main population (seed 662607, own seasonal-level stream). Same settings as pilot 108020.
#SBATCH --job-name=mg-v3-main
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=logs/main-%A_%a.out
#SBATCH --error=logs/main-%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH=<DEPS_DIR>:${PYTHONPATH:-}
read -r d s < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")
<PYTHON_ENV>/bin/python run_pit_case_v3.py --population population_main.npz \
  --design "$d" --scenario "$s" --h-surface 2 --grading .5 --h-max 12 --tol .02 --max-adapt 0 \
  --spinup-years 30 --psi 0 --out results/main
