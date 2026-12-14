#!/bin/bash
# v3 pilot: 24 designs (angles 25/30/35 deg x drain 0/15/30/45 m x pump 0/5e-6) x 8 scenarios (first 8 of 32)
# (v2 KL fields + storms, seasonal level U(45,55) m). Coarse graded mesh; FELA bounds with Davis psi=0.
#SBATCH --job-name=mg-v3-pilot
#SBATCH --partition=B720-ibe-compute_28_64
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-191%96
#SBATCH --output=logs/pilot-%A_%a.out
#SBATCH --error=logs/pilot-%A_%a.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH=<DEPS_DIR>:${PYTHONPATH:-}
i=$SLURM_ARRAY_TASK_ID; d=$((i / 8)); s=$((i % 8))
<PYTHON_ENV>/bin/python run_pit_case_v3.py --population population_v2.npz \
  --design "$d" --scenario "$s" --h-surface 2 --grading .5 --h-max 12 --tol .02 --max-adapt 0 \
  --spinup-years 30 --psi 0 --out results/pilot
