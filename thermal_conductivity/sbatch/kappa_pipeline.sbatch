#!/bin/bash
#SBATCH --job-name=kappa
#SBATCH --output=thermal_conductivity/runs/logs/%x-%j.out
#SBATCH --partition=short
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#
# Chains stages 1-4 for each tag dir (runs/<run_id>/<tag>), skipping stages whose outputs already exist (resumable).
# Submit from workflow/ (the --output path is relative), one cell per job, job name = <cell>-<tag>:
#   mkdir -p thermal_conductivity/runs/logs
#   sbatch --job-name=MoS2_bilayer_3R-v5e20 thermal_conductivity/sbatch/kappa_pipeline.sbatch \
#          thermal_conductivity/runs/MoS2_bilayer_3R__healthy/pft-v5-tmd-cellrelax-omat-baresub-e20_d3
# Optional: --export=ALL,KAPPA_STOP_AFTER_FORCES=1 stops after the FC3 forces (stage 4 then runs via kappa_cpu_perlmutter.sbatch).
# Optional: --export=ALL,KAPPA_FDCHECK=1 also runs the analytic-vs-finite-difference Hessian check after stage 2.
# (SBATCH_EXPORT=none on this cluster: pass variables with --export=ALL,VAR=..., never as an env prefix.)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
WF="$(pwd)"
TC="$WF/thermal_conductivity"
NEQ="$WF/../nequix"
PY="${KAPPA_CONDA_PY:-/projects/twist2d/gowers/miniconda3/bin/python3}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
echo "host $(hostname)  job ${SLURM_JOB_ID:-?}  phono3py $($PY -c 'import phono3py;print(phono3py.__version__)')"
nvidia-smi -L 2>/dev/null || true

for T in "$@"; do
  TD="$(cd "$T" && pwd)"
  echo "=================== $TD  ($(date))"
  [ -f "$TD/relaxed/POSCAR" ]            || (cd "$NEQ" && uv run python -u "$TC/model_forces.py" relax "$TD")
  [ -f "$TD/fc3/supercells.extxyz" ]     || "$PY" -u "$TC/make_fc3_disps.py" "$TD"
  if [ "${KAPPA_FDCHECK:-0}" = "1" ] && [ ! -f "$TD/fdcheck.json" ]; then
    (cd "$NEQ" && uv run python -u "$TC/model_forces.py" fdcheck "$TD")
  fi
  [ -f "$TD/fc3/forces_fc3.npz" ]        || (cd "$NEQ" && uv run python -u "$TC/model_forces.py" forces "$TD")
  if [ "${KAPPA_STOP_AFTER_FORCES:-0}" = "1" ]; then echo "stop after forces (run_kappa in a separate CPU job)"; continue; fi
  "$PY" -u "$TC/run_kappa.py" "$TD"
done
echo "done $(date)"
