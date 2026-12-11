#!/bin/bash
#SBATCH --job-name=kforces-bulk
#SBATCH --output=thermal_conductivity/runs/logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
# bulk_kappa.py stages relax (uv, GPU) -> disps (phonon-env) -> forces (uv, GPU); kappa then runs on a CPU node via
# kappa_cpu_perlmutter.sbatch with KAPPA_SCRIPT="thermal_conductivity/bulk_kappa.py kappa". Submit from workflow/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1 UV_CACHE_DIR="$SCRATCH/.cache/uv"
PY="${KAPPA_CONDA_PY:-$HOME/.conda/envs/phonon-env/bin/python3}"
TC="$(pwd)/thermal_conductivity"
TD="$(cd "$1" && pwd)"
nvidia-smi -L 2>/dev/null || true
[ -f "$TD/relaxed/POSCAR" ]        || (cd ../nequix && uv run python -u "$TC/bulk_kappa.py" relax "$TD")
[ -f "$TD/fc3/supercells.extxyz" ] || "$PY" -u "$TC/bulk_kappa.py" disps "$TD"
[ -f "$TD/fc3/forces_fc3.npz" ]    || (cd ../nequix && uv run python -u "$TC/bulk_kappa.py" forces "$TD")
echo "done $(date)"
