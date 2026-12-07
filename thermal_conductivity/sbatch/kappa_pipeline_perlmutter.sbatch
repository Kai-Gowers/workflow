#!/bin/bash
#SBATCH --job-name=kappa
#SBATCH --output=thermal_conductivity/runs/logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
# Perlmutter wrapper (2026-12-07): shared GPU QOS, 1x A100. Runs the UNCHANGED Andromeda body kappa_pipeline.sbatch
# (its #SBATCH lines are ignored when exec'd by bash) with the NERSC phonon-env python (phono3py 4.4.0 = phonopy 4.4.0 there).
# Submit from workflow/, same positional args:
#   mkdir -p thermal_conductivity/runs/logs
#   sbatch --job-name=<cell>-<tag> thermal_conductivity/sbatch/kappa_pipeline_perlmutter.sbatch thermal_conductivity/runs/<run_id>/<tag>
# Env vars via --export=ALL,VAR=... (e.g. KAPPA_FDCHECK=1).
cd "$SLURM_SUBMIT_DIR"
export UV_NO_SYNC=1                        # use nequix's existing .venv; never sync on a compute node
export UV_CACHE_DIR="$SCRATCH/.cache/uv"   # $HOME (DVS) refuses flock on compute nodes
export KAPPA_CONDA_PY="${KAPPA_CONDA_PY:-$HOME/.conda/envs/phonon-env/bin/python3}"
exec bash thermal_conductivity/sbatch/kappa_pipeline.sbatch "$@"
