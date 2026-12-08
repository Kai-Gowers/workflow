#!/bin/bash
#SBATCH --job-name=raman-gamma
#SBATCH --output=raman/runs/logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
# Perlmutter, shared GPU QOS, 1x A100. Submit from workflow/; all arguments go to raman/model_gamma.py, e.g.
#   sbatch --job-name=raman-small raman/sbatch/model_gamma_perlmutter.sbatch --source builder MoS2_twist_m2_near0
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/../nequix"
export UV_NO_SYNC=1
export UV_CACHE_DIR="$SCRATCH/.cache/uv"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "host $(hostname) job ${SLURM_JOB_ID:-?} $(date)"
uv run python -u ../workflow/raman/model_gamma.py "$@"
echo "done $(date)"
