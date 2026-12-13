#!/bin/bash
#SBATCH --job-name=kappa-cpu
#SBATCH --output=thermal_conductivity/runs/logs/%x-%j.out
#SBATCH --account=m5370
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --cpus-per-task=256
#SBATCH --time=24:00:00
# Stage 4 only (run_kappa.py, phono3py RTA/LBTE) on a full Perlmutter CPU node (128 cores), for tag dirs whose relax + FC3
# forces already exist (GPU job with KAPPA_STOP_AFTER_FORCES=1). phono3py's OpenMP kernels are CPU-only, so this keeps the
# GPU node free. Submit from workflow/:
#   sbatch --job-name=kappa-<cell> thermal_conductivity/sbatch/kappa_cpu_perlmutter.sbatch thermal_conductivity/runs/<run_id>/<tag> [...]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="${KAPPA_CONDA_PY:-$HOME/.conda/envs/phonon-env/bin/python3}"
export OMP_NUM_THREADS="${KAPPA_OMP:-128}" OMP_PLACES=cores OMP_PROC_BIND=spread
echo "host $(hostname)  job ${SLURM_JOB_ID:-?}  phono3py $($PY -c 'import phono3py;print(phono3py.__version__)')  OMP $OMP_NUM_THREADS"
# KAPPA_SCRIPT (default thermal_conductivity/run_kappa.py) selects the stage-4 script, e.g. "thermal_conductivity/bulk_kappa.py kappa"
# Split RTA (run_kappa.py only): submit as an array with KAPPA_NPARTS=N (task i runs --part i/N), then one job with
# KAPPA_ARGS=--assemble and --dependency=afterok:<array id>, e.g.
#   sbatch --array=1-4 --export=ALL,KAPPA_NPARTS=4 --job-name=kpart-<cell> thermal_conductivity/sbatch/kappa_cpu_perlmutter.sbatch <tag dir>
#   sbatch --dependency=afterok:<id> --time=02:00:00 --export=ALL,KAPPA_ARGS=--assemble --job-name=kasm-<cell> thermal_conductivity/sbatch/kappa_cpu_perlmutter.sbatch <tag dir>
EXTRA="${KAPPA_ARGS:-}"
if [ -n "${KAPPA_NPARTS:-}" ]; then
  [ -n "${SLURM_ARRAY_TASK_ID:-}" ] || { echo "KAPPA_NPARTS set but not an array job"; exit 1; }
  EXTRA="$EXTRA --part ${SLURM_ARRAY_TASK_ID}/${KAPPA_NPARTS}"
fi
[ -z "$EXTRA" ] || echo "extra args: $EXTRA"
for T in "$@"; do
  TD="$(cd "$T" && pwd)"
  for f in relaxed/POSCAR fc3/forces_fc3.npz; do [ -f "$TD/$f" ] || { echo "missing $TD/$f"; exit 1; }; done
  echo "=================== $TD  ($(date))"
  $PY -u ${KAPPA_SCRIPT:-thermal_conductivity/run_kappa.py} $EXTRA "$TD"   # unquoted: KAPPA_SCRIPT may carry a subcommand
done
echo "done $(date)"
