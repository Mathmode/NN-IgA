#!/bin/bash
#SBATCH --job-name=nniga_cost_scaling_1d
#SBATCH --array=0-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/cost_scaling_1d_%A_%a.out
#SBATCH --error=logs/cost_scaling_1d_%A_%a.err
#
# Revision v3 (Section 5.7): cost of one online query, one iteration of Algorithm 1 and one
# training step per sample versus the number of DOFs, Experiment 1 (1D/scripts/cost_scaling_1d.py).
# Same environment as the Table 6 timings: 4 cores, --xla_cpu_multi_thread_eigen=false.
#   task 0: p = 2      task 1: p = 3
# Output: ${OUT_DIR}/cost_scaling_1d_p<p>.csv and .json
#
# Submit from the repository root with the icelake node selection of the Table 6 run:
#   mkdir -p logs && sbatch <icelake flags> slurm_v2/cost_scaling_1d.sbatch
# Env: CONDA_ENV (default p1d_v2), PYTHON (default python), OUT_DIR, LEVELS, SMOKE=1

set -eo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
cd "${REPO_ROOT}"
mkdir -p logs
CONDA_ENV="${CONDA_ENV:-p1d_v2}"
if [ -d "$HOME/.conda/envs/${CONDA_ENV}/bin" ]; then
    export PATH="$HOME/.conda/envs/${CONDA_ENV}/bin:$PATH"
fi
PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
export JAX_ENABLE_X64=true
export JAX_PLATFORMS=cpu
export PYTHONUNBUFFERED=1

TASK="${TASK:-${SLURM_ARRAY_TASK_ID:-0}}"
P=$(( TASK + 2 ))
OUT_DIR="${OUT_DIR:-data_results_v2/icelake/cost_scaling}"
LEVELS="${LEVELS:-2 4 8 16 32 64 128 256 512 1024 2048 4096}"
REPEATS=5; MIN_BLOCK=0.2
if [ "${SMOKE:-0}" = "1" ]; then LEVELS="2 16 128"; REPEATS=1; MIN_BLOCK=0.01; fi
mkdir -p "${OUT_DIR}"

echo "=== cost_scaling_1d p=${P} $(date -Iseconds) host=$(hostname) levels=${LEVELS} ==="
"${PYTHON}" -u 1D/scripts/cost_scaling_1d.py --degrees "${P}" --levels ${LEVELS} \
    --repeats "${REPEATS}" --min-block "${MIN_BLOCK}" --out "${OUT_DIR}/cost_scaling_1d_p${P}.csv"
echo "=== cost_scaling_1d p=${P} done $(date -Iseconds) ==="
