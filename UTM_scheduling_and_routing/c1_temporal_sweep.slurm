#!/bin/bash
#SBATCH --account=dtiwari2-ic
#SBATCH --partition=IllinoisComputes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:15:00
#SBATCH --job-name=c1-temporal
#SBATCH --output=slurm_logs/c1-temporal-%A-%a.out
#SBATCH --error=slurm_logs/c1-temporal-%A-%a.err
#SBATCH --array=0-199%20

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

SCENARIO_ROOT="${SCENARIO_ROOT:-$SLURM_SUBMIT_DIR/scenarios_new/nwp10_na8}"
SWEEP_OUTPUT="${SWEEP_OUTPUT:-$SCENARIO_ROOT/c1_temporal_cluster_sweep}"
PYTHON_BIN="${PYTHON_BIN:-/projects/illinois/eng/mechse/salapaka/dhananjay/.venv/bin/python}"
TIME_LIMIT="${TIME_LIMIT:-3600}"

export MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
    exit 1
fi

"$PYTHON_BIN" c1_temporal_cluster.py solve \
    --scenario-root "$SCENARIO_ROOT" \
    --output-dir "$SWEEP_OUTPUT" \
    --task-index "$SLURM_ARRAY_TASK_ID" \
    --time-limit "$TIME_LIMIT"
