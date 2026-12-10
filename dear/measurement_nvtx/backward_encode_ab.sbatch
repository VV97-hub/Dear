#!/usr/bin/env bash
#SBATCH --output=dear/logs/nvtx/backward_module_ab_%j.out
# Formal performance experiment; submit from repository root after mkdir -p dear/logs/nvtx:
# sbatch -N 4 -p gpu --gres=gpu:1 --qos=gpugpu --time=00:30:00 \
#   --exclude=g0052,g0087,g0005 dear/measurement_nvtx/backward_encode_ab.sbatch
set -eo pipefail
export HELIX_PROJECT_DIR="${HELIX_GRAPH_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ ! -f "$HELIX_PROJECT_DIR/dear/measurement_nvtx/env_sczd744.sh" ]]; then
    echo 'Submit from repository root or set HELIX_GRAPH_PROJECT_DIR to the checkout.' >&2
    exit 2
fi
source "$HELIX_PROJECT_DIR/dear/measurement_nvtx/env_sczd744.sh"
: "${SLURM_NNODES:?Run inside a Slurm allocation}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$HELIX_PROJECT_DIR/dear:${PYTHONPATH:-}"
export HELIX_REPORT_DIR="$HELIX_PROJECT_DIR/dear/logs/nvtx/BWD_MODULE_AB_${SLURM_JOB_ID}"
mkdir -p "$HELIX_REPORT_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" | awk '{print $0 " slots=1"}' > "$HELIX_REPORT_DIR/hosts"
exec "$PYTHON" -u "$HELIX_PROJECT_DIR/dear/measurement_nvtx/run_backward_encode_ab.py" "$@"
