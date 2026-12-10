#!/usr/bin/env bash
#SBATCH --output=dear/logs/graph_tests/graph_smoke_%j.out
# Submit on the same cluster/environment as measurement_nvtx, e.g.:
# From the repository root, first: mkdir -p dear/logs/graph_tests
# sbatch -N 2 -p gpu --gres=gpu:1 --qos=gpugpu --time=00:05:00 \
#   --exclude=g0052,g0087,g0005 tests/run_training_graph_smoke.sh
set -eo pipefail
export HELIX_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Slurm copies this script to spool. Set the original checkout with --export
# HELIX_GRAPH_PROJECT_DIR=/path/to/repository when submitted through sbatch.
if [[ -n "${HELIX_GRAPH_PROJECT_DIR:-}" ]]; then
    export HELIX_PROJECT_DIR="$HELIX_GRAPH_PROJECT_DIR"
elif [[ ! -f "$HELIX_PROJECT_DIR/dear/measurement_nvtx/env_sczd744.sh" &&
        -f "${SLURM_SUBMIT_DIR:-}/dear/measurement_nvtx/env_sczd744.sh" ]]; then
    export HELIX_PROJECT_DIR="$SLURM_SUBMIT_DIR"
fi
source "$HELIX_PROJECT_DIR/dear/measurement_nvtx/env_sczd744.sh"
: "${SLURM_NNODES:?Run inside a Slurm GPU allocation}"
export HELIX_GRAPH_TEST_NCCL=1 NCCL_GRAPH_MIXING_SUPPORT=0 DEAR_EVENT_SYNC=1 HELIX_NVTX=0
export DEAR_TRAINING_GRAPH=off DEAR_TRAINING_GRAPH_WARMUP=4 DEAR_FORWARD_UPDATE_GRAPH=off
export DEAR_BACKWARD_ENCODE_GRAPH=off
export DEAR_AG_SUBMIT_MODE="${DEAR_AG_SUBMIT_MODE:-all}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$HELIX_PROJECT_DIR/dear:$HELIX_PROJECT_DIR/tests:${PYTHONPATH:-}"
export HELIX_REPORT_DIR="$HELIX_PROJECT_DIR/dear/logs/graph_tests/training_graph_unit_${SLURM_JOB_ID}"
mkdir -p "$HELIX_REPORT_DIR"
scontrol show hostnames "$SLURM_JOB_NODELIST" | awk '{print $0 " slots=1"}' > "$HELIX_REPORT_DIR/hosts"
mpi=("$MPIPATH/bin/mpirun" --prefix "$MPIPATH" -np "$SLURM_NNODES"
     --bind-to none --map-by slot --hostfile "$HELIX_REPORT_DIR/hosts")
if [[ -n "${HELIX_MPI_TCP_IF_INCLUDE:-}" ]]; then
    mpi+=(--mca btl_tcp_if_include "$HELIX_MPI_TCP_IF_INCLUDE")
fi
for key in PATH LD_LIBRARY_PATH PYTHONPATH HELIX_GRAPH_TEST_NCCL NCCL_GRAPH_MIXING_SUPPORT \
           DEAR_EVENT_SYNC HELIX_NVTX HELIX_REPORT_DIR PYTHONUNBUFFERED NCCL_SOCKET_IFNAME \
           NCCL_IB_HCA NCCL_IB_GID_INDEX NCCL_IB_DISABLE NCCL_DEBUG NCCL_LAUNCH_MODE UCX_MEMTYPE_CACHE \
           DEAR_TRAINING_GRAPH DEAR_TRAINING_GRAPH_WARMUP DEAR_FORWARD_UPDATE_GRAPH DEAR_BACKWARD_ENCODE_GRAPH DEAR_AG_SUBMIT_MODE; do
    mpi+=(-x "$key")
done
if [[ "${1:-}" == --bert || "${1:-}" == --bert-module || "${1:-}" == --bert-backward ]]; then
    # Integration smoke only: 35 real batches, not a performance/convergence run.
    if [[ "$1" == --bert-backward ]]; then
        "${mpi[@]}" "$PYTHON" -u "$HELIX_PROJECT_DIR/tests/test_backward_encode_graph.py"
        export DEAR_TRAINING_GRAPH=off DEAR_FORWARD_UPDATE_GRAPH=module DEAR_BACKWARD_ENCODE_GRAPH=module
        export DEAR_ATTENTION_BACKEND=eager DEAR_LOSS_LOG_AFTER_STEP=1 DEAR_EMBEDDING_BACKWARD=chunked
        mpi+=(-x DEAR_ATTENTION_BACKEND -x DEAR_LOSS_LOG_AFTER_STEP -x DEAR_EMBEDDING_BACKWARD)
    elif [[ "$1" == --bert-module ]]; then
        export DEAR_TRAINING_GRAPH=off DEAR_FORWARD_UPDATE_GRAPH=module
    else
        export DEAR_TRAINING_GRAPH=full
    fi
    cd "$HELIX_PROJECT_DIR/dear"
    exec "${mpi[@]}" "$PYTHON" -u bert_benchmark.py \
        --model bert_base --batch-size 4 --sentence-len 16 \
        --num-warmup-batches 2 --num-batches-per-iter 4 --num-iters 8 \
        --threshold 67108864 --loss-log-every 1 --compressor halfrankk \
        --density 0.125 --compress-rank 2 --compress-warmup 4 --compress-refresh-k 0 \
        --rank-schedule fixed --embedding-policy word --active-prefix-enabled 1 \
        --nvtx-capture-steps 0 --overlap-console 0
elif [[ "${1:-}" == --embedding ]]; then
    exec "${mpi[@]}" "$PYTHON" -u "$HELIX_PROJECT_DIR/tests/test_graph_embedding.py"
elif [[ "${1:-}" == --backward-unit ]]; then
    exec "${mpi[@]}" "$PYTHON" -u "$HELIX_PROJECT_DIR/tests/test_backward_encode_graph.py"
elif (($# == 0)); then
    exec "${mpi[@]}" "$PYTHON" -u "$HELIX_PROJECT_DIR/tests/test_training_graph.py"
else
    echo 'Usage: run_training_graph_smoke.sh [--bert|--bert-module|--bert-backward|--backward-unit|--embedding]' >&2
    echo 'Performance AB: submit dear/measurement_nvtx/backward_encode_ab.sbatch from the repository root.' >&2
    exit 2
fi
