#!/usr/bin/env bash
# Invoked by profile_rank.sh after its CPU sampling preflight. One MPI rank per node.
set -euo pipefail
: "${NSYS_BIN:?}" "${HELIX_REPORT_DIR:?}" "${VCLOCK_PEERS:?}" "${VCLOCK_DOMAIN_ID:?}"
: "${VCLOCK_SOCKET_DIRECTORY:?}" "${VCLOCK_PORT:?}" "${HELIX_VCLOCK_WORKERS:?}"
rank="${OMPI_COMM_WORLD_RANK:?}"
node="$(hostname -s)"
provider="$(dirname -- "$NSYS_BIN")/plugins/vclock/vclock_plugin"
logs="$HELIX_REPORT_DIR/vclock"
mkdir -p "$logs"
if [[ ! -x "$provider" ]]; then
    echo "[rank $rank] vClock provider is missing: $provider" >&2
    exit 1
fi
if [[ ! "$HELIX_VCLOCK_WORKERS" =~ ^[0-9]+$ ]] || ((HELIX_VCLOCK_WORKERS < 2)); then
    echo "[rank $rank] vClock requires at least two workers" >&2
    exit 2
fi
if [[ ! "$VCLOCK_DOMAIN_ID" =~ ^[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$ ]]; then
    echo "[rank $rank] Invalid vClock domain UUID" >&2
    exit 2
fi
if [[ -e "$VCLOCK_SOCKET_DIRECTORY" ]]; then
    echo "[rank $rank] Refusing to reuse an existing vClock socket directory" >&2
    exit 1
fi
peers=()
IFS=',' read -r -a hosts <<< "$VCLOCK_PEERS"
for host in "${hosts[@]}"; do
    if [[ "$host" != "$node" ]]; then peers+=("$host"); fi
done
if ((${#peers[@]} != HELIX_VCLOCK_WORKERS - 1)); then
    echo "[rank $rank] Peer list does not match this node allocation" >&2
    exit 1
fi
peer_list="$(IFS=,; echo "${peers[*]}")"
mkdir -p "$VCLOCK_SOCKET_DIRECTORY"
provider_pid=''
profiler_pid=''
cleanup() {
    if [[ -n "$profiler_pid" ]]; then
        kill "$profiler_pid" 2>/dev/null || true
        wait "$profiler_pid" 2>/dev/null || true
    fi
    if [[ -n "$provider_pid" ]]; then
        kill "$provider_pid" 2>/dev/null || true
        wait "$provider_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# This function is invoked in the background: exec keeps $! as the actual PID,
# and clearing the child environment leaves this wrapper's MPI settings intact.
start_vclock_process() {
    local variable
    for variable in "${!VCLOCK_@}"; do unset "$variable"; done
    exec "$@"
}
start_vclock_process "$provider" --peers "$peer_list" --listen 0.0.0.0 --port "$VCLOCK_PORT" \
    --domain-id "$VCLOCK_DOMAIN_ID" --socket-dir "$VCLOCK_SOCKET_DIRECTORY" \
    > "$logs/provider_rank${rank}.log" 2>&1 &
provider_pid=$!
sleep 1
kill -0 "$provider_pid"
touch "$logs/provider_rank${rank}.started"
deadline=$((SECONDS + 60))
while true; do
    count=0
    for ((index=0; index<HELIX_VCLOCK_WORKERS; index++)); do
        if [[ -f "$logs/provider_rank${index}.started" ]]; then count=$((count + 1)); fi
    done
    if ((count == HELIX_VCLOCK_WORKERS)); then break; fi
    if ((SECONDS > deadline)); then
        echo "[rank $rank] vClock provider startup timed out" >&2
        exit 1
    fi
    kill -0 "$provider_pid"
    sleep 1
done
# Installed 2026.5.1 manifest requires >=1s after every provider has started.
sleep 3
kill -0 "$provider_pid"
socket="$VCLOCK_SOCKET_DIRECTORY/$VCLOCK_DOMAIN_ID-vclock.sock"
deadline=$((SECONDS + 30))
while [[ ! -S "$socket" ]]; do
    kill -0 "$provider_pid"
    if ((SECONDS > deadline)); then
        echo "[rank $rank] vClock provider socket is not ready: $socket" >&2
        exit 1
    fi
    sleep 1
done
# Passing only --enable=vclock does not connect the consumer to our custom
# domain/socket. Inherited VCLOCK_PEERS can even switch it into provider mode.
consumer_plugin="vclock,--domain-id,$VCLOCK_DOMAIN_ID,--socket-dir,$VCLOCK_SOCKET_DIRECTORY"
echo "[rank $rank] vClock requested on $node; domain=$VCLOCK_DOMAIN_ID port=$VCLOCK_PORT peers=$peer_list; verify VCLOCK in the report"
start_vclock_process "$NSYS_BIN" profile --enable="$consumer_plugin" \
    --trace="${HELIX_NSYS_TRACE:-cuda,nvtx,osrt}" --sample="${HELIX_NSYS_SAMPLE:-none}" \
    --cuda-graph-trace="${HELIX_NSYS_CUDA_GRAPH_TRACE:-graph}" \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    --output="$HELIX_REPORT_DIR/helix_${SLURM_JOB_ID:-local}_rank${rank}" "$@" &
profiler_pid=$!
while kill -0 "$profiler_pid" 2>/dev/null; do
    if ! kill -0 "$provider_pid" 2>/dev/null; then
        echo "[rank $rank] vClock provider exited while profiling; calibration is incomplete" >&2
        exit 1
    fi
    sleep 1
done
status=0
wait "$profiler_pid" || status=$?
profiler_pid=''
exit "$status"
