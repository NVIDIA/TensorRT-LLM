#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# 2-node KV cache transceiver bandwidth / UCX-tuning harness.
# Submitted by submit.py, which passes --partition/--account/--time/--job-name,
# --nodes=2, --ntasks-per-node=<gpus_per_node>, and exports CTT_CONFIG.
#
# For each UCX env-var set (a "sweep") this relaunches two srun steps -- one ctx
# instance on node A, one gen instance on node B, each its own MPI world of size
# N -- because UCX env vars only take effect at process start.

# Fallback batch log location; submit.py overrides this with --output pointing
# at <work_dir>/logs/ctt-%j.log (stderr merged in, no separate --error).
#SBATCH --output=ctt-%j.log

set -u

# submit.py exports CTT_SCRIPT_DIR (absolute path of this harness directory).
HERE="${CTT_SCRIPT_DIR:?CTT_SCRIPT_DIR must be exported by submit.py}"
CONFIG="${CTT_CONFIG:?CTT_CONFIG must be exported by submit.py}"

# Pull derived values out of the config.
eval "$(python3 "${HERE}/report.py" "${CONFIG}" --emit-launch-vars)"
echo "N=${N} IMAGE=${IMAGE} WORK=${WORK} NUM_SWEEPS=${NUM_SWEEPS} PER_SWEEP_TIMEOUT=${PER_SWEEP_TIMEOUT}"

mkdir -p "${WORK}/logs" "${WORK}/csv" "${WORK}/status"

NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
if [ "${#NODES[@]}" -lt 2 ]; then
    echo "ERROR: need 2 nodes, got ${#NODES[@]}" >&2
    exit 1
fi
CTX_HOST="${NODES[0]}"
GEN_HOST="${NODES[1]}"
ZMQ_PORT=$((20000 + (SLURM_JOB_ID % 20000)))
CONTAINER_NAME="ctt_${SLURM_JOB_ID}"
DRIVER="python3 ${HERE}/run_cache_transceiver_test.py"

echo "ctx_node=${CTX_HOST} gen_node=${GEN_HOST} zmq_port=${ZMQ_PORT}"

# ---------------------------------------------------------------------------
# One-time TensorRT-LLM install (mirrors benchmark/disaggr_torch.slurm).
# Uses --container-name so the install persists across the per-sweep srun steps.
# ---------------------------------------------------------------------------
if [ -n "${WHEEL_PATH}" ]; then
    INSTALL_CMD="pip install ${WHEEL_PATH}[devel]"
elif [ -n "${REPO}" ]; then
    if [ "${BUILD_WHEEL}" = "true" ]; then
        echo "Building TensorRT-LLM wheel on one node..."
        BUILD_CMD="cd ${REPO} && python3 scripts/build_wheel.py --trt_root /usr/local/tensorrt --use_ccache --clean"
        [ -n "${CUDA_ARCH}" ] && BUILD_CMD="${BUILD_CMD} --cuda_architectures \"${CUDA_ARCH}\""
        if ! srun --container-image="${IMAGE}" --container-name="${CONTAINER_NAME}" \
                --container-mounts="${MOUNTS}" --mpi=pmix -N1 --ntasks-per-node=1 \
                bash -c "${BUILD_CMD}" &> "${WORK}/logs/build.log"; then
            echo "ERROR: build failed; see ${WORK}/logs/build.log" >&2
            exit 1
        fi
        echo "Build OK."
    fi
    INSTALL_CMD="cd ${REPO} && pip install -e .[devel]"
else
    INSTALL_CMD="echo 'Using TensorRT-LLM pre-installed in the container'"
fi

echo "Install: ${INSTALL_CMD}"
if ! srun --container-image="${IMAGE}" --container-name="${CONTAINER_NAME}" \
        --container-mounts="${MOUNTS}" -N2 --ntasks-per-node=1 \
        bash -c "${INSTALL_CMD}" &> "${WORK}/logs/install.log"; then
    echo "ERROR: install failed; see ${WORK}/logs/install.log" >&2
    exit 1
fi
echo "Install OK."

# Resolve the context node's local unicast IPv4 inside the container (falling
# back to CTX_HOST if none passes verification) over srun stdout so gen avoids
# stale compute-node /etc/hosts entries without writing an address file under
# ${WORK}/logs. Clear inherited Slurm output/label env vars for this step and
# forward untagged stdout lines to stderr (the batch log) on success or failure.
# Keep CTX_HOST/GEN_HOST as scheduler node names for --nodelist placement, and
# export CTX_NODE before srun so Slurm's --export=ALL inherits the destination.
CTX_ADDR_RC=0
CTX_ADDR_OUT="$(env -u SLURM_LABELIO -u SRUN_OUTPUT -u SRUN_ERROR \
    srun --container-image="${IMAGE}" --container-name="${CONTAINER_NAME}" \
        --container-mounts="${MOUNTS}" --mpi=pmix --nodelist="${CTX_HOST}" -N1 --ntasks=1 \
        python3 "${HERE}/report.py" "${CONFIG}" --resolve-ctx-addr "${CTX_HOST}")" || CTX_ADDR_RC=$?
if [ -n "${CTX_ADDR_OUT}" ]; then
    printf '%s\n' "${CTX_ADDR_OUT}" | awk -F= '$1 != "CTT_CTX_ADDR" && $1 != "CTT_CTX_CANDIDATES"' >&2
fi
if [ "${CTX_ADDR_RC}" -ne 0 ]; then
    echo "ERROR: failed to resolve ctx address on ${CTX_HOST}" >&2
    exit 1
fi
CTX_ADDR="$(printf '%s\n' "${CTX_ADDR_OUT}" | awk -F= '$1 == "CTT_CTX_ADDR" {val = substr($0, index($0, "=") + 1)} END {print val}' | tr -d '[:space:]')"
CTX_CANDIDATES="$(printf '%s\n' "${CTX_ADDR_OUT}" | awk -F= '$1 == "CTT_CTX_CANDIDATES" {val = substr($0, index($0, "=") + 1)} END {print val}' | tr -d '[:space:]')"
if [ -z "${CTX_ADDR}" ]; then
    echo "ERROR: resolved ctx address is empty" >&2
    exit 1
fi
export CTX_NODE="${CTX_ADDR}"
export CTT_CTX_HOST="${CTX_HOST}"
export CTT_CTX_CANDIDATES="${CTX_CANDIDATES}"
echo "ctx_addr=${CTX_ADDR}"

# ---------------------------------------------------------------------------
# Sweep loop.
# ---------------------------------------------------------------------------
# --kill-on-bad-exit=1: if any rank dies (e.g. the driver's watchdog SIGKILLs a
# rank wedged on a hung transfer), tear down the whole step instead of leaving
# the surviving ranks blocked in an MPI barrier waiting for the dead one.
COMMON="--container-image=${IMAGE} --container-name=${CONTAINER_NAME} \
        --container-mounts=${MOUNTS} --mpi=pmix --kill-on-bad-exit=1"

OVERALL_RC=0

for SWEEP_IDX in $(seq 0 $((NUM_SWEEPS - 1))); do
    # This sweep's UCX_* exports (and CTT_SWEEP_NAME) as shell `export` lines.
    UCX_ENV="$(python3 "${HERE}/report.py" "${CONFIG}" --emit-ucx-env --sweep "${SWEEP_IDX}")"
    eval "${UCX_ENV}"  # local copy, for the log line below

    echo "=== sweep ${SWEEP_IDX} (${CTT_SWEEP_NAME}) UCX_TLS=${UCX_TLS:-} UCX_NET_DEVICES=${UCX_NET_DEVICES:-} ==="

    # IMPORTANT: some container images set their own default UCX_TLS via the
    # entrypoint/profile, which would override anything passed through
    # `srun --export`. So we (re-)export the sweep's UCX vars INSIDE the
    # container `bash -c`, after the profile has run, where they win.
    #
    # UCX_PROTO_INFO makes UCX print protocol-selection info that report.py parses
    # into selected_transport. PROTO_INFO_VALUE comes from run.capture_proto_info
    # (default "used" = compact/quiet; "y" = full per-size tables, ~50x log size;
    # empty = disabled). See report.emit_launch_vars.
    PRELUDE="${UCX_ENV}"
    if [ -n "${PROTO_INFO_VALUE}" ]; then
        PRELUDE="${PRELUDE}
export UCX_PROTO_INFO=${PROTO_INFO_VALUE}"
    fi

    EXPORTS="ALL,CTX_NODE=${CTX_ADDR},ZMQ_PORT=${ZMQ_PORT},CTT_CONFIG=${CONFIG},CTT_SWEEP=${SWEEP_IDX}"

    # `timeout -k 60 --signal=TERM`: send SIGTERM at PER_SWEEP_TIMEOUT, then
    # SIGKILL 60s later. Without --kill-after, a srun/native process that
    # ignores SIGTERM would leave `timeout` (and this loop) blocked forever, so
    # a single hung sweep would prevent every later UCX env set from running.
    # One combined log per rank: omit --error so srun merges stderr into
    # --output (stdout + stderr, incl. UCX_PROTO_INFO, in a single .log file).
    timeout -k 60 --signal=TERM "${PER_SWEEP_TIMEOUT}" srun ${COMMON} --export="${EXPORTS}" \
        --nodelist="${CTX_HOST}" -N1 --ntasks-per-node="${N}" \
        --output="${WORK}/logs/sweep${SWEEP_IDX}_ctx_rank%t.log" \
        bash -c "${PRELUDE}
${DRIVER} --role ctx" &
    CTX_PID=$!

    timeout -k 60 --signal=TERM "${PER_SWEEP_TIMEOUT}" srun ${COMMON} --export="${EXPORTS}" \
        --nodelist="${GEN_HOST}" -N1 --ntasks-per-node="${N}" \
        --output="${WORK}/logs/sweep${SWEEP_IDX}_gen_rank%t.log" \
        bash -c "${PRELUDE}
${DRIVER} --role gen" &
    GEN_PID=$!

    wait "${CTX_PID}"; CTX_RC=$?
    wait "${GEN_PID}"; GEN_RC=$?
    if [ "${CTX_RC}" -ne 0 ] || [ "${GEN_RC}" -ne 0 ]; then
        OVERALL_RC=1
    fi
    echo "sweep ${SWEEP_IDX} done (ctx_rc=${CTX_RC} gen_rc=${GEN_RC})"
done

# ---------------------------------------------------------------------------
# Aggregate results.
# ---------------------------------------------------------------------------
python3 "${HERE}/report.py" "${CONFIG}" --aggregate --out "${WORK}/results.json" || exit 1
echo "Results written to ${WORK}/results.json"
exit "${OVERALL_RC}"
