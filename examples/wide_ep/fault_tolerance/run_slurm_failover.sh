#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Launch a multi-node Wide-EP fault-tolerant trtllm-serve deployment under Slurm
# and run failover_benchmark.py against it.
#
# Required environment variables:
#   CONTAINER_IMAGE   Enroot/Pyxis container image or .sqsh path with TensorRT-LLM
#   MODEL_DIR         Path to model checkpoint visible inside the container
#
# Optional environment variables:
#   TLLM_CONFIG       Serving YAML (default: ./config_deepseek_r1_ft.yaml)
#   CONTAINER_MOUNTS  Comma-separated container mounts (default: "$MODEL_DIR:$MODEL_DIR:ro,$OUT_DIR:$OUT_DIR")
#   OUT_DIR           Output directory for logs and summary.json (default: ./ft-bench-${SLURM_JOB_ID})
#   GPUS_PER_NODE     GPUs per node (default: 4)
#   PORT              Frontend HTTP port on node 0 (default: 8000)
#   MODE              Benchmark mode: matrix | openloop (default: matrix)
#   TACTICS_PATH      Optional autotuner cache path for repeatable timing
#   EXTRA_DRIVER_ARGS Extra CLI arguments passed to failover_benchmark.py
#
# Example:
#   sbatch -N 4 --gpus-per-node=4 --segment=4 --time=01:30:00 \
#     --export=ALL,CONTAINER_IMAGE=/path/to/trtllm.sqsh,MODEL_DIR=/models/DeepSeek-R1-FP4 \
#     run_slurm_failover.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

: "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to a TensorRT-LLM container image or .sqsh file}"
: "${MODEL_DIR:?Set MODEL_DIR to the HuggingFace model checkpoint path}"

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
PORT="${PORT:-8000}"
MODE="${MODE:-matrix}"
TLLM_CONFIG="${TLLM_CONFIG:-${SCRIPT_DIR}/config_deepseek_r1_ft.yaml}"
OUT_DIR="${OUT_DIR:-${PWD}/ft-bench-${SLURM_JOB_ID:-local}}"
CONTAINER_MOUNTS="${CONTAINER_MOUNTS:-${MODEL_DIR}:${MODEL_DIR}:ro,${OUT_DIR}:${OUT_DIR},${SCRIPT_DIR}:${SCRIPT_DIR}:ro}"
TACTICS_PATH="${TACTICS_PATH:-${OUT_DIR}/tactics.json}"
EXTRA_DRIVER_ARGS="${EXTRA_DRIVER_ARGS:-}"

NODES=($(scontrol show hostnames "${SLURM_JOB_NODELIST}"))
NUM_NODES="${#NODES[@]}"
WORLD_SIZE="$((NUM_NODES * GPUS_PER_NODE))"
NODE0="${NODES[0]}"
NODE0_IP="$(getent ahostsv4 "${NODE0}" | awk 'NR==1{print $1}')"
CNAME="wideep-ft-${SLURM_JOB_ID:-$$}"
SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"

LOG_DIR="${OUT_DIR}/logs"
INJECT_DIR="${OUT_DIR}/inject"
mkdir -p "${LOG_DIR}" "${INJECT_DIR}"

echo "[ft-bench] nodes=${NUM_NODES} (${NODES[*]}) world=${WORLD_SIZE} node0=${NODE0}(${NODE0_IP})"

# Warm the container on every allocated node and clear any stale EPLB shm segments.
srun -N "${NUM_NODES}" --ntasks-per-node=1 --gpus-per-node="${GPUS_PER_NODE}" \
  --container-image="${CONTAINER_IMAGE}" --container-name="${CNAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  bash -c 'rm -f /dev/shm/moe_shared_* /dev/shm/trtllm_ft_* 2>/dev/null || true'

SRV_PIDS=()
INJ_PID=""

cleanup() {
  touch "${INJECT_DIR}/stop"
  [ -n "${INJ_PID}" ] && wait "${INJ_PID}" 2>/dev/null || true
  for sp in "${SRV_PIDS[@]}"; do
    kill -TERM "${sp}" 2>/dev/null || true
  done
  sleep 3
  for sp in "${SRV_PIDS[@]}"; do
    kill -KILL "${sp}" 2>/dev/null || true
    wait "${sp}" 2>/dev/null || true
  done
  srun -N "${NUM_NODES}" --ntasks-per-node=1 --container-name="${CNAME}" \
    --container-mounts="${CONTAINER_MOUNTS}" \
    bash -c 'pkill -9 -f "[_]llmapi_node_supervisor|[t]rtllm-serve|[t]rtllm-llmapi-launch" 2>/dev/null || true; rm -f /dev/shm/trtllm_ft_* 2>/dev/null || true' || true
}
trap cleanup EXIT

# Start one node supervisor per node.
for idx in "${!NODES[@]}"; do
  srun --overlap -N 1 -w "${NODES[$idx]}" --ntasks=1 --gpus-per-node="${GPUS_PER_NODE}" \
    --container-name="${CNAME}" --container-mounts="${CONTAINER_MOUNTS}" \
    bash -c "
set -euo pipefail
unset OMPI_COMM_WORLD_RANK OMPI_COMM_WORLD_SIZE OMPI_COMM_WORLD_LOCAL_SIZE
export TLLM_FAULT_TOLERANCE_SHARED_SECRET='${SECRET}'
export TLLM_FAULT_TOLERANCE_RENDEZVOUS='${NODE0_IP}:29500'
export TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL=fence
export TRTLLM_NVLINK_ONE_SIDED_A2A_FORCE_CFT=0
export TLLM_AUTOTUNER_CACHE_PATH='${TACTICS_PATH}'
export TRTLLM_EPLB_SHM_NAME='trtllm_ft_${SLURM_JOB_ID:-local}'
export TLLM_LOG_LEVEL=INFO
exec python3 -m tensorrt_llm.llmapi._llmapi_node_supervisor \
  --node-rank ${idx} --nodes ${NUM_NODES} --gpus-per-node ${GPUS_PER_NODE} -- \
  trtllm-llmapi-launch trtllm-serve '${MODEL_DIR}' \
  --host 0.0.0.0 --port ${PORT} \
  --tp_size ${WORLD_SIZE} --ep_size ${WORLD_SIZE} --gpus_per_node ${GPUS_PER_NODE} \
  --config '${TLLM_CONFIG}' \
  > '${LOG_DIR}/server.node${idx}.log' 2>&1
" &
  SRV_PIDS+=($!)
done

# Serve fault injection requests written by failover_benchmark.py.
(
  n=0
  while [ ! -f "${INJECT_DIR}/stop" ]; do
    req="${INJECT_DIR}/req.${n}"
    if [ -f "${req}" ]; then
      read -r kind node rank < "${req}"
      srun --overlap -N 1 -w "${NODES[$node]}" --ntasks=1 --container-name="${CNAME}" \
        --container-mounts="${CONTAINER_MOUNTS}" \
        python3 "${SCRIPT_DIR}/inject_fault.py" "${kind}" ${rank} \
        > "${req}.done.tmp" 2> "${req}.err" || true
      mv "${req}.done.tmp" "${req}.done"
      n=$((n + 1))
    else
      sleep 0.05
    fi
  done
) &
INJ_PID=$!

# Run the failover benchmark driver on node 0 alongside the frontend.
# shellcheck disable=SC2086
srun --overlap -N 1 -w "${NODE0}" --ntasks=1 --container-name="${CNAME}" \
  --container-mounts="${CONTAINER_MOUNTS}" \
  python3 -u "${SCRIPT_DIR}/failover_benchmark.py" "${MODE}" \
    --host 127.0.0.1 --port "${PORT}" \
    --model "${MODEL_DIR}" \
    --world "${WORLD_SIZE}" --gpus-per-node "${GPUS_PER_NODE}" \
    --out "${OUT_DIR}/results" \
    --log-dir "${LOG_DIR}" \
    --inject-dir "${INJECT_DIR}" \
    ${EXTRA_DRIVER_ARGS} &
DRV_PID=$!

while kill -0 "${DRV_PID}" 2>/dev/null; do
  for sp in "${SRV_PIDS[@]}"; do
    if ! kill -0 "${sp}" 2>/dev/null; then
      echo "[ERROR] A node supervisor exited unexpectedly; aborting driver." >&2
      kill -TERM "${DRV_PID}" 2>/dev/null || true
      wait "${DRV_PID}" 2>/dev/null || true
      exit 1
    fi
  done
  sleep 5
done
wait "${DRV_PID}"
echo "[ft-bench] complete: ${OUT_DIR}/results/summary.json"
