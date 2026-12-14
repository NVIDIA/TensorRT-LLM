#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
#SBATCH --account=$SLURM_ACCOUNT
#SBATCH --partition=$SLURM_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --job-name=gemma4-vr:fp8-128k1k
# One single-GPU TensorRT-LLM server (GPU 0, port 8000) and one aiperf client on the same node. The whole node is requested
# (--exclusive) so that no other job can use the same GPU or port.
set -uo pipefail
RUN_DIR=${RUN_DIR:?}; HF_HUB=${HF_HUB:?}; FP8_CKPT=${FP8_CKPT:?}
cd "$RUN_DIR"; mkdir -p slot0
hostname > hostname.txt; scontrol show job "$SLURM_JOB_ID" > slurm-job.txt; nvidia-smi -q > nvidia-smi.txt 2>&1 || true
CONTAINER="--container-image=nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5.dev202611240007 --container-mounts=$HF_HUB:$HF_HUB:ro,$RUN_DIR:$RUN_DIR,$FP8_CKPT:$FP8_CKPT:ro --no-container-mount-home"
srun --overlap --nodes=1 --ntasks=1 --mpi=pmix --overcommit --oversubscribe --cpu-bind=none $CONTAINER --container-env=SHELL bash "$RUN_DIR/server.sh" > "$RUN_DIR/slot0/server.log" 2>&1 &
SPID=$!
t0=$(date +%s); ready=0
until curl -sf -o /dev/null http://127.0.0.1:8000/health && ready=1; do
  if ! kill -0 "$SPID" 2>/dev/null; then echo "server died during load"; break; fi
  if [ $(( $(date +%s) - t0 )) -gt 1500 ]; then echo "server not healthy after 1500 s"; break; fi
  sleep 10
done
if [ "$ready" != 1 ]; then
  # the server never became healthy: stop it, record the failure and do not start the client
  kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
  echo 1 > job-exit-code.txt; exit 1
fi
echo "server ready after $(( $(date +%s) - t0 )) s"
srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none $CONTAINER bash "$RUN_DIR/client.sh" > "$RUN_DIR/slot0/client.log" 2>&1; rc=$?
echo "client rc=$rc"
kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true
grep -h '^RESULT ' "$RUN_DIR"/slot0/client.log > "$RUN_DIR/results.jsonl" || true
printf '%s\n' "$rc" > job-exit-code.txt; exit $rc
