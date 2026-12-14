#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Submit one point: scripts/run_point.sh recipes/<workload> [extra sbatch args]
# Needs: SLURM_ACCOUNT, SLURM_PARTITION, HF_HUB (hub cache holding the checkpoint and drafter snapshots), RUNS (writable root for run directories).
# The FP8 workloads also need FP8_CKPT (directory of the FP8 checkpoint produced by quantization/quantize_fp8.sh).
set -euo pipefail
P=${1:?point folder}; shift || true
: "${SLURM_ACCOUNT:?}" "${SLURM_PARTITION:?}" "${HF_HUB:?}" "${RUNS:?}"
P=$(cd "$P" && pwd); name=$(basename "$(dirname "$P")")-$(basename "$P")
case "$name" in *fp8*) : "${FP8_CKPT:?set FP8_CKPT to the FP8 checkpoint directory}"; export FP8_CKPT;; esac
export RUN_DIR="$RUNS/$name-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"; cp "$P"/*.sh "$P"/job.sbatch "$RUN_DIR"/
# the sbatch header cannot expand variables: substitute account/partition into a copy
sed -e "s|\$SLURM_ACCOUNT|$SLURM_ACCOUNT|" -e "s|\$SLURM_PARTITION|$SLURM_PARTITION|" "$P/job.sbatch" > "$RUN_DIR/job.sbatch"
jid=$(cd "$RUN_DIR" && sbatch --parsable --export=ALL,RUN_DIR="$RUN_DIR",HF_HUB="$HF_HUB" --output="$RUN_DIR/slurm-%j.out" "$@" job.sbatch)
echo "$jid $name $RUN_DIR" | tee -a "$RUNS/submitted.txt"
