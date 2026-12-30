#!/bin/bash
#SBATCH --job-name=k31-profile16
#SBATCH --nodes=8
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=36
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --time-min=00:45:00
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
umask 077
# Use a new private directory for each job.
: "${K31_SOURCE:?}" "${K31_MODEL:?}" "${K31_DRAFT:?}" "${K31_IMAGE:?}" "${K31_MOUNTS:?}" "${K31_FLASH_CACHE:?}"
export K31_WHEEL=${K31_WHEEL:-/usr/local/lib/python3.12/dist-packages/tensorrt_llm}
export K31_LOCAL="${K31_SCRATCH:-/raid/scratch}/k31-$SLURM_JOB_ID"
export RUN="$SLURM_SUBMIT_DIR/k31-$SLURM_JOB_ID"
mkdir -m 700 "$RUN"
cd "$RUN"
cp "$K31_SOURCE/examples/disaggregated/slurm/kimi_profile_switch/"{chunk.cpp,k31_pair.py,node.sh,prepare.py,probe.py} .
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST" | sort -V)
echo "$SLURM_JOB_ID ${hosts[*]}"
export K31_CHUNK_MIB=512
python3 prepare.py "${hosts[0]}" "${hosts[4]}"
python3 -c 'import secrets; print(secrets.token_hex(32))' > .control
container=(--container-image="$K31_IMAGE" --no-container-mount-home --container-workdir=/tmp --container-mounts="$K31_MOUNTS")
srun --exact -N1 -n1 -w "${hosts[0]}" --mpi=none -c1 --gres=gpu:1 "${container[@]}" \
    g++ -std=c++17 -O2 -shared -fPIC -DK31_CHUNK_MIB="$K31_CHUNK_MIB" "$RUN/chunk.cpp" -o "$RUN/chunk.so" -ldl
pids=()
cleanup() {
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
}
trap cleanup EXIT
export PMIX_MCA_gds=hash
for role in ctx gen; do
    if [[ $role == ctx ]]; then offset=0; else offset=4; fi
    group=$(IFS=,; echo "${hosts[*]:offset:4}")
    srun --exact --overlap --kill-on-bad-exit=1 --mpi=pmix -w "$group" -N4 -n16 --ntasks-per-node=4 -c32 --gres=gpu:4 --gpu-bind=none --distribution=block:block "${container[@]}" bash "$RUN/node.sh" "$role" > "$role.log" 2>&1 &
    pids+=("$!")
done
for _ in $(seq 1 1440); do
    for p in "${pids[@]}"; do kill -0 "$p" || exit 2; done
    if curl -fs --noproxy '*' --max-time 3 "http://${hosts[0]}:29111/server_info" >ctx.json && curl -fs --noproxy '*' --max-time 3 "http://${hosts[4]}:29112/server_info" >gen.json; then break; fi
    sleep 3
done
test -s ctx.json && test -s gen.json || exit 3
echo "worker pair ready $(date -u)"
srun --overlap --exact -N1 -n1 -w "${hosts[0]}" --mpi=none -c4 --gres=gpu:4 --gpu-bind=none "${container[@]}" bash "$RUN/node.sh" router >router.log 2>&1 &
pids+=("$!")
wait -n "${pids[@]}"
test -s results.json
