#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
role=$1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRTLLM_NO_USAGE_STATS=1
export TRTLLM_MODELING_V2=require TLLM_LOG_LEVEL=INFO OMP_NUM_THREADS=1 TLLM_K3_EXPERT_PREAD=1
# Avoid pinning TEP backing during its initial release.
export UCX_TLS=^gdr_copy
nic=${K31_NIC:-bond0}
export UCX_NET_DEVICES="$nic" NCCL_SOCKET_IFNAME="=$nic" GLOO_SOCKET_IFNAME="$nic"
export OMPI_MCA_btl_tcp_if_include="$nic" OMPI_MCA_btl=^openib
export OMPI_MCA_pml=ob1 OMPI_MCA_coll_hcoll_enable=0 OMPI_MCA_coll_ucc_enable=0 PMIX_MCA_gds=hash
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 UCX_CUDA_IPC_ENABLE_MNNVL=y UCX_CUDA_IPC_CACHE=n
export NCCL_GRAPH_MIXING_SUPPORT=0
export TLLM_INDEXER_MQA_LOGITS_ELEM_BUDGET=268435456 TRTLLM_DSA_INDEXER_BF16=1
export TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS TRTLLM_DISAGG_SHARED_DRAFT_KV
export NO_PROXY='*' no_proxy='*'
export TRTLLM_RUNTIME_CONTROL_API_KEY
read -r TRTLLM_RUNTIME_CONTROL_API_KEY < "$RUN/.control"
d=$K31_LOCAL
mkdir -p "$d"/{tmp,kv,kv-tep,home,cache,flash}
export TMPDIR="$d/tmp" HOME="$d/home" XDG_CACHE_HOME="$d/cache" FLASHINFER_WORKSPACE_BASE="$d/flash"
export TLLM_SPAWN_PROXY_PROCESS_IPC_ADDR="ipc://$d/tmp/proxy.ipc"
export TRITON_CACHE_DIR="$d/triton" CUDA_CACHE_PATH="$d/cuda"
if [[ $SLURM_LOCALID == 0 && $role != router ]]; then
    cp -r "$K31_FLASH_CACHE/.cache" "$d/flash/"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,memory.free --format=csv
    touch "$d/ready"
fi
for _ in $(seq 1 120); do [[ -f "$d/ready" ]] && break; sleep 1; done
test -f "$d/ready"
export PYTHONPATH="$RUN/overlay:$RUN:${PYTHONPATH:-}"
echo "K31 $role $(hostname) $SLURM_PROCID $CUDA_VISIBLE_DEVICES"
if [[ $role == router ]]; then
    trtllm-serve disaggregated -c "$RUN/router.yaml" &
    pid=$!
    trap 'kill "$pid" 2>/dev/null || true' EXIT
    for _ in $(seq 1 180); do
        kill -0 "$pid" || exit 4
        if curl -fs --max-time 2 http://127.0.0.1:29120/cluster_info > "$RUN/cluster.json"; then
            python3 "$RUN/probe.py" > "$RUN/probe.log" 2>&1
            exit
        fi
        sleep 2
    done
    exit 5
fi
if [[ $role == ctx ]]; then srv=CONTEXT; port=29111; else srv=GENERATION; port=29112; fi
if [[ $SLURM_PROCID == 0 ]]; then
    grep -Fq "$(hostname -s):$port" "$RUN/router.yaml" || { echo "rank zero routing mismatch"; exit 6; }
fi
export LD_PRELOAD="$RUN/chunk.so${LD_PRELOAD:+:$LD_PRELOAD}"
exec trtllm-llmapi-launch trtllm-serve serve "$K31_MODEL" --host 0.0.0.0 --port "$port" --server_role "$srv" --config "$RUN/$role.yaml"
