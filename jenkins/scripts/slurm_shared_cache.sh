#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# These hooks run in the read-only test container. Only sbatch can launch the writer.
shared_cache_call() {
    [[ -n "${TRTLLM_CACHE_APPS:-}" && "${DISABLE_SHARED_CACHE:-0}" != 1 ]] || return 0
    local entry name dir adapter
    for entry in $TRTLLM_CACHE_APPS; do
        name=${entry%%:*}
        [[ "$name" =~ ^[a-z][a-z0-9_]*$ ]] || continue
        dir="/tmp/trtllm_shared/$name/data"
        adapter="$llmSrcNode/jenkins/scripts/shared_cache_adapters/$name"
        if [[ "$1" != load && ! -f "$dir/.loaded.json" ]]; then
            continue
        fi
        if [[ "$1" == export ]]; then
            if [[ -f "$adapter.sh" ]]; then
                source "$adapter.sh" "$dir" || echo "[shared_cache] $name export failed"
            fi
            continue
        fi
        TRTLLM_CACHE_POLICY="${entry#*:}" timeout -k 5s "$2" python3 -I "$adapter.py" "$1" ||
            echo "[shared_cache] $name $1 failed or timed out. Continue without the result."
    done
}

shared_cache_load() {
    [[ "${SLURM_LOCALID:-0}" == 0 ]] || return 0
    shared_cache_call load 900
}

shared_cache_init() {
    _cache_local_rank="${SLURM_LOCALID:-0}"
    _cache_node="${SLURM_NODEID:-0}"
    _cache_job="${SLURM_JOB_ID:-}"
}

shared_cache_export() {
    shared_cache_call export
}

shared_cache_finish() {
    [[ -n "${TRTLLM_CACHE_APPS:-}" && -n "${_cache_job:-}" ]] || return 0
    if [[ -n "${TRTLLM_CACHE_WRITEBACK:-}" ]]; then
        printf '%s\n' "$1" > "$jobWorkspace/cache_${TRTLLM_CACHE_WRITEBACK}_${SLURM_PROCID}.status" || return 0
    fi
    if [[ "$_cache_local_rank" == 0 ]]; then
        SLURM_NODEID="$_cache_node" SLURM_JOB_ID="$_cache_job" shared_cache_call usage 120
    fi
}
