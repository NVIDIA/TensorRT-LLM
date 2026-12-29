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


# Embedded in the sbatch script. Do not source this file from a test container.
cache_one_per_node() {
    srun --nodes="$SLURM_JOB_NUM_NODES" --ntasks="$SLURM_JOB_NUM_NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 "$@"
}

cache_cleanup() {
    if [[ -n "${cacheLocal:-}" ]]; then
        cache_one_per_node --time=00:01:00 rm -rf -- "$cacheLocal" || echo "[shared_cache] Local cleanup failed"
    fi
}

cache_prepare() {
    sharedCacheMounts=''
    cacheLocal=''
    cacheRoot=''
    unset TRTLLM_CACHE_POLICY TRTLLM_CACHE_WRITEBACK
    local root=$1
    if ! timeout -k 2s 10s bash -c '
        dir=$1
        [[ -d "$dir" && ! -L "$dir" && -O "$dir" && -r "$dir" && -x "$dir" ]] || exit 1
        mode=$(stat -c %a -- "$dir") || exit 1
        (( (8#$mode & 022) == 0 ))
    ' bash "$root"; then
        echo "[shared_cache] Host directory check failed. Starting cold."
        return 0
    fi
    cacheRoot=$root
    sharedCacheMounts=",$root:/ci-cache/kernel_cache:ro"
    export TRTLLM_CACHE_POLICY="$2"
    [[ "$3" == post_merge && -w "$root" ]] || return 0
    local localPath="/tmp/trtllm-ci-${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}"
    if ! cache_one_per_node --time=00:01:00 mkdir -m 700 -- "$localPath"; then
        echo "[shared_cache] Cannot prepare node-local handoff. Read only."
        return 0
    fi
    cacheLocal=$localPath
    trap cache_cleanup EXIT
    sharedCacheMounts+=",$cacheLocal:/tmp/trtllm_shared:rw"
    export TRTLLM_CACHE_WRITEBACK="${SLURM_JOB_ID}_${SLURM_RESTART_COUNT:-0}"
}

cache_all_passed() {
    local rank status
    [[ "$1" =~ ^[1-9][0-9]*$ ]] || return 1
    for ((rank=0;rank<$1;rank++)); do
        status="$jobWorkspace/cache_${TRTLLM_CACHE_WRITEBACK}_${rank}.status"
        [[ -f "$status" && ! -L "$status" && "$(cat "$status")" == 0 ]] || return 1
    done
}

cache_publish() {
    [[ -n "${cacheLocal:-}" && -n "${TRTLLM_CACHE_WRITEBACK:-}" && "${DISABLE_SHARED_CACHE:-0}" != 1 ]] || return 0
    if ! cache_all_passed "$1"; then
        echo "[shared_cache] Skip writeback: missing or failed rank."
        return 0
    fi
    # Start an unnamed container without the test workspace or its environment.
    cache_one_per_node --time=00:25:00 --export=TRTLLM_CACHE_POLICY --container-image="$enrootImagePath" --no-container-mount-home --container-workdir=/tmp \
        --container-mounts="$cacheLocal:/tmp/trtllm_shared:ro,$cacheRoot:/ci-cache/kernel_cache:rw" \
        python3 -I -c 'import base64,sys; exec(compile(base64.b64decode(sys.argv.pop()),"shared_cache_adapter.py","exec"))' store "$2" ||
        echo "[shared_cache] Writer failed. Keeping the test result."
}
