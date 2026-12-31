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

cache_init() {
    sharedCacheMounts=''
    cacheWriters=()
    export TRTLLM_CACHE_APPS=''
    unset TRTLLM_CACHE_POLICY TRTLLM_CACHE_WRITEBACK
}

cache_cleanup() {
    local entry name handoff root policy
    for entry in "${cacheWriters[@]}"; do
        IFS=: read -r name handoff root policy <<< "$entry"
        cache_one_per_node --time=00:01:00 rm -rf -- "$handoff" ||
            echo "[shared_cache] $name cleanup failed"
    done
}

cache_prepare() {
    local name=$1 root=$2 policy=$3 role=$4
    if ! timeout -k 2s 10s bash -c '
        dir=$1
        [[ -d "$dir" && ! -L "$dir" && -O "$dir" && -r "$dir" && -x "$dir" ]] || exit 1
        mode=$(stat -c %a -- "$dir") || exit 1
        (( (8#$mode & 022) == 0 ))
    ' bash "$root"; then
        echo "[shared_cache] $name host directory check failed. Starting cold."
        return 0
    fi
    # Names and base64 policies contain neither whitespace nor colons.
    sharedCacheMounts+=",$root:/ci-cache/$name:ro"
    TRTLLM_CACHE_APPS+=" $name:$policy"
    [[ "$role" == post_merge && -w "$root" ]] || return 0
    local handoff="/tmp/trtllm-ci-${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}-$name"
    if ! cache_one_per_node --time=00:01:00 mkdir -m 700 -- "$handoff"; then
        echo "[shared_cache] Cannot prepare $name handoff. Read only."
        return 0
    fi
    cacheWriters+=("$name:$handoff:$root:$policy")
    trap cache_cleanup EXIT
    sharedCacheMounts+=",$handoff:/tmp/trtllm_shared/$name:rw"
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
    [[ -n "${TRTLLM_CACHE_WRITEBACK:-}" && "${DISABLE_SHARED_CACHE:-0}" != 1 ]] || return 0
    if ! cache_all_passed "$1"; then
        echo "[shared_cache] Skip writeback: missing or failed rank."
        return 0
    fi
    local entry name handoff root policy
    for entry in "${cacheWriters[@]}"; do
        IFS=: read -r name handoff root policy <<< "$entry"
        [[ "$name" == "$2" ]] || continue
        # Infra provisions this directory outside the checkout. Never execute the
        # workspace adapter or load test-container dependencies on the host.
        local writers=/opt/trtllm-ci/cache-writers image=${enrootImagePath##*/}
        if [[ $name == kernel_cache && -d $writers ]]; then
            if [[ ! $image =~ ^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*[.]sqsh$ || ! -f $writers/$image.pyz ]]; then
                echo "[shared_cache] No approved host writer for this image. Skipping publication."
                continue
            fi
            cache_one_per_node --time=00:05:00 --export=NONE --chdir=/ \
                /usr/bin/python3 -IS -c '
import pathlib, runpy, stat, sys
bundle = pathlib.Path(sys.argv.pop(1))
# Verify the local installation on every node before importing any writer code.
for path in (*reversed(bundle.parents), bundle):
    info = path.lstat()
    if info.st_uid != 0 or info.st_mode & 0o022 or stat.S_ISLNK(info.st_mode):
        raise PermissionError(path)
if not stat.S_ISREG(info.st_mode):
    raise PermissionError(bundle)
runpy.run_path(str(bundle), run_name="__main__")
' "$writers/$image.pyz" "$root" "$policy" ||
                echo "[shared_cache] Host writer failed. Keeping the test result."
            continue
        fi
        # Each fresh container sees only its own input, policy and writable destination.
        TRTLLM_CACHE_POLICY="$policy" cache_one_per_node --time=00:25:00 --export=TRTLLM_CACHE_POLICY \
            --container-image="$enrootImagePath" --no-container-mount-home --container-workdir=/tmp \
            --container-mounts="$handoff:/tmp/trtllm_shared/$name:ro,$root:/ci-cache/$name:rw" \
            python3 -I -c 'import base64,sys; exec(compile(base64.b64decode(sys.argv.pop()),"adapter.py","exec"))' store "$3" ||
            echo "[shared_cache] $name writer failed. Keeping the test result."
    done
}
