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

# Sourced by each test rank after the load barrier.
[[ -f "$1/.runtime-env" ]] || return 0
while read -r cache_var cache_path; do
    case "$cache_var" in
        FLASHINFER_INPUTS)
            [[ "$cache_path" =~ ^[0-9a-f]{16}$ ]] || continue
            for flag in FLASHINFER_EXTRA_CFLAGS FLASHINFER_EXTRA_CUDAFLAGS; do
                export "$flag=${!flag:-} -DTRTLLM_FLASHINFER_INPUTS=$cache_path"
            done
            continue ;;
        TRITON_CACHE_DIR|TORCHINDUCTOR_CACHE_DIR)
            [[ -z "${TRTLLM_LOCAL_CACHE_DIR:-}" ]] || continue ;;
        FLASHINFER_WORKSPACE_BASE|TRTLLM_CUTE_DSL_CACHE_DIR|CUDA_CACHE_PATH|TRTLLM_GEN_JIT_CACHE_DIR|DG_JIT_CACHE_DIR) ;;
        *) continue ;;
    esac
    [[ "$cache_path" =~ ^[a-z0-9_-]+(/[a-z0-9_-]+)?$ && -z "${!cache_var:-}" ]] || continue
    export "$cache_var=$1/$cache_path"
    if [[ $cache_var == FLASHINFER_WORKSPACE_BASE ]]; then
        # Let the launcher and MPI workers allocate rank-specific workspaces.
        TRTLLM_KERNEL_CACHE_MANAGED=$(python3 -I -S -c '
import json, os
managed = json.loads(os.environ.get("TRTLLM_KERNEL_CACHE_MANAGED") or "{}")
managed["FLASHINFER_WORKSPACE_BASE"] = os.environ["FLASHINFER_WORKSPACE_BASE"]
print(json.dumps(managed))') || return 1
        export TRTLLM_KERNEL_CACHE_MANAGED
    fi
done < "$1/.runtime-env"
unset cache_var cache_path flag
