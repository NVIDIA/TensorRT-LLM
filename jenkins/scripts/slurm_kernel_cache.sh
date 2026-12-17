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

# JIT kernel caches of CI stages, shared between their runs through a store by
# tensorrt_llm/kernel_cache.py. slurm_install.sh calls kernel_cache_load, slurm_run.sh the other
# functions. Nothing here runs unless the launch script sets TRTLLM_CI_KERNEL_CACHE_STORE (the
# store, mounted in the container) together with TRTLLM_CI_KERNEL_CACHE_SCOPE (the stage).
# TRTLLM_CI_KERNEL_CACHE_NAME names the run whose kernels the job adds; without it, the job only
# loads, which a read-only store allows. L0_Test.groovy sets it in post-merge pipelines only. No
# function here fails the job: a step that fails leaves the run cold, as it is without a store.
#
# Callers set jobWorkspace.

# The tests' TRTLLM_KERNEL_CACHE_DIR. The path is fixed because some caches record absolute paths,
# such as the ninja files of FlashInfer's JIT builds.
KERNEL_CACHE_DIR=/tmp/trtllm_kernel_cache
# tensorrt_llm.kernel_cache.MARKER: the directory was made by load.
KERNEL_CACHE_MARKER=.trtllm_kernel_cache.json

_kernel_cache_now_ms() {
    local ms
    ms=$(date +%s%3N 2>/dev/null || true)
    if [[ "$ms" =~ ^[0-9]{13,}$ ]]; then
        echo "$ms"
    else
        echo "$(date +%s)000"
    fi
}

# Appends a phase line of rank 0 to the job's phase timeline.
_kernel_cache_phase() {
    if [ "${SLURM_PROCID:-0}" != "0" ] || [ -z "${jobWorkspace:-}" ]; then
        return 0
    fi
    printf '%s\n' "$1" >> "$jobWorkspace/phase_timeline.jsonl" 2>/dev/null || true
}

# Prints the path of the installed tensorrt_llm/kernel_cache.py, which runs without importing
# TensorRT-LLM.
_kernel_cache_module() {
    python3 -I -c 'import importlib.util, os
print(os.path.join(os.path.dirname(importlib.util.find_spec("tensorrt_llm").origin), "kernel_cache.py"))'
}

# In slurm_install.sh, on the first task of each node, after the install: copy the kernels of the
# store that the node can use into the kernel cache directory, and record the result for the end
# of the run.
kernel_cache_load() {
    [ -n "${TRTLLM_CI_KERNEL_CACHE_STORE:-}" ] && [ -n "${jobWorkspace:-}" ] || return 0
    [ "${SLURM_LOCALID:-0}" = "0" ] || return 0
    local state_dir node start_ms module state=cold
    state_dir="$jobWorkspace/kernel_cache_job_${SLURM_JOB_ID:-local}"
    node="${SLURM_NODEID:-0}"
    mkdir -p "$state_dir" || return 0
    start_ms=$(_kernel_cache_now_ms)
    if module=$(_kernel_cache_module); then
        state=$(timeout 900 python3 -I "$module" load \
            --store "$TRTLLM_CI_KERNEL_CACHE_STORE" \
            --dir "$KERNEL_CACHE_DIR" \
            --summary "$state_dir/load_node${node}.json") || state=cold
    fi
    case "$state" in
        warm:*) ;;
        *) state=cold ;;
    esac
    echo "Kernel caches of node ${node}: $state"
    printf '%s\n' "$state" > "$state_dir/load_node${node}" || true
    _kernel_cache_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"kernel_cache_load\",\"start_ms\":${start_ms},\"end_ms\":$(_kernel_cache_now_ms),\"meta\":{\"state\":\"${state%%:*}\"}}"
}

# In slurm_run.sh, on every rank, before a single-node run clears the Slurm variables: note where
# the task runs.
kernel_cache_init() {
    [ -n "${TRTLLM_CI_KERNEL_CACHE_STORE:-}" ] && [ -n "${jobWorkspace:-}" ] || return 0
    _kc_localid="${SLURM_LOCALID:-0}"
    _kc_nodeid="${SLURM_NODEID:-0}"
    _kc_nnodes="${SLURM_STEP_NUM_NODES:-${SLURM_JOB_NUM_NODES:-1}}"
    _kc_state_dir="$jobWorkspace/kernel_cache_job_${SLURM_JOB_ID:-local}"
}

# After the rank barrier, on every rank: let the tests use the kernel cache directory that
# kernel_cache_load made.
kernel_cache_export() {
    [ -n "${_kc_state_dir:-}" ] || return 0
    if [ -f "$KERNEL_CACHE_DIR/$KERNEL_CACHE_MARKER" ]; then
        export TRTLLM_KERNEL_CACHE_DIR="$KERNEL_CACHE_DIR"
        echo "TRTLLM_KERNEL_CACHE_DIR=$TRTLLM_KERNEL_CACHE_DIR"
    fi
    # Read by tests/integration/defs/perf/test_perf_sanity.py to report cold and warm runs apart.
    export TRTLLM_CI_KERNEL_CACHE_STATE_DIR="$_kc_state_dir"
    export TRTLLM_CI_KERNEL_CACHE_NODES="${_kc_nnodes:-1}"
}

# After the tests, on every rank, with the exit code of the rank's tests: rank 0 records the job's
# result. In a named run, the first task of each node then adds the node's new kernels to the store
# if the job passed. A failed job adds nothing and quarantines nothing: a failure does not
# tell which kernels of the store, if any, it came from.
# The servers of a disaggregated run stop apart from the benchmark, so they store nothing.
kernel_cache_finish() {
    local exit_code="$1"
    [ -n "${_kc_state_dir:-}" ] && [ -z "${DISAGG_SERVING_TYPE:-}" ] || return 0
    if [ "${SLURM_PROCID:-0}" = "0" ]; then
        { printf '%s\n' "$exit_code" > "$_kc_state_dir/verdict.tmp" &&
            mv -f "$_kc_state_dir/verdict.tmp" "$_kc_state_dir/verdict"; } || true
    fi
    [ -n "${TRTLLM_CI_KERNEL_CACHE_NAME:-}" ] && [ "${_kc_localid:-}" = "0" ] || return 0

    local deadline=$((SECONDS + 900)) verdict start_ms module
    while [ ! -f "$_kc_state_dir/verdict" ] && [ "$SECONDS" -lt "$deadline" ]; do
        sleep 5
    done
    verdict=$(cat "$_kc_state_dir/verdict" 2>/dev/null) || verdict=""
    start_ms=$(_kernel_cache_now_ms)
    if [ "$verdict" = "0" ] && [ -f "$KERNEL_CACHE_DIR/$KERNEL_CACHE_MARKER" ] &&
        module=$(_kernel_cache_module); then
        timeout 1500 python3 -I "$module" store \
            --store "$TRTLLM_CI_KERNEL_CACHE_STORE" \
            --dir "$KERNEL_CACHE_DIR" \
            --name "$TRTLLM_CI_KERNEL_CACHE_NAME" \
            --scope "${TRTLLM_CI_KERNEL_CACHE_SCOPE:-}" \
            --node-index "$_kc_nodeid" \
            --commit "${gitlabCommit:-}" || true
    fi
    _kernel_cache_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"kernel_cache_store\",\"start_ms\":${start_ms},\"end_ms\":$(_kernel_cache_now_ms),\"meta\":{\"verdict\":\"${verdict}\"}}"
    return 0
}
