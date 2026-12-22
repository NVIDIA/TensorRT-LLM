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
# tensorrt_llm/kernel_cache.py. slurm_install.sh calls kernel_cache_load, the last step of a
# disaggregated run kernel_cache_store_node, and slurm_run.sh the other functions. Nothing here
# runs unless the launch script sets TRTLLM_CI_KERNEL_CACHE_STORE (the store, mounted in the
# container) together with TRTLLM_CI_KERNEL_CACHE_SCOPE (the stage).
# TRTLLM_CI_KERNEL_CACHE_NAME names the run whose kernels the job adds; without it, the job only
# loads, which a read-only store allows. L0_Test.groovy sets it in post-merge pipelines only. A
# named job of one node also prunes the store after it stores. No function here fails the job: a
# step that fails leaves the run cold, as it is without a store.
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

# In slurm_run.sh, on every rank, before a single-node run clears the Slurm variables and before
# the rank barrier: note where the task runs. In a named run, the task also marks its start on its
# node, so that every task of the node has marked its start before any of them runs a test.
kernel_cache_init() {
    [ -n "${TRTLLM_CI_KERNEL_CACHE_STORE:-}" ] && [ -n "${jobWorkspace:-}" ] || return 0
    _kc_localid="${SLURM_LOCALID:-0}"
    _kc_nodeid="${SLURM_NODEID:-0}"
    _kc_nnodes="${SLURM_STEP_NUM_NODES:-${SLURM_JOB_NUM_NODES:-1}}"
    if [ -n "${DISAGG_SERVING_TYPE:-}" ]; then
        # The steps of a disaggregated run span some of the job's nodes; its install, which loads,
        # spans all of them.
        _kc_nnodes="${SLURM_JOB_NUM_NODES:-1}"
    fi
    _kc_state_dir="$jobWorkspace/kernel_cache_job_${SLURM_JOB_ID:-local}"
    _kc_tasks_dir="$_kc_state_dir/tasks_step${SLURM_STEP_ID:-0}_node${_kc_nodeid}"
    if [ -n "${TRTLLM_CI_KERNEL_CACHE_NAME:-}" ] && [ -z "${DISAGG_SERVING_TYPE:-}" ]; then
        { mkdir -p "$_kc_tasks_dir" && : > "$_kc_tasks_dir/${_kc_localid}.started"; } || true
    fi
}

# Whether every task that marked its start on this node has marked the end of its tests.
_kernel_cache_node_ended() {
    local started ended
    started=("$_kc_tasks_dir"/*.started)
    ended=("$_kc_tasks_dir"/*.ended)
    [ -e "${ended[0]}" ] && [ "${#ended[@]}" -ge "${#started[@]}" ]
}

# Adds the kernels of the kernel cache directory that the store lacks, as node $1 of the run, if
# kernel_cache_load made the directory.
_kernel_cache_store() {
    local module
    [ -f "$KERNEL_CACHE_DIR/$KERNEL_CACHE_MARKER" ] && module=$(_kernel_cache_module) || return 0
    timeout 1500 python3 -I "$module" store \
        --store "$TRTLLM_CI_KERNEL_CACHE_STORE" \
        --dir "$KERNEL_CACHE_DIR" \
        --name "$TRTLLM_CI_KERNEL_CACHE_NAME" \
        --scope "${TRTLLM_CI_KERNEL_CACHE_SCOPE:-}" \
        --node-index "$1" \
        --commit "${gitlabCommit:-}" || true
}

# After the store of a named job with $1 nodes: remove from the store the kernels that no run added
# or read in the last 10 days. Of the jobs that prune at the same time, one prunes each type of
# kernels, at most once an hour. Only jobs of one node prune, because the prune keeps every node of
# the job allocated until it ends.
_kernel_cache_prune() {
    local module start_ms
    [ "$1" = "1" ] && module=$(_kernel_cache_module) || return 0
    start_ms=$(_kernel_cache_now_ms)
    timeout 600 python3 -I "$module" prune --store "$TRTLLM_CI_KERNEL_CACHE_STORE" --timeout 300 ||
        true
    _kernel_cache_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"kernel_cache_prune\",\"start_ms\":${start_ms},\"end_ms\":$(_kernel_cache_now_ms)}"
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
# result. In a named run, each task marks the end of its tests, and the first task of each node
# then adds the node's new kernels to the store if the job passed, once every task of the node has
# ended its tests: a task that still runs can leave a file of the kernel cache directory half
# written. The first task waits 15 minutes at most for both, and without them adds nothing. A
# passed job of one node then prunes the store. A failed job adds nothing and quarantines nothing:
# a failure does not tell which kernels of the store, if any, it came from.
# The servers of a disaggregated run stop before its benchmark decides whether the run passed, so
# its steps store nothing here: its last step does, with kernel_cache_store_node.
kernel_cache_finish() {
    local exit_code="$1"
    [ -n "${_kc_state_dir:-}" ] && [ -z "${DISAGG_SERVING_TYPE:-}" ] || return 0
    if [ "${SLURM_PROCID:-0}" = "0" ]; then
        { printf '%s\n' "$exit_code" > "$_kc_state_dir/verdict.tmp" &&
            mv -f "$_kc_state_dir/verdict.tmp" "$_kc_state_dir/verdict"; } || true
    fi
    [ -n "${TRTLLM_CI_KERNEL_CACHE_NAME:-}" ] || return 0
    : > "$_kc_tasks_dir/${_kc_localid}.ended" || true
    [ "${_kc_localid:-}" = "0" ] || return 0

    local deadline=$((SECONDS + 900)) verdict="" start_ms
    while [ "$SECONDS" -lt "$deadline" ]; do
        verdict=$(cat "$_kc_state_dir/verdict" 2>/dev/null) || verdict=""
        if [ -n "$verdict" ] && { [ "$verdict" != "0" ] || _kernel_cache_node_ended; }; then
            break
        fi
        sleep 5
    done
    start_ms=$(_kernel_cache_now_ms)
    if [ "$verdict" = "0" ] && ! _kernel_cache_node_ended; then
        echo "Not storing the kernels of node ${_kc_nodeid}: not every task of the node ended its tests"
    elif [ "$verdict" = "0" ]; then
        _kernel_cache_store "$_kc_nodeid"
    fi
    _kernel_cache_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"kernel_cache_store\",\"start_ms\":${start_ms},\"end_ms\":$(_kernel_cache_now_ms),\"meta\":{\"verdict\":\"${verdict}\"}}"
    if [ "$verdict" = "0" ]; then
        _kernel_cache_prune "${_kc_nnodes:-}"
    fi
    return 0
}

# The last step of a disaggregated run, which jenkins/scripts/perf/disaggregated/
# slurm_launch_draft.sh starts on one task of each node once the benchmark passed and every server
# has exited: in a named run, add the node's new kernels to the store. A job of one node then
# prunes the store.
kernel_cache_store_node() {
    [ -n "${TRTLLM_CI_KERNEL_CACHE_STORE:-}" ] && [ -n "${TRTLLM_CI_KERNEL_CACHE_NAME:-}" ] &&
        [ -n "${jobWorkspace:-}" ] || return 0
    local start_ms
    start_ms=$(_kernel_cache_now_ms)
    _kernel_cache_store "${SLURM_NODEID:-0}"
    _kernel_cache_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"kernel_cache_store\",\"start_ms\":${start_ms},\"end_ms\":$(_kernel_cache_now_ms),\"meta\":{\"verdict\":\"0\"}}"
    _kernel_cache_prune "${SLURM_JOB_NUM_NODES:-}"
}
