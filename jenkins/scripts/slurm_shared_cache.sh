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

# Shared CI cache lifecycle hooks for Slurm sbatch stages.
#
# L0_Test.groovy resolves jenkins/config/shared_cache_registry.yml and exports:
#   TRTLLM_SHARED_CACHE_APPS      Comma-separated entries:
#                                 name:mount_path:local_dir:mode:load_timeout:store_timeout
#   TRTLLM_SHARED_CACHE_ROLE      pre_merge | post_merge
#   TRTLLM_SHARED_CACHE_SCOPE     Stage name
#   TRTLLM_SHARED_CACHE_RUN_NAME  Post-merge run identifier (unset on pre-merge)
#
# Every function in this file degrades safely to a cold run and returns 0 so
# cache errors never fail a CI stage.

SHARED_CACHE_KERNEL_MARKER=".trtllm_kernel_cache.json"

_shared_cache_now_ms() {
    local ms
    ms=$(date +%s%3N 2>/dev/null || true)
    if [[ "$ms" =~ ^[0-9]{13,}$ ]]; then
        echo "$ms"
    else
        echo "$(date +%s)000"
    fi
}

_shared_cache_disabled() {
    case "${DISABLE_SHARED_CACHE:-}" in
        1|true|TRUE|yes|YES|on|ON) return 0 ;;
        *) return 1 ;;
    esac
}

_shared_cache_emit_phase() {
    if [ "${SLURM_PROCID:-0}" != "0" ] || [ -z "${jobWorkspace:-}" ]; then
        return 0
    fi
    mkdir -p "$jobWorkspace" 2>/dev/null || true
    printf '%s\n' "$1" >> "$jobWorkspace/phase_timeline.jsonl" 2>/dev/null || true
}

_shared_cache_run_with_timeout() {
    local secs="$1"
    shift
    if command -v timeout >/dev/null 2>&1; then
        timeout "$secs" "$@"
    else
        "$@"
    fi
}

_shared_cache_check_dir_safe() {
    local dir="$1"
    [ -d "$dir" ] || return 1
    python3 -I - "$dir" <<'PY'
import os, sys
p = sys.argv[1]
st = os.lstat(p)
if st.st_uid != os.geteuid():
    sys.exit(2)
if st.st_mode & 0o022:
    sys.exit(3)
PY
}

_shared_cache_kernel_module() {
    if [ -n "${TRTLLM_SHARED_CACHE_KERNEL_MODULE:-}" ] && [ -f "$TRTLLM_SHARED_CACHE_KERNEL_MODULE" ]; then
        printf '%s\n' "$TRTLLM_SHARED_CACHE_KERNEL_MODULE"
        return 0
    fi
    python3 -I -c '
import importlib.util, os, sys
spec = importlib.util.find_spec("tensorrt_llm")
if not spec or not spec.origin:
    sys.exit(1)
path = os.path.join(os.path.dirname(spec.origin), "kernel_cache.py")
if not os.path.isfile(path):
    sys.exit(1)
print(path)
' 2>/dev/null
}

# Called in slurm_install.sh on SLURM_LOCALID=0 before writing the install lock.
shared_cache_load() {
    if _shared_cache_disabled; then
        echo "[shared_cache] DISABLE_SHARED_CACHE is set; skipping load."
        return 0
    fi
    [ -n "${TRTLLM_SHARED_CACHE_APPS:-}" ] && [ -n "${jobWorkspace:-}" ] || return 0
    [ "${SLURM_LOCALID:-0}" = "0" ] || return 0

    local state_dir node start_ms entry name mount_path local_dir mode load_timeout store_timeout
    state_dir="$jobWorkspace/shared_cache_job_${SLURM_JOB_ID:-local}"
    node="${SLURM_NODEID:-0}"
    mkdir -p "$state_dir" 2>/dev/null || return 0
    start_ms=$(_shared_cache_now_ms)

    local overall_state="cold"
    local IFS_ORIG="$IFS"
    IFS=',' read -r -a _sc_entries <<< "$TRTLLM_SHARED_CACHE_APPS"
    IFS="$IFS_ORIG"

    for entry in "${_sc_entries[@]}"; do
        IFS=':' read -r name mount_path local_dir mode load_timeout store_timeout <<< "$entry"
        [ -n "$name" ] && [ -n "$mount_path" ] || continue
        local app_state="fallback"
        if ! _shared_cache_check_dir_safe "$mount_path"; then
            echo "[shared_cache] WARNING: store '$mount_path' for '$name' failed existence/owner/mode check; falling back to cold."
            printf '%s\n' "fallback" > "$state_dir/load_${name}_node${node}" 2>/dev/null || true
            continue
        fi

        if [ "$name" = "kernel_cache" ]; then
            local module=""
            if module=$(_shared_cache_kernel_module); then
                app_state=$(_shared_cache_run_with_timeout "${load_timeout:-900}" python3 -I "$module" load \
                    --store "$mount_path" \
                    --dir "$local_dir" \
                    --summary "$state_dir/load_${name}_node${node}.json") || app_state="cold"
                case "$app_state" in
                    warm:*) overall_state="warm" ;;
                    *) app_state="cold" ;;
                esac
            else
                app_state="mount_verified_cold"
            fi
        else
            app_state="mount_verified"
        fi
        echo "[shared_cache] node=${node} app=${name} mode=${mode} state=${app_state}"
        printf '%s\n' "$app_state" > "$state_dir/load_${name}_node${node}" 2>/dev/null || true
    done

    _shared_cache_emit_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"shared_cache_load\",\"start_ms\":${start_ms},\"end_ms\":$(_shared_cache_now_ms),\"meta\":{\"state\":\"${overall_state}\",\"role\":\"${TRTLLM_SHARED_CACHE_ROLE:-pre_merge}\"}}"
    return 0
}

# Called in slurm_run.sh on every rank before Slurm vars are cleared and before rank barrier.
shared_cache_init() {
    if _shared_cache_disabled; then
        return 0
    fi
    [ -n "${TRTLLM_SHARED_CACHE_APPS:-}" ] && [ -n "${jobWorkspace:-}" ] || return 0
    _sc_localid="${SLURM_LOCALID:-0}"
    _sc_nodeid="${SLURM_NODEID:-0}"
    _sc_nnodes="${SLURM_STEP_NUM_NODES:-${SLURM_JOB_NUM_NODES:-1}}"
    if [ -n "${DISAGG_SERVING_TYPE:-}" ]; then
        _sc_nnodes="${SLURM_JOB_NUM_NODES:-1}"
    fi
    _sc_state_dir="$jobWorkspace/shared_cache_job_${SLURM_JOB_ID:-local}"
    _sc_tasks_dir="$_sc_state_dir/tasks_step${SLURM_STEP_ID:-0}_node${_sc_nodeid}"
    if [ "${TRTLLM_SHARED_CACHE_ROLE:-}" = "post_merge" ] && \
       [ -n "${TRTLLM_SHARED_CACHE_RUN_NAME:-}" ] && \
       [ -z "${DISAGG_SERVING_TYPE:-}" ]; then
        { mkdir -p "$_sc_tasks_dir" && : > "$_sc_tasks_dir/${_sc_localid}.started"; } 2>/dev/null || true
    fi
    return 0
}

# Called in slurm_run.sh on every rank after the rank barrier.
shared_cache_export() {
    if _shared_cache_disabled || [ -z "${_sc_state_dir:-}" ]; then
        return 0
    fi
    local entry name mount_path local_dir mode load_timeout store_timeout
    local IFS_ORIG="$IFS"
    IFS=',' read -r -a _sc_entries <<< "${TRTLLM_SHARED_CACHE_APPS:-}"
    IFS="$IFS_ORIG"

    for entry in "${_sc_entries[@]}"; do
        IFS=':' read -r name mount_path local_dir mode load_timeout store_timeout <<< "$entry"
        if [ "$name" = "kernel_cache" ] && [ -n "$local_dir" ]; then
            if [ -f "$local_dir/$SHARED_CACHE_KERNEL_MARKER" ]; then
                export TRTLLM_KERNEL_CACHE_DIR="$local_dir"
                echo "[shared_cache] TRTLLM_KERNEL_CACHE_DIR=$TRTLLM_KERNEL_CACHE_DIR"
            fi
            export TRTLLM_CI_KERNEL_CACHE_STATE_DIR="$_sc_state_dir"
            export TRTLLM_CI_KERNEL_CACHE_NODES="${_sc_nnodes:-1}"
        fi
    done
    return 0
}

_shared_cache_node_tasks_ended() {
    local started ended
    started=("$_sc_tasks_dir"/*.started)
    ended=("$_sc_tasks_dir"/*.ended)
    [ -e "${ended[0]}" ] && [ "${#ended[@]}" -ge "${#started[@]}" ]
}

# Called in slurm_run.sh on every rank after pytest finishes, with exit_code as $1.
shared_cache_finish() {
    local exit_code="${1:-1}"
    if _shared_cache_disabled || [ -z "${_sc_state_dir:-}" ] || [ -n "${DISAGG_SERVING_TYPE:-}" ]; then
        return 0
    fi
    if [ "${SLURM_PROCID:-0}" = "0" ]; then
        { mkdir -p "$_sc_state_dir" &&
            printf '%s\n' "$exit_code" > "$_sc_state_dir/verdict.tmp" &&
            mv -f "$_sc_state_dir/verdict.tmp" "$_sc_state_dir/verdict"; } 2>/dev/null || true
    fi
    if [ "${TRTLLM_SHARED_CACHE_ROLE:-}" != "post_merge" ] || [ -z "${TRTLLM_SHARED_CACHE_RUN_NAME:-}" ]; then
        return 0
    fi
    : > "$_sc_tasks_dir/${_sc_localid}.ended" 2>/dev/null || true
    [ "${_sc_localid:-0}" = "0" ] || return 0

    local wait_limit="${TRTLLM_SHARED_CACHE_VERDICT_WAIT_S:-900}"
    local deadline=$((SECONDS + wait_limit))
    local verdict=""
    while [ "$SECONDS" -lt "$deadline" ]; do
        verdict=$(cat "$_sc_state_dir/verdict" 2>/dev/null) || verdict=""
        if [ -n "$verdict" ] && { [ "$verdict" != "0" ] || _shared_cache_node_tasks_ended; }; then
            break
        fi
        sleep 1
    done

    local start_ms
    start_ms=$(_shared_cache_now_ms)
    if [ "$verdict" = "0" ] && ! _shared_cache_node_tasks_ended; then
        echo "[shared_cache] Skip store on node ${_sc_nodeid}: not all local tasks ended."
    elif [ "$verdict" = "0" ]; then
        local entry name mount_path local_dir mode load_timeout store_timeout
        local IFS_ORIG="$IFS"
        IFS=',' read -r -a _sc_entries <<< "${TRTLLM_SHARED_CACHE_APPS:-}"
        IFS="$IFS_ORIG"
        for entry in "${_sc_entries[@]}"; do
            IFS=':' read -r name mount_path local_dir mode load_timeout store_timeout <<< "$entry"
            [ "$mode" = "rw" ] || continue
            if [ "$name" = "kernel_cache" ] && [ -f "$local_dir/$SHARED_CACHE_KERNEL_MARKER" ]; then
                local module=""
                if module=$(_shared_cache_kernel_module); then
                    _shared_cache_run_with_timeout "${store_timeout:-1500}" python3 -I "$module" store \
                        --store "$mount_path" \
                        --dir "$local_dir" \
                        --name "$TRTLLM_SHARED_CACHE_RUN_NAME" \
                        --scope "${TRTLLM_SHARED_CACHE_SCOPE:-}" \
                        --node-index "${_sc_nodeid:-0}" \
                        --commit "${gitlabCommit:-}" || true
                fi
            fi
        done
    fi
    _shared_cache_emit_phase "{\"v\":1,\"layer\":\"L3\",\"kind\":\"phase\",\"phase_id\":\"shared_cache_store\",\"start_ms\":${start_ms},\"end_ms\":$(_shared_cache_now_ms),\"meta\":{\"verdict\":\"${verdict}\"}}"
    return 0
}
