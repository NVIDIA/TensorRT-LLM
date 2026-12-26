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

# Set up error handling
set -xEeuo pipefail
trap 'rc=$?; echo "Error in file ${BASH_SOURCE[0]} on line $LINENO: $BASH_COMMAND (exit $rc)"; exit $rc' ERR

# Source utilities
bashUtilsPath="$(dirname "${BASH_SOURCE[0]}")/$(basename "${BASH_SOURCE[0]}" | sed 's/slurm_install\.sh/bash_utils.sh/')"
source "$bashUtilsPath"

# The read helper (jenkins/scripts/fetch_build_artifact.sh) sits beside this script, under the same
# per-job prefix. ARTIFACTORY_NETRC and ARTIFACTORY_CREDENTIAL_ID reach it from the job script.
# fetchHelperPath is used after slurm_install_setup changes into $resourcePathNode, so run or
# source this script by an absolute path.
fetchHelperPath="$(dirname "${BASH_SOURCE[0]}")/$(basename "${BASH_SOURCE[0]}" | sed 's/slurm_install\.sh/fetch_build_artifact.sh/')"
# The read helper's exit status for a transfer that still failed after its own retries, the one
# failure of the helper that the download tries again. Its other failures, such as an absent package
# or a rejected credential, are final.
FETCH_TRANSFER_FAILED=4

# ARTIFACTORY_NETRC holds the token of the credential that publishes build artifacts to
# artifactory.nvidia.com and pushes CI's container images, and package downloads are its only
# readers, so it is deleted once every node has downloaded the main and optional C++ test
# archives, before any rank starts the tests; on one node, before the package is extracted. The nodes of a multi-node step
# share the one file in the job workspace: each marks its download finished beside it and goes on to
# install the package, and the node that finds every node of this run of the step finished deletes
# it. No later step of the job downloads the package again. A run that Slurm requeues after the
# deletion has no netrc, so its download fails.
remove_artifactory_netrc() {
    local netrc="${ARTIFACTORY_NETRC:-}"
    if [ -z "$netrc" ]; then
        return 0
    fi
    local numNodes="${SLURM_STEP_NUM_NODES:-1}"
    # With an unexpected count, the job cleanup removes the netrc instead.
    if ! [[ "$numNodes" =~ ^[1-9][0-9]*$ ]]; then
        return 0
    fi
    if [ "$numNodes" -gt 1 ]; then
        local doneDir
        doneDir="$(dirname "$netrc")/netrc_done_job_${SLURM_JOB_ID:-local}"
        doneDir+="_restart_${SLURM_RESTART_COUNT:-0}_step_${SLURM_STEP_ID:-0}"
        mkdir -p "$doneDir"
        touch "$doneDir/node_${SLURM_NODEID:-0}"
        local markers=("$doneDir"/node_*)
        if [ "${#markers[@]}" -lt "$numNodes" ]; then
            return 0
        fi
    fi
    rm -f "$netrc"
}

download_cpp_tests() {
    cppTestArchive=""
    if [[ -z "${cppTestTarArtifactPath:-}" ]]; then
        return 0
    fi
    cppTestArchive="$resourcePathNode/cpp-tests-$tarName"
    if ! retry_command --timeout 1800 --retry-on "$FETCH_TRANSFER_FAILED,124" \
        bash "$fetchHelperPath" "$cppTestTarArtifactPath" "$cppTestArchive"; then
        remove_artifactory_netrc
        echo "C++ test artifact download failed: $cppTestTarArtifactPath"
        return 1
    fi
}

_phase_now_ms() {
    local ms
    ms=$(date +%s%3N 2>/dev/null || true)
    if [[ "$ms" =~ ^[0-9]{13,}$ ]]; then
        echo "$ms"
    else
        echo "$(date +%s)000"
    fi
}

_emit_install_phase_event() {
    if [ "${SLURM_PROCID:-0}" -ne 0 ] || [ -z "${jobWorkspace:-}" ]; then
        return 0
    fi
    local start_ms="$1" end_ms="$2" fat_hit="$3"
    mkdir -p "$jobWorkspace" 2>/dev/null || true
    printf '{"v":1,"layer":"L3","kind":"phase","phase_id":"container_install","start_ms":%s,"end_ms":%s,"meta":{"fat_sqsh_hit":%s}}\n' \
        "$start_ms" "$end_ms" "$fat_hit" \
        >> "$jobWorkspace/phase_timeline.jsonl" 2>/dev/null || true
}

slurm_install_setup() {
    : "${tarName:?tarName is required}"
    : "${llmTarArtifactPath:?llmTarArtifactPath is required}"
    : "${resourcePathNode:?resourcePathNode is required}"
    : "${stageName:?stageName is required}"
    : "${pytestCommand:?pytestCommand is required}"
    # Both are recomputed after the install block below, because the fat sqsh path
    # points resourcePathNode at the pre-baked tree. Setting them here as well keeps
    # the lock file that the SLURM_LOCALID != 0 ranks wait on in one directory: the
    # stale-lock cleanup runs before that block, so without this cd it would look in
    # whatever directory slurm_run.sh happened to be in.
    cd $resourcePathNode
    llmSrcNode=$resourcePathNode/TensorRT-LLM/src

    # Use unique lock file for this job ID
    lock_file="install_lock_job_${SLURM_JOB_ID:-local}_node_${SLURM_NODEID:-0}.lock"

    if [ $SLURM_LOCALID -eq 0 ]; then
        local _install_start_ms _fat_sqsh_hit
        _install_start_ms=$(_phase_now_ms)
        _fat_sqsh_hit=false
        # Authenticate github.com traffic. GITHUB_CLONE_TOKEN is exported by the sbatch launch script
        set +x
        if [ -n "${GITHUB_CLONE_TOKEN:-}" ]; then
            git config --global --replace-all \
                url."https://x-access-token:${GITHUB_CLONE_TOKEN}@github.com/".insteadOf \
                "https://github.com/"
            echo "Configured authenticated github.com access via git insteadOf."
        fi
        set -x

        if [ -f "$lock_file" ]; then
            rm -f "$lock_file"
        fi

        nvidia-smi && nvidia-smi -q && nvidia-smi topo -m
        local _fat_root=""
        local _fat_sqsh_dir="${FAT_SQSH_DIR:-/opt/trtllm-fat}"
        if [[ "${SKIP_INSTALL:-0}" == "1" ]]; then
            if [ -f "$_fat_sqsh_dir/trtllm_installed.txt" ] && [ -d "$_fat_sqsh_dir/TensorRT-LLM/src" ]; then
                _fat_root="$_fat_sqsh_dir"
            elif [ -f "$resourcePathNode/trtllm_installed.txt" ] && [ -d "$resourcePathNode/TensorRT-LLM/src" ]; then
                _fat_root="$resourcePathNode"
            else
                echo "WARNING: SKIP_INSTALL=1 but pre-baked TensorRT-LLM tree was not found under $_fat_sqsh_dir or $resourcePathNode; falling back to full install."
            fi
        fi
        if [[ -n "$_fat_root" ]]; then
            # Fat sqsh: source tree and packages are already in the container.
            echo "SKIP_INSTALL=1: using the source and wheel pre-baked in fat sqsh at ${_fat_root}/TensorRT-LLM/"
            _fat_sqsh_hit=true
            resourcePathNode=/tmp
            if [[ "$_fat_root" != "$resourcePathNode" ]]; then
                rm -rf "$resourcePathNode/TensorRT-LLM"
                ln -sfn "$_fat_root/TensorRT-LLM" "$resourcePathNode/TensorRT-LLM"
            fi
            download_cpp_tests
            remove_artifactory_netrc
        else
            cd "$resourcePathNode"
            archive_path="$resourcePathNode/$tarName"
            # Job/node-specific tmp path to avoid collisions on concurrent jobs
            archive_tmp="${archive_path}.tmp.${SLURM_JOB_ID:-local}.${SLURM_NODEID:-0}"
            rm -f "$archive_path" "$archive_tmp"
            # Download the artifact idempotently with retry: each attempt writes to the tmp path, and
            # only a successful one promotes it. A failed transfer, or an attempt that timed out (124),
            # is tried again; any other failure is final.
            if ! retry_command --timeout 1800 --retry-on "$FETCH_TRANSFER_FAILED,124" bash -c 'bash "$1" "$2" "$3" && mv -f "$3" "$4"' _ "$fetchHelperPath" "$llmTarArtifactPath" "$archive_tmp" "$archive_path"; then
                rm -f "$archive_tmp"
                remove_artifactory_netrc
                echo "Artifact download failed: $llmTarArtifactPath"
                return 1
            fi
            download_cpp_tests
            remove_artifactory_netrc
            if [ ! -f "$archive_path" ]; then
                rm -f "$archive_tmp"
                echo "Artifact download did not produce $archive_path"
                return 1
            fi
            tar -zxf "$archive_path"
            which python3
            python3 --version
            retry_command apt-get install -y libffi-dev
            if [[ "${pytestCommand:-}" == *--run-ray* ]]; then
                retry_command --timeout 2700 pip3 install --retries 10 "ray[default]==2.55.1"
            fi
            llmSrcNode=$resourcePathNode/TensorRT-LLM/src
            retry_command --timeout 2700 bash -c "cd $llmSrcNode && pip3 install --retries 10 -r requirements-dev.txt"
            retry_command --timeout 2700 bash -c "cd $llmSrcNode && pip3 install --retries 10 -r requirements-grpc-smg.txt"
            retry_command --timeout 2700 bash -c "cd $resourcePathNode && pip3 install --retries 10 --force-reinstall --no-deps TensorRT-LLM/tensorrt_llm-*.whl"
        fi
        # The sbatch launch script exports MODEL_EXPRESS_VERSION for ModelExpress stages only.
        if [[ -n "${MODEL_EXPRESS_VERSION:-}" ]]; then
            # The wheel goes in with --no-deps, so its `mx` extra never applies.
            retry_command --timeout 2700 pip3 install --retries 10 "modelexpress==${MODEL_EXPRESS_VERSION}"
        fi
        llmSrcNode=$resourcePathNode/TensorRT-LLM/src
        if [[ -n "${cppTestArchive:-}" ]]; then
            tar -zxf "$cppTestArchive" -C "$llmSrcNode"
        fi
        cd $resourcePathNode
        gpuUuids=$(nvidia-smi -q | grep "GPU UUID" | awk '{print $4}' | tr '\n' ',' || true)
        hostNodeName="${HOST_NODE_NAME:-$(hostname -f || hostname)}"
        echo "HOST_NODE_NAME = $hostNodeName ; GPU_UUIDS = $gpuUuids ; STAGE_NAME = $stageName"
        # JIT kernels that earlier runs added to the store (a no-op unless the launch script
        # names one), loaded before the lock lets the node's other tasks start.
        source "$llmSrcNode/jenkins/scripts/slurm_kernel_cache.sh"
        kernel_cache_load
        echo "(Writing install lock) Current directory: $(pwd)"
        touch "$lock_file"
        _emit_install_phase_event "$_install_start_ms" "$(_phase_now_ms)" "$_fat_sqsh_hit"
    else
        echo "(Waiting for install lock) Current directory: $(pwd)"
        while [ ! -f "$lock_file" ]; do
            sleep 10
        done
    fi
}

# Only run slurm_install_setup when script is executed directly (not sourced)
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    slurm_install_setup
fi
