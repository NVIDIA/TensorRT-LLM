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
# readers, so it is deleted once every node has downloaded the main, optional C++ test, and
# optional sanity wheel archives, before any rank starts the tests; on one node, before the package is extracted. The nodes of a multi-node step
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

_download_artifact_atomic() {
    local artifact_path="$1" dest_path="$2" timeout_secs="$3" label="$4"
    local tmp_path="${dest_path}.tmp.${SLURM_JOB_ID:-local}.${SLURM_NODEID:-0}"
    rm -f "$dest_path" "$tmp_path"
    if ! retry_command --timeout "$timeout_secs" --retry-on "$FETCH_TRANSFER_FAILED,124" \
        bash -c 'bash "$1" "$2" "$3" && mv -f "$3" "$4"' _ \
        "$fetchHelperPath" "$artifact_path" "$tmp_path" "$dest_path"; then
        rm -f "$tmp_path"
        remove_artifactory_netrc
        echo "${label} download failed: ${artifact_path}"
        return 1
    fi
}

download_sanity_wheel() {
    sanityWheelFile=""
    if [[ "${SANITY_MODE:-}" == "package" && -z "${SANITY_WHEEL_ARTIFACT_PATH:-}" ]]; then
        remove_artifactory_netrc
        echo "SANITY_WHEEL_ARTIFACT_PATH is required when SANITY_MODE=package" >&2
        return 1
    fi
    if [[ -z "${SANITY_WHEEL_ARTIFACT_PATH:-}" ]]; then
        return 0
    fi
    local wheel_dir="$resourcePathNode/sanity-wheel"
    mkdir -p "$wheel_dir"
    sanityWheelFile="$wheel_dir/$(basename "$SANITY_WHEEL_ARTIFACT_PATH")"
    _download_artifact_atomic "$SANITY_WHEEL_ARTIFACT_PATH" "$sanityWheelFile" 2400 "Sanity wheel"
}

_configure_git_auth() {
    set +x
    if [ -n "${GITHUB_CLONE_TOKEN:-}" ] && command -v git >/dev/null 2>&1; then
        git config --global --replace-all \
            url."https://x-access-token:${GITHUB_CLONE_TOKEN}@github.com/".insteadOf \
            "https://github.com/"
        echo "Configured authenticated github.com access via git insteadOf."
    fi
    set -x
}

_apt_install() {
    # Keep host-injected conffiles (such as read-only /etc/ssh/ssh_config) non-interactively.
    retry_command apt-get install -y \
        -o Dpkg::Options::=--force-confdef \
        -o Dpkg::Options::=--force-confold \
        "$@"
}

_configure_ubuntu_apt_mirror() {
    if [ ! -f /etc/os-release ]; then
        return 0
    fi
    local id codename arch repo_url
    id=$(grep '^ID=' /etc/os-release | cut -d= -f2 | tr -d '"')
    if [ "$id" != "ubuntu" ]; then
        return 0
    fi
    codename=$(grep '^VERSION_CODENAME=' /etc/os-release | cut -d= -f2 | tr -d '"')
    arch=$(uname -m)
    if [ ! -f /etc/ssl/certs/ca-certificates.crt ]; then
        retry_command apt-get update
        _apt_install ca-certificates
    fi
    if [ "$arch" = "x86_64" ]; then
        repo_url="https://artifactory.nvidia.com/artifactory/ubuntu-remote"
    else
        repo_url="https://artifactory.nvidia.com/artifactory/ubuntu-ports-remote"
    fi
    rm -f /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources
    cat > /etc/apt/sources.list <<EOF
deb $repo_url $codename main restricted universe multiverse
deb $repo_url $codename-updates main restricted universe multiverse
deb $repo_url $codename-backports main restricted universe multiverse
deb $repo_url $codename-security main restricted universe multiverse
EOF
}

_sync_hf_cache() {
    export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
    mkdir -p "$HF_HOME"
    if [ -d /scratch.trt_llm_data/llm-models/hugging-face-cache ] && command -v rsync >/dev/null 2>&1; then
        retry_command rsync -r /scratch.trt_llm_data/llm-models/hugging-face-cache/ "$HF_HOME/"
    fi
}

_install_cuda_compat_if_needed() {
    local toolkit_pkg="${1:-}"
    if [[ ! "$toolkit_pkg" =~ ^cuda-toolkit-([0-9]+)-([0-9]+)$ ]]; then
        return 0
    fi
    local toolkit_major="${BASH_REMATCH[1]}"
    local toolkit_minor="${BASH_REMATCH[2]}"
    local compat_pkg="cuda-compat-${toolkit_major}-${toolkit_minor}"

    if ! command -v nvidia-smi >/dev/null 2>&1; then
        return 0
    fi
    local smi_out driver_cuda driver_major
    smi_out="$(nvidia-smi -q 2>/dev/null || true)"
    driver_cuda="$(awk -F: '!found && /^[[:space:]]*CUDA Version[[:space:]]*:/ { gsub(/[[:space:]]/, "", $2); print $2; found=1 }' <<< "$smi_out")"
    if [[ ! "$driver_cuda" =~ ^([0-9]+)\.[0-9]+$ ]]; then
        echo "Could not determine host driver CUDA version; skipping ${compat_pkg}" >&2
        return 0
    fi
    driver_major="${BASH_REMATCH[1]}"
    # CUDA minor version compatibility covers same-major drivers; install compat only for older majors.
    if (( 10#$driver_major >= 10#$toolkit_major )); then
        echo "Host driver CUDA ${driver_cuda} supports ${toolkit_pkg}; skipping ${compat_pkg}"
        return 0
    fi

    echo "Host driver CUDA ${driver_cuda} is older than ${toolkit_pkg}; installing ${compat_pkg}"
    _apt_install "$compat_pkg"

    local compat_base="${CUDA_COMPAT_BASE_DIR:-/usr/local}"
    local compat_dir="" candidate
    for candidate in \
        "${compat_base}/cuda-${toolkit_major}.${toolkit_minor}/compat" \
        "${compat_base}/cuda/compat"; do
        if [ -d "$candidate" ]; then
            compat_dir="$candidate"
            break
        fi
    done
    if [ -z "$compat_dir" ]; then
        echo "ERROR: ${compat_pkg} installed but compat directory not found under ${compat_base}" >&2
        return 1
    fi

    # The cuda-compat package does not ship an ld.so.conf.d entry; register it ahead of system libs.
    local ld_conf_dir="${CUDA_COMPAT_LD_CONF_DIR:-/etc/ld.so.conf.d}"
    mkdir -p "$ld_conf_dir"
    printf '%s\n' "$compat_dir" > "${ld_conf_dir}/00-cuda-compat.conf"
    ldconfig
    ldconfig -p 2>/dev/null | grep 'libcuda\.so\.1' || true
}

_install_sanity_environment() {
    local apt_pkgs
    export DEBIAN_FRONTEND=noninteractive
    case "${SANITY_MODE}" in
        package) apt_pkgs="python3-pip python3-dev git rsync curl wget" ;;
        image)   apt_pkgs="git rsync curl" ;;
        *)
            echo "Unsupported SANITY_MODE: ${SANITY_MODE}" >&2
            return 1
            ;;
    esac
    if [[ "${SANITY_MODE}" == "package" && "${SANITY_IS_DLFW:-false}" == "true" ]]; then
        [ -f /etc/pip/constraint.txt ] && : > /etc/pip/constraint.txt || true
        retry_command apt-get remove -y python3-pygments || true
        retry_command pip3 uninstall -y \
            nvidia-cutlass-dsl nvidia-cutlass-dsl-libs-base \
            nvidia-cutlass-dsl-libs-core nvidia-cutlass-dsl-libs-cu12 \
            nvidia-cutlass-dsl-libs-cu13 || true
        local site_dir
        site_dir="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
        if [ -n "$site_dir" ]; then
            rm -rf "$site_dir"/nvidia_cutlass_dsl*
        fi
    fi
    if [ "${_sanity_apt_ready:-0}" -eq 0 ]; then
        _configure_ubuntu_apt_mirror
        retry_command apt-get update
    fi
    # Word-splitting is intentional: apt_pkgs is a space-separated package list.
    _apt_install $apt_pkgs
    git config --global --add safe.directory "*"
    _configure_git_auth
    if [[ "${SANITY_MODE}" == "package" ]]; then
        retry_command pip3 config set global.break-system-packages true
        retry_command pip3 install --retries 10 'requests>=2.32.4,<3'
        pip3 uninstall -y tensorrt || true
        if [[ "${SANITY_IS_DLFW:-false}" != "true" && -n "${SANITY_CUDA_REPO:-}" ]]; then
            local cuda_deb="/tmp/cuda-keyring_1.1-1_all.deb"
            retry_command wget "https://developer.download.nvidia.com/compute/cuda/repos/${SANITY_CUDA_REPO}/${SANITY_CUDA_PLATFORM:-sbsa}/cuda-keyring_1.1-1_all.deb" -O "$cuda_deb"
            dpkg -i "$cuda_deb"
            rm -f "$cuda_deb"
            retry_command apt-get update
            _apt_install "${SANITY_CUDA_TOOLKIT_PKG:?SANITY_CUDA_TOOLKIT_PKG is required}"
            _install_cuda_compat_if_needed "${SANITY_CUDA_TOOLKIT_PKG}"
            if [ -d /usr/local/cuda/bin ]; then
                export PATH="/usr/local/cuda/bin:$PATH"
            fi
        fi
        if [[ -n "${SANITY_EXTRA_TORCH_ARGS:-}" ]]; then
            # Word-splitting is intentional: SANITY_EXTRA_TORCH_ARGS holds packages and --extra-index-url.
            retry_command --timeout 2700 bash -c "pip3 install --retries 10 ${SANITY_EXTRA_TORCH_ARGS}"
        fi
    fi
    if [[ "${SANITY_MODE}" == "image" ]]; then
        _sync_hf_cache
    fi
    if [[ "${SANITY_MODE}" == "package" ]]; then
        retry_command 2 10 --timeout 1800 bash -c '
            set -euo pipefail
            # Sanitize host UCX settings before unsetting SLURM_JOB_NUM_NODES. Preload system NVRTC.
            source "$1/jenkins/scripts/slurm_env_setup.sh"
            slurm_sanitize_ucx_env
            slurm_preload_system_nvrtc
            for v in ${!PMI@} ${!PMIX@} ${!MPI@} ${!OMPI@} ${!SLURM@}; do
                unset "$v"
            done
            export LLM_MODELS_ROOT=/scratch.trt_llm_data/llm-models
            export MODEL_CACHE_DIR=/scratch.trt_llm_data/llm-models
            export OMPI_ALLOW_RUN_AS_ROOT=1
            export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
            export PRTE_ALLOW_RUN_AS_ROOT=1
            export PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1
            export PMIX_HOSTNAME=mpi-node0
            # Pin single-node OpenMPI TCP transports to loopback on multi-NIC hosts.
            export OMPI_MCA_btl_tcp_if_include=lo
            export OMPI_MCA_oob_tcp_if_include=lo
            cd "$1/tests/unittest"
            python3 check_pip_install.py --wheel_path "$2"
        ' _ "$llmSrcNode" "$sanityWheelFile"
    fi
    retry_command --timeout 2700 bash -c "cd '$llmSrcNode' && pip3 install --retries 10 -r requirements-dev.txt"
    retry_command --timeout 2700 bash -c "cd '$llmSrcNode' && pip3 install --retries 10 -r requirements-grpc-smg.txt"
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
    mkdir -p "$resourcePathNode"
    cd "$resourcePathNode"
    llmSrcNode="$resourcePathNode/TensorRT-LLM/src"

    # Use unique lock file for this job ID
    lock_file="install_lock_job_${SLURM_JOB_ID:-local}_node_${SLURM_NODEID:-0}.lock"

    if [ $SLURM_LOCALID -eq 0 ]; then
        local _install_start_ms _fat_sqsh_hit
        _install_start_ms=$(_phase_now_ms)
        _fat_sqsh_hit=false
        # Authenticate github.com traffic. GITHUB_CLONE_TOKEN is exported by the sbatch launch script
        _configure_git_auth

        if [ -f "$lock_file" ]; then
            rm -f "$lock_file"
        fi

        nvidia-smi && nvidia-smi -q && nvidia-smi topo -m
        if [[ "${SKIP_INSTALL:-0}" == "1" ]]; then
            if [ -f "$resourcePathNode/trtllm_installed.txt" ] && [ -d "$resourcePathNode/TensorRT-LLM/src" ]; then
                _fat_sqsh_hit=true
            else
                echo "WARNING: SKIP_INSTALL=1 but pre-baked TensorRT-LLM tree was not found under $resourcePathNode; falling back to full install."
                record_fat_sqsh_fallback "$stageName" "${slurmClusterName:-unknown}" "prebaked_tree_missing" "${enrootImagePath:-$resourcePathNode}"
            fi
        fi
        if [[ "$_fat_sqsh_hit" == "true" ]]; then
            # Fat sqsh: source tree and packages are already in the container.
            echo "SKIP_INSTALL=1: using the source and wheel pre-baked in fat sqsh at ${resourcePathNode}/TensorRT-LLM/"
            download_cpp_tests
            remove_artifactory_netrc
        else
            cd "$resourcePathNode"
            archive_path="$resourcePathNode/$tarName"
            # Minimal base images (e.g. stock ubuntu:24.04) omit curl, which fetch_build_artifact.sh requires.
            local _sanity_apt_ready=0
            if [[ -n "${SANITY_MODE:-}" ]] && ! command -v curl >/dev/null 2>&1; then
                export DEBIAN_FRONTEND=noninteractive
                _configure_ubuntu_apt_mirror
                retry_command apt-get update
                _apt_install curl ca-certificates
                _sanity_apt_ready=1
            fi
            # Download the artifact idempotently with retry: each attempt writes to the tmp path, and
            # only a successful one promotes it. A failed transfer, or an attempt that timed out (124),
            # is tried again; any other failure is final.
            _download_artifact_atomic "$llmTarArtifactPath" "$archive_path" 1800 "Artifact"
            download_cpp_tests
            download_sanity_wheel
            remove_artifactory_netrc
            if [ ! -f "$archive_path" ]; then
                echo "Artifact download did not produce $archive_path"
                return 1
            fi
            tar -zxf "$archive_path"
            if [[ -n "${SANITY_MODE:-}" ]]; then
                _install_sanity_environment
            else
                which python3
                python3 --version
                _apt_install libffi-dev
                if [[ "${pytestCommand:-}" == *--run-ray* ]]; then
                    retry_command --timeout 2700 pip3 install --retries 10 "ray[default]==2.55.1"
                fi
                retry_command --timeout 2700 bash -c "cd $llmSrcNode && pip3 install --retries 10 -r requirements-dev.txt"
                retry_command --timeout 2700 bash -c "cd $llmSrcNode && pip3 install --retries 10 -r requirements-grpc-smg.txt"
                retry_command --timeout 2700 bash -c "cd $resourcePathNode && pip3 install --retries 10 --force-reinstall --no-deps TensorRT-LLM/tensorrt_llm-*.whl"
            fi
        fi
        # The sbatch launch script exports MODEL_EXPRESS_VERSION for ModelExpress stages only.
        if [[ -n "${MODEL_EXPRESS_VERSION:-}" ]]; then
            # The wheel goes in with --no-deps, so its `mx` extra never applies.
            retry_command --timeout 2700 pip3 install --retries 10 "modelexpress==${MODEL_EXPRESS_VERSION}"
        fi
        if [[ -n "${cppTestArchive:-}" ]]; then
            tar -zxf "$cppTestArchive" -C "$llmSrcNode"
        fi
        cd "$resourcePathNode"
        gpuUuids=$(nvidia-smi -q | grep "GPU UUID" | awk '{print $4}' | tr '\n' ',' || true)
        hostNodeName="${HOST_NODE_NAME:-$(hostname -f || hostname)}"
        echo "HOST_NODE_NAME = $hostNodeName ; GPU_UUIDS = $gpuUuids ; STAGE_NAME = $stageName"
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
