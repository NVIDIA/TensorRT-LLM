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
#
# Body of the fat-sqsh SLURM sbatch job. Called from a thin generated wrapper
# that sets the following required environment variables:
#
#   FAT_ENROOT_CONFIG_PATH - private registry configuration from the submitter
#   FAT_CONTAINER_DIR       - scratch path for enroot base .sqsh files
#   FAT_CONTAINER           - docker URI of the base image, in enroot's host#path form
#   FAT_SQSH_PATH           - fat .sqsh path to write, named by computeFatSqshPath() in L0_Test.groovy
#   FAT_LLM_TAR_ARTIFACT_PATH - artifact path of the TRT-LLM tarball, read with FAT_FETCH_HELPER_PATH
#   FAT_BUILD_SCRIPT_PATH   - path to fat_build_inline.sh on the SLURM node
#   FAT_TAR_NAME            - tarball filename (e.g. TensorRT-LLM.tar.gz)
#   FAT_FETCH_HELPER_PATH   - path to fetch_build_artifact.sh on the SLURM node
#   ARTIFACTORY_NETRC, ARTIFACTORY_CREDENTIAL_ID
#                           - read by fetch_build_artifact.sh; ARTIFACTORY_NETRC is deleted on exit

set -euo pipefail
trap 'rc=$?; echo "Error on line $LINENO: exit $rc"; exit $rc' ERR
export ENROOT_CACHE_PATH='/home/svc_tensorrt/.cache/enroot'
# fat_build_inline.sh deletes the netrc after its download; this covers every other way out.
removeNetrc() {
    if [ -n "${ARTIFACTORY_NETRC:-}" ]; then
        rm -f "$ARTIFACTORY_NETRC"
    fi
}
removeBuilderConfig() {
    rm -f "${FAT_ENROOT_CONFIG_PATH:?}/.credentials"
    rmdir "$FAT_ENROOT_CONFIG_PATH" 2>/dev/null || [ ! -d "$FAT_ENROOT_CONFIG_PATH" ]
}
trap 'removeBuilderConfig; removeNetrc' EXIT

# Resolve base sqsh using image digest (shared cache, same logic as srunPrologue).
mkdir -p "${FAT_CONTAINER_DIR}"
if printf '%s' "${FAT_CONTAINER}" | grep -q '@sha256:'; then
    imageDigest=$(printf '%s' "${FAT_CONTAINER}" | grep -oP '(?<=@sha256:)[a-f0-9]+')
else
    imageDigest=$(printf '%s' "${FAT_CONTAINER}" | sha256sum | cut -d' ' -f1)
fi
baseSqshPath="${FAT_CONTAINER_DIR}/container-${imageDigest}.sqsh"

# Import base sqsh if not already cached (flock so concurrent builds share one import).
importContainerWithRetries() {
    local docker_uri=$1
    local output_path=$2
    local max_attempts=${3:-3}
    local delay=${4:-60}
    local attempt=1
    local tmp_path
    local import_base
    local import_tmp_dir
    exec 9>"${output_path}.lock" || true
    flock 9 || true
    if [ -f "$output_path" ]; then
        echo "[fat_build_sbatch] Reusing cached base sqsh: $output_path"
        touch "$output_path" || true
        flock -u 9 || true
        return 0
    fi
    tmp_path="${output_path}.${SLURM_JOB_ID:-$$}.tmp"
    rm -f "$tmp_path" || true
    # enroot import unpacks the image layers under ENROOT_TEMP_PATH. On some MARS
    # Slurm clusters (for example cs-oci-ord), the prolog of a new job can wrongly
    # chown the directories in the default ENROOT_TEMP_PATH to another user, and an
    # import running at that time then produces a broken .sqsh. See TRTLLMINF-548.
    # As a workaround, point ENROOT_TEMP_PATH to a job-private directory under this
    # user's enroot data directory, or under /tmp when enroot cannot report that
    # directory.
    import_base=$(enroot info 2>/dev/null | sed -n 's/^[[:space:]]*ENROOT_DATA_PATH=//p' || true)
    if [ -z "$import_base" ] || [ ! -O "$import_base" ] || [ ! -w "$import_base" ]; then
        echo "[fat_build_sbatch] WARNING: no writable per-user ENROOT_DATA_PATH from 'enroot info' ('$import_base'); importing in /tmp"
        import_base=/tmp
    fi
    # Remove directories left behind by killed imports: ours, last changed more than
    # one day ago (an import takes far less).
    find "$import_base" -mindepth 1 -maxdepth 1 -type d -name '.enroot-import.*' -user "$(id -u)" -mmin +1440 -exec rm -rf {} + 2>/dev/null || true
    import_tmp_dir=$(mktemp -d "$import_base/.enroot-import.XXXXXX")
    echo "[fat_build_sbatch] enroot import temp dir: $import_tmp_dir"
    df -hP "$import_tmp_dir" || true
    until ENROOT_CONFIG_PATH="$FAT_ENROOT_CONFIG_PATH" ENROOT_TEMP_PATH="$import_tmp_dir" \
        enroot import -o "$tmp_path" -- "docker://$docker_uri"; do
        if (( attempt >= max_attempts )); then
            echo "[fat_build_sbatch] enroot import failed after $max_attempts attempts"
            rm -f "$tmp_path" || true
            rm -rf "$import_tmp_dir" || true
            flock -u 9 || true
            return 1
        fi
        echo "[fat_build_sbatch] enroot import failed (attempt $attempt of $max_attempts). Retrying in ${delay}s..."
        rm -f "$tmp_path" || true
        sleep $delay
        attempt=$((attempt + 1))
    done
    rm -rf "$import_tmp_dir" || true
    mv -f "$tmp_path" "$output_path"
    flock -u 9 || true
}
importContainerWithRetries "${FAT_CONTAINER}" "$baseSqshPath"
trap removeNetrc EXIT
removeBuilderConfig

# Build fat sqsh from cached base sqsh.
fatSqshPath="${FAT_SQSH_PATH}"
mkdir -p "$(dirname "$fatSqshPath")"
if [ -f "$fatSqshPath" ]; then
    echo "[fat_build_sbatch] Fat sqsh already exists: $fatSqshPath"
    exit 0
fi
bash "${FAT_BUILD_SCRIPT_PATH}" "$fatSqshPath" "$baseSqshPath" "${FAT_LLM_TAR_ARTIFACT_PATH}" "${FAT_TAR_NAME}" || echo "[fat_build_sbatch] Build failed (non-fatal); GPU job will fall back to base sqsh + full install"
