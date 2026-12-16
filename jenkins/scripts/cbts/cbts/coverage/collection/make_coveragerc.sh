#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Materialize $JOB_WORKSPACE/.coveragerc from coveragerc.template by substituting env placeholders.

set -euo pipefail

: "${TRTLLM_WHEEL_PATH:?TRTLLM_WHEEL_PATH is required}"
: "${JOB_WORKSPACE:?JOB_WORKSPACE is required}"
: "${STAGE_NAME:?STAGE_NAME is required}"

TEMPLATE_DIR="$(cd "$(dirname "$0")" && pwd)"
TEMPLATE_FILE="${TEMPLATE_DIR}/coveragerc.template"
OUTPUT_FILE="${JOB_WORKSPACE}/.coveragerc"

if [[ ! -f "${TEMPLATE_FILE}" ]]; then
    echo "error: template not found at ${TEMPLATE_FILE}" >&2
    exit 1
fi

CBTS_NATIVE_DIR="${CBTS_NATIVE_DIR:-/tmp/cbts_native}"
mkdir -p "${JOB_WORKSPACE}" "${CBTS_NATIVE_DIR}"
if [[ -n "${CBTS_PREBUILT_NATIVE_DIR:-}" && -d "${CBTS_PREBUILT_NATIVE_DIR}" ]]; then
    for probe_so in libcbts_cuda_hook.so _cbts_torch_dispatch.so; do
        if [[ -s "${CBTS_PREBUILT_NATIVE_DIR}/${probe_so}" && ! -s "${CBTS_NATIVE_DIR}/${probe_so}" ]]; then
            cp -f "${CBTS_PREBUILT_NATIVE_DIR}/${probe_so}" "${CBTS_NATIVE_DIR}/${probe_so}" 2>/dev/null || true
        fi
    done
fi
CBTS_OUTER_DIR="$(cd "${TEMPLATE_DIR}/../../.." && pwd)"
if [[ ! -s "${CBTS_NATIVE_DIR}/libcbts_cuda_hook.so" ]]; then
    PYTHONPATH="${CBTS_OUTER_DIR}" CBTS_NATIVE_DIR="${CBTS_NATIVE_DIR}" python3 -c \
        'import os; from cbts.coverage.collection.native_runtime import build_cuda_preload_hook; build_cuda_preload_hook(os.path.join(os.environ["CBTS_NATIVE_DIR"], "libcbts_cuda_hook.so"))' \
        >/dev/null 2>&1 || true
fi
if [[ ! -s "${CBTS_NATIVE_DIR}/_cbts_torch_dispatch.so" ]]; then
    PYTHONPATH="${CBTS_OUTER_DIR}" CBTS_NATIVE_DIR="${CBTS_NATIVE_DIR}" python3 -c \
        'import os; from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook; build_torch_dispatch_hook(os.path.join(os.environ["CBTS_NATIVE_DIR"], "_cbts_torch_dispatch.so"))' \
        >/dev/null 2>&1 || true
fi

sed \
    -e "s|@TRTLLM_WHEEL_PATH@|${TRTLLM_WHEEL_PATH}|g" \
    -e "s|@JOB_WORKSPACE@|${JOB_WORKSPACE}|g" \
    -e "s|@STAGE_NAME@|${STAGE_NAME}|g" \
    "${TEMPLATE_FILE}" > "${OUTPUT_FILE}"

echo "${OUTPUT_FILE}"
