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

mkdir -p "${JOB_WORKSPACE}" /tmp/cbts_native
CBTS_OUTER_DIR="$(cd "${TEMPLATE_DIR}/../../.." && pwd)"
PYTHONPATH="${CBTS_OUTER_DIR}" python3 -c \
    'from cbts.coverage.collection.native_runtime import build_cuda_preload_hook; build_cuda_preload_hook("/tmp/cbts_native/libcbts_cuda_hook.so")' \
    >/dev/null 2>&1 || true
PYTHONPATH="${CBTS_OUTER_DIR}" python3 -c \
    'from cbts.coverage.collection.native_runtime import build_torch_dispatch_hook; build_torch_dispatch_hook("/tmp/cbts_native/_cbts_torch_dispatch.so")' \
    >/dev/null 2>&1 || true

sed \
    -e "s|@TRTLLM_WHEEL_PATH@|${TRTLLM_WHEEL_PATH}|g" \
    -e "s|@JOB_WORKSPACE@|${JOB_WORKSPACE}|g" \
    -e "s|@STAGE_NAME@|${STAGE_NAME}|g" \
    "${TEMPLATE_FILE}" > "${OUTPUT_FILE}"

echo "${OUTPUT_FILE}"
