#! /usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

unset PYTHONPATH BASH_ENV
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
fi
exec uv run --no-project --isolated --python 3.12 \
    --with-requirements "$(dirname "$0")/requirements.txt" -- aiperf profile \
    -m "${AIPERF_MODEL:-Qwen2.5-VL-3B-Instruct}" \
    --tokenizer "${AIPERF_TOKENIZER_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}" \
    --endpoint-type chat \
    --random-seed 123 \
    --image-width-mean 64 \
    --image-height-mean 64 \
    --image-format png \
    --synthetic-input-tokens-mean 128 \
    --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 128 \
    --output-tokens-stddev 0 \
    --request-count "${AIPERF_REQUEST_COUNT:-5}" \
    --request-rate 1 \
    --profile-export-file my_profile_export.json \
    --url localhost:8000 \
    --streaming "$@"
