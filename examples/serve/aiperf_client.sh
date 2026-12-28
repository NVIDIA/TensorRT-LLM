#! /usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

unset PYTHONPATH BASH_ENV
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
    export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
fi
exec uv run --no-project --isolated --python 3.12 \
    --with-requirements "$(dirname "$0")/requirements.txt" -- aiperf profile \
    -m "${AIPERF_MODEL:-TinyLlama-1.1B-Chat-v1.0}" \
    --tokenizer "${AIPERF_TOKENIZER_PATH:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}" \
    --endpoint-type chat \
    --random-seed 123 \
    --synthetic-input-tokens-mean 128 \
    --synthetic-input-tokens-stddev 0 \
    --output-tokens-mean 128 \
    --output-tokens-stddev 0 \
    --request-count "${AIPERF_REQUEST_COUNT:-100}" \
    --request-rate 10 \
    --profile-export-file my_profile_export.json \
    --url localhost:8000 \
    --streaming "$@"
