#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# aiperf-based benchmark script for disaggregated serving
# Args: model_name dataset_file multi_round num_gen_servers concurrency_list streaming log_path hostname port ucx_warmup_requests

set -e
set -u
trap 'echo "Error occurred at line $LINENO"; exit 1' ERR

if [ "$#" -lt 10 ]; then
    echo "Error: Missing required arguments, got $# arguments, args: $@"
    echo "Usage: $0 model_name dataset_file multi_round num_gen_servers concurrency_list streaming log_path hostname port ucx_warmup_requests"
    exit 1
fi

model_name=$1
dataset_file=$2
multi_round=$3
num_gen_servers=$4
concurrency_list=$5
streaming=$6
log_path=$7
hostname=$8
port=$9
ucx_warmup_requests=${10}

# check process id is not 0
if [[ ${SLURM_PROCID} != "0" ]]; then
    echo "Process id is ${SLURM_PROCID} for loadgen, exiting"
    exit 0
fi

if ! command -v uv >/dev/null || ! uv python find --no-python-downloads 3.12 >/dev/null; then
    echo "Install uv and Python 3.12 in the benchmark container before running AIPerf." >&2
    exit 1
fi

# warmup requests for ucx connections
if [ "${ucx_warmup_requests}" -gt 0 ]; then
    echo "warming up ucx connections with small requests... ${ucx_warmup_requests}"
    python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model ${model_name} \
        --dataset-name random \
        --random-ids \
        --random-input-len 100 \
        --random-output-len 10 \
        --num-prompts ${ucx_warmup_requests} \
        --host ${hostname} \
        --port ${port} \
        --ignore-eos \
        --trust-remote-code \
        --non-streaming
    echo "UCX warmup done"
fi

# Keep the UCX warm-up in the server environment. Only the profiler needs the client fork.
unset PYTHONPATH BASH_ENV
client_ref='git+https://github.com/ai-dynamo/aiperf.git@ac3d91652e5e024bfb4ac38d48603423aad666bc'

# Trust remote code globally for custom tokenizers in parallel workers
export HF_HUB_TRUST_REMOTE_CODE=1

echo "Hostname: ${hostname}, Port: ${port}"
echo "Starting aiperf benchmark..."

concurrency_list=$(echo "${concurrency_list}" | tr ',' ' ')
for concurrency in ${concurrency_list}; do
    concurrency=$((concurrency))
    request_count=$((concurrency * multi_round))
    # benchmark_duration: 20min per round
    benchmark_duration=$((multi_round * 1200))
    echo "Benchmarking with concurrency ${concurrency} ... ${request_count} requests, duration ${benchmark_duration}s"
    mkdir -p ${log_path}/concurrency_${concurrency}

    uv run --no-project --isolated --python 3.12 --with "aiperf @ $client_ref" \
        --with 'sentencepiece>=0.1.99,<0.2.3' --with 'protobuf>=6.33.6,<7' -- aiperf profile \
        -m ${model_name} \
        --tokenizer ${model_name} \
        --tokenizer-trust-remote-code \
        --url http://${hostname}:${port} \
        --streaming \
        --ui simple \
        --input-file ${dataset_file} \
        --artifact-dir ${log_path}/concurrency_${concurrency} \
        --concurrency ${concurrency} \
        --concurrency-ramp-duration 60 \
        --custom-dataset-type mooncake_trace \
        --benchmark-duration ${benchmark_duration} \
        --benchmark-grace-period 60 \
        --workers-max 200 \
        --request-timeout-seconds 1200 \
        --profile-export-level records \
        --extra-inputs ignore_eos:true \
        --request-count ${request_count} \
        --record-processors 8

    echo "Benchmark with concurrency ${concurrency} done"
done

# Configure perf_metrics_output_dir on each server to persist per-request JSONL.
echo "Per-request metrics are available in the configured server-side JSONL output."
