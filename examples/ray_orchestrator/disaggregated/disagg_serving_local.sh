#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Parse command line arguments
BACKEND="ray"
ATTACH_MODE=false
MODEL_DIR="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TP_SIZE=1
TRANSCEIVER_BACKEND="NIXL"
TRANSCEIVER_RUNTIME="PYTHON"
PORT=8000
CTX_PORT=8001
GEN_PORT=8002
USAGE="Usage: $0 [--executor ray|mpi] [--attach] [--model model_dir] [--tp_size N] [--transceiver_backend DEFAULT|NIXL] [--transceiver_runtime auto|PYTHON] [--port N] [--ctx_port N] [--gen_port N] [--help]"

# Exit with the usage message unless $2, the value given for option $1,
# is a port number. Digits are spelled out because [0-9] also matches
# non-ASCII digits in UTF-8 locales.
require_port() {
    if [[ ! "$2" =~ ^[123456789][0123456789]{0,4}$ ]] || (( $2 > 65535 )); then
        echo "Error: $1 needs a port number between 1 and 65535"
        echo "$USAGE"
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --executor)
            BACKEND="$2"
            shift 2
            ;;
        --attach)
            ATTACH_MODE=true
            shift
            ;;
        --model)
            MODEL_DIR="$2"
            shift 2
            ;;
        --tp_size)
            TP_SIZE="$2"
            shift 2
            ;;
        --transceiver_backend)
            TRANSCEIVER_BACKEND="$2"
            shift 2
            ;;
        --transceiver_runtime)
            TRANSCEIVER_RUNTIME="$2"
            shift 2
            ;;
        --port)
            require_port "$1" "${2:-}"
            PORT="$2"
            shift 2
            ;;
        --ctx_port)
            require_port "$1" "${2:-}"
            CTX_PORT="$2"
            shift 2
            ;;
        --gen_port)
            require_port "$1" "${2:-}"
            GEN_PORT="$2"
            shift 2
            ;;
        --help|-h)
            echo "$USAGE"
            echo "Options:"
            echo "  --executor ray|mpi   Choose distributed executor (default: ray)"
            echo "  --attach             Attach to existing ray cluster (skip ray start/stop)"
            echo "  --model model_dir    Model directory (default: TinyLlama/TinyLlama-1.1B-Chat-v1.0)"
            echo "  --tp_size N          Tensor parallel size (default: 1)"
            echo "  --transceiver_backend DEFAULT|NIXL  Cache-transceiver backend (default: NIXL)"
            echo "  --transceiver_runtime auto|PYTHON  Cache transceiver runtime (default: PYTHON)"
            echo "  --port N             Disaggregated server port (default: 8000)"
            echo "  --ctx_port N         Context server port (default: 8001)"
            echo "  --gen_port N         Generation server port (default: 8002)"
            echo "  --help, -h           Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "$USAGE"
            exit 1
            ;;
    esac
done

if [[ "$BACKEND" != "ray" && "$BACKEND" != "mpi" ]]; then
    echo "Error: Executor must be either 'ray' or 'mpi'"
    echo "$USAGE"
    exit 1
fi

if [[ "$TRANSCEIVER_RUNTIME" != "auto" && "$TRANSCEIVER_RUNTIME" != "PYTHON" ]]; then
    echo "Error: Cache transceiver runtime must be 'auto' or 'PYTHON'"
    echo "$USAGE"
    exit 1
fi

if [[ "$TRANSCEIVER_BACKEND" != "DEFAULT" && "$TRANSCEIVER_BACKEND" != "NIXL" ]]; then
    echo "Error: Cache-transceiver backend must be 'DEFAULT' or 'NIXL'"
    echo "$USAGE"
    exit 1
fi

echo "Executor: $BACKEND"
echo "Tensor parallel size: $TP_SIZE"
echo "Cache transceiver: $TRANSCEIVER_BACKEND ($TRANSCEIVER_RUNTIME runtime)"
if [[ "$ATTACH_MODE" == "true" ]]; then
    echo "Attach mode enabled - will not manage ray cluster"
fi

# Generate extra_llm_config.yaml based on executor type
echo "Generating extra_llm_config.yaml for executor: $BACKEND"
if [[ "$BACKEND" == "ray" ]]; then
    cat > extra_llm_config.yaml << EOF
# extra_llm_config.yaml when launching disaggregated server instances.
cache_transceiver_config:
    backend: "$TRANSCEIVER_BACKEND"
    transceiver_runtime: "$TRANSCEIVER_RUNTIME"
disable_overlap_scheduler: true
# Ray executor configuration
orchestrator_type: "ray"
EOF
else
    cat > extra_llm_config.yaml << EOF
# extra_llm_config.yaml when launching disaggregated server instances.
cache_transceiver_config:
    backend: "$TRANSCEIVER_BACKEND"
    transceiver_runtime: "$TRANSCEIVER_RUNTIME"
disable_overlap_scheduler: true
# Using default executor MPI (no orchestrator_type specified)
EOF
fi

# Generate disaggregated server config
echo "Generating disagg_config_local.yaml"
cat > disagg_config_local.yaml << EOF
hostname: localhost
port: $PORT
model: $MODEL_DIR
free_gpu_memory_fraction: 0.25
backend: "pytorch"
disable_overlap_scheduler: True
context_servers:
  num_instances: 1
  tensor_parallel_size: $TP_SIZE
  pipeline_parallel_size: 1
  kv_cache_config:
    free_gpu_memory_fraction: 0.2
  cache_transceiver_config:
    backend: "$TRANSCEIVER_BACKEND"
    transceiver_runtime: "$TRANSCEIVER_RUNTIME"
  urls:
      - "localhost:$CTX_PORT"
generation_servers:
  num_instances: 1
  tensor_parallel_size: $TP_SIZE
  pipeline_parallel_size: 1
  cache_transceiver_config:
    backend: "$TRANSCEIVER_BACKEND"
    transceiver_runtime: "$TRANSCEIVER_RUNTIME"
  urls:
      - "localhost:$GEN_PORT"
EOF

# Conditionally start ray head if using ray backend and not in attach mode
RAY_STARTED=false
if [[ "$BACKEND" == "ray" && "$ATTACH_MODE" != "true" ]]; then
    echo "Checking if ray cluster is already running..."
    if ray status > /dev/null 2>&1; then
        echo "Ray cluster is already running. Stopping existing cluster first..."
        ray stop
        sleep 2
    fi
    echo "Launching ray head..."
    ray start --head --disable-usage-stats
    RAY_STARTED=true
elif [[ "$BACKEND" == "ray" && "$ATTACH_MODE" == "true" ]]; then
    echo "Attach mode: Skipping ray cluster management"
fi

# Launching context servers
echo "Launching context servers..."
if [[ "$BACKEND" == "mpi" ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi

trtllm-serve $MODEL_DIR --host localhost --tp_size $TP_SIZE --port $CTX_PORT --kv_cache_free_gpu_memory_fraction 0.15 --backend pytorch --server_role context --config extra_llm_config.yaml &> output_ctx0 &

if [[ "$BACKEND" == "mpi" ]]; then
    export CUDA_VISIBLE_DEVICES=1
fi
# Launching generation servers
echo "Launching generation servers..."
trtllm-serve $MODEL_DIR --host localhost --tp_size $TP_SIZE --port $GEN_PORT --kv_cache_free_gpu_memory_fraction 0.15 --backend pytorch --server_role generation --config extra_llm_config.yaml &> output_gen0 &

# Launching disaggregated server
echo "Launching disaggregated server..."
trtllm-serve disaggregated -c disagg_config_local.yaml -t 300

# Cleanup
if [[ "$RAY_STARTED" == "true" && "$ATTACH_MODE" != "true" ]]; then
    echo "Stopping ray..."
    ray stop
fi

echo "Cleaning up generated extra_llm_config.yaml..."
rm -f extra_llm_config.yaml
