#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Reproduction script for Gemma 4 26B-A4B on Vera Rubin with TensorRT-LLM (nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc5.dev202611240007). Required environment:
#   RUN_DIR          writable directory for this run (logs, aiperf artifacts, HF cache), created by scripts/run_point.sh
#   HF_HUB           Hugging Face hub cache that holds the checkpoint and drafter snapshots (mounted read-only into the container)
#   MODEL            checkpoint snapshot directory inside HF_HUB (default: $HF_HUB/models--nvidia--Gemma-4-26B-A4B-NVFP4/snapshots/a19cfe00be84568a6867111c9a68c9c44fdcffe6)
#   DRAFTER          MTP drafter snapshot directory inside HF_HUB (default: $HF_HUB/models--google--gemma-4-26B-A4B-it-assistant/snapshots/6e5aaaf4c42b98394530b8fda2e95cadd65c151c)
RUN_DIR=${RUN_DIR:?}; HF_HUB=${HF_HUB:?}; MODEL=${MODEL:-$HF_HUB/models--nvidia--Gemma-4-26B-A4B-NVFP4/snapshots/a19cfe00be84568a6867111c9a68c9c44fdcffe6}; DRAFTER=${DRAFTER:-$HF_HUB/models--google--gemma-4-26B-A4B-it-assistant/snapshots/6e5aaaf4c42b98394530b8fda2e95cadd65c151c}
# Single-GPU TensorRT-LLM server (GPU 0, port 8000), max server concurrency 896
set -euo pipefail
export HF_HOME=$RUN_DIR/slot0/hf_cache
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export TRTLLM_ENABLE_PDL=1 TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1
python3 -c 'import importlib.metadata as m; print("tensorrt_llm",m.version("tensorrt_llm")); print("transformers",m.version("transformers"))' || true
# Server options (TensorRT-LLM extra_llm_api_options)
cat > "$RUN_DIR/slot0/extra_llm_api_options.yaml" <<YAML
attn_backend: FLASHINFER
max_batch_size: 896
max_num_tokens: 65536
max_seq_len: 9236
enable_chunked_prefill: true
stream_interval: 100
num_postprocess_workers: 4
print_iter_log: false
enable_attention_dp: false
moe_expert_parallel_size: 1
moe_config:
  use_low_precision_moe_combine: false
kv_cache_config:
  dtype: fp8
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.85
  max_tokens: 30000000
  avg_seq_len: 9216
cuda_graph_config:
  enable_padding: true
  batch_sizes: [1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 384, 512, 640, 768, 896]
use_fine_grained_sync: true
speculative_config:
  decoding_type: MTP
  max_draft_len: 4
  speculative_model: $DRAFTER
YAML
exec trtllm-llmapi-launch trtllm-serve $MODEL \
  --tp_size 1 --pp_size 1 --gpus_per_node 4 \
  --host 0.0.0.0 --port 8000 \
  --extra_llm_api_options $RUN_DIR/slot0/extra_llm_api_options.yaml
