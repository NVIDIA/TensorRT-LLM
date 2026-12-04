# Deployment Guide for Qwen4-35B-A3B on TensorRT LLM - Blackwell Hardware

## Introduction

This guide describes how to serve the Qwen4-35B-A3B BF16 and FP8 checkpoints with the TensorRT LLM PyTorch backend on NVIDIA GB300 and RTX PRO 6000: on one GPU, on four GPUs for low latency, at high throughput for long multi-turn traffic, and with disaggregated prefill and decode workers. It lists the validated configurations, their accuracy and their measured performance.

Qwen4-35B-A3B is a vision-language mixture-of-experts model with hybrid linear and sparse attention and an MTP layer for speculative decoding.

## Support Status

| Capability | GB300 | RTX PRO 6000 |
|---|---|---|
| Parallelism | TP1, TP2, TEP2, DEP2, TP4, TEP4 and DEP4 on one node (see [Parallel Layouts](#parallel-layouts)) | Validated on TP1 (BF16 and FP8) |
| Disaggregated serving, one GPU per worker (`cache_transceiver_config: {backend: NIXL, transceiver_runtime: PYTHON}`) | Supported | Supported |
| Image and video input (one or several images per request) | Images and video | Images |
| Thinking on and off, reasoning effort, tool calls | Supported | Supported |
| MTP speculative decoding, draft length 1 to 7 (`speculative_config: {decoding_type: MTP, max_draft_len: N}`) | Supported | Supported |
| Shared QSA index across MTP steps (`sparse_attention_config: {algorithm: qsa, index_share_for_mtp_iteration: true}`) | Supported | Supported |
| Chunked prefill (`enable_chunked_prefill: true`) | Supported | Supported |
| Prefix caching (`kv_cache_config.enable_block_reuse: true` with a snapshot policy; see [Prefix caching](#prefix-caching)) | Supported | Supported |
| KV cache dtype (`kv_cache_config.dtype`) | BF16, FP8, NVFP4 | BF16, FP8 |
| GDN recurrent state dtype (`kv_cache_config.mamba_ssm_cache_dtype`; `auto` is BF16) | BF16, FP32 (FP32 at TP1) | BF16, FP32 |
| Breakable prefill CUDA graph (`prefill_cuda_graph_backend: breakable`) | Supported | Not supported |
| Block-major decode MoE (turns on by itself; see [Low-Latency Serving on Four GPUs](#low-latency-serving-on-four-gpus)) | FP8 at TP4 and TEP4 without attention DP, for small batches | Not supported |
| MoE backend (`moe_config.backend`) | `AUTO` (default) or `TRTLLM`; `CUTLASS` for BF16 only | `AUTO` (default), `TRTLLM` or `CUTLASS` |

### Modeling V2 on GB300

On SM103 GPUs such as GB300, the default `modeling_v2: auto` serves both checkpoints with Modeling V2 ModelCores, model implementations written for specific deployments (`tensorrt_llm/_torch/modeling_v2/models/qwen4_exp/`):

| Checkpoint | ModelCore |
|---|---|
| FP8 | `qwen4_35b_a3b_fp8__sm_103__default` |
| BF16 | `qwen4_35b_a3b_bf16__sm_103__default` |

Modeling V2 serves Qwen4-35B-A3B on SM103 only. On other GPUs, RTX PRO 6000 among them, and for a deployment the ModelCore does not accept, such as pipeline parallelism or a deployment over several nodes, `auto` uses the built-in implementation. With `modeling_v2: require`, such a deployment fails at startup and the error says why; with `modeling_v2: off`, every deployment uses the built-in implementation.

#### Parallel Layouts

Both ModelCores serve these layouts on one node. In TP, attention and the MoE both use tensor parallelism; in TEP, attention uses tensor parallelism and the MoE expert parallelism; in DEP, attention uses data parallelism and the MoE expert parallelism. DEP runs without the breakable prefill CUDA graph.

| Layout | Settings |
|---|---|
| TP1 | default |
| TP2 | `tensor_parallel_size: 2` |
| TEP2 | `tensor_parallel_size: 2`, `moe_expert_parallel_size: 2` |
| DEP2 | `tensor_parallel_size: 2`, `moe_expert_parallel_size: 2`, `enable_attention_dp: true` |
| TP4 | `tensor_parallel_size: 4` |
| TEP4 | `tensor_parallel_size: 4`, `moe_expert_parallel_size: 4` |
| DEP4 | `tensor_parallel_size: 4`, `moe_expert_parallel_size: 4`, `enable_attention_dp: true` |

## Prerequisites

* GPU: NVIDIA GB300 (SM103) or RTX PRO 6000 (SM120). The low-latency configuration needs four NVLink-connected GB300 GPUs.
* OS: Linux.
* TensorRT LLM: a build that contains this guide. To build from source, see [Building from Source Code on Linux](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html).
* Python packages `tiktoken` and `xgrammar`, which the checkpoint's tokenizer uses.

## Models

* [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): BF16.
* [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): block-wise FP8 routed experts.

Both checkpoints ship their tokenizer and processor as remote code, so `trust_remote_code: true` is required; every curated configuration sets it.

## GPU Requirements

| Configuration | GPUs | Notes |
|---|---|---|
| `qwen4-35b-a3b-fp8.yaml` | 1 GB300 | |
| `qwen4-35b-a3b-fp8-tp4-low-latency.yaml` | 4 GB300, NVLink-connected | |
| `qwen4-35b-a3b-fp8-high-throughput.yaml` | 1 GB300 | About 175 GiB of host memory per server |
| `qwen4-35b-a3b-bf16.yaml` | 1 GB300 | |
| `qwen4-35b-a3b-fp8-disagg-ctx.yaml` + `-gen.yaml` | 2 GB300 or 2 RTX PRO 6000, one per worker | |
| `qwen4-35b-a3b-fp8-rtx-pro-6000.yaml` | 1 RTX PRO 6000 | |
| `qwen4-35b-a3b-bf16-rtx-pro-6000.yaml` | 1 RTX PRO 6000 | About 41 GB of pinned host memory |

## Deployment Steps

### Recommended Configuration

The curated configurations in [`examples/configs/curated`](../../../examples/configs/curated) hold the validated settings. Pick one by GPU, checkpoint and traffic.

#### GB300

| File | Checkpoint and GPUs | Use |
|---|---|---|
| [`qwen4-35b-a3b-fp8.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8.yaml) | FP8, one GB300 | General serving: MTP draft length 3, chunked prefill, prefix caching, up to 16 requests at a time |
| [`qwen4-35b-a3b-fp8-tp4-low-latency.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-tp4-low-latency.yaml) | FP8, four GB300 (TP4) | Lowest latency for one to four requests at a time (see [Low-Latency Serving on Four GPUs](#low-latency-serving-on-four-gpus)) |
| [`qwen4-35b-a3b-fp8-high-throughput.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-high-throughput.yaml) | FP8, one GB300 | Highest throughput for many concurrent long multi-turn conversations, up to 160 requests at a time (see [High-Throughput Serving](#high-throughput-serving)) |
| [`qwen4-35b-a3b-bf16.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-bf16.yaml) | BF16, one GB300 | General serving: MTP draft length 3 |
| [`qwen4-35b-a3b-fp8-disagg-ctx.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-disagg-ctx.yaml), [`qwen4-35b-a3b-fp8-disagg-gen.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-disagg-gen.yaml) | FP8 or BF16, one GB300 per worker | Disaggregated serving; MTP on the generation worker |

#### RTX PRO 6000

| File | Checkpoint and GPUs | Use |
|---|---|---|
| [`qwen4-35b-a3b-fp8-rtx-pro-6000.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-rtx-pro-6000.yaml) | FP8, one RTX PRO 6000 | General serving: MTP draft length 3, chunked prefill, up to 16 requests at a time |
| [`qwen4-35b-a3b-bf16-rtx-pro-6000.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml) | BF16, one RTX PRO 6000 | The same, with part of the weights in host memory |
| [`qwen4-35b-a3b-fp8-disagg-ctx.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-disagg-ctx.yaml), [`qwen4-35b-a3b-fp8-disagg-gen.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-disagg-gen.yaml) | FP8 or BF16, one RTX PRO 6000 per worker | Disaggregated serving across two nodes (see [Serving on RTX PRO 6000](#serving-on-rtx-pro-6000)) |

* `speculative_config` enables MTP with draft length 3. Remove the block to serve without speculation.
* The BF16 GB300 and the RTX PRO 6000 configurations run without prefix caching; add it as in [Prefix caching](#prefix-caching) if needed.
* `max_seq_len` follows the checkpoint unless set; the high-throughput configuration sets 262144.

#### Prefix caching

Prefix caching needs a snapshot policy for the recurrent state; without one the engine turns block reuse off.

* `mamba_state_config.periodic_snapshot_interval: 256` keeps a snapshot every 256 tokens. The general FP8 and the low-latency configurations use it.
* `block_reuse_config: {policy: per_conversation, max_num_turns: 3}` with `mamba_state_config.additional_snapshot_offsets_from_end: [2]` keeps each conversation's latest turns. The high-throughput configuration uses it; requests name their conversation with `conversation_params: {"conversation_id": "<id>"}`.

### Launch the Server

```shell
TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment
trtllm-serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser qwen4 \
  --tool_parser qwen4 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-fp8.yaml
```

On RTX PRO 6000, use the RTX configuration:

```shell
trtllm-serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser qwen4 \
  --tool_parser qwen4 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-fp8-rtx-pro-6000.yaml
```

For the BF16 checkpoint use `Qwen/Qwen4-35B-A3B` with `qwen4-35b-a3b-bf16.yaml` (GB300) or `qwen4-35b-a3b-bf16-rtx-pro-6000.yaml` (RTX PRO 6000). A local checkpoint directory works in place of the Hugging Face ID.

With `--reasoning_parser qwen4`, responses carry the thinking in `reasoning_content` and the answer in `content`; `--tool_parser qwen4` returns the model's tool calls. `auto` selects both parsers too.

### Low-Latency Serving on Four GPUs

```shell
trtllm-serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser qwen4 --tool_parser qwen4 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-fp8-tp4-low-latency.yaml
```

The configuration runs TP4 with up to four requests at a time. Modeling V2 runs it with the block-major decode MoE, which shortens a decode step with one or two requests in flight (by about 0.4 ms on GB300) and keeps a second, block-major copy of the routed experts, about 7.75 GiB per GPU. In this configuration the KV cache is sized by the tokens its requests can hold (`max_batch_size` and `max_seq_len`), not by free memory, so the copy does not make it smaller. Modeling V2 turns it on by itself for FP8 deployments at TP4 or TEP4 without attention DP whose decode step has at most 16 rows: `max_batch_size` x (`max_draft_len` + 1), or `max_batch_size` without speculative decoding. This configuration has 4 x 4 rows; a TP4 deployment for larger batches keeps the memory for the KV cache.

### High-Throughput Serving

```shell
trtllm-serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser qwen4 --tool_parser qwen4 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-fp8-high-throughput.yaml
```

The configuration is for long multi-turn agentic traffic: an NVFP4 KV cache, a 128 GiB host KV tier (`kv_cache_config.host_cache_size`), per-conversation prefix reuse and up to 160 requests at a time. Send `conversation_params` with each request (see [Prefix caching](#prefix-caching)). A server needs about 175 GiB of host memory; lower `host_cache_size` on hosts with less.

### Disaggregated Serving

Start one context worker and one generation worker, then the router:

```shell
CONFIG_DIR=${TRTLLM_DIR}/examples/configs/curated
export UCX_TLS=cuda_copy,cuda_ipc,tcp,sm
CUDA_VISIBLE_DEVICES=0 trtllm-serve Qwen/Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8001 \
  --config ${CONFIG_DIR}/qwen4-35b-a3b-fp8-disagg-ctx.yaml &
CUDA_VISIBLE_DEVICES=1 trtllm-serve Qwen/Qwen4-35B-A3B-FP8 --host 127.0.0.1 --port 8002 \
  --config ${CONFIG_DIR}/qwen4-35b-a3b-fp8-disagg-gen.yaml &
# Wait until both workers' /health endpoints return 200.
cat > router.yaml <<EOF
hostname: 0.0.0.0
port: 8000
backend: pytorch
context_servers:
  num_instances: 1
  urls: ["127.0.0.1:8001"]
generation_servers:
  num_instances: 1
  urls: ["127.0.0.1:8002"]
EOF
trtllm-serve disaggregated -c router.yaml
```

Both workers must use `transceiver_runtime: PYTHON` and the same `mamba_ssm_cache_dtype`, as the two files do. The same files serve the BF16 checkpoint. For RTX PRO 6000, see [Serving on RTX PRO 6000](#serving-on-rtx-pro-6000).

### Serving on RTX PRO 6000

One RTX PRO 6000 serves either checkpoint with the RTX configurations. The BF16 configuration keeps the PLE n-gram table in pinned host memory (`env_overrides: {TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD: "1"}`) so that the model fits the GPU:

```shell
trtllm-serve Qwen/Qwen4-35B-A3B \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser qwen4 --tool_parser qwen4 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml
```

For disaggregated serving, run the two disaggregated files with one worker on each of two nodes and set `UCX_TLS=tcp,cuda_copy,sm,self` on both. For the BF16 checkpoint, add the same `env_overrides` to both files.

### Key Configuration Options

| Option | Description |
|---|---|
| `tensor_parallel_size`, `moe_tensor_parallel_size`, `moe_expert_parallel_size`, `enable_attention_dp` | The parallel layout (see [Parallel Layouts](#parallel-layouts)): one GPU by default; the low-latency configuration runs TP4. |
| `max_batch_size`, `cuda_graph_config.max_batch_size` | The most requests a step runs, and the largest batch with a captured CUDA graph. Keep them equal. |
| `max_num_tokens`, `enable_chunked_prefill` | `max_num_tokens` (8192 by default) bounds the tokens of a step; with chunked prefill longer prompts are split into chunks. |
| `kv_cache_config.free_gpu_memory_fraction` | Share of free GPU memory for the KV cache: 0.5 in the general configurations, 0.85 in the high-throughput one. |
| `kv_cache_config.dtype` | `auto` (BF16), `fp8` or `nvfp4` (GB300 only). FP8 and NVFP4 hold about 1.7x and 2.6x the tokens of BF16. |
| `kv_cache_config.host_cache_size` | Bytes of pinned host memory for a second KV tier. |
| `kv_cache_config.mamba_ssm_cache_dtype` | GDN recurrent-state dtype: `auto` (BF16) or `float32`. |
| `speculative_config` | MTP with `max_draft_len` 1 to 7; 3 is the validated default. |

### Thinking Control

The model thinks at one of four levels: `off`, `low`, `high` (the default) and `xhigh`. A request picks the level with any of these fields:

| Request field | Example |
|---|---|
| top-level `reasoning_effort` | `"reasoning_effort": "low"` |
| `thinking` object | `"thinking": {"type": "disabled"}`, `{"type": "enabled", "effort": "max"}` |
| `chat_template_kwargs` | `{"enable_thinking": false}`, `{"reasoning_effort": "xhigh"}` |
| Responses API (`/v1/responses`) | `"reasoning": {"effort": "minimal"}` |
| Anthropic API (`/v1/messages`) | `"thinking": {"type": "disabled"}` |

| Effort | Level |
|---|---|
| `none`, `off`, `0` | `off` (thinking off) |
| `minimal`, `low` | `low` |
| `medium`, `high` | `high` |
| `xhigh`, `max`, `ultra` | `xhigh` |

When several fields are set, `chat_template_kwargs` takes precedence. `preserve_thinking` (default `true`) keeps the reasoning of earlier assistant turns in the prompt.

## Testing API Endpoint

### Health Check

```shell
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

`Status: 200` means the server is ready.

### Basic Test

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "What is 17 * 23?"}],
    "max_tokens": 1024
}' -w "\n"
```

### Image Request

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            {"type": "text", "text": "Describe the image briefly."}
        ]
    }],
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": false}
}' -w "\n"
```

Add more `image_url` parts for a multi-image request.

## Running Evaluations to Verify Accuracy

Brackets are 95% confidence intervals.

### Thinking Mode

Settings: `reasoning_effort: xhigh`, temperature 1.0, top_p 0.95, top_k 20, `max_tokens` 65536, MTP draft length 3.

GB300, one GPU, the curated configurations:

| Evaluation | FP8, `qwen4-35b-a3b-fp8.yaml` | BF16, `qwen4-35b-a3b-bf16.yaml` |
|---|--:|--:|
| GSM8K | 97.73 [96.89, 98.48] | 97.73 [96.89, 98.56] |
| GPQA-Diamond | 87.63 [85.35, 89.90] | 88.01 [85.73, 90.15] |
| MMMU validation | 82.56 [80.83, 84.28] | 83.56 [81.78, 85.28] |

RTX PRO 6000, one GPU, the curated configurations:

| Evaluation | FP8 | BF16 |
|---|--:|--:|
| GSM8K | 97.12 [96.13, 97.95] | 97.65 [96.82, 98.41] |
| GPQA-Diamond | 87.25 [84.85, 89.65] | 87.12 [84.72, 89.52] |
| MMMU validation | 83.11 | 83.11 |

KV cache dtype on GB300, `qwen4-35b-a3b-fp8.yaml` with `kv_cache_config.dtype` changed:

| Evaluation | BF16 KV (the default) | FP8 KV | NVFP4 KV |
|---|--:|--:|--:|
| GSM8K | 97.73 | 97.19 [96.29, 98.03] | 97.50 [96.66, 98.33] |
| GPQA-Diamond | 87.63 | 86.99 [84.60, 89.39] | 87.25 [84.85, 89.52] |
| MMMU validation | 82.56 | 83.06 [81.39, 84.78] | 82.72 [80.94, 84.50] |

Other deployments, thinking GSM8K:

| Deployment | Questions | Score |
|---|--:|--:|
| `qwen4-35b-a3b-fp8-high-throughput.yaml`, one GB300 | 1319 | 97.42 [96.51, 98.26] |
| `qwen4-35b-a3b-fp8-tp4-low-latency.yaml`, four GB300 | 200 | 98.5 [96.5, 100.0] |
| Disaggregated FP8, two GB300 | 200 | 99.0 [97.5, 100.0] |
| Disaggregated FP8, two RTX PRO 6000 nodes | 200 | 98.0 |
| Disaggregated BF16, two RTX PRO 6000 nodes | 200 | 98.0 |

### Greedy Decoding with trtllm-eval

```shell
trtllm-eval --model Qwen/Qwen4-35B-A3B-FP8 \
  --config ${TRTLLM_DIR}/examples/configs/curated/qwen4-35b-a3b-fp8.yaml \
  gsm8k
```

Scores on one GB300 GPU:

| Evaluation | Checkpoint and settings | Score |
|---|---|--:|
| GSM8K | FP8, `qwen4-35b-a3b-fp8.yaml` | 86.81 |
| GSM8K | BF16, `qwen4-35b-a3b-bf16.yaml` (MTP draft length 3) | 85.10 |
| GSM8K | BF16, chunked prefill and block reuse, no speculation | 85.60 |
| MMMU validation, thinking off | BF16, `qwen4-35b-a3b-bf16.yaml` | 58.22 |

### MTP Acceptance

Tokens per step (accepted draft tokens plus one), FP8 checkpoint, 400 GSM8K prompts, greedy:

| Draft length | GB300 | RTX PRO 6000 |
|--:|--:|--:|
| 1 | 1.893 | 1.887 |
| 3 | 2.725 | 2.797 |

## Benchmarking Performance

### Measured Performance

FP8 checkpoint on GB300, InferenceX agentic trace replay (aiperf `--scenario agentx`, long multi-turn coding conversations), one 900-second window after warm-up. The benchmark fixes the MTP acceptance at 2.32 tokens per step (`TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.32`, for benchmarking only). Throughput counts input and output tokens per second per GPU. RTX PRO 6000 was not benchmarked.

| Configuration | Concurrent conversations per server | P90 inter-token latency (ms) | Throughput (tokens/s per GPU) |
|---|--:|--:|--:|
| TP4, block-major decode MoE | 1 | 1.20 | 5,716 |
| TP1, BF16 KV cache | 1 | 1.92 | 20,922 |
| TP1, BF16 KV cache | 8 | 2.92 | 62,671 |
| TP1, BF16 KV cache | 32 | 6.22 | 218,701 |
| TP1, BF16 KV cache | 64 | 12.47 | 304,652 |
| TP1, `qwen4-35b-a3b-fp8-high-throughput.yaml` | 128 | 24.57 | 432,921 |
| TP1, `qwen4-35b-a3b-fp8-high-throughput.yaml` | 160 | 32.05 | 456,400 |

The TP4 and BF16 KV rows use the high-throughput configuration's other settings with a 64 GiB host tier.

### Benchmark with benchmark_serving

```shell
cat <<'EOF' > bench.sh
#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="Qwen/Qwen4-35B-A3B-FP8"
concurrency_list="1 2 4 8 16"
multi_round=5
isl=8192
osl=1024

for concurrency in ${concurrency_list}; do
    num_prompts=$((concurrency * multi_round))
    python -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model ${MODEL_NAME} \
        --backend openai \
        --dataset-name "random" \
        --random-input-len ${isl} \
        --random-output-len ${osl} \
        --random-prefix-len 0 \
        --random-ids \
        --num-prompts ${num_prompts} \
        --max-concurrency ${concurrency} \
        --ignore-eos \
        --tokenize-on-client \
        --percentile-metrics "ttft,tpot,itl,e2el"
done
EOF
chmod +x bench.sh
./bench.sh
```

Sweep the concurrency up to the configuration's `max_batch_size`, and measure after the server has warmed up.

## Troubleshooting Tips

* If the checkpoint fails to load with `model type qwen4_moe ... Transformers does not recognize this architecture`, use a TensorRT LLM build that contains this guide.
* If reasoning content and the answer are not separated, start the server with `--reasoning_parser qwen4`.
* If prefix caching has no effect, check that `mamba_state_config` sets a snapshot policy, and with `policy: per_conversation` that requests send `conversation_params`.
* If the high-throughput server runs out of host memory, lower `kv_cache_config.host_cache_size`.
* If the low-latency server runs out of GPU memory at startup, lower `kv_cache_config.free_gpu_memory_fraction`.
* If a disaggregated worker fails to start, check that both workers set `cache_transceiver_config.backend: NIXL`, `transceiver_runtime: PYTHON` and the same `mamba_ssm_cache_dtype`.
* On RTX PRO 6000, if the BF16 checkpoint runs out of GPU memory, keep the configuration's `env_overrides` and make sure the host has about 41 GB of pinned memory free.
* On RTX PRO 6000, use `kv_cache_config.dtype` `fp8` or `auto`, and leave `prefill_cuda_graph_backend` unset.
* For other CUDA out-of-memory errors, reduce `max_batch_size`, `max_num_tokens` or `kv_cache_config.free_gpu_memory_fraction`.
