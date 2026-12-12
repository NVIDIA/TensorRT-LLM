<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deploy Qwen4-35B-A3B and Qwen3.8-Flash-Next with TensorRT LLM

Both models accept text and images and support multi-token prediction (MTP), chunked prefill and prefix caching. They use the same `trtllm-serve` command, but **the checkpoint, configuration file and parser names must match**. Start with the single-server recipe for your model and GPU; use separate context and generation workers only if you want disaggregated serving.

## Models and GPU requirements

The Flash-Next memory figures below assume PLE host offload. Host memory is in addition to GPU memory. A checkpoint's weight precision does not select its KV-cache precision.

| Checkpoint | GPU configuration | Host memory considerations |
|---|---|---|
| [Qwen4-35B-A3B BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 1 GB300 or 1 RTX PRO 6000 | The RTX BF16 recipe needs about 41 GB of pinned host memory. |
| [Qwen4-35B-A3B FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 1 GB300 or 1 RTX PRO 6000 for general serving; 4 NVLink-connected GB300 GPUs for the low-latency recipe | Budget about 175 GiB per server for the GB300 high-throughput recipe, including its 128 GiB host KV tier. |
| [Qwen3.8-Flash-Next BF16](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 2 Hopper or Blackwell GPUs, 142 GB per GPU | 128 GiB |
| [Qwen3.8-Flash-Next FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Blackwell, 145 GB per GPU for the single-GPU recipe | 96 GiB |
| [Qwen3.8-Flash-Next NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | Blackwell, 100 GB per GPU for the single-GPU recipe | 96 GiB |

Flash-Next NVFP4 is a mixed-precision **checkpoint**. Use its supplied quantization metadata. Qwen4's high-throughput recipe, by contrast, uses the **FP8 checkpoint with an NVFP4 KV cache**.

## Support status

| Capability | Qwen4-35B-A3B on GB300 | Qwen4-35B-A3B on RTX PRO 6000 | Qwen3.8-Flash-Next |
|---|---|---|---|
| Parallelism | Validated on TP1, TP2, TEP2, DEP2, TP4, TEP4 and DEP4 on one node | Validated on TP1 (BF16 and FP8) | Tensor parallelism, expert parallelism and attention data parallelism; see the Flash-Next recipe below |
| Multimodal input | Images and video | Images | Images with a local vision encoder |
| MTP (`speculative_config.max_draft_len`) | Draft lengths 1 to 7; recipes use 3 | Draft lengths 1 to 7; recipes use 3 | Aggregated recipe uses 3 |
| Chunked prefill and prefix caching | Supported | Supported | Supported |
| Attention KV-cache dtype | BF16, FP8, NVFP4 | BF16, FP8 | BF16, FP8; NVFP4 KV also tested on selected Blackwell configurations |
| GDN recurrent state | BF16; FP32 at TP1 | BF16, FP32 | Set independently of the attention KV cache; curated recipes use BF16 |
| Disaggregated serving | NIXL, one GPU per worker in the supplied recipes | NIXL, one GPU per worker on two nodes | NIXL with separate context and generation configurations |
| Chat parsers: reasoning / tools | `qwen4` / `qwen4` | `qwen4` / `qwen4` | `qwen3_5` / `qwen3` (pass both explicitly) |

## Deployment steps

Use Linux and a TensorRT LLM installation that includes the selected recipe. For container or source installation, see [Container Images](../installation/containers.md) or [Build from Source](../installation/build-from-source.md). Qwen4 also needs `tiktoken` and `xgrammar`. The recipes set `trust_remote_code: true`; use a trusted checkpoint.

### 1. Choose a configuration

**Qwen4-35B-A3B**

| GPU and workload | Configuration | When to use it |
|---|---|---|
| GB300, general serving | [FP8](source:examples/configs/curated/qwen4-35b-a3b-fp8.yaml) or [BF16](source:examples/configs/curated/qwen4-35b-a3b-bf16.yaml) | Both use MTP3. FP8 enables chunked prefill and periodic prefix snapshots. BF16 prefills whole prompts, up to 32,768 tokens per step, without prefix caching by default. |
| GB300, low latency | [FP8 TP4](source:examples/configs/curated/qwen4-35b-a3b-fp8-tp4-low-latency.yaml) | Use four GPUs for one to four concurrent requests. The recipe selects the small-batch decode optimization automatically; its extra expert weights use about 7.75 GiB per GPU. |
| GB300, high throughput | [FP8 with NVFP4 KV](source:examples/configs/curated/qwen4-35b-a3b-fp8-high-throughput.yaml) | For long conversations that resend their prefix: up to 160 concurrent requests, a 262,144-token sequence limit and a 128 GiB host KV tier. Send a stable conversation ID on each turn. |
| RTX PRO 6000, general serving | [FP8](source:examples/configs/curated/qwen4-35b-a3b-fp8-rtx-pro-6000.yaml) or [BF16](source:examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml) | Both use one GPU, MTP3 and chunked prefill. The BF16 file enables PLE host offload; leave its `env_overrides` in place. |

For a custom Qwen4 layout on GB300, set `tensor_parallel_size` to the number of GPUs. For **TP**, shard attention and experts by tensor. For **TEP**, set `moe_expert_parallel_size` to the same GPU count and `moe_tensor_parallel_size: 1`. For **DEP**, use the TEP settings and add `enable_attention_dp: true`. Do not combine DEP with `prefill_cuda_graph_backend: breakable`. On RTX PRO 6000, use `auto` or `fp8` for the KV cache and leave the prefill graph backend unset.

**Qwen3.8-Flash-Next**

Start with [qwen3.8-flash-next.yaml](source:examples/configs/curated/qwen3.8-flash-next.yaml) for block-FP8 or NVFP4. It enables chunked prefill and MTP3, uses the `TRTLLM` MoE backend and leaves prefix caching off. Set `TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1` in each worker's environment for the memory budgets above.

* **BF16:** copy the YAML, set `tensor_parallel_size: 2` and change the existing `moe_config.backend` to `CUTLASS`.
* **Four-GPU FP8 or NVFP4:** for attention TP and expert parallelism, set `tensor_parallel_size: 4`, `moe_expert_parallel_size: 4` and `moe_tensor_parallel_size: 1`. Keeping each expert intact avoids splitting its quantization blocks. For the throughput-oriented attention-DP recipe, also set `enable_attention_dp: true` and `enable_lm_head_tp_in_adp: true`. These are Flash-Next settings, not overrides for the Qwen4 TP4 recipe.
* **Sampling with MTP:** for non-greedy Flash-Next requests, add `use_rejection_sampling: true` and `advanced_sampling_mode: full` to the existing `speculative_config` block. To disable MTP, remove that block.

### 2. Launch a server

Set `CONFIG_DIR` to the curated configs **from the same build** as `trtllm-serve`. Choose **one** of the following blocks, then run the common launch command. A local checkpoint directory can be used instead of the Hugging Face ID.

```shell
export CONFIG_DIR=/app/tensorrt_llm/examples/configs/curated
```

**Qwen4 on GB300** (general FP8; substitute the appropriate file above for TP4 or high throughput):

```shell
export MODEL=Qwen/Qwen4-35B-A3B-FP8
CONFIG="$CONFIG_DIR/qwen4-35b-a3b-fp8.yaml"
REASONING=qwen4 TOOL=qwen4
```

**Qwen4 on RTX PRO 6000** (BF16; for FP8 select the FP8 checkpoint and the RTX FP8 YAML together):

```shell
export MODEL=Qwen/Qwen4-35B-A3B
CONFIG="$CONFIG_DIR/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml"
REASONING=qwen4 TOOL=qwen4
```

**Qwen3.8-Flash-Next on Blackwell** (NVFP4; the same YAML also serves the block-FP8 checkpoint):

```shell
export MODEL=nvidia/Qwen3.8-Flash-Next-NVFP4
CONFIG="$CONFIG_DIR/qwen3.8-flash-next.yaml"
REASONING=qwen3_5 TOOL=qwen3
export TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1
```

**Launch** from that shell:

```shell
trtllm-serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --reasoning_parser "$REASONING" --tool_parser "$TOOL" --config "$CONFIG"
```

### 3. Test the endpoint

From another terminal, set `MODEL` to the same model ID or local path passed to the server. `/health` returns HTTP 200 when the server is ready. With the reasoning parser enabled, read the final answer from `content`, not `reasoning_content`.

```shell
curl -fsS -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' -d "{
    \"model\": \"$MODEL\",
    \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23?\"}],
    \"max_tokens\": 256,
    \"chat_template_kwargs\": {\"enable_thinking\": false}
  }"
```

For an image request, replace the user message's `content` with the following array. Supply an image URL reachable from the server, or a supported data URL. Add multiple `image_url` parts to send more than one image.

```json
[
  {"type": "image_url", "image_url": {"url": "https://example.com/your-image.jpg"}},
  {"type": "text", "text": "Describe the image briefly."}
]
```

Both models accept `chat_template_kwargs.enable_thinking`. On Qwen4, set `reasoning_effort` to `off`, `low`, `high` (default) or `xhigh`. For example, use `{"chat_template_kwargs":{"reasoning_effort":"xhigh"}}`. `preserve_thinking` defaults to `true` on Qwen4.

## Prefix caching

For either model, `enable_block_reuse` needs a snapshot policy: attention KV pages alone cannot restore the recurrent state. To cache shared prefixes at fixed intervals, add the following keys to the existing `kv_cache_config` rather than replacing the whole block:

```yaml
kv_cache_config:
  enable_block_reuse: true
  mamba_state_config:
    periodic_snapshot_interval: 256
```

The Qwen4 FP8 general and TP4 recipes already set this. The Qwen4 high-throughput recipe instead keeps snapshots for the last three turns of each conversation (`policy: per_conversation`, `additional_snapshot_offsets_from_end: [2]`). With that recipe, include `"conversation_params": {"conversation_id": "<stable-id>"}` in each request. For disaggregated serving, configure compatible cache settings on both workers. See [KV Cache](../features/kvcache.md) for partial reuse and additional snapshot options.

## Disaggregated serving

Both models use the Flash-Next [context (prefill) YAML](source:examples/configs/curated/qwen3.8-flash-next-disagg-ctx.yaml) and [generation (decode) YAML](source:examples/configs/curated/qwen3.8-flash-next-disagg-gen.yaml). Both workers must use the same checkpoint revision, parallel layout and recurrent-state dtype. The YAMLs select the Python NIXL transceiver to transfer attention, recurrent and PLE state. Set `CONFIG_DIR` as above in each worker shell.

**Qwen4-35B-A3B.** In both shells, choose the block for your hardware:

```shell
# FP8 on two GB300 GPUs on one host
MODEL=Qwen/Qwen4-35B-A3B-FP8
WORKER_HOST=127.0.0.1 GEN_GPU=1
export UCX_TLS=cuda_copy,cuda_ipc,tcp,sm
```

```shell
# BF16 on two RTX PRO 6000 nodes, one GPU per node
MODEL=Qwen/Qwen4-35B-A3B
WORKER_HOST=$(hostname -f) GEN_GPU=0  # Each node's router-reachable hostname
export UCX_TLS=tcp,cuda_copy,sm,self
export TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1
```

RTX BF16 needs about 41 GB of pinned memory **on each node** for the PLE table. If configuring the worker environment in YAML rather than in the shell, copy the `env_overrides` block from the [RTX BF16 recipe](source:examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml) into both worker YAMLs; `--set` does not accept `env_overrides`.

Start the context worker in one shell and the generation worker in the other. Qwen4 uses its default `AUTO` MoE backend on **both** instead of Flash-Next's `TRTLLM`. Only context enables chunked prefill; only generation enables MTP3.

```shell
CUDA_VISIBLE_DEVICES=0 trtllm-serve "$MODEL" --host "$WORKER_HOST" --port 8001 \
  --config "$CONFIG_DIR/qwen3.8-flash-next-disagg-ctx.yaml" \
  --set moe_config.backend=AUTO --set enable_chunked_prefill=true
```

```shell
CUDA_VISIBLE_DEVICES="$GEN_GPU" trtllm-serve "$MODEL" --host "$WORKER_HOST" --port 8002 \
  --config "$CONFIG_DIR/qwen3.8-flash-next-disagg-gen.yaml" \
  --set moe_config.backend=AUTO --set 'speculative_config={decoding_type: MTP, max_draft_len: 3}'
```

**Qwen3.8-Flash-Next.** For FP8 or NVFP4 on two Blackwell GPUs on one host, use the worker files unchanged: the MoE backend is `TRTLLM` and neither worker enables MTP. In each shell, set the checkpoint and enable PLE offload:

```shell
MODEL=nvidia/Qwen3.8-Flash-Next-NVFP4
export TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1
export UCX_TLS=cuda_copy,cuda_ipc,tcp,sm
```

```shell
# Context shell
CUDA_VISIBLE_DEVICES=0 trtllm-serve "$MODEL" --host 127.0.0.1 --port 8001 \
  --config "$CONFIG_DIR/qwen3.8-flash-next-disagg-ctx.yaml"
```

```shell
# Generation shell
CUDA_VISIBLE_DEVICES=1 trtllm-serve "$MODEL" --host 127.0.0.1 --port 8002 \
  --config "$CONFIG_DIR/qwen3.8-flash-next-disagg-gen.yaml"
```

For Flash-Next BF16, use two GPUs **per worker**, set `tensor_parallel_size: 2` and `moe_config.backend: CUTLASS` on both. To enable Flash-Next MTP, add `speculative_config` to generation only. For chat with reasoning or tools, pass the parser pair for your checkpoint from step 2 to the workers.

**Router.** Once both `/health` endpoints return 200, save the following as `router.yaml` and run `trtllm-serve disaggregated -c router.yaml`. For the two-node example, replace each loopback worker URL with the corresponding node's hostname and port. Restrict access to the worker endpoints; see [Disaggregated Serving](../features/disagg-serving.md) for worker authentication.

```yaml
hostname: 127.0.0.1
port: 8000
backend: pytorch
context_servers:
  num_instances: 1
  urls: ["127.0.0.1:8001"]
generation_servers:
  num_instances: 1
  urls: ["127.0.0.1:8002"]
```

## Running Evaluations to Verify Accuracy

For a quick GSM8K check, reuse the `MODEL` and `CONFIG` selected for your GPU:

```shell
trtllm-eval --model "$MODEL" --config "$CONFIG" gsm8k
```

**Qwen4-35B-A3B.** The following are thinking-mode scores for the general single-GPU recipes, not the default greedy `trtllm-eval` scores. Settings: `reasoning_effort: xhigh`, temperature 1.0, top-p 0.95, top-k 20, maximum output 65,536 tokens and MTP3. Brackets give 95% confidence intervals.

| Evaluation | GB300 FP8 | GB300 BF16 | RTX PRO 6000 FP8 | RTX PRO 6000 BF16 |
|---|---:|---:|---:|---:|
| GSM8K | 97.73 [96.89, 98.48] | 97.73 [96.89, 98.56] | 97.12 [96.13, 97.95] | 97.65 [96.82, 98.41] |
| GPQA-Diamond | 87.63 [85.35, 89.90] | 88.01 [85.73, 90.15] | 87.25 [84.85, 89.65] | 87.12 [84.72, 89.52] |
| MMMU validation | 82.56 [80.83, 84.28] | 83.56 [81.78, 85.28] | 83.11 | 83.11 |

With the Qwen4 FP8 general recipe on GB300, changing only the KV-cache precision gave the following thinking-mode scores. With the complete high-throughput recipe, GSM8K scored 97.42 on 1,319 questions; the TP4 low-latency recipe scored 98.5 on a 200-question check.

| KV cache | GSM8K | GPQA-Diamond | MMMU validation |
|---|---:|---:|---:|
| BF16 | 97.73 | 87.63 | 82.56 |
| FP8 | 97.19 | 86.99 | 83.06 |
| NVFP4 | 97.50 | 87.25 | 82.72 |

For comparison with the quick check, **greedy** GSM8K on GB300 scored 86.81 with the general FP8 recipe and 85.10 with the general BF16 recipe. With FP8 weights on 400 greedy GSM8K prompts, measured MTP acceptance (tokens per verification step, including the verified token) was:

| Draft length | GB300 | RTX PRO 6000 |
|---|---:|---:|
| 1 | 1.893 | 1.887 |
| 3 | 2.725 | 2.797 |

**Qwen3.8-Flash-Next.** These are the repository's [GSM8K](source:tests/integration/defs/accuracy/references/gsm8k.yaml), [MMLU](source:tests/integration/defs/accuracy/references/mmlu.yaml) and [MMMU](source:tests/integration/defs/accuracy/references/mmmu.yaml) references. The [accuracy suite](source:tests/integration/defs/accuracy/test_llm_api_pytorch.py) uses a short-reasoning prompt for GSM8K and disables thinking for MMLU. These settings differ from the Qwen4 thinking-mode protocol above.

| Checkpoint | GSM8K | MMLU | MMMU validation |
|---|---:|---:|---:|
| BF16 | 95.72 | 87.82 | Not reported |
| Block-FP8, MTP3 | 95.11 | 87.91 | Not reported |
| NVFP4, MTP3 | 95.57 | 87.57 | 59.22 |

## Benchmarking performance

The following **Qwen4-35B-A3B FP8 on GB300** results are from AgentX long multi-turn trace replay, with a 900-second scored window after 300 seconds of warm-up. Throughput includes input and output tokens per second per GPU. MTP3 acceptance was **fixed at 2.32** for this benchmark; it is not the measured acceptance above and should not be forced in production. These numbers are not measurements of Flash-Next or RTX PRO 6000.

| Qwen4 settings | Concurrent conversations per server | P90 full-response inter-token latency (ms) | Total tokens/s/GPU |
|---|---:|---:|---:|
| TP4, small-batch decode | 1 | 1.20 | 5,716 |
| TP1, BF16 KV | 1 | 1.92 | 20,922 |
| TP1, BF16 KV | 8 | 2.92 | 62,671 |
| TP1, BF16 KV | 32 | 6.22 | 218,701 |
| TP1, BF16 KV | 64 | 12.47 | 304,652 |
| TP1, high-throughput recipe | 128 | 24.57 | 432,921 |
| TP1, high-throughput recipe | 160 | 32.05 | 456,400 |

The TP4 and TP1 BF16-KV runs used a 64 GiB host KV tier and per-conversation caching, not the general recipes as shipped. At 160 conversations the high-throughput recipe was still gaining throughput; this is the highest concurrency measured, not a proven peak.

To benchmark either model with your own server, start with [the serving benchmark](source:tensorrt_llm/serve/scripts/benchmark_serving.py). For example, after warm-up:

```shell
python -m tensorrt_llm.serve.scripts.benchmark_serving \
  --model "$MODEL" --backend openai --dataset-name random \
  --random-input-len 8192 --random-output-len 1024 --random-ids \
  --num-prompts 80 --max-concurrency 16 --ignore-eos --tokenize-on-client
```

Use a concurrency appropriate for the recipe (at most 4 for the Qwen4 low-latency recipe). Random prompts measure a different workload from multi-turn trace replay and do not test conversation-prefix reuse.

## Troubleshooting

* **Missing reasoning text or tool calls:** use the parser pair for the checkpoint in the support table. In particular, do not use the Qwen4 parsers for Flash-Next.
* **No prefix-cache hits:** verify that block reuse is enabled and a recurrent-state snapshot policy is set. For per-conversation reuse, send the same conversation ID on later turns.
* **Out of GPU memory:** reduce `max_batch_size`, `cuda_graph_config.max_batch_size` or `kv_cache_config.free_gpu_memory_fraction`. On RTX PRO 6000 with Qwen4 BF16, keep the recipe's PLE offload setting and reserve pinned host memory. For a Qwen4 high-throughput server that runs out of **host** memory, reduce `kv_cache_config.host_cache_size` instead.
* **Flash-Next expert weights fail to load after a topology change:** check the expert split. For multi-GPU quantized recipes, use expert parallelism rather than splitting a quantization block across ranks.
