<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment Guide for Muse Spark Open on TensorRT LLM - Blackwell

## Introduction

This deployment guide provides step-by-step instructions for running the Muse Spark Open (816B-A42B) model using TensorRT LLM on NVIDIA Blackwell GPUs. The deployment configuration in this guide was validated on NVIDIA GB300 NVL GPUs and also runs unchanged on NVIDIA B200 GPUs. It covers preparing the model weights, configuring TensorRT LLM parameters, launching the server on a single 4-GPU node, and validating inference output.

Muse Spark Open is a large multimodal sparse Mixture-of-Experts (MoE) model. Its 62 decoder layers are all sparse: each MoE block routes every token to 8 of 256 experts, with no shared expert. Attention interleaves two window regimes in a repeating 3:1 pattern — three sliding-window layers (2,048-token window) followed by one full-attention layer (46 sliding-window and 16 full-attention layers in total) — with 128 query heads of head dimension 64 grouped over 16 KV heads. The model applies final logit softcapping (20.0), uses a 202,048-token vocabulary, and supports context lengths up to 1M tokens (`max_position_embeddings: 1048576`). The published checkpoint quantizes the routed-expert weights to NVFP4 (group size 16, via ModelOpt); the attention projections, the LM head, and the first and last decoder layers stay in BF16.

Beyond text, the checkpoint carries a vision tower (image and video input) and a convolutional audio tower (audio input from a 24 kHz feature extractor). In TensorRT LLM the checkpoint (`model_type: muse_spark`, architecture `MuseSparkForConditionalGeneration`) is loaded through the MuseSpark model path.

The configuration walkthrough focuses on the validated aggregated serving deployment: **TP4/EP4 on a single 4-GPU node** (`tensor_parallel_size: 4`, `moe_expert_parallel_size: 4`), with an FP8 KV cache, CUDA graphs, chunked prefill, and KV-cache block reuse enabled.

## Prerequisites

* GPU: 4x NVIDIA Blackwell GPUs (`SM100` family) on one node. The configuration in this guide was validated on GB300 NVL GPUs (`SM103`) and B200 GPUs (`SM100`). B200 has less memory per GPU, which mainly limits the KV cache and speculative decoding (see [Feature Support Notes](#feature-support-notes)).
* OS: Linux
* Drivers: CUDA Driver 580 or later
* Container runtime with NVIDIA GPU support
* Disk/shared filesystem space for the checkpoint and the configuration file

## Models

* A complete Hugging Face-format Muse Spark Open checkpoint and tokenizer, e.g. [`meta-models/Muse-Spark-Open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4) (`model_type: muse_spark`, architecture `MuseSparkForConditionalGeneration`). The checkpoint ships the routed-expert weights pre-quantized to NVFP4; no additional quantization step is needed.

The examples below use `/path/to/musespark-open-checkpoint` — replace it with your local path or the Hub id. The Hub repository is gated: request access on its Hugging Face page and set `HF_TOKEN` before serving it by id.

## Feature Support Notes

* **Blackwell (`SM100` family) GPUs are supported.** The results and constraints in this guide were validated on GB300 NVL (`SM103`). The recommended configuration below also runs unchanged on 4x B200 (`SM100`), with the same GSM8K accuracy (94.5 against 94.8 on GB300, within run-to-run variation). Two differences matter on B200:
  * **KV-cache capacity.** B200 has about 180 GiB per GPU, against about 280 GiB on GB300, and the weights take about 132 GiB per GPU on both. On B200 the KV cache therefore gets about 30 GiB per GPU, about 2.4 million tokens, instead of about 108 GiB. With 8,192-token prompts and 1,024-token outputs the cache is full at about 256 concurrent requests; further requests wait for KV-cache space, which raises their time to first token.
  * **Kernel fusions.** Two fused kernels used on `SM103`, the MoE expert finalize fused with the tensor-parallel all-reduce and a fused layer-boundary kernel, are not used on `SM100`, which runs the unfused equivalents.
* **Aggregated serving with TP4/EP4 is the validated deployment.** Attention runs tensor-parallel (`enable_attention_dp: false`) and the 256 experts shard 4-way (`moe_expert_parallel_size: 4`).
* **The model runs on the KV cache manager v2**, the default; setting `kv_cache_config.use_kv_cache_manager_v2: false` is refused.
* **FP8 KV cache is required with chunked prefill or KV reuse on `SM103`.** For head dimension 64 on `SM103`, the fused paged-context FMHA kernel exists only for the FP8 KV-cache dtype. Paged-context FMHA is exercised whenever a request enters attention with a non-zero cached prefix — chunked prefill, KV-cache block reuse, or speculative draft verification — so those features require `kv_cache_config.dtype: fp8` on `SM103`; a 16-bit KV cache in that combination is refused rather than risking silent accuracy loss. The recommended configuration below satisfies this. On `SM100` a 16-bit KV cache is not refused and works with chunked prefill and block reuse, but it holds far fewer tokens: on B200 it leaves about 6 GiB per GPU for the full-attention layers' KV cache, about 0.4 million tokens. Keep `kv_cache_config.dtype: fp8` there as well.
* **CUDA graphs and the overlap scheduler are enabled** (`disable_overlap_scheduler: false`, `cuda_graph_config.max_batch_size: 256` with `enable_padding: true`).
* **Chunked prefill is supported and enabled** (`enable_chunked_prefill: true`).
* **KV-cache block reuse is supported and enabled** (`enable_block_reuse: true`, `enable_partial_reuse: true`).
* **Guided decoding is supported** with the `xgrammar` backend (`guided_decoding_backend: xgrammar`), including JSON-schema constrained output.
* **Speculative decoding is supported** with a DFlash2 drafter and with model-free suffix-automaton (SA) drafting; see [Speculative Decoding](#speculative-decoding) below.
* **Agentic workloads** (long multi-turn sessions, up to the full 1M-token context) have two curated recipes; see [Agentic Workloads](#agentic-workloads) below.
* **Disaggregated serving:** the KV cache manager v2 keeps disaggregated serving on the NIXL backend with the Python transceiver runtime, which are the defaults (`cache_transceiver_config: {backend: NIXL, transceiver_runtime: PYTHON}`); other transceiver configurations are refused at startup. Some disaggregated configurations additionally require adjusting the attention-kernel library selection with `TLLM_FMHA_LIBS=-fallback` in the server environment (this removes the fallback attention library from the default selection order). On GB300 (`SM103`, aarch64) also set `UCX_TLS=cuda_copy,cuda_ipc,sm,self,tcp` in every worker environment: with the default UCX transport list, NIXL memory registration fails at startup (`registerMem: registration failed for the specified or all potential backends`).

## Deployment Steps

### Run Docker Container

Run the docker container using the TensorRT LLM NVIDIA NGC image. The image is multi-arch (x86_64 and aarch64), so it runs on GB300 trays directly:

```shell
docker run --rm -it \
--ipc=host \
--gpus all \
-p 8000:8000 \
-v ~/.cache:/root/.cache:rw \
--name tensorrt_llm \
nvcr.io/nvidia/tensorrt-llm/release:x.y.z \
/bin/bash
```

Note:

* The command mounts your user `.cache` directory to save the downloaded model checkpoints which are saved to `~/.cache/huggingface/hub/` by default. This prevents having to redownload the weights each time you rerun the container. If the `~/.cache` directory doesn't exist please create it using `$ mkdir ~/.cache`.
* You can mount additional directories and paths using the `-v <host_path>:<container_path>` flag if needed, such as mounting the downloaded weight paths.
* The command also maps port `8000` from the container to your host so you can access the LLM API endpoint from your host.
* See the <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags> for all the available containers. The containers published in the main branch weekly have `rcN` suffix, while the monthly release with QA tests has no `rcN` suffix. Use a release that includes Muse Spark Open support; the `rc` releases have the latest model and feature support.

If you want to use latest main branch, you can choose to build from source to install TensorRT LLM, the steps refer to [https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html)

> **All commands below should be run inside the Docker container.**

### Recommended Performance Settings

**Treat these as a starting point and tune the parameters for your workload.**

Create a YAML configuration file. The settings below are the validated TP4/EP4 aggregated serving configuration. The curated recipe `examples/configs/curated/musespark-open.yaml`, which the recipe selector on the Model Recipes page also offers, has the same effective settings; it leaves out the ones that are already the defaults:

```shell
EXTRA_LLM_API_FILE=/path/to/musespark-open-config.yml

cat << EOF > ${EXTRA_LLM_API_FILE}
# Muse Spark Open aggregated serving: attention tensor-parallel across 4
# GPUs, 256 experts sharded 4-way.
tensor_parallel_size: 4
moe_expert_parallel_size: 4
enable_attention_dp: false
max_batch_size: 256
max_num_tokens: 8192
max_seq_len: 49152
trust_remote_code: true
enable_chunked_prefill: true
disable_overlap_scheduler: false
attn_backend: TRTLLM
allreduce_strategy: NCCL
guided_decoding_backend: xgrammar
cuda_graph_config:
  max_batch_size: 256
  enable_padding: true
moe_config:
  backend: TRTLLM
kv_cache_config:
  dtype: fp8
  enable_block_reuse: true
  enable_partial_reuse: true
  free_gpu_memory_fraction: 0.8
EOF
```

Notes:

* `kv_cache_config.dtype: fp8` is required on `SM103` whenever chunked prefill or block reuse is enabled, and recommended on `SM100` for KV-cache capacity (see Feature Support Notes).
* `max_seq_len: 49152` is the validated serving window; the model itself supports up to 1M tokens of context. Longer windows need proportionally more KV-cache memory.

### Launch the TensorRT LLM Server

Muse Spark Open at TP4/EP4 fits on a single 4-GPU node, so `trtllm-serve` can be launched directly (no multi-node launcher is needed):

```bash
MODEL=/path/to/musespark-open-checkpoint

trtllm-serve ${MODEL} \
    --host 0.0.0.0 --port 8000 \
    --config ${EXTRA_LLM_API_FILE} \
    --tool_parser musespark \
    --reasoning_parser musespark
```

The `--tool_parser` / `--reasoning_parser` flags enable tool-call and reasoning-content extraction on `/v1/chat/completions`. `auto` also selects `musespark` for both when `${MODEL}` is a local checkpoint directory, because the resolution reads the checkpoint's `config.json`; when serving by Hub id, pass `musespark` explicitly.

The tokenizer and chat template are used as shipped in the checkpoint; no custom tokenizer is needed.

TensorRT LLM will load weights and select kernels during startup. The server is successfully launched when the following log is shown:

```text
INFO:     Started server process [xxxxx]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://localhost:8000 (Press CTRL+C to quit)
```

### Key YAML Options

These options are set within the YAML file passed to `trtllm-serve` via the `--config` argument. Only the MuseSpark-relevant knobs are described here; see the [`TorchLlmArgs` class](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the full reference.

#### `tensor_parallel_size` / `moe_expert_parallel_size`

* **Description:** The validated deployment uses `4` for both: attention is tensor-parallel across the 4 GPUs and the 256 routed experts shard 4-way (64 experts per rank).

#### `kv_cache_config`

* **Options:**
  * `dtype`: `fp8`. Required on `SM103` when chunked prefill or block reuse is enabled (head-dimension-64 paged-context constraint; see Feature Support Notes).
  * `enable_block_reuse` / `enable_partial_reuse`: `true` in the validated configuration; repeated prefixes across requests then reuse cached KV blocks.
  * `free_gpu_memory_fraction`: `0.8` in the validated configuration. Lower it if you hit out-of-memory errors.

#### `cuda_graph_config`

* **Description:** The validated configuration captures CUDA graphs up to `max_batch_size: 256` with `enable_padding: true`, which pads generation batches to a captured size.

#### `enable_chunked_prefill`

* **Description:** `true` in the validated configuration; prompts longer than `max_num_tokens` are scheduled across multiple prefill steps.

#### `guided_decoding_backend`

* **Description:** Set to `xgrammar` to enable guided decoding (JSON mode, JSON schema, structural tags) on the OpenAI-compatible endpoints.

#### `attn_backend` / `allreduce_strategy` / `moe_config.backend`

* **Description:** The validated configuration uses the `TRTLLM` attention backend, `NCCL` all-reduce, and the `TRTLLM` MoE backend.
* **`allreduce_strategy`:** For this model, `AUTO` (the default) is replaced by `NCCL`, `NCCL_SYMMETRIC` is rejected, and any other value is used as given. Its NCCL all-reduce runs with NCCL graph mixing enabled by default; setting `NCCL_GRAPH_MIXING_SUPPORT=0` is not safe with `musespark-open.yaml`, because eager prefill steps can overlap captured decode graphs on the same communicator.

#### `trust_remote_code`

* **Description:** `true` in the validated configuration.

## Multimodal Inputs

Muse Spark Open accepts image, video, and audio inputs alongside text:

* **Image and video** are encoded by the checkpoint's vision tower (14x14 patches, 2x2 spatial merge, 2-frame temporal patching). Per the checkpoint's processor configuration, an image contributes up to 4,096 tokens and a video contributes up to 256 tokens per sampled frame (2 frames per second, up to 600 frames).
* **Audio** is encoded by the convolutional audio tower from a 24 kHz feature extractor; each audio token covers 1,920 input samples (80 ms).

Token budgets for multimodal items count against `max_num_tokens` and `max_seq_len` like text tokens; size long-video requests accordingly. For text-only serving, `disable_mm_encoder: true` skips loading the vision and audio towers, which leaves more GPU memory for the KV cache; image, video, and audio requests are then rejected.

## Speculative Decoding

Muse Spark Open supports speculative decoding with a **DFlash2 drafter** — a small draft model that cross-attends to hidden states captured from the target model and predicts multiple draft tokens in one forward pass. The published drafter checkpoint is [`nvidia/Muse-Spark-Open-816B-A42B-DFlash2`](https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2). `examples/musespark_open/spec_dflash.yaml` holds a typical configuration, which drafts `K = 7` tokens per step:

```yaml
speculative_config:
  decoding_type: DFlash
  max_draft_len: 7
  speculative_model: nvidia/Muse-Spark-Open-816B-A42B-DFlash2
  attention_backend: TRTLLM
```

In aggregated serving with `attention_backend: TRTLLM`, the drafter keeps the context it attends to in the shared KV-cache pool, so the recommended `max_batch_size: 256` stays. On GB300 the KV cache shrinks from about 108 GiB to about 98 GiB per GPU. Disaggregated workers share it only as described in [DFlash draft KV cache](../features/speculative-decoding.md#dflash-draft-kv-cache).

The default backend, `VANILLA`, instead keeps a context buffer, sized for `max_seq_len`, for every request slot of the executor, and the executor keeps twice `max_batch_size` plus one request slots. At `max_seq_len: 49152` each slot takes about 0.23 GiB per GPU, so every unit of `max_batch_size` adds about 0.47 GiB per GPU, and that memory comes out of the KV cache. At `max_batch_size: 256` the buffer would take about 120 GiB per GPU, most of the memory left after the weights even on GB300. With `VANILLA`, lower `max_batch_size` (or `max_seq_len`) and set `cuda_graph_config.max_batch_size` to the same value. On B200 the `VANILLA` buffer fits up to `max_batch_size: 48` at `max_seq_len: 49152`, which leaves about 6 GiB per GPU for the KV cache; `max_batch_size: 32` leaves about 12 GiB. To keep `max_batch_size: 64`, halve `max_seq_len` to 24576, which also leaves about 12 GiB.

The drafter pays off up to moderate concurrency. With the benchmark in [Benchmarking Performance](#benchmarking-performance) on GB300, the recommended configuration measured as follows, without and with the overlay above (with the overlay, `guided_decoding_backend` removed as described below):

| Concurrency | Output throughput (tokens/s), without / with DFlash2 | TTFT p50 (s) | TPOT p50 (ms) |
|---|---|---|---|
| 1 | 120 / 223 | 0.23 / 0.25 | 8.2 / 4.1 |
| 32 | 1,267 / 1,615 | 0.89 / 0.73 | 23.6 / 15.2 |
| 256 | 2,973 / 2,774 | 0.92 / 19.5 | 83.9 / 57.0 |

At 256 concurrent requests the server is at capacity: requests wait about 19 s for their first token, and throughput drops slightly. On GB300 the drafter measured a mean acceptance length of 4.25 tokens per step on coding prompts at temperature 0, and 3.3 on SPEED-Bench coding prompts at temperature 1.0.

DFlash requires the `TRTLLM` attention backend for the target model — the backend the validated aggregated recipe above already ships; a FlashInfer-attention configuration is refused at startup.

When you add a `speculative_config` (DFlash2 or SA), also remove `guided_decoding_backend` from the configuration unless requests need structured output. With speculative decoding the guided decoder runs on every step, even for requests without a grammar, and under heavy load (hundreds of concurrent requests) the server can stop making progress. The recommended configuration enables `xgrammar`, so this applies to the overlay above.

Draft-token acceptance is strict: an accepted token is exactly the token the target model emits at that position. At temperature 0, completions still often differ from the same server with speculation off: draft verification runs the target model through a different attention path than one-token decoding, and the resulting small numeric differences flip which of two near-tied candidate tokens wins. Near-ties are common in this model's reasoning text, so the greedy text often diverges early in the reasoning. KV-cache prefix reuse and batch composition change temperature-0 completions in the same way; at temperature > 0 the effect disappears into ordinary sampling variation.

Suffix-automaton (SA) drafting — model-free speculation that drafts from the request's own token history — is also available for low-concurrency or copy-heavy serving. Its configuration and measured trade-offs are covered in the [Muse Spark Open speculative-decoding guide](deployment-guide-for-musespark-open-speculative-decoding-on-trtllm.md).

## Agentic Workloads

Agentic coding sessions resend their whole conversation with every request. In the AgentX runs measured below, the median request carried 88,000 to 101,000 input tokens and the 99th percentile 510,000 to 680,000, nearly all of it the context of an earlier request in the same session, and the median response was about 340 tokens. Serving this traffic is mostly a matter of keeping and reusing the KV cache of earlier turns. Two curated recipes cover it, measured on one GB300 NVL node; the recipe selector on the Model Recipes page also offers them:

| Recipe | Concurrent sessions | Total throughput (tokens/s/GPU) | Output speed per session (tokens/s, p50 / p90) | TTFT (s, p50 / p90) |
|---|---|---|---|---|
| [`musespark-open-agentic-max-throughput.yaml`](../../../examples/configs/curated/musespark-open-agentic-max-throughput.yaml) | 48 | 26,403 | 24.4 / 65.4 | 1.3 / 2.6 |
| [`musespark-open-agentic-balanced.yaml`](../../../examples/configs/curated/musespark-open-agentic-balanced.yaml) | 24 | 19,486 | 42.4 / 103.6 | 0.9 / 2.0 |

Use the max-throughput recipe to serve the most sessions per node, and the balanced one when each session should get its first token and its output sooner; [Choosing the Concurrency](#choosing-the-concurrency) shows how the two points were picked. Launch either one in place of the recommended settings above:

```bash
MODEL=/path/to/musespark-open-checkpoint
TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment

trtllm-serve ${MODEL} \
    --host 0.0.0.0 --port 8000 \
    --config ${TRTLLM_DIR}/examples/configs/curated/musespark-open-agentic-max-throughput.yaml \
    --tool_parser musespark \
    --reasoning_parser musespark
```

Startup takes about 6 to 10 minutes, most of it spent capturing CUDA graphs for the decode batch sizes and the prefill token counts.

### What the Agentic Recipes Change

Compared with the recommended settings above:

* **Full context.** `max_seq_len: 1048576`, the model's context window.
* **KV-cache reuse tuned for long sessions.** As with the recommended settings, blocks become reusable after every prefill chunk rather than at the end of the prompt (`block_reuse_config.policy` defaults to `all_reusable`), so requests that share a long prefix can reuse it while it is still being prefilled. On top of that, under cache pressure the sliding-window blocks that end each prompt are kept longest (`block_reuse_config.swa_endpoint_rewind_tokens: 1024`), and the GPU KV pool is split at a fixed ratio between the sliding-window and the full-attention layers (`pool_ratio: [0.25, 0.75]`, sliding-window layers first).
* **A host-memory KV tier.** `host_cache_size` gives each GPU 160 GiB of host memory for KV blocks evicted from GPU memory, so a session that comes back copies its context back instead of recomputing it. The node needs 640 GiB of host memory for this tier in addition to the server processes: in the measured runs, host memory use peaked at about 851 GiB of 950 GiB. On a host with a different amount of memory, start from a `host_cache_size` per GPU of (host memory - 300 GiB) / 4, in bytes: on the 950 GiB host this gives about the measured 160 GiB.
* **Prefill CUDA graphs** (`prefill_cuda_graph_backend: breakable` with `prefill_capture_num_tokens`) and the `MAX_UTILIZATION` capacity-scheduler policy.
* **Serving-side settings:** `num_postprocess_workers: 8`, `stream_interval: 20` and `enable_tokenization_cache: true`. Postprocess workers apply to `trtllm-serve`; with the LLM API (for example `trtllm-eval`), leave `num_postprocess_workers` unset, or the outputs come back without text.
* **Iteration statistics.** `enable_iter_perf_stats: true` with `iter_perf_stats_interval: 40` records batch, KV-cache and prefix-reuse counters every 40th step and serves them as JSON at `/metrics`. The measured runs had them on; remove both lines if nothing reads `/metrics`.
* **Text only.** `disable_mm_encoder: true` skips loading the vision and audio towers, which leaves more GPU memory for the KV cache; image, video and audio requests are rejected. Remove the line to serve multimodal requests.
* **No guided decoding.** The recipes leave out `guided_decoding_backend`, so JSON-schema constrained output is not available; tool calls work without it. Adding `guided_decoding_backend: xgrammar` enables it, but slows decoding even for requests that do not use it: in 20-minute runs, the p90 output speed per session fell from 152.5 to 128.8 tokens/s at 16 sessions and from 100.7 to 97.4 tokens/s at 24 sessions, with the same total throughput.
* **No speculative decoding.** The recipes leave out a `speculative_config`. [Adding DFlash2 Speculative Decoding](#adding-dflash2-speculative-decoding) shows how to add the DFlash2 drafter and what it changes.

With the same engine settings, minus the serving-side ones that `trtllm-eval` does not take, GSM8K scores 94.92 with the max-throughput recipe and 94.96 with the balanced one.

### Choosing the Concurrency

The two recipes are points of a sweep from 16 to 64 concurrent sessions, in 20-minute runs with these settings (the hour-long results below are the reference):

* **Max-throughput: 48 sessions**, the knee of the sweep. 56 and 64 sessions added 2 % and 7 % throughput, while the p90 time to first token rose from 3.0 s to 8.5 s and 9.7 s.
* **Balanced: 24 sessions**, the highest-throughput point whose p90 output speed per session is at least 100 tokens/s. aiperf takes its percentiles over requests, so at p90, one request in ten streams at least that fast. For a different target, pick the point from the output-speed rows below.

| Concurrent sessions (= `max_batch_size`) | 16 | 24 | 32 | 40 | 48 | 56 | 64 |
|---|---|---|---|---|---|---|---|
| Total throughput (tokens/s/GPU) | 13,361 | 16,283 | 22,113 | 24,512 | 27,681 | 28,178 | 29,538 |
| Output speed per session (tokens/s, p50) | 53.1 | 34.1 | 30.3 | 27.7 | 24.6 | 21.2 | 18.9 |
| Output speed per session (tokens/s, p90) | 152.5 | 100.7 | 83.0 | 72.7 | 68.7 | 67.0 | 65.7 |
| TTFT p90 (s) | 1.4 | 3.0 | 6.4 | 3.5 | 3.0 | 8.5 | 9.7 |

Each concurrency replays a different subset of the traces, so tail latency need not rise steadily with concurrency, as the 32-session point shows. The hour-long runs below cover more of the traces (at 24 sessions, 2,250 requests with a median input of about 101,000 tokens, against 842 requests and 79,000 tokens in the sweep), which is why their results differ from the sweep's.

### Adding DFlash2 Speculative Decoding

The DFlash2 drafter (see [Speculative Decoding](#speculative-decoding)) runs with the agentic recipes when its context attention uses the `TRTLLM` backend, which keeps the drafter's context in the shared KV-cache pool. The default backend, `VANILLA`, reserves a context buffer sized for `max_seq_len` in every slot of the executor's request-slot pool: about 5 GiB per GPU per slot at 1M tokens. With these recipes the pool has twice `max_batch_size` plus one slots, so that buffer would take 485 GiB per GPU with the max-throughput recipe and 245 GiB with the balanced one, more than the GPU has left after the model weights.

To add the drafter to a recipe, append

```yaml
speculative_config:
  decoding_type: DFlash
  max_draft_len: 7
  speculative_model: nvidia/Muse-Spark-Open-816B-A42B-DFlash2
  attention_backend: TRTLLM
```

and set `kv_cache_config.pool_ratio` to `[0.29, 0.71]`: the drafter's layers join the sliding-window group, and this ratio keeps the two groups' share of tokens as in the recipes. Draft acceptance is strict. Leave `use_rejection_sampling` unset: with these recipes it passes validation, then fails during warm-up with an index-out-of-bounds error in a gather.

The drafter trades time to first token for output speed. Results of 20-minute runs (2026-12-07), with a mean acceptance length of about 2.6 tokens per step:

| Sessions | Speculation | Total throughput (tokens/s/GPU) | Output speed per session (tokens/s, p50 / p90) | TTFT (s, p50 / p90) |
|---|---|---|---|---|
| 24 | none | 16,227 | 34.1 / 99.6 | 1.0 / 3.5 |
| 24 | DFlash2 | 22,717 | 61.9 / 171.3 | 1.4 / 2.9 |
| 48 | none | 27,589 | 24.8 / 70.8 | 1.3 / 3.2 |
| 48 | DFlash2 | 28,431 | 40.2 / 106.3 | 6.2 / 20.6 |

At 24 sessions the drafter raises throughput by 40 % and nearly doubles the median output speed, for 0.4 s more median time to first token. At 48 sessions it adds 3 % throughput while the time to first token grows five- to six-fold, so add it to the balanced recipe rather than the max-throughput one.

### Measuring with AgentX

The numbers come from the AgentX scenario of SemiAnalysis's [agentx-harness](https://github.com/SemiAnalysisAI/agentx-harness) (aiperf 0.12.0), which replays the public dataset [`semianalysisai/cc-traces-weka-062126`](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) (Apache-2.0): 393 Claude Code sessions with their sub-agents, recorded as each request's input and output length and its prefix overlap with earlier requests. The pinned harness commit installs as the `aiperf` package, version 0.12.0, so it needs no separate aiperf install; give it its own virtual environment, since it replaces any other `aiperf`. To measure a server the same way:

```bash
pip install "git+https://github.com/SemiAnalysisAI/agentx-harness.git@104c7c8086666385fbf3962911b55f68bf08a04a"

aiperf profile --scenario agentx \
    --url http://localhost:8000 --endpoint /v1/chat/completions --endpoint-type chat --streaming \
    --model ${MODEL} --tokenizer ${MODEL} --tokenizer-trust-remote-code \
    --public-dataset semianalysis_cc_traces_weka_062126 --num-dataset-entries 393 \
    --max-context-length 1048576 --concurrency 48 \
    --benchmark-duration 3600 --benchmark-grace-period 30 \
    --warmup-requests-per-lane 10 --warmup-grace-period 1800 \
    --trace-idle-gap-cap-seconds 300 \
    --trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75 \
    --use-server-token-count --random-seed 42 --failed-request-threshold 0.10 \
    --stats-interval 30 --slice-duration 1.0 --no-gpu-telemetry \
    --output-artifact-dir agentx-results
```

Notes on the measurement:

* Each replayed session starts between 25 % and 75 % of the way into its trace, and each of the concurrent sessions first replays 10 warm-up requests, so the measured hour starts with a populated cache.
* Total throughput counts input and output tokens; about 96 % of the input tokens are served from the prefix cache.
* The chat template writes the current date into each prompt, so a date change during a run invalidates every cached prefix. Start the server with a `TZ` whose date does not change during the run.
* With `--reasoning_parser musespark`, a response whose few output tokens are all reasoning has no `content`, and aiperf counts it as a failed request.

Results of one measured hour per recipe (2026-11-18), on one GB300 NVL node (4 GPUs) at commit `39f06858fe` of the main branch, with the checkpoint `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` (revision `4239e4db`):

| Recipe | Sessions | Total (tokens/s/GPU) | Output (tokens/s/GPU) | Output speed per session (tokens/s, p50 / p90) | TTFT (s, p50 / p90 / p99) | Inter-token latency p50 (ms) | Prefix-cache hits | Failed requests |
|---|---|---|---|---|---|---|---|---|
| Max-throughput | 48 | 26,403 | 177 | 24.4 / 65.4 | 1.3 / 2.6 / 11.6 | 40.7 | 95.9 % | 6 of 2,997 (0.2 %) |
| Balanced | 24 | 19,486 | 145 | 42.4 / 103.6 | 0.9 / 2.0 / 7.5 | 23.2 | 96.6 % | 5 of 2,250 (0.2 %) |

## Testing API Endpoint

### Health Check

```shell
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

When the `Status: 200` code is returned, the server is ready for queries. Note that the very first query may take longer due to initialization and compilation.

### Basic Test

After the TensorRT LLM server shows `Application startup complete`, you can send requests to the server.

The checkpoint's chat template has four reasoning efforts: `low`, `medium`, `high`, and `xhigh`, the default. Reasoning tokens count toward `max_tokens`: at the default effort, a small `max_tokens` can be spent entirely on reasoning and leave `content` empty. The examples below set `"reasoning_effort": "low"`; raise the effort and `max_tokens` together for harder prompts. The server maps the other OpenAI effort values onto the template's levels: `max` becomes `xhigh`, and `none` and `minimal` become `low`, because the template cannot turn reasoning off.

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "/path/to/musespark-open-checkpoint",
    "messages": [
        {
            "role": "user",
            "content": "Where is New York?"
        }
    ],
    "max_tokens": 1024,
    "temperature": 0,
    "reasoning_effort": "low"
}' -w "\n"
```

The response should contain a `choices[0].message.content` field completing the request, plus a `usage` section with the token counts. With `--reasoning_parser musespark`, the model's reasoning is returned separately in `choices[0].message.reasoning_content`.

### Guided Decoding Test

With `guided_decoding_backend: xgrammar` in the configuration, constrained JSON output is available through the standard `response_format` field:

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "/path/to/musespark-open-checkpoint",
    "messages": [{"role": "user", "content": "Give me a city and its country as JSON."}],
    "max_tokens": 1024,
    "reasoning_effort": "low",
    "response_format": {"type": "json_object"}
}' -w "\n"
```

With `--reasoning_parser musespark`, the model writes its reasoning before the constrained answer, so the reasoning tokens count toward `max_tokens` here as well; the JSON object is returned in `choices[0].message.content`.

## Benchmarking Performance

Launch the server with the deployment YAML that you want to measure, as described in [Launch the TensorRT LLM Server](#launch-the-tensorrt-llm-server). From a machine that can reach the server, choose the input length, output length, and concurrency for your workload:

```bash
MODEL=/path/to/musespark-open-checkpoint
HOST=localhost
PORT=8000
ISL=8192
OSL=1024
CONCURRENCIES="1 32 256"
NUM_ROUNDS=5
RESULT_DIR=/path/to/musespark-open-results

mkdir -p "${RESULT_DIR}"

for concurrency in ${CONCURRENCIES}; do
    python3 -m tensorrt_llm.serve.scripts.benchmark_serving \
        --model "${MODEL}" \
        --host "${HOST}" \
        --port "${PORT}" \
        --dataset-name random \
        --random-ids \
        --tokenize-on-client \
        --random-input-len "${ISL}" \
        --random-output-len "${OSL}" \
        --num-prompts "$((concurrency * NUM_ROUNDS))" \
        --max-concurrency "${concurrency}" \
        --ignore-eos \
        --trust-remote-code \
        --save-result \
        --result-dir "${RESULT_DIR}" \
        --result-filename "concurrency_${concurrency}.json"
done
```

Before running the benchmark, adjust `ISL` and `OSL` for the server configuration being measured. Their sum must not exceed the server's `max_seq_len`.

### Key Metrics

#### Time to First Token (TTFT)
  * The typical time elapsed from when a request is sent until the first output token is generated.

#### Time Per Output Token (TPOT) and Inter-Token Latency (ITL)
  * TPOT is the typical time required to generate each token *after* the first one.
  * ITL is the typical time delay between the completion of one token and the completion of the next.
  * Both TPOT and ITL ignore TTFT.

#### End-to-End (E2E) Latency
  * The typical total time from when a request is submitted until the final token of the response is received.

#### Total Token Throughput
  * The combined rate at which the system processes both input (prompt) tokens and output (generated) tokens.

## Troubleshooting Tips

* **Startup fails with a paged-context FMHA error naming head dimension 64 on `SM103`:** chunked prefill, KV-cache block reuse, and speculative decoding require the FP8 KV cache for this model on `SM103` (`kv_cache_config.dtype: fp8`); a 16-bit KV cache in that combination is refused by design. Either keep the FP8 KV cache (recommended) or disable chunked prefill, block reuse, and speculative decoding.
* **CUDA out-of-memory errors:** Reduce `kv_cache_config.free_gpu_memory_fraction`, `max_batch_size`, or `max_seq_len`. With DFlash2 and the default `VANILLA` drafter backend, see the batch sizes for B200 in [Speculative Decoding](#speculative-decoding); `attention_backend: TRTLLM` keeps the drafter's context in the KV cache instead.
* **The server stops making progress (0 % GPU utilization) with speculative decoding:** if the configuration also sets `guided_decoding_backend`, remove it unless requests need structured output (see [Speculative Decoding](#speculative-decoding)).
* **Disaggregated serving produces attention-kernel errors:** Set `TLLM_FMHA_LIBS=-fallback` in the server environment for the affected configuration.
* **Startup refuses the cache transceiver configuration:** keep the defaults (`backend: NIXL`, `transceiver_runtime: PYTHON`); the model needs the KV cache manager v2, and disaggregated serving supports it only on that route.
* **Model fails to load:** Make sure the checkpoint path is a complete Hugging Face-format Muse Spark Open checkpoint with its tokenizer and processor files.
* **Tool calls or reasoning content not parsed:** Pass `--tool_parser musespark` and `--reasoning_parser musespark` on the `trtllm-serve` command line; `auto` resolves to `musespark` only for a local checkpoint directory.
* **GPU utilization:** For performance issues, check GPU utilization with `nvidia-smi` while the server is running.
