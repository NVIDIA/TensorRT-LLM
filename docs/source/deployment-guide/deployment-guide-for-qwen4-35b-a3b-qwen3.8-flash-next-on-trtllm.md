# Deployment Guide for Qwen4-35B-A3B and Qwen3.8-Flash-Next on TensorRT LLM - Blackwell & Hopper Hardware

## Introduction

This guide describes how to serve Qwen4-35B-A3B and Qwen3.8-Flash-Next with the TensorRT LLM PyTorch backend. It covers the BF16, block-scaled FP8, and NVFP4 checkpoints, aggregated and disaggregated serving, MTP speculative decoding, and image- and video-language input.

The Hugging Face checkpoints are composite vision-language models mapped to `Qwen4ExpForConditionalGeneration` (`Qwen4MoeForConditionalGeneration` with `model_type: qwen4_moe` for Qwen4-35B-A3B; `model_type: qwen4_exp` for Qwen3.8-Flash-Next). Language-only serving flattens them to the text decoder, which TensorRT LLM registers as `Qwen4ExpForCausalLM`. The same decoder serves both modes; the vision tower is loaded unless `disable_mm_encoder: true` is set.

The decoder is a hybrid model rather than a plain MoE transformer. It interleaves Gated DeltaNet (GDN) linear-attention layers with QSA sparse full-attention layers, routes tokens through routed experts (256 experts with top-8 routing on Qwen4-35B-A3B; 512 experts with top-10 routing on Qwen3.8-Flash-Next) plus a shared expert, mixes several residual streams with Hyper-Connections, and adds a PLE n-gram side path. One recurrent MTP module ships with the checkpoint.

## Support Status

The BF16, block-FP8, and NVFP4 checkpoints support the same feature set:

| Capability | Status |
|---|---|
| Aggregated and disaggregated serving | Supported (text-only for disaggregated) |
| MTP speculative decoding with draft length 3 | Supported |
| Image- and video-language input | Supported (aggregated; precomputed embeddings require `modeling_v2: off` on `sm_103`) |
| Tensor, expert, and attention data parallelism (TP, EP, ADP) | Supported |
| Chunked prefill | Supported |
| FP8 and NVFP4 KV cache | Supported |
| Prefix caching (block reuse) | Supported |
| KV cache manager V2 | Required, and selected by default |

The KV-cache dtype and the GDN recurrent-state dtype are selected independently of the model weight precision, through `kv_cache_config.dtype` and `kv_cache_config.mamba_ssm_cache_dtype`.

With an FP8 KV cache, QSA sparse attention selects the PrimTS kernel on SM100/SM103/SM107 when the inputs qualify, and Triton otherwise (small decode batches, unsupported shapes, or PrimTS unavailable). PrimTS converts the BF16 queries to FP8 (unit scale, clamped to the E4M3 range) and attends against the FP8 cache; Triton upcasts K/V to BF16 instead. The two differ at FP8 rounding level: full GSM8K on B300 at TP1 scores 95.45 with either kernel.

## Prerequisites

* GPU: NVIDIA Hopper or Blackwell architecture (see [GPU Requirements](#gpu-requirements))
* OS: Linux
* Drivers: CUDA Driver 575 or later
* Docker with NVIDIA Container Toolkit installed
* Python3 and python3-pip (optional, for accuracy evaluation only)

## Models

* [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (base, BF16)
* [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (block-scaled FP8 routed experts)
* [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (base, BF16)
* [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) (block-scaled FP8 routed experts)
* [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) (mixed-precision NVFP4)

The NVFP4 checkpoint is a mixed-precision export: its routed experts are NVFP4, while the PLE n-gram table and the MTP experts are FP8. TensorRT LLM therefore reports `MIXED_PRECISION` rather than `NVFP4` for it. The per-layer quantization metadata is part of the checkpoint contract, so do not override it with a single global quantization algorithm.

The FP8 checkpoint is pre-quantized. It is not produced by enabling an FP8 option while loading the BF16 checkpoint. Its routed-expert projections carry FP8 weights with 128x128 block scales, while attention, GDN projections, the shared expert, routers, embeddings, and the LM head keep their checkpoint dtypes.

## GPU Requirements

The following table lists the minimum resources for each checkpoint. These minimums assume the PLE n-gram table stays in host memory (always on host for the Qwen4-35B-A3B `sm_103` ModelCore, or via `TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1` on the built-in model). Configurations that also add a host KV cache tier require additional host memory.

| Checkpoint | Platform | Minimum GPUs | GPU memory per GPU | Host memory |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B BF16 | Hopper or Blackwell | 1 | 96 GB | 64 GiB |
| Qwen4-35B-A3B Block-FP8 | Hopper or Blackwell | 1 | 80 GB | 64 GiB |
| Qwen3.8-Flash-Next BF16 | Hopper or Blackwell | 2 | 142 GB | 128 GiB |
| Qwen3.8-Flash-Next Block-FP8 | Blackwell | 1 | 145 GB | 96 GiB |
| Qwen3.8-Flash-Next NVFP4 | Blackwell | 1 | 100 GB | 96 GiB |

## Deployment Steps

### Run Docker Container

Run the docker container using the TensorRT LLM NVIDIA NGC image.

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
* See the <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags> for all the available containers. The containers published in the main branch weekly have `rcN` suffix, while the monthly release with QA tests has no `rcN` suffix. Use the `rc` release to get the latest model and feature support.

If you want to use latest main branch, you can choose to build from source to install TensorRT LLM, the steps refer to [https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html).

### PLE Table Host Offload

The PLE n-gram table is a large weight read once per token. Keeping it in pinned host memory frees GPU memory for the KV cache at the cost of host memory and a host-to-device read.

Under `modeling_v2: auto`, routing builds the Qwen4-35B-A3B ModelCore on `sm_103` when it admits the deployment. The ModelCore always keeps the PLE table in pinned host memory, ignores `TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD`, and logs `ple n-gram table: ...` at startup. Set `TRTLLM_MODELING_V2_PLE_HOST_TABLE` to choose one copy per `node` (default, shared among one user's processes in one network namespace, falling back to `server` or `rank` with a warning), per `server`, or per `rank`.

On the built-in model (for example Qwen3.8-Flash-Next, RTX PRO 6000, or `modeling_v2: off`), enable host offload in the environment of every worker before starting the server (or via `env_overrides` as in [`qwen4-35b-a3b-bf16-rtx-pro-6000.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml)):

```shell
export TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1
```

In both implementations, offloading moves the n-gram table only. The per-request PLE short-convolution state and n-gram context stay in the cache manager on the device and remain part of every disaggregated handoff.

### Recommended Performance Settings

We maintain YAML configuration files with recommended performance settings in the [`examples/configs`](https://github.com/NVIDIA/TensorRT-LLM/tree/main/examples/configs) directory. These config files are present in the TensorRT LLM container at the path `/app/tensorrt_llm/examples/configs`. You can use these out-of-the-box, or adjust them to your specific use case.

Set the TensorRT LLM directory and select one of the configuration files listed below:

```shell
TRTLLM_DIR=/app/tensorrt_llm # change as needed to match your environment
EXTRA_LLM_API_FILE=${TRTLLM_DIR}/examples/configs/curated/qwen3.8-flash-next.yaml
```

| Deployment | Configuration file |
|---|---|
| Qwen4-35B-A3B BF16 on GB300 (general) | [`qwen4-35b-a3b-bf16.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-bf16.yaml) |
| Qwen4-35B-A3B FP8 on GB300 (general) | [`qwen4-35b-a3b-fp8.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8.yaml) |
| Qwen4-35B-A3B FP8 on GB300 (TP4 low latency) | [`qwen4-35b-a3b-fp8-tp4-low-latency.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-tp4-low-latency.yaml) |
| Qwen4-35B-A3B FP8 on GB300 (high throughput, NVFP4 KV) | [`qwen4-35b-a3b-fp8-high-throughput.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-high-throughput.yaml) |
| Qwen4-35B-A3B BF16 on RTX PRO 6000 | [`qwen4-35b-a3b-bf16-rtx-pro-6000.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-bf16-rtx-pro-6000.yaml) |
| Qwen4-35B-A3B FP8 on RTX PRO 6000 | [`qwen4-35b-a3b-fp8-rtx-pro-6000.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-rtx-pro-6000.yaml) |
| Qwen3.8-Flash-Next aggregated serving | [`qwen3.8-flash-next.yaml`](../../../examples/configs/curated/qwen3.8-flash-next.yaml) |
| Qwen3.8-Flash-Next disaggregated context worker | [`qwen3.8-flash-next-disagg-ctx.yaml`](../../../examples/configs/curated/qwen3.8-flash-next-disagg-ctx.yaml) |
| Qwen3.8-Flash-Next disaggregated generation worker | [`qwen3.8-flash-next-disagg-gen.yaml`](../../../examples/configs/curated/qwen3.8-flash-next-disagg-gen.yaml) |

`Qwen4ExpForCausalLM` already selects QSA sparse attention and KV cache manager V2, and already disables block reuse, so these files set only what differs from those defaults. Size `max_batch_size`, `max_num_tokens`, and `max_seq_len` for your workload before treating them as a performance baseline.

To adapt the `qwen3.8-flash-next*.yaml` files (which target block-FP8 and NVFP4 on one GPU):

* **Qwen3.8-Flash-Next BF16**: set `tensor_parallel_size: 2` and `moe_config.backend: CUTLASS`. (For Qwen4-35B-A3B BF16 on one B300/GB300 GPU, use `qwen4-35b-a3b-bf16.yaml` directly; setting `moe_config.backend: CUTLASS` or `DEEPGEMM` on Qwen4-35B-A3B falls back to the built-in model.)
* **Four GPUs**: set `tensor_parallel_size: 4` and `moe_expert_parallel_size: 4`, and leave `moe_tensor_parallel_size` at `1` so each expert keeps its complete intermediate dimension. Add `enable_attention_dp: true` with `enable_lm_head_tp_in_adp: true` for the throughput-oriented layout (note: `enable_lm_head_tp_in_adp` falls back to the built-in model on Qwen4-35B-A3B).
* **No speculative decoding**: remove the `speculative_config` block.

#### Non-greedy MTP

The `speculative_config` block in those files is correct for greedy decoding. For requests with a nonzero temperature or top-p, add rejection sampling so the sampled distribution stays correct:

```yaml
speculative_config:
  decoding_type: MTP
  max_draft_len: 3
  use_rejection_sampling: true
  advanced_sampling_mode: full
```

`advanced_sampling_mode: full` keeps per-request top-k and top-p filtering. The runtime detects non-greedy requests automatically. Acceptance depends on the prompt distribution, sampling parameters, checkpoint, and batch shape; a rate measured on one workload is not a model constant.

#### Prefix caching

Attention KV blocks alone cannot restore GDN and PLE state, so the model disables block reuse by default. Enable it together with a snapshot policy:

```yaml
kv_cache_config:
  enable_block_reuse: true
  enable_partial_reuse: true
  copy_on_partial_reuse: true
  mamba_state_config:
    periodic_snapshot_interval: 256
```

Block reuse stays on only if `mamba_state_config` sets at least one snapshot placement: `periodic_snapshot_interval`, `additional_snapshot_offsets_from_start`, or `additional_snapshot_offsets_from_end`. `block_reuse_config.enable_branch_snapshot` refines where snapshots land but does not by itself keep reuse enabled. The same settings apply in disaggregated serving; configure them on both workers. A snapshot restores the PLE short-convolution state and n-gram context along with the GDN state, because they share one recurrent page. Check the effective LLM arguments and the per-request `num_reused_blocks` metric rather than assuming the submitted setting took effect.

Each periodic snapshot point ends a prefill step, so a small `periodic_snapshot_interval` splits a long uncached prompt into many short steps. Size the interval for the prompts you serve. For multi-turn sessions with prompts longer than about ten thousand tokens, set `block_reuse_config.enable_branch_snapshot: true` and either use an interval of a few thousand tokens (for example `4096`) or set the interval to `0` and snapshot two tokens before the prompt end with `additional_snapshot_offsets_from_end: [2]`, the placement that [`qwen4-35b-a3b-fp8-high-throughput.yaml`](../../../examples/configs/curated/qwen4-35b-a3b-fp8-high-throughput.yaml) uses. With `block_reuse_config.policy: per_conversation` the runtime ignores a periodic interval and logs a warning, so use the end offset with that policy. This was measured on the built-in model on GB200. The Modeling V2 ModelCores end prefill steps at periodic snapshot points in the same way but were not measured.

### Launch the TensorRT LLM Server

```shell
trtllm-serve <model_path_or_hf_id> \
  --host 0.0.0.0 --port 8000 \
  --reasoning_parser auto \
  --tool_parser auto \
  --config ${EXTRA_LLM_API_FILE}
```

The chat template pre-injects a `<think>` block, so reasoning starts at the beginning of the response. When `<model_path_or_hf_id>` is a local checkpoint directory, `auto` selects `qwen4` / `qwen4` for Qwen4-35B-A3B and `qwen3_5` / `qwen3_coder` for Qwen3.8-Flash-Next from `config.json`; when serving by Hugging Face Hub ID, pass those parser names explicitly. Thinking is controlled per request through `chat_template_kwargs`, for example `{"chat_template_kwargs": {"enable_thinking": false}}` to answer directly, or `{"chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "xhigh"}}` for a longer trace.

### Disaggregated Serving

Disaggregated serving separates prefill (context) and decode (generation) onto different workers (text requests only; image and video requests require aggregated serving). For this model the transferred request state is larger than an attention KV cache: it also carries the QSA index state, the GDN recurrent state, and the PLE n-gram context and short-convolution state. Only the Python NIXL transceiver can move that state, and this model does not declare a preferred runtime, so both workers must set `cache_transceiver_config.transceiver_runtime` to `PYTHON` explicitly. Leaving it at its `auto` default selects the C++ transceiver, and KV cache manager V2 then rejects the configuration rather than serving wrong results.

Use [`qwen3.8-flash-next-disagg-ctx.yaml`](../../../examples/configs/curated/qwen3.8-flash-next-disagg-ctx.yaml) and [`qwen3.8-flash-next-disagg-gen.yaml`](../../../examples/configs/curated/qwen3.8-flash-next-disagg-gen.yaml) for the two workers (for Qwen4-35B-A3B, pass `--set moe_config.backend=AUTO` on both workers). Both must load the same checkpoint revision and use the same parallel layout. Add `speculative_config` to the generation worker only. For long generations, raise `cache_transceiver_config.kv_transfer_timeout_ms` above the expected request duration.

The orchestrator is launched with a disaggregated config that lists the worker URLs:

```yaml
hostname: localhost
port: 8000
backend: pytorch
context_servers:
  num_instances: 1
  urls:
    - "localhost:8001"
generation_servers:
  num_instances: 1
  urls:
    - "localhost:8002"
```

```bash
# Start each worker first, and wait for both /health endpoints to return 200.
trtllm-serve <model_path_or_hf_id> --host 0.0.0.0 --port 8001 --config ${TRTLLM_DIR}/examples/configs/curated/qwen3.8-flash-next-disagg-ctx.yaml
trtllm-serve <model_path_or_hf_id> --host 0.0.0.0 --port 8002 --config ${TRTLLM_DIR}/examples/configs/curated/qwen3.8-flash-next-disagg-gen.yaml

trtllm-serve disaggregated -c disagg_config.yaml
```

Clients then send OpenAI-compatible requests to the orchestrator on port `8000`. To restrict the worker endpoints to requests coming from the orchestrator, set the same `internal_request_auth_key` value in both worker configs and in the orchestrator config. For the full walkthrough, per-worker GPU placement, and multi-node or SLURM launch, see the [Disaggregated Serving guide](../features/disagg-serving.md).

### Image-Language Serving

The same configurations serve image input; the vision tower is loaded unless `disable_mm_encoder: true` is set. On the built-in model (and Qwen3.8-Flash-Next), size the encoder separately from the decoder:

```yaml
encoder_max_batch_size: 8
encoder_max_num_tokens: 65536
```

For Qwen4-35B-A3B on `sm_103`, the default ModelCore runs the vision tower inline during prefill, does not read `encoder_max_batch_size` or `encoder_max_num_tokens`, does not maintain a cross-request encoder cache, and rejects precomputed image/video embeddings. Set `modeling_v2: off` to use the built-in path instead; setting `multimodal_config.encoder_cuda_graph`, `multimodal_config.encoder_side_stream_max_ahead`, or `multimodal_config.encoder_scheduling_policy: EAGER` selects the built-in model under `auto` (and fails at routing under `require`).

Image and video input is supported in aggregated serving with a local encoder. Disaggregated serving is text-only.

### Key Configuration Options

These options control TensorRT LLM behavior and are set in the YAML file passed to `trtllm-serve` with the `--config` argument.

#### `tensor_parallel_size`

Sets the tensor-parallel size for attention, GDN, and PLE layers. This should typically match the number of GPUs used by one model instance.

#### `moe_tensor_parallel_size`

Sets the tensor-parallel size for routed experts, independently of `tensor_parallel_size`. On Qwen3.8-Flash-Next, keep it at `1` and use expert parallelism instead: the routed-expert intermediate dimension is five 128-element blocks, so a pure MoE tensor-parallel split of 2 or 4 would cut FP8 scale blocks. Qwen4-35B-A3B (intermediate size 512, four 128-element blocks) also supports `moe_tensor_parallel_size: 2` or `4` on GB300, as in `qwen4-35b-a3b-fp8-tp4-low-latency.yaml`.

#### `moe_expert_parallel_size`

Sets the expert-parallel size for MoE layers. Use it together with `moe_tensor_parallel_size: 1` for multi-GPU deployments.

#### `enable_attention_dp`

Runs attention and linear-attention layers data-parallel while the MoE layers stay expert-parallel. This is the throughput-oriented layout. Pair it with `enable_lm_head_tp_in_adp: true` to keep the LM head tensor-parallel.

#### `kv_cache_config.free_gpu_memory_fraction`

Fraction of free GPU memory reserved for the KV cache and recurrent state after the model is loaded. Reduce it if initialization reports an out-of-memory error.

#### `kv_cache_config.mamba_ssm_cache_dtype`

Selects the GDN recurrent-state dtype independently of the attention KV-cache dtype. Supported values are `auto`, `float16`, `bfloat16`, and `float32`.

#### `kv_cache_config.mamba_state_config.periodic_snapshot_interval`

Number of tokens between recurrent-state snapshots in the prefix cache. Snapshots at a fixed interval suit a workload whose shared prefixes vary in length. The interval also bounds the length of each prefill step, so size it for long prompts; see [Prefix caching](#prefix-caching).

#### `kv_cache_config.mamba_state_config.additional_snapshot_offsets_from_start`, `..._from_end`

Snapshot the recurrent state at fixed token offsets measured from the start or the end of each prompt, instead of, or in addition to, a periodic interval. An offset of `0` from the end selects the prompt end, which suits multi-turn workloads that reuse a whole previous turn. Offsets that fall outside a prompt are ignored.

#### `max_batch_size`, `max_num_tokens`, `max_seq_len`

Set the maximum number of requests per scheduled batch, the maximum total tokens per scheduled batch, and the maximum length of a single request including generated tokens.

#### `cuda_graph_config`

Controls CUDA graph capture and padding. The model defaults to eager execution, so set this explicitly:

* `enable_padding`: Pads input batches to a captured CUDA graph batch size.
* `max_batch_size`: Largest batch size for which graphs are captured. Set it to match `max_batch_size`.

#### `moe_config`

Controls MoE execution:

* `backend`: Selects the MoE backend. On the built-in model, use `CUTLASS` for BF16 and `TRTLLM` for FP8 and NVFP4 (`DEEPGEMM` is an alternative for block-scaled FP8 on SM100+). The Qwen4-35B-A3B `sm_103` ModelCore accepts `AUTO` or `TRTLLM`; other values fall back to the built-in model.
* `max_num_tokens`: Limits the tokens processed by one fused MoE invocation before chunking.
* `disable_finalize_fusion`: Uses the separate deterministic finalization path on the CUTLASS BF16 backend. The fused path is numerically valid but not bitwise reproducible, so set this only when exact run-to-run replay is required.

#### `speculative_config`

Configures MTP speculative decoding:

* `decoding_type`: Set to `MTP`.
* `max_draft_len`: Draft length; typically `3` (the Qwen4-35B-A3B `sm_103` ModelCore supports `1` to `7`).
* `use_rejection_sampling` and `advanced_sampling_mode`: See [Non-greedy MTP](#non-greedy-mtp).

#### `cache_transceiver_config`

Configures the disaggregated state transfer. This model requires `backend: NIXL` with `transceiver_runtime: PYTHON`; see [Disaggregated Serving](#disaggregated-serving).

#### `trust_remote_code`

Allows Hugging Face to load custom model and tokenizer code from the model repository. Enable it only for trusted model sources.

See the [`TorchLlmArgs` API reference](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the complete configuration schema, [KV cache documentation](../features/kvcache.md) for hybrid-state cache settings, and [speculative decoding documentation](../features/speculative-decoding.md) for MTP details.

## Testing API Endpoint

### Health Check

Start a new terminal on the host to test the TensorRT LLM server you just launched.

```shell
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

When the `Status: 200` code is returned, the server is ready for queries. The very first query may take longer due to initialization and compilation.

### Basic Test

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "<model_path_or_hf_id>",
    "messages": [
        {
            "role": "user",
            "content": "Where is New York?"
        }
    ],
    "max_tokens": 1024,
    "top_p": 1.0
}' -w "\n"
```

### Image Request

An OpenAI-compatible image request uses an `image_url` content part followed by the text instruction. Add more `image_url` parts for a multi-image request and preserve their order:

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "<model_path_or_hf_id>",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
            {"type": "text", "text": "Describe the image briefly."}
        ]
    }],
    "max_tokens": 128
}' -w "\n"
```

The image URL must be reachable from the serving frontend; a supported data URL may be used instead.

## Running Evaluations to Verify Accuracy (Optional)

`trtllm-eval` runs the same tasks as the in-tree accuracy suite:

```shell
export TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1
trtllm-eval --model <model_path_or_hf_id> \
  --config config.yaml \
  gsm8k
```

The reference scores committed with the model are:

| Checkpoint | GSM8K | MMLU | MMMU |
|---|--:|--:|--:|
| Qwen4-35B-A3B BF16 with MTP3 | 95.45 | — | 59.00 |
| Qwen4-35B-A3B Block-FP8 with MTP3 | 95.00 | — | 60.44 |
| Qwen3.8-Flash-Next BF16 | 95.72 | 87.82 | — |
| Qwen3.8-Flash-Next Block-FP8 with MTP3 | 95.11 | 87.91 | — |
| Qwen3.8-Flash-Next NVFP4 with MTP3 | 95.57 | 87.57 | 59.22 |

The GSM8K and MMLU runs use the chat template with `enable_thinking` on and off respectively; see `TestQwen4_35B_A3B` and `TestQwen3_8_Flash_Next` in `tests/integration/defs/accuracy/test_llm_api_pytorch.py` for the exact evaluator settings. Small differences of roughly half a point are expected across checkpoint and dependency revisions.

## Benchmarking Performance

To benchmark the performance of your TensorRT LLM server you can leverage the built-in `benchmark_serving.py` script. To do this, first create a wrapper `bench.sh` script.

```shell
cat <<'EOF' > bench.sh
#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="<model_path_or_hf_id>"

concurrency_list="1 2 4 8 16 32 64 128 256"
multi_round=5
isl=8192
osl=1024
result_dir=/tmp/qwen3.8_flash_next_output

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
```

To achieve max throughput, with attention DP on, one needs to sweep up to `concurrency = max_batch_size * num_gpus`.

If you want to save the results to a file add the following options.

```shell
--save-result \
--result-dir "${result_dir}" \
--result-filename "concurrency_${concurrency}.json"
```

For more benchmarking options see [benchmark_serving.py](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/serve/scripts/benchmark_serving.py)

Run `bench.sh` to begin a serving benchmark. This will take a long time if you run all the concurrencies mentioned in the above `bench.sh` script.

```shell
./bench.sh
```

Complete initialization, CUDA graph capture, and warmup before measuring; the first requests after startup are not representative of steady state.

## Troubleshooting Tips

* If you encounter CUDA out-of-memory errors, try reducing `max_batch_size`, `max_num_tokens`, or `kv_cache_config.free_gpu_memory_fraction`. If the error occurs during CUDA graph capture, also reduce `cuda_graph_config.max_batch_size`. On the built-in model, enabling `TRTLLM_QWEN4_EXP_PLE_HOST_OFFLOAD=1` frees additional device memory at the cost of host memory (the Qwen4-35B-A3B `sm_103` ModelCore already keeps the PLE table in host memory).
* If weight loading fails on the FP8 or NVFP4 checkpoint after a multi-GPU change, check that `moe_tensor_parallel_size` is `1`. A pure MoE tensor-parallel split of 2 or 4 cuts the routed experts' quantization blocks.
* If block reuse appears to have no effect, check the effective LLM arguments for `enable_block_reuse`. The runtime turns it off when `kv_cache_config.mamba_state_config` configures no snapshot placement, because the recurrent state cannot be restored from attention blocks alone.
* If a disaggregated worker fails to start with a KV cache manager V2 error, check that both workers set `cache_transceiver_config.backend: NIXL` and `transceiver_runtime: PYTHON`.
* If MTP output is empty or incorrect, confirm that the checkpoint contains its MTP weights and that `max_draft_len` is configured identically on every rank.
* If reasoning content is not separated from the answer, confirm that the server was started with `--reasoning_parser auto` for a local checkpoint directory, or `--reasoning_parser qwen4` (for Qwen4-35B-A3B) / `--reasoning_parser qwen3_5` (for Qwen3.8-Flash-Next) when serving by Hub ID.
* If the container fails to start, verify that the NVIDIA Container Toolkit is properly installed.
* For connection issues, make sure the server port (`8000` in this guide) is not being used by another application.
