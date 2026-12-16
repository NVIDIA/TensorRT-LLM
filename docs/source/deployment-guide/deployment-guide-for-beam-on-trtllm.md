<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment Guide for Beam on TensorRT LLM

This guide serves the complete 52-layer Beam model with NVFP4 weights through the standard
`trtllm-serve` command, using TensorRT LLM's experimental ModelingV2 implementation. The same
configuration is available to the Python `LLM` API.

One node with four GB300 GPUs serves prefill and decode.

The recipe adds the DFlash2 drafter for speculative decoding and stores the target's and the
drafter's KV caches as FP8 with an explicit per-layer scale table. The server provides streaming and
non-streaming text chat completions through the native OpenAI-compatible server.

The eager recipe provides a baseline. The `-go.yaml` recipe enables grouped GPU expert dispatch,
decode CUDA graphs and DFlash2 overlap. At startup the executor captures eligible generation
steps for batch sizes 1, 2, 4, 8, 16, 32 and 64. A batch can replay a padded graph if its draft
cache is eligible. Steps that include context run eagerly.

Tool calling is unsupported with `reasoning_parser: beam_harmony_text`.
Chat Completions and Responses reject nonempty `tools` lists with HTTP 400 before
generation, including streaming requests and `tool_choice: none`. Omit `tools`
or pass an empty list for text-only requests.

## Prerequisites

- **GPUs**: four NVIDIA GB300 GPUs (SM103) per node, visible to the same Linux environment, with
  working GPU peer communication. The worker runs attention
  TP4; single-GPU execution and other parallel layouts are not supported.
- **TensorRT LLM**: an installation containing the Beam ModelingV2 target and matching native
  libraries. Follow the [source build instructions](../installation/build-from-source.md) for
  the checkout containing this guide. An older release image may not contain this experimental
  target.
- **Two checkpoints and the bundled scale file** must be readable by every rank of every worker.

  | Placeholder | Input |
  |---|---|
  | `<TARGET_CHECKPOINT>` | [reflection/Beam-1.0-501B-A23B-NVFP4](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4/tree/80a30d8345244752aef49aa9ad66c9f6df1e2dea). Download the full snapshot, including all indexed weight shards, quantization metadata, tokenizer and chat template. |
  | `<DRAFTER_CHECKPOINT>` | [reflection/Beam-1.0-501B-A23B-DFlash2](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/tree/163b276be744c8ce2b8385ea85de54edb3088211). Download its `config.json` and `model.safetensors`. |
  | `<KV_SCALES>` | Save the [calibrated FP8 KV scales](../../../examples/configs/curated/beam-1.0-nvfp4-dflash2-kv-scales.json) beside the DFlash2 YAML file. |

  Point the recipe at the local directories for these revisions. The server reads the weights directly.

  For the target weights, the loader reads `hf_quant_config.json` when present,
  otherwise `quantization_config` in `config.json`. It requires ModelOpt NVFP4
  with group size 16. Exclude all non-expert linear layers and leave all expert
  projections quantized. A checkpoint that declares KV-cache quantization is
  refused. The FP8 serving recipes below supply KV-cache scales separately.

  For the [eager BF16 KV baseline](../../../examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml) on four GB300 GPUs, run
  `trtllm-serve <TARGET_CHECKPOINT> --config examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml`
  from the repository root. The recipe sets `max_batch_size: 1` and leaves `kv_cache_config.max_tokens` unset.

The bundled table uses `"scale": 1.0` for all 52 target layers. The drafter uses a
`scales` map with a separate entry for each of its five layers. The target also accepts
a per-layer `scales` map in place of `scale`. Each layer shares its scale between keys and
values. Use a separately calibrated table when serving a different checkpoint.
Run the following commands from the repository root on each worker.

## Deployment configuration

| Setting | Configuration |
|---|---|
| Model | All 52 layers, with checkpoint-defined sliding-window and full attention |
| Parallelism | Attention TP4, MoE TP4/EP1, PP1 per worker; attention data parallelism disabled |
| Precision | Packed NVFP4 experts with native W4A4 GEMMs; BF16 excluded modules and activations; FP32 router |
| Speculative decoding | DFlash2 drafter (`decoding_type: DFlash`), seven proposals per step (eight verification rows), TRTLLM draft attention, strict greedy verification |
| KV cache | One `KVCacheManagerV2` holding the target's 52 and the drafter's 5 KV layers, FP8 E4M3 with the explicit scale table; full-block prefix reuse enabled, partial-block reuse disabled |
| Attention backend | TRTLLM |
| Execution | Eager or native decode CUDA graphs with overlap. Chunked prefill is enabled. |
| Server | Native OpenAI-compatible server, one frontend, text-only |

Download the DFlash2 recipe for your deployment from `examples/configs/curated/`.

| Recipe | Role |
|---|---|
| [`beam-nvfp4-dflash2-fp8kv-aggregated.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated.yaml) | Aggregated server |
| [`beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml) | Aggregated server with decode graphs and overlap |

Set `max_num_tokens` to an integer from 1 through 8192; `null` is not supported.
Paged-context attention (cache reuse, chunked prefill, or supported speculative decoding)
requires `kv_cache_config.tokens_per_block: 32`.

Each recipe selects the Beam target and its supporting pieces by name:

- `modeling_v2: require` builds the ModelingV2 Beam target and fails clearly if the configuration
  does not fit it.
- Leave `checkpoint_format` at its default. Beam loads the packed target weights through
  `load_checkpoint()`. The Hugging Face loader reads the DFlash2 weights.
- The standard tokenizer loader recognizes Beam checkpoints through the shared config
  and tokenizer registries; no `custom_tokenizer` setting is required.
- The recipe sets `reasoning_parser: beam_harmony_text` to separate the model's analysis
  channel from its final answer. To select the same parser on the command line, pass
  `--reasoning_parser beam_harmony_text` to `trtllm-serve`.
- `speculative_config` adds the DFlash2 drafter. Its KV layers are placed in the target's KV
  cache after the target's layers, so `kv_cache_config.max_tokens` sizes one cache for both.

Settings that equal today's defaults are written out on purpose: they are part of the qualified
configuration. An explicit command-line flag still overrides the same recipe value, so do not
add flags such as `--enable_chunked_prefill` or `--max_batch_size` unless you intend to leave the
qualified configuration.

The FP8 KV cache is an explicit opt-in. Without `kv_cache_config.dtype: fp8` the target keeps its
default BF16 KV cache, which takes no scale table. Each FP8 recipe sets
`beam_kv_cache_scale_file` to the bundled JSON beside the YAML. When copying a recipe,
copy the JSON beside it or set the field to an absolute path readable by the workers.

### Environment settings

Export these in the shell that starts each `trtllm-serve` worker. The MPI session forwards
`TRTLLM*` variables to every rank of the worker.

| Variable | Value | Purpose |
|---|---|---|
| `TRTLLM_SKIP_KV_CACHE_ESTIMATION` | Leave unset for aggregated serving | Setting this to `1` skips the startup profiling pass used to estimate KV capacity. |
| `TRTLLM_MODELING_V2_KV_CACHE_SCALES` | `<KV_SCALES>` (optional) | Overrides the recipe file for this process. The worker validates the selected table during argument processing and checks that all ranks agree at model load. |
| `TLLM_LOG_LEVEL` | `info` (optional) | Shows the rank logs used in [Verify the deployment](#verify-the-deployment). |

### Capacity and batching

Both recipes use the following limits.

| Limit | Recipe value | Basis |
|---|---|---|
| Concurrent requests per engine step (`max_batch_size`) | 64 | In aggregated serving, 64 concurrent GSM8K requests were answered (64/64, finish reason `stop`). |
| Prompt plus generated tokens per request (`max_seq_len`) | 1,048,576 | The target and drafter have the same context limit. Leave room for the reply. |
| New token rows per engine step (`max_num_tokens`) | 8,192 | The target's maximum per model call. |
| KV-cache sizing limit (`kv_cache_config.max_tokens`) | 4,456,448 | The worker uses this limit to size the shared KV cache. Full-length concurrency depends on the capacity of each attention pool. |

- `kv_cache_config.max_tokens` caps the shared cache across requests. Setting it leaves the
  startup profiling pass enabled unless the skip flag is set. To reproduce the original GSM8K qualification, use
  `TRTLLM_SKIP_KV_CACHE_ESTIMATION=1`.
- `max_seq_len` bounds the prompt plus all generated tokens, including reasoning tokens. A
  configured capacity is not a claim of evaluated accuracy at that length.
- Chunked prefill processes long prompts in steps of at most 8,192 tokens.
- In two earlier launches with a shorter sequence limit on four GB300s, the server reached readiness in
  178 s with profiling enabled and 166 s with profiling skipped. Both launches allocated
  the same three pools on each rank, totaling 23,420,387,328 bytes per rank at 32 tokens
  per block.

  | Attention pool | Layers | Blocks per rank | Token positions |
  |---|---:|---:|---:|
  | Target, full attention | 9 | 53,020 | 1,696,640 |
  | Target, 512-token sliding window | 43 | 11,049 | 353,568 |
  | Drafter, 4,096-token sliding window | 5 | 95,436 | 3,053,952 |

  At 32 tokens per block, a full-length request needs 32,768 full-attention blocks
  before scheduler reserves. The pool above could hold only one such request.
  Check the pool sizes in your startup log before choosing concurrency. The
  64-request measurement used shorter GSM8K requests.
- The drafter is trained with a larger block than the eight verification rows of this recipe, so
  the server logs a warning recommending a larger `max_draft_len`. Seven proposals is the
  qualified setting; the target accepts no other draft length.

## Aggregated serving

### Launch the server

To enable decode CUDA graphs and overlap, use `beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml`
in place of the eager recipe in the command below.

Run one `trtllm-serve` process with access to all four GPUs of the node; it starts the TP4
workers. Copy the aggregated recipe and its adjacent scale JSON, then replace `<DRAFTER_CHECKPOINT>` in the YAML with the drafter
directory.

```bash
trtllm-serve <TARGET_CHECKPOINT> \
  --config beam-nvfp4-dflash2-fp8kv-aggregated.yaml \
  --chat_template <TARGET_CHECKPOINT>/chat_template.jinja \
  --served_model_name beam-nvfp4 \
  --host 127.0.0.1 --port 8000
```

The example binds to loopback; choose a reachable bind address when deploying behind your
service's access controls. Loading takes several minutes. The server is ready when
`curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health` returns `200`.

### Send chat requests

Non-streaming:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "beam-nvfp4",
    "messages": [{"role": "user", "content": "What is 12 plus 7?"}],
    "temperature": 0,
    "max_tokens": 256,
    "chat_template_kwargs": {"reasoning_effort": 128}
  }'
```

The response's `choices[0].message.content` holds the final answer and
`choices[0].message.reasoning_content` holds the analysis-channel text; the parser removes the
channel delimiters.

Streaming:

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "beam-nvfp4",
    "messages": [{"role": "user", "content": "What is 12 plus 7?"}],
    "temperature": 0,
    "max_tokens": 256,
    "stream": true,
    "chat_template_kwargs": {"reasoning_effort": 128}
  }'
```

Each server-sent event carries `choices[0].delta.content` or `choices[0].delta.reasoning_content`;
the stream ends with `data: [DONE]`.

`max_tokens` includes reasoning tokens. A response that reaches its limit while reasoning may
have no final answer (`finish_reason` is `length`); raise `max_tokens` within the configured
sequence capacity.

### Stop the server

Stop the server with Ctrl+C in its terminal, or send SIGTERM to the `trtllm-serve` process. The
TP4 workers exit with it. Confirm that `nvidia-smi` lists no remaining processes on the node's
GPUs before starting another deployment there.

### Python LLM API

The aggregated recipe's settings, passed to `LLM()` in one process on the same node. The
checkpoint's tokenizer applies its chat template, and the registered `beam_harmony_text` parser
splits the reply:

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.llmapi.reasoning_parser import ReasoningParserFactory

llm = LLM(
    model="<TARGET_CHECKPOINT>",
    modeling_v2="require",
    beam_kv_cache_scale_file="examples/configs/curated/beam-1.0-nvfp4-dflash2-kv-scales.json",
    reasoning_parser="beam_harmony_text",
    tensor_parallel_size=4,
    pipeline_parallel_size=1,
    moe_tensor_parallel_size=4,
    moe_expert_parallel_size=1,
    enable_attention_dp=False,
    attn_backend="TRTLLM",
    disable_overlap_scheduler=True,
    enable_chunked_prefill=True,
    cuda_graph_config=None,
    max_batch_size=64,
    max_seq_len=1048576,
    max_num_tokens=8192,
    kv_cache_config=KvCacheConfig(
        enable_block_reuse=True,
        enable_partial_reuse=False,
        use_kv_cache_manager_v2=True,
        max_tokens=4456448,
        dtype="fp8",
    ),
    speculative_config=DFlashDecodingConfig(
        max_draft_len=7, speculative_model="<DRAFTER_CHECKPOINT>", attention_backend="TRTLLM"
    ),
)
messages = [{"role": "user", "content": "What is 12 plus 7?"}]
prompt = llm.tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, reasoning_effort=128
)
output = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=256))
reply = ReasoningParserFactory.create_reasoning_parser("beam_harmony_text").parse(
    output.outputs[0].text
)
print(reply.content)  # the final answer
print(reply.reasoning_content)  # the analysis-channel text
llm.shutdown()
```

## Verify the deployment

With `TLLM_LOG_LEVEL=info`, each rank of a worker logs the facts that identify this
configuration:

- `[modeling_v2] ModelingV2BeamFullModelNvfp4Sm103Tp4: 52 layers, rank <r> of 4, ... speculative decoding DFlash, KV cache FP8`
- `[modeling_v2] FP8 KV cache: {...}` with the scale table's digest and the per-layer target and draft scales
- `DFlash: target and draft KV layers share one KV cache manager (57 layers, disagg=False)`

Check that every rank reports the same scale-table digest.

## Accuracy and limitations

The full 1,319-question GSM8K evaluation used BF16 KV without speculative decoding.
That run set `max_batch_size: 128` and `kv_cache_config.max_tokens: 1048576`.
The [first-100 regression](#first-100-gsm8k-regression) evaluates DFlash2 with FP8 KV
on a smaller set of questions.

- FP8 KV-cache quantization changes attention numerics relative to the BF16 KV cache.
- Speculative decoding commits only tokens that match the target's own greedy choices; the
  drafter changes how many tokens a step commits. Greedy outputs can still differ across batch
  sizes and between fresh and reused-cache execution or speculative and ordinary decoding
  because the target's own numerics differ
  across these execution shapes. Exact token parity across these modes is not established.
- Tool calling, attention data parallelism,
  other GPU architectures and other parallel layouts are not qualified by these recipes.

The model's implementation and generated-input regression coverage are described in the
[Beam source README](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/modeling_v2/models/beam/README.md).

## Evaluate GSM8K accuracy

`examples/llm-api/eval_gsm8k.py` asks the first N questions (1 to 1319) of the pinned GSM8K test
split through `/v1/chat/completions` and scores the final answers. Stage the dataset at revision
`cc7b047b6e5bb11b4f1af84efc572db110a51b3c` as described in
[the evaluator README](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/gsm8k_eval/README.md).

For a running server, install `lm_eval[api]==0.4.10`, `requests` and `pyarrow` on the client.
Endpoint mode leaves the server running.

```bash
python examples/llm-api/eval_gsm8k.py \
  --endpoint http://127.0.0.1:8000 --served-model-name beam-nvfp4 \
  --chat-template-kwargs '{"reasoning_effort":128}' \
  --dataset-dir <DATASET> --num-questions 100 --output-dir <RESULTS>
```

With a server that the evaluator launches, owns and stops (managed mode; the aggregated recipe
with `<DRAFTER_CHECKPOINT>` replaced). The command sets the same skip flag as the GSM8K qualification run:

```bash
python examples/llm-api/eval_gsm8k.py \
  --model <TARGET_CHECKPOINT> --config beam-nvfp4-dflash2-fp8kv-aggregated.yaml \
  --chat-template <TARGET_CHECKPOINT>/chat_template.jinja \
  --server-env TRTLLM_SKIP_KV_CACHE_ESTIMATION=1 \
  --monitor-gpus 0,1,2,3 \
  --chat-template-kwargs '{"reasoning_effort":128}' \
  --dataset-dir <DATASET> --num-questions 100 --output-dir <RESULTS>
```

The evaluator records each question attempt in `results.jsonl` and summarizes the run in
`summary.json`. To resume with unchanged settings, reuse the output directory.

Use a fresh output directory if you change the FP8 scales, even at the same path.
Managed mode checks the SHA-256 digest of the scale file the server uses.
It also requires a fresh directory for older calibrated runs that lack this digest.
Endpoint mode cannot detect changes to the server's calibration.

## First-100 GSM8K regression

The QA/LR functional test runs the graph-enabled recipe on one node with four GB300 GPUs.
It evaluates the first 100 GSM8K questions with a 45-minute timeout.
The test requires **at least 95 correct answers** and a mean DFlash acceptance length
of **at least 4.75** tokens per verification step across those same replies.

The test counts a completed reply with an empty final answer or no parseable number as incorrect.
Missing replies, execution errors, timeouts, truncated replies or missing speculative decoding
counters fail the test.

The manual commands above report accuracy. Only the QA test checks both thresholds.

Both runs used the Beam Python sources with the TensorRT LLM
`1.4.0rc8` native wheel on four GB300 GPUs.

| DFlash2 recipe with FP8 KV | Correct answers | Mean acceptance length |
|---|---:|---:|
| Eager | 98/100 | 4.936 |
| Decode CUDA graphs and overlap | 98/100 | 4.823 |

The first-100 test runs outside L0. Full GSM8K evaluation is manual only.

See the [nightly staging layout and environment overrides](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/gsm8k_eval/README.md#optimized-aggregated-recipe-test).
Nightly reads the scale file from the recipe unless QA stages a `kv_cache_scales.json`
beside the checkpoints or sets `TRTLLM_TEST_KV_SCALES_RELATIVE_PATH`.
On a four-GB300 worker, the selected QA test uses the staged checkpoints by default and
fails if required assets are missing. Set `TRTLLM_RUN_NVFP4_SERVING_GSM8K100=0` to skip it explicitly.
