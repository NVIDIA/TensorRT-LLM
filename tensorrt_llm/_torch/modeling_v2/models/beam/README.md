<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Beam with ModelingV2

This experimental target runs the complete 52-layer Beam model through TRT-LLM's
native PyTorch executor using ModelingV2. It includes dense
and MoE decoder blocks, checkpoint loading, cached generation, shared-prefix KV
reuse, optional DFlash2 speculative decoding and an optional FP8 KV cache. It is
served by the standard `trtllm-serve` command or the Python `LLM` API with
`modeling_v2: require`, which does not fall back to the built-in model
implementation.

## Supported deployment

| Setting | Supported configuration |
|---|---|
| Hardware | Four GB300 GPUs (SM103) per node |
| Parallel layout | Attention TP4, MoE TP4/EP1, PP1; attention DP disabled |
| Parameters and arithmetic | Packed NVFP4 experts with native W4A4 GEMMs; BF16 excluded modules/activations; FP32 routing |
| Attention | TRTLLM backend; 512-token sliding attention and full attention according to the checkpoint's layer schedule |
| KV cache | BF16 by default. The target also supports FP8 E4M3 with unit or custom scales. The drafter uses BF16. Native `KVCacheManagerV2` supports full-block prefix reuse. |
| Generation | Native `TorchSampler` for ordinary decoding; native DFlash worker and speculative sampler for optional DFlash2 greedy decoding |
| [Output constraints](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md#guided-decoding-and-logits-post-processing) | XGrammar with or without DFlash2. Custom logits processors require aggregated serving without speculative decoding. |
| Execution | Eager or decode CUDA graphs with overlap. Chunked prefill is enabled. |
| Serving | Aggregated `trtllm-serve` or [disaggregated serving](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md#disaggregated-serving) with one TP4 context worker and one TP4 generation worker |

The graph-enabled recipe keeps expert routing and NVFP4 dispatch on the GPU.
It requires grouped expert kernels so capture never falls back to host dispatch.

## Launch and request

Use a TensorRT-LLM installation built from the commit containing this target, with
matching native libraries and access to the four GPUs of a node. Download the target and matching DFlash2 drafter from the
[deployment guide’s prerequisites](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md#prerequisites).
Keep the target’s original configuration, tokenizer, chat template and indexed safetensors weights together.

The curated recipe under `examples/configs/curated/` holds the qualified
configuration of the NVFP4 target with the DFlash2 drafter and FP8 target KV
and BF16 draft KV (`beam-nvfp4-dflash2-fp8kv-aggregated.yaml`). The
[deployment guide](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md)
gives the inputs, limits, launch, request, verification and shutdown steps, and
the equivalent `LLM()` example.

For aggregated serving, copy the recipe and replace `<DRAFTER_CHECKPOINT>` with
the path to the drafter checkpoint. Start the server with the updated recipe.

```bash
trtllm-serve /path/to/checkpoint \
  --config beam-nvfp4-dflash2-fp8kv-aggregated.yaml \
  --chat_template /path/to/checkpoint/chat_template.jinja \
  --served_model_name beam-nvfp4 --host 127.0.0.1 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"beam-nvfp4","messages":[{"role":"user","content":"What is 12 plus 7?"}],"temperature":0,"max_tokens":4096,"stream":false,"chat_template_kwargs":{"reasoning_effort":128}}'
```

The DFlash2 recipes set `kv_cache_config.max_tokens: 4456448` for the shared cache.
Aggregated serving can use the default startup estimator. The deployment guide reports
the observed pool sizes and the settings used for serving and GSM8K. Baseline
BF16 KV startup and DFlash2/FP8 KV startup are distinct qualification cases.

Set `stream` to `true` for streaming. Analysis-channel text is returned as
`reasoning_content`; final-channel text is returned as `content`. `max_tokens`
includes reasoning tokens, so a short budget can terminate before final-channel
text is produced. The request above is an invocation example, not a promise of a
particular response or token length.

The recipes reach this target through TensorRT LLM's shared registries:

- The runtime calls Beam's `load_checkpoint()` to stream packed NVFP4 target weights.
  The standard Hugging Face loader reads the separate DFlash2 checkpoint.
  Older recipes that set `checkpoint_format: beam_nvfp4` use the same path.
- The standard tokenizer loader recognizes Beam through the shared config and tokenizer
  registries and loads the checkpoint's `tokenizer.json`.
- `reasoning_parser: beam_harmony_text` is the channel parser in
  `tensorrt_llm/llmapi/reasoning_parser.py`.

Tool calling is not supported with `reasoning_parser: beam_harmony_text`.
Chat Completions and Responses requests with a nonempty `tools` list return
HTTP 400 before generation, including streaming requests and `tool_choice: none`.
Omit `tools` or pass an empty list for text-only requests.


The DFlash2 recipes allow up to 1,048,576 tokens across the prompt and reply.
Chunked prefill handles long prompts in steps of at most 8,192 tokens
(`max_num_tokens`). The drafter reserves extra positions for speculative lookahead
without changing the request limit.
Configured sequence capacity does not establish accuracy at the maximum sequence
length. Shared KV capacity must cover concurrently active requests; do not infer
capacity from batch size alone.

For ordinary decoding with the default BF16 KV cache, use the curated
`beam-nvfp4-bf16kv-baseline.yaml` recipe and leave the scale override unset.
This recipe sets `max_batch_size: 1` and omits `kv_cache_config.max_tokens` and
`speculative_config`. The full GSM8K evaluation below
used `max_batch_size: 128` and `kv_cache_config.max_tokens: 1048576`.
`enable_iter_perf_stats: true` enables native iteration statistics.

## Optional DFlash2 speculative decoding

`speculative_config` with `decoding_type: DFlash`, `max_draft_len: 7`,
`attention_backend: TRTLLM` and a compatible DFlash2 drafter directory as
`speculative_model` adds the native DFlash worker and greedy verifier. The target
supplies completed-block captures at the layers named by the drafter; the drafter
shares the target's embedding and vocabulary head. The drafter's five KV layers
are placed in the target's `KVCacheManagerV2` after the target's 52 layers, so one
KV-cache capacity holds both models' context. Seven proposals per step (eight
target verification rows) is the only draft length the target serves; selection
refuses other draft lengths, schedules and rejection sampling.

Draft attention reads BF16 KV from the shared manager using the TRTLLM backend. Target verification also uses TRTLLM attention. Accepted proposals must match the target's greedy choice
on the verification logits; independent ordinary and speculative runs can still
diverge at near ties when GEMM/collective shapes change.

The `beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml` recipe enables decode CUDA graphs and
overlap. Capture uses batch sizes 1, 2, 4, 8, 16, 32 and 64. Context batches run eagerly. The bounded eager
timing measurements are not a production throughput claim.

## Optional FP8 target KV cache

`kv_cache_config.dtype: fp8` stores target KV in FP8 E4M3 for ordinary and speculative
decoding. The drafter always stores BF16 KV. The FP8 target uses a scale of 1.0 for all
52 layers by default. For calibration, set `TRTLLM_MODELING_V2_KV_CACHE_SCALES` to the
absolute JSON path in the process environment or the serving YAML's `env_overrides`.
The YAML value takes precedence.
BF16 remains the default. Cache precision does not
change the NVFP4 expert weights.

The scale file requires a `target` object with a layer count. The default is equivalent to
`{"target": {"layers": 52, "scale": 1.0}}`.
For per-layer values, replace `scale` with a `scales` map keyed by each logical layer
index as a string. Legacy `draft` entries are ignored.

K and V share each positive scale `s`. The cache stores the quantized value of
`x / s` and reads `code * s`. Use KV-cache scales for the selected checkpoint
and workload. NVFP4 weight scales serve a different purpose.
An unreadable or malformed custom table, a table given with a BF16 cache, unsupported cache formats,
ranks holding different tables, and scales or reciprocals that are not finite
normal FP32 values are rejected.

FP8 halves target KV storage at equal token capacity. Draft KV storage is unchanged.
Generated-input tests exercise scaled writes/reads, window boundaries, rollback,
isolation, and bad scale detection. This does not establish a throughput
improvement.

FP8 can change greedy token choices and serving responses relative to BF16 KV.
Some native target attention outputs exceed the original FP32-reference limits
(relative RMS 0.0314 and worst-row normalized maximum error 0.142). Isolated
native-operator replays reproduce those outputs bitwise; query and intermediate
probability rounding in the native FP8 kernel explains the localized deviation.
Use BF16 KV when the workload requires the tighter reference tolerance. Evaluate
greedy output quality on representative prompts before enabling FP8.

## Validation and regression coverage

The initial full-model evaluation (ordinary decoding, BF16 KV cache) completed all
1,319 GSM8K test questions with 10-shot prompting, greedy decoding, reasoning
effort 128, and a 65,536-token completion allowance. It scored
**1,263/1,319 (95.75%)**, with no execution errors or truncated completions.
Evaluation used disjoint subsets on two four-GPU replicas, followed by resumptions
of unfinished questions; completed samples were retained and each question was
scored once. It does not qualify the DFlash2 + FP8 KV recipes.

The comparison baseline is the recorded BF16 mean of **95.53%** across three runs,
not a same-precision NVFP4 reference. Precision, runtime, and batching differ.
Greedy token trajectories are not guaranteed to be identical across batch sizes,
and this small score difference is not evidence that quantization improves
accuracy.

Portable generated-input tests cover the component implementations and their
composition. CPU coverage includes parsing, routing, registration, recipes and sampler row selection.
GPU tests cover attention metadata.

```bash
python -m pytest -m cpu_only \
  tests/unittest/llmapi/test_beam_reasoning_parser.py \
  tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_serving.py \
  tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_serving_cli.py
python -m pytest \
  tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_batching.py
```

The second command requires a compatible CUDA environment but no checkpoint.
These unit tests do not reproduce the full 52-layer accuracy evaluation.
The first-100 integration test is
`tests/integration/defs/accuracy/modeling_v2/beam/full_model_nvfp4__sm_103__tp4/test_nvfp4_serving_gsm8k.py`, listed with a
45-minute timeout in `tests/integration/test_lists/qa/functional/llm_function_core.txt`.
It requires at least 95 correct answers and a mean DFlash acceptance length of at least 4.75.
It uses the staged checkpoints and dataset. QA can supply custom scales.
See the [evaluator README](../../../../../examples/llm-api/gsm8k_eval/README.md).
A test-list entry does not establish that a CI run selected or passed the test.

For a generated-data four-rank load-error and collective check, with four GPUs
visible and working MPI peer communication:

```bash
env -u TLLM_DISABLE_MPI mpirun -n 4 python -m pytest -q \
  tests/integration/defs/beam/test_distributed_loading.py
```

This manual check needs no checkpoint. Its communication capture/replay case does
not qualify whole-model CUDA graphs. Inspect the selected test names and results
in `tests/integration/test_lists/test-db/l0_b300.yml` and the corresponding CI run;
an umbrella directory entry alone does not guarantee GPU coverage. Large component
and multi-GPU checks are not lightweight L0 smoke tests. Full GSM8K evaluation is
manual-only and must not be registered in L0, nightly or long-running CI.

## File organization and limits

- [`full_model_nvfp4__sm_103__tp4/`](full_model_nvfp4__sm_103__tp4/) contains the
  engine-facing target, full-model execution, NVFP4 expert layout and loading.
- [`_tp4/`](_tp4/) holds the shared BF16 layout, loading and component helpers.
  [`_attention.py`](_attention.py) and [`dispatch_combine.py`](dispatch_combine.py)
  provide the family-level attention and expert dispatch helpers.
- [`weights.py`](full_model_nvfp4__sm_103__tp4/weights.py) validates the calibration table.
  [`beam.py`](../../../configs/beam.py) defines `BeamConfig`, and
  [`reasoning_parser.py`](../../../../llmapi/reasoning_parser.py) registers `beam_harmony_text`.
- The [TP1 components](../../../../../tests/unittest/_torch/modeling_v2/models/beam/_components/)
  live in the test tree alongside their generated-input tests.

Other GPU architectures, parallel layouts, other speculative modes,
and tool calling are not
qualified by this implementation.
