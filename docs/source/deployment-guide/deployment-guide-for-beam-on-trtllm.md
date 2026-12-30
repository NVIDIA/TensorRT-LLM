<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment Guide for Beam on TensorRT LLM

This guide serves the complete 52-layer Beam model with NVFP4 weights through the standard
`trtllm-serve` command, using TensorRT LLM's ModelingV2 implementation. Use one node with
four GB300 GPUs for aggregated serving or the Python `LLM` API. For
[disaggregated serving](#disaggregated-serving), use one four-GPU node for
prefill and another for decode.

The recipe uses DFlash2 speculative decoding. It stores the target's KV in FP8 with
unit scales by default and the drafter's KV in BF16. The server provides streaming and
non-streaming text chat completions through the native OpenAI-compatible server.

The eager aggregated recipe provides a baseline. The `-go.yaml` recipe enables grouped GPU expert dispatch,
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
  the checkout containing this guide. An older release image may not contain this target.
- **Two checkpoints** must be readable by every rank of every worker.

  | Placeholder | Input |
  |---|---|
  | `<TARGET_CHECKPOINT>` | [reflection/Beam-1.0-501B-A23B-NVFP4](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4/tree/80a30d8345244752aef49aa9ad66c9f6df1e2dea). Download the full snapshot, including all indexed weight shards, quantization metadata, tokenizer and chat template. |
  | `<DRAFTER_CHECKPOINT>` | [reflection/Beam-1.0-501B-A23B-DFlash2](https://huggingface.co/reflection/Beam-1.0-501B-A23B-DFlash2/tree/163b276be744c8ce2b8385ea85de54edb3088211). Download its `config.json` and `model.safetensors`. |

  Point the recipe at the local directories for these revisions. The server reads the weights directly.
  In the shell, set `TARGET_CHECKPOINT` to the local target directory:

  ```bash
  TARGET_CHECKPOINT="/path/to/beam-target"
  ```

  For the target weights, the loader reads `hf_quant_config.json` when present,
  otherwise `quantization_config` in `config.json`. It requires ModelOpt NVFP4
  with group size 16. Exclude all non-expert linear layers and leave all expert
  projections quantized. A checkpoint that declares KV-cache quantization is
  refused.

  For the [eager BF16 KV baseline](../../../examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml) on four GB300 GPUs, run
  `trtllm-serve "$TARGET_CHECKPOINT" --config examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml`
  from the repository root. The recipe sets `max_batch_size: 1` and leaves `kv_cache_config.max_tokens` unset.

The FP8 target uses a scale of `1.0` for keys and values in all 52 layers by default.
Run the following commands from the repository root on each worker.

## Deployment configuration

| Setting | Configuration |
|---|---|
| Model | All 52 layers, with checkpoint-defined sliding-window and full attention |
| Parallelism | Attention TP4, MoE TP4/EP1, PP1 per worker; attention data parallelism disabled |
| Precision | Packed NVFP4 experts with native W4A4 GEMMs; BF16 excluded modules and activations; FP32 router |
| Speculative decoding | DFlash2 drafter (`decoding_type: DFlash`), seven proposals per step (eight verification rows), TRTLLM draft attention, strict greedy verification |
| KV cache | One `KVCacheManagerV2` holds 52 FP8 E4M3 target layers and five BF16 draft layers. Only full blocks can be reused. |
| Attention backend | TRTLLM |
| Execution | Eager or native decode CUDA graphs with overlap. Chunked prefill is enabled. |
| Server | Native OpenAI-compatible server, one frontend, text-only |

Download the DFlash2 recipe for your deployment from `examples/configs/curated/`.

| Recipe | Role |
|---|---|
| [`beam-nvfp4-dflash2-fp8kv-aggregated.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated.yaml) | Aggregated server |
| [`beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml) | Aggregated server with decode graphs and overlap |
| [`beam-nvfp4-dflash2-fp8kv-disagg-ctx.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-disagg-ctx.yaml) | Disaggregated context worker for prefill |
| [`beam-nvfp4-dflash2-fp8kv-disagg-gen.yaml`](../../../examples/configs/curated/beam-nvfp4-dflash2-fp8kv-disagg-gen.yaml) | Disaggregated generation worker for decode |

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

FP8 is opt-in for the target. The drafter always uses BF16 KV. Without `kv_cache_config.dtype: fp8` the target keeps its
default BF16 KV cache, which takes no scale table.

For custom FP8 calibration, add the following top-level setting to the serving YAML.
Use an absolute path readable by every worker. The YAML value takes precedence over
the environment of the process that starts the server.

```yaml
env_overrides:
  TRTLLM_MODELING_V2_KV_CACHE_SCALES: /absolute/path/to/kv_cache_scales.json
```

The JSON equivalent of the default is `{"target": {"layers": 52, "scale": 1.0}}`.
For per-layer calibration, replace `scale` with a `scales` map keyed by strings
`"0"` through `"51"`. A missing or invalid file stops startup.

### Guided decoding and logits post-processing

To enable [guided decoding](../features/guided-decoding.md), add this top-level
setting to the aggregated recipe. For disaggregated serving, add it to both
worker recipes before you generate the private configurations.

```yaml
guided_decoding_backend: xgrammar
```

Set `response_format` on the chat request to specify a JSON schema, regular
expression or grammar. With `beam_harmony_text`, the constraint starts at the
final answer. Allow enough output tokens for both reasoning and the answer.
XGrammar works with or without DFlash2. Leave it disabled when you do not
need structured output. Enabling it can reduce throughput even for requests
without constraints.

For a custom [logits post-processor](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/llm_logits_processor.py),
use the aggregated Python `LLM` API without speculative decoding.
Omit `speculative_config` when you construct `LLM`. Pass the callback to
`SamplingParams(logits_processor=...)` for each request that needs it.
DFlash2 rejects custom callbacks. Disaggregated serving does not support them.

### Environment settings

Export these in the shell that starts each `trtllm-serve` worker. The MPI session forwards
`TRTLLM*` variables to every rank of the worker.

| Variable | Value | Purpose |
|---|---|---|
| `TRTLLM_SKIP_KV_CACHE_ESTIMATION` | Leave unset for both serving modes | Setting this to `1` skips the startup profiling pass used to estimate KV capacity. |
| `TRTLLM_MODELING_V2_KV_CACHE_SCALES` | Absolute JSON path (optional) | Supplies custom FP8 target scales. All ranks must agree at load time. |
| `TLLM_LOG_LEVEL` | `info` (optional) | Shows the rank logs used in [Verify the deployment](#verify-the-deployment). |

### Capacity and batching

Both aggregated DFlash2 recipes use the following limits. The [disaggregated workers](#disaggregated-serving) use smaller limits.

| Limit | Recipe value | Basis |
|---|---|---|
| Concurrent requests per engine step (`max_batch_size`) | 64 | In aggregated serving, 64 concurrent GSM8K requests were answered (64/64, finish reason `stop`). |
| Prompt plus generated tokens per request (`max_seq_len`) | 1,048,576 | The target and drafter have the same context limit. Leave room for the reply. |
| New token rows per engine step (`max_num_tokens`) | 8,192 | The target's maximum per model call. |
| KV-cache sizing limit (`kv_cache_config.max_tokens`) | 4,456,448 | The worker uses this limit to size the shared KV cache. Full-length concurrency depends on the capacity of each attention pool. |

- `kv_cache_config.max_tokens` caps the shared cache across requests. Setting it leaves the
  startup profiling pass enabled unless the skip flag is set.
- `max_seq_len` bounds the prompt plus all generated tokens, including reasoning tokens. A
  configured capacity is not a claim of evaluated accuracy at that length.
- Chunked prefill processes long prompts in steps of at most 8,192 tokens.
- On four GB300s, the manager set a device quota of 22.48 GiB per rank for the
  52 FP8 target layers and five BF16 draft layers. The target uses nine full-attention
  layers and 43 layers with a 512-token window. The drafter uses a 4,096-token window.
  At 32 tokens per block, one full-length request needs 32,768 full-attention blocks
  before scheduler reserves. Check the pool sizes in the startup log before choosing
  concurrency. The 64-request measurement used shorter GSM8K prompts.
- The drafter is trained with a larger block than the eight verification rows of this recipe, so
  the server logs a warning recommending a larger `max_draft_len`. Seven proposals is the
  qualified setting; the target accepts no other draft length.

## Aggregated serving

### Launch the server

To enable decode CUDA graphs and overlap, use `beam-nvfp4-dflash2-fp8kv-aggregated-go.yaml`
in place of the eager recipe in the command below.

Run one `trtllm-serve` process with access to all four GPUs of the node; it starts the TP4
workers. Copy the aggregated recipe, then replace `<DRAFTER_CHECKPOINT>` in the YAML with the drafter
directory.

```bash
trtllm-serve "$TARGET_CHECKPOINT" \
  --config beam-nvfp4-dflash2-fp8kv-aggregated.yaml \
  --chat_template "$TARGET_CHECKPOINT/chat_template.jinja" \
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
    reasoning_parser="beam_harmony_text",
    tensor_parallel_size=4,
    moe_tensor_parallel_size=4,
    moe_expert_parallel_size=1,
    disable_overlap_scheduler=True,
    enable_chunked_prefill=True,
    cuda_graph_config=None,
    max_batch_size=64,
    max_seq_len=1048576,
    kv_cache_config=KvCacheConfig(
        enable_partial_reuse=False,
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

## Disaggregated serving

Use two nodes with four GB300 GPUs each. The context worker runs chunked prefill
eagerly and transfers the prompt KV to the generation worker through the Python
NIXL transceiver. The generation worker decodes with DFlash2, overlap and CUDA
graphs for batch sizes 1, 2, 4 and 8. Both recipes set `max_batch_size: 8`,
`max_seq_len: 131072` and `kv_cache_config.max_tokens: 1048576` per worker.

Use the same TensorRT LLM build, checkpoint revisions and FP8 scales on both
nodes. Follow the [disaggregated serving guide](../features/disagg-serving.md)
to configure NIXL and network connectivity. Restrict the worker endpoints to
the private network and keep the clocks synchronized.

### Prepare the worker and router configurations

Set `CTX_IP` and `GEN_IP` to the workers' private IP addresses in each shell.
On the context node, run this once from the repository root. Replace the
drafter path with one accessible on both nodes. The example creates a private
directory containing a fresh authentication key shared by all three processes.
Keep these files out of version control. Securely copy `gen.yaml` to the same
relative path on the generation node if the directory is not shared.

```bash
export CTX_IP=10.0.0.1 GEN_IP=10.0.0.2
export DRAFTER_CHECKPOINT=/path/to/beam-drafter
python - <<'PY'
import os
import secrets
from pathlib import Path

import yaml

out = Path("beam-private")
out.mkdir(mode=0o700)
key = secrets.token_hex(32)
for role in ("ctx", "gen"):
    recipe = Path(f"examples/configs/curated/beam-nvfp4-dflash2-fp8kv-disagg-{role}.yaml")
    config = yaml.safe_load(recipe.read_text())
    config["speculative_config"]["speculative_model"] = os.environ["DRAFTER_CHECKPOINT"]
    config["internal_request_auth_key"] = key
    (out / f"{role}.yaml").write_text(yaml.safe_dump(config))

router = {
    "hostname": "127.0.0.1",
    "port": 18200,
    "backend": "pytorch",
    "internal_request_auth_key": key,
    "context_servers": {"num_instances": 1, "urls": [os.environ["CTX_IP"] + ":18201"]},
    "generation_servers": {"num_instances": 1, "urls": [os.environ["GEN_IP"] + ":18202"]},
}
(out / "router.yaml").write_text(yaml.safe_dump(router))
PY
```

### Launch the workers and router

Set `TARGET_CHECKPOINT` on each node as in [Prerequisites](#prerequisites).
Both workers need `TRTLLM_DISAGG_SHARED_DRAFT_KV=1` so the transfer covers the
five draft layers along with the 52 target layers.

On the context node, start the prefill worker.

```bash
export TRTLLM_DISAGG_SHARED_DRAFT_KV=1
trtllm-serve "$TARGET_CHECKPOINT" --server_role CONTEXT \
  --config beam-private/ctx.yaml --host "$CTX_IP" --port 18201 \
  --chat_template "$TARGET_CHECKPOINT/chat_template.jinja" --served_model_name beam-nvfp4
```

On the generation node, start the decode worker.

```bash
export TRTLLM_DISAGG_SHARED_DRAFT_KV=1
trtllm-serve "$TARGET_CHECKPOINT" --server_role GENERATION \
  --config beam-private/gen.yaml --host "$GEN_IP" --port 18202 \
  --chat_template "$TARGET_CHECKPOINT/chat_template.jinja" --served_model_name beam-nvfp4
```

In a separate shell on the context node, start the router. Allow extra time
for both workers to load the checkpoints and for generation to capture graphs.

```bash
trtllm-serve disaggregated -c beam-private/router.yaml \
  --server_start_timeout 1200 --request_timeout 180
```

When `curl -f http://127.0.0.1:18200/health` succeeds, send the
[chat requests](#send-chat-requests) to port `18200` on the context node.
To shut down, stop the router first and then both workers.

## Verify the deployment

With `TLLM_LOG_LEVEL=info`, each rank of a worker logs the facts that identify this
configuration:

- `[modeling_v2] ModelingV2BeamFullModelNvfp4Sm103Tp4: 52 layers, rank <r> of 4, ... speculative decoding DFlash, KV cache FP8`
- `[modeling_v2] FP8 KV cache: {...}` with the source and all 52 target scales
- `DFlash: binding the drafter ctx cache` with five layers and `torch.bfloat16`
- `DFlash: target and draft KV layers share one KV cache manager (57 layers, disagg=False)`
  for aggregated serving. For disaggregated serving, check for `disagg=True` and
  `Using KvCacheTransceiverV2` on both workers.

Check for `source` set to `default` and 52 unit scales, or the same file digest on every rank for a custom table.

## Accuracy and limitations

The full 1,319-question GSM8K evaluation used BF16 KV without speculative decoding.
That run set `max_batch_size: 128` and `kv_cache_config.max_tokens: 1048576`.
The [first-100 regression](#first-100-gsm8k-regression) evaluates DFlash2 with FP8 target KV and BF16 draft KV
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
Set these shell variables to the staged dataset directory and your desired output directory:

```bash
DATASET_DIR="/path/to/gsm8k"
RESULTS_DIR="/path/to/results"
```

For a running server, install `lm_eval[api]==0.4.10`, `requests` and `pyarrow` on the client.
Endpoint mode leaves the server running.

```bash
python examples/llm-api/eval_gsm8k.py \
  --endpoint http://127.0.0.1:8000 --served-model-name beam-nvfp4 \
  --chat-template-kwargs '{"reasoning_effort":128}' \
  --dataset-dir "$DATASET_DIR" --num-questions 100 --output-dir "$RESULTS_DIR"
```

With a server that the evaluator launches, owns and stops (managed mode; the aggregated recipe
with `<DRAFTER_CHECKPOINT>` replaced). The command sets the same skip flag as the GSM8K qualification run:

```bash
python examples/llm-api/eval_gsm8k.py \
  --model "$TARGET_CHECKPOINT" --config beam-nvfp4-dflash2-fp8kv-aggregated.yaml \
  --chat-template "$TARGET_CHECKPOINT/chat_template.jinja" \
  --server-env TRTLLM_SKIP_KV_CACHE_ESTIMATION=1 \
  --monitor-gpus 0,1,2,3 \
  --chat-template-kwargs '{"reasoning_effort":128}' \
  --dataset-dir "$DATASET_DIR" --num-questions 100 --output-dir "$RESULTS_DIR"
```

The evaluator records each question attempt in `results.jsonl` and summarizes the run in
`summary.json`. To resume with unchanged settings, reuse the output directory.

Use a fresh output directory if you change the FP8 scales, even at the same path.
Managed mode checks the SHA-256 digest of any custom scale file.
It also requires a fresh directory for older calibrated runs that lack this digest.
Endpoint mode cannot detect changes to the server's calibration.

## First-100 GSM8K regression

The QA/LR functional test runs the graph-enabled recipe on one node with four GB300 GPUs.
It evaluates the first 100 GSM8K questions with a 45-minute timeout.
The test requires **at least 95 correct answers** and a mean DFlash acceptance length
of **at least 4.75** tokens per verification step across those same replies.

The test counts a completed reply with an empty final answer or no parseable number as incorrect.
Missing replies, execution errors, timeouts and truncated replies fail the test.
A reply that stops normally after one token can omit speculative decoding counters.
It still counts toward accuracy. The acceptance check requires valid counters for all other
replies and at least one measured verification step overall.

The manual commands above report accuracy. Only the QA test checks both thresholds.

Both runs used the Beam Python sources with the TensorRT LLM
`1.4.0rc8` native wheel on four GB300 GPUs.

| DFlash2 recipe with FP8 target KV and BF16 draft KV | Correct answers | Mean acceptance length |
|---|---:|---:|
| Eager | 98/100 | 5.082 |
| Decode CUDA graphs and overlap | 98/100 | 5.083 |

The first-100 test runs outside L0. Full GSM8K evaluation is manual only.

See the [nightly staging layout and environment overrides](https://github.com/NVIDIA/TensorRT-LLM/blob/main/examples/llm-api/gsm8k_eval/README.md#optimized-aggregated-recipe-test).
Nightly uses unit scales unless QA sets `TRTLLM_TEST_KV_SCALES_RELATIVE_PATH`.
On a four-GB300 worker, the selected QA test uses the staged checkpoints by default and
fails if required assets are missing. Set `TRTLLM_RUN_NVFP4_SERVING_GSM8K100=0` to skip it explicitly.
