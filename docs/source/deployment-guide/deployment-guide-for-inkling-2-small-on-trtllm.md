<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Deployment Guide for Inkling-2-Small on TensorRT LLM - Blackwell

## Introduction

This deployment guide provides step-by-step instructions for running Thinking Machines' Inkling-2-Small model with TensorRT LLM on NVIDIA GB300 GPUs. It covers the validated deployment on one 4-GPU GB300 tray: preparing the configuration, launching the server, and checking reasoning and tool-call output.

Inkling-2-Small is a sparse Mixture-of-Experts (MoE) model with about 594B total and 17B active parameters. Its text decoder has 48 layers with hidden size 4,608. Forty sliding-window layers attend the last 1,024 tokens, and eight global layers (5, 11, ..., 47) attend the whole prefix. Attention has 48 query and 8 KV heads of dimension 128 and no rotary embeddings: position enters through a learned relative bias over distances below 1,024, and each token and head also has a sink logit and an output gate. Short causal convolutions run on the keys, the values and each sublayer's output, and every six layers the residual stream closes a block that later layers mix back in. Each MoE layer routes every token to 8 of 384 experts. The released checkpoint stores the experts of layers 0-39 in NVFP4, with per-token NVFP4 activations, and those of layers 40-47 in MXFP8; the rest of the model is BF16. The checkpoint also carries a vision tower and a DSpark draft model, which this deployment does not use.

TensorRT LLM runs the model (`model_type: inkling2`, architecture `Inkling2ForConditionalGeneration`) as a Modeling V2 target, `inkling_2_small_nvfp4__sm_103__tep4`: attention tensor-parallel and the experts expert-parallel across four GB300 GPUs, with a BF16 KV cache.

## Prerequisites

* GPU: 4x NVIDIA GB300 GPUs (`SM103`) on one node. This guide was validated on a GB300 NVL tray. TensorRT LLM also builds the model on B300, the other `SM103` GPU, which was not validated.
* OS: Linux
* Drivers: CUDA Driver 580 or later
* Container runtime with NVIDIA GPU support
* About 400 GB of disk or shared-filesystem space for the checkpoint

## Models

* [`thinkingmachines/Inkling-2-Small`](https://huggingface.co/thinkingmachines/Inkling-2-Small) (Apache-2.0, 393.5 GB). The checkpoint ships pre-quantized; no quantization step is needed.

The examples below serve the model by its Hub id. Replace it with a local checkpoint directory if you have downloaded one.

## Feature Support Notes

* **The validated deployment is attention TP4 with MoE EP4 on one GB300 tray** (`tensor_parallel_size: 4`, `moe_expert_parallel_size: 4`), with text and image input and a BF16 KV cache, on the default KV cache manager (v2). Decode steps run under CUDA graphs, and every step runs under the overlap scheduler. Steps that compute prompt tokens run eagerly. The exception is a final one-token context (a one-token prompt or last chunk), which runs as a decode row.
* **TensorRT LLM builds the model only for that deployment.** Unless the configuration sets them, the model turns KV cache block reuse off and sets `max_seq_len` to 262,144. So the deployment needs no setting beyond its parallelism. The model refuses a `max_seq_len` above 262,144, and these changes to the defaults:
  * in `kv_cache_config`: `use_kv_cache_manager_v2: false`, a `dtype` other than `auto` (`bfloat16` included; the KV cache is BF16 already), `enable_swa_scratch_reuse: true`, a `max_attention_window` other than the model's windows, `enable_kv_pool_rebalance: true`, and a `pool_ratio`;
  * an attention backend other than `TRTLLM`, beam search (`max_beam_width` above 1), LoRA, `torch_compile_config`, prefill CUDA graphs (`prefill_cuda_graph_backend`), a KV cache connector (`kv_connector_config`), routed experts in the output (`enable_return_routed_experts`), sparse attention (`sparse_attention_config`), a vision-encoder-only engine (`mm_encoder_only`), the `multimodal_config` options `encoder_data_parallel_size`, `encoder_cuda_graph`, `encoder_attention_backend`, `vision_gpu_normalize`, `encoder_side_stream_max_ahead` and `video_pruning_rate`, the encoder limits `encoder_max_batch_size` and `encoder_max_num_tokens`, speculative decoding, disaggregated serving through a cache transceiver other than the Python NIXL one, KV cache block reuse (`enable_block_reuse: true`) in a server with a cache transceiver, and pipeline, context or attention-data parallelism.

  Any other deployment fails at startup; see [Troubleshooting Tips](#troubleshooting-tips) for how to read the reason.
* **Not supported yet:** beam search, speculative decoding (DSpark), GPUs other than `SM103`, and the MXFP8 variant of the checkpoint.
* **KV cache block reuse is supported**, off unless the configuration turns it on; see [`kv_cache_config`](#kv_cache_config).
* **Chunked prefill is supported.** With `enable_chunked_prefill: true`, as in the configuration below, a prompt longer than `max_num_tokens` is computed over several steps.
* **Reasoning and tool calling are supported** with the `inkling` reasoning and tool parsers.
* **Image input is supported**, one or more images per request; see [Image Input](#image-input). Each image costs one prompt token per 40x40-pixel tile, since images are never resized.
* **Disaggregated serving is supported** with the Python cache transceiver over NIXL, the context and generation servers each on a GB300 tray at TP4/EP4; see [Disaggregated Serving](#disaggregated-serving).
* **Performance:** decode steps run under CUDA graphs with the overlap scheduler; the attention and MoE kernels are functional, not yet tuned.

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
* See the <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tensorrt-llm/containers/release/tags> for all the available containers. The containers published in the main branch weekly have `rcN` suffix, while the monthly release with QA tests has no `rcN` suffix. Use a release that includes Inkling 2 support; the `rc` releases have the latest model and feature support.

If you want to use latest main branch, you can choose to build from source to install TensorRT LLM, the steps refer to [https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html](https://nvidia.github.io/TensorRT-LLM/latest/installation/build-from-source.html)

> **All commands below should be run inside the Docker container.**

### Configuration

The model needs no configuration file: `trtllm-serve thinkingmachines/Inkling-2-Small --tp_size 4 --ep_size 4` serves it with the defaults. These run every step under the overlap scheduler. They capture decode steps of 1 to 32, 64 and 128 requests in CUDA graphs, without padding, so a decode step of another batch size runs eagerly. Chunked prefill is off, so a prompt longer than the default `max_num_tokens` of 8192 is rejected.

Create a YAML configuration file with the settings we validated. They pad every decode step up to a captured batch size, chunk long prompts and size the server:

```shell
EXTRA_LLM_API_FILE=/path/to/inkling2.yaml

cat << EOF > ${EXTRA_LLM_API_FILE}
tensor_parallel_size: 4
moe_expert_parallel_size: 4
max_seq_len: 32768
max_num_tokens: 8192
max_batch_size: 64
cuda_graph_config:
  batch_sizes: [1, 2, 4, 8, 16, 32, 64]
  enable_padding: true
enable_chunked_prefill: true
EOF
```

### Launch the TensorRT LLM Server

Inkling-2-Small at TP4/EP4 fits on a single 4-GPU node, so `trtllm-serve` can be launched directly:

```bash
trtllm-serve thinkingmachines/Inkling-2-Small \
    --host 0.0.0.0 --port 8000 \
    --config ${EXTRA_LLM_API_FILE} \
    --reasoning_parser inkling \
    --tool_parser inkling
```

The `--reasoning_parser` and `--tool_parser` flags return the model's reasoning in `reasoning_content` and its tool calls in `tool_calls` on `/v1/chat/completions`. `auto` also selects `inkling` for both when the model argument is a local checkpoint directory, because the resolution reads the checkpoint's `config.json`; when serving by Hub id, pass `inkling` explicitly.

Each GPU reads only its own experts' weights from the checkpoint; in our runs the server was ready about 3.5 minutes after launch. During startup the log names the Modeling V2 target being built:

```text
[TRT-LLM] [W] [_torch][RANK 0] modeling_v2: building tensorrt_llm._torch.modeling_v2.models.inkling2.inkling_2_small_nvfp4__sm_103__tep4.modeling.ModelingV2Inkling2SmallNvfp4Sm103Tep4 on all 4 rank(s)
```

The server is ready when the log shows:

```text
INFO:     Application startup complete.
```

### Disaggregated Serving

The context (prefill) and generation (decode) phases can run on two GB300 trays, each a TP4/EP4 server of its own, behind the disaggregated router. The context server hands each request over to the generation server with its KV cache and the windows of its short convolutions, which the Python cache transceiver moves over NIXL; give both servers the same `cache_transceiver_config`. On the context tray:

```shell
cat << EOF > ctx.yaml
tensor_parallel_size: 4
moe_expert_parallel_size: 4
max_seq_len: 32768
max_num_tokens: 8192
max_batch_size: 64
cuda_graph_config: null
disable_overlap_scheduler: true
enable_chunked_prefill: true
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
EOF
trtllm-serve thinkingmachines/Inkling-2-Small --host 0.0.0.0 --port 8001 --config ctx.yaml \
    --reasoning_parser inkling --tool_parser inkling
```

On the generation tray, the [configuration above](#configuration) with the same transceiver:

```shell
cp ${EXTRA_LLM_API_FILE} gen.yaml
cat << EOF >> gen.yaml
cache_transceiver_config:
  backend: NIXL
  transceiver_runtime: PYTHON
EOF
trtllm-serve thinkingmachines/Inkling-2-Small --host 0.0.0.0 --port 8002 --config gen.yaml \
    --reasoning_parser inkling --tool_parser inkling
```

Then the router, on either tray, with the two servers' addresses:

```shell
cat << EOF > router.yaml
hostname: 0.0.0.0
port: 8000
backend: pytorch
context_servers:
  num_instances: 1
  urls:
    - "<context tray>:8001"
generation_servers:
  num_instances: 1
  urls:
    - "<generation tray>:8002"
EOF
trtllm-serve disaggregated -c router.yaml --request_timeout 7200
```

Clients send their requests to the router (port 8000) as to a single server. The router gives up on a request after `--request_timeout` seconds (180 by default), and a request that reasons for thousands of tokens can take longer, so the command above raises it. See [Disaggregated Serving](../features/disagg-serving.md) for the transceiver's other settings.

Image requests go through the router as they go to a single server. KV cache block reuse is not available in disaggregated serving: leave `enable_block_reuse` unset or off in both servers.

### Key YAML Options

These options are set within the YAML file passed to `trtllm-serve` via the `--config` argument; see the [`TorchLlmArgs` class](https://nvidia.github.io/TensorRT-LLM/llm-api/reference.html#tensorrt_llm.llmapi.TorchLlmArgs) for the full reference.

#### `tensor_parallel_size` / `moe_expert_parallel_size`

Both must be 4. Each GPU runs 12 query and 2 KV heads of every attention layer and 96 of the 384 experts of every MoE layer.

#### `max_batch_size`

`max_batch_size` bounds the requests in one step. Set it to your expected concurrency; the YAML file sets 64. Every request that holds a KV cache keeps the windows of its short convolutions, about 2.7 MiB per GPU. Under the overlap scheduler, a request that completes keeps its KV cache while the request that replaces it starts. The KV cache thus keeps room for 2 × `max_batch_size` + 1 sets of windows, and more with GEN preemption. With `disable_overlap_scheduler: true`, it keeps `max_batch_size` + 1 sets. Each server of a disaggregated deployment keeps 2 × `max_batch_size` + 1 sets with either setting. At the default `max_batch_size` of 2048 with the overlap scheduler, the windows take about 10.7 GiB per GPU from the KV cache.

#### `max_seq_len` / `max_num_tokens`

`max_seq_len` bounds the prompt plus the generated tokens, including reasoning: at most 262,144, which is also the default. `max_num_tokens` bounds the tokens of one forward step. With `enable_chunked_prefill: true` a longer prompt is computed in chunks of at most that many tokens; without it, `max_num_tokens` must cover the longest prompt, and a longer one is rejected with `The prompt length (...) should not exceed max_num_tokens (...)`.

#### `cuda_graph_config` / `enable_chunked_prefill`

`cuda_graph_config` captures decode steps of the listed batch sizes in CUDA graphs. With `enable_padding: true`, a decode step of another batch size is padded up to the next listed one; without it, that step runs eagerly. Steps that compute prompt tokens run eagerly too, except a final one-token context, which runs as a decode row. The overlap scheduler (on by default) prepares each step while the previous one runs. `enable_chunked_prefill` lets a prompt exceed `max_num_tokens`. All three are optional: `cuda_graph_config: null`, `disable_overlap_scheduler: true` and `enable_chunked_prefill: false` give the eager baseline.

#### `kv_cache_config`

Besides its KV cache, each request carries the windows of its short convolutions, which the KV cache keeps for reuse only at snapshot points of the prompt. Block reuse stays off, the model's default, unless the configuration turns it on. To reuse a whole earlier prompt, as the next turn of a conversation does, save the windows at the end of every prompt:

```yaml
kv_cache_config:
  enable_block_reuse: true
  mamba_state_config:
    additional_snapshot_offsets_from_end: [0]
```

A later request reuses a cached prefix up to the last snapshot point it shares; without snapshot points, block reuse finds little to reuse. A prefix with images is reused only by a request that sends the same images. `mamba_state_config.periodic_snapshot_interval` (in tokens) also saves the windows along the prompt, for requests that share a long prefix but not a whole prompt. Each snapshot takes memory from the KV cache. Lower `free_gpu_memory_fraction` (default 0.9) if other processes share the GPUs.

### LLM API

The same deployment through the Python LLM API:

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig


def main():
    llm = LLM(
        "thinkingmachines/Inkling-2-Small",
        tensor_parallel_size=4,
        moe_expert_parallel_size=4,
        max_seq_len=32768,
        max_num_tokens=8192,
        max_batch_size=64,
        cuda_graph_config=CudaGraphConfig(batch_sizes=[1, 2, 4, 8, 16, 32, 64], enable_padding=True),
        enable_chunked_prefill=True,
    )
    for output in llm.generate(["The capital of France is"], SamplingParams(max_tokens=16)):
        print(output.outputs[0].text)


if __name__ == "__main__":
    main()
```

## Testing API Endpoint

### Health Check

```shell
curl -s -o /dev/null -w "Status: %{http_code}\n" "http://localhost:8000/health"
```

When the `Status: 200` code is returned, the server is ready for queries.

### Basic Test

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "thinkingmachines/Inkling-2-Small",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
    "max_tokens": 3072
}' -w "\n"
```

The answer is in `choices[0].message.content` and the model's reasoning in `choices[0].message.reasoning_content`. A response from our validation run, abridged:

```json
{
  "object": "chat.completion",
  "model": "thinkingmachines/Inkling-2-Small",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris.",
        "reasoning_content": "The user asks a simple factual question and wants one sentence. Need answer exactly one sentence. Capital of France is Paris. ...",
        "tool_calls": []
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 27, "completion_tokens": 66, "total_tokens": 93}
}
```

With `"stream": true`, the reasoning arrives first, in `delta.reasoning_content`, followed by the answer in `delta.content`.

### Reasoning Effort

The chat template inserts a thinking-effort level into every conversation. It takes `reasoning_effort` as a number from 0 to 0.99 or as a name: `none` (0), `minimal` (0.1), `low` (0.2), `medium` (0.7), `high` (0.9), `xhigh` or `max` (0.99). The default is 0.9. Reasoning tokens count toward `max_tokens`, so at a high effort a small `max_tokens` can be spent on reasoning and leave `content` empty, with `finish_reason` `length`.

Pass a name in the request-level `reasoning_effort` field, as OpenAI-compatible clients do:

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "thinkingmachines/Inkling-2-Small",
    "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
    "max_tokens": 1024,
    "reasoning_effort": "none"
}' -w "\n"
```

At `none`, the model answers without reasoning, and `reasoning_content` is empty. The field takes the names above; for a number, pass `"chat_template_kwargs": {"reasoning_effort": 0.5}` instead, which wins over the field when both are set. On the Responses API, `reasoning.effort` takes the same names, except `none`: there it only turns off a `thinking` flag this template does not read. To turn reasoning off on that API, pass `"chat_template_kwargs": {"reasoning_effort": "none"}`, or use `minimal` for the least reasoning.

A thinking budget is not supported: a request that sets `thinking_token_budget`, or an Anthropic Messages request with `thinking.budget_tokens`, is rejected, because a tool call can follow the thought where a budget expects the answer. Anthropic clients send `thinking` as `adaptive` or `disabled`, or set the effort in `output_config`. `disabled` selects effort `none`, also when `output_config` sets an effort.

Structured output needs `guided_decoding_backend: xgrammar` in the YAML file and is untested with this model (the feature matrix lists guided decoding as untested). Without it, a `response_format`, a Responses `text.format` or an Anthropic `output_config.format` is accepted but not enforced. With it, such a constraint (other than a structural tag) applies to the answer, which follows a thinking block, so the request opens with one even at reasoning effort `none`.

### Tool Calling Test

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "thinkingmachines/Inkling-2-Small",
    "messages": [{"role": "user", "content": "What'\''s the weather in Paris right now?"}],
    "max_tokens": 3072,
    "tools": [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, for example Paris"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                },
                "required": ["city"]
            }
        }
    }]
}' -w "\n"
```

The tool call is returned in `choices[0].message.tool_calls`, with `finish_reason` `tool_calls`. From our validation run, abridged:

```json
"message": {
  "role": "assistant",
  "content": "",
  "reasoning_content": "The user asks current weather in Paris. ...",
  "tool_calls": [
    {
      "id": "chatcmpl-tool-9892aae685384e13b6063a707c4f7e7d",
      "type": "function",
      "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"unit\": \"celsius\"}"}
    }
  ]
},
"finish_reason": "tool_calls"
```

Streaming returns the call in `delta.tool_calls`. To continue, append the assistant message with its `tool_calls` as returned, and the result as a `tool` message with the call's `tool_call_id`, then send the conversation again with the same `tools`:

```json
{"role": "tool", "tool_call_id": "chatcmpl-tool-9892aae685384e13b6063a707c4f7e7d",
 "content": "{\"city\": \"Paris\", \"temperature\": 18, \"unit\": \"celsius\", \"condition\": \"sunny\"}"}
```

The model then answers from the result; in our run: `Paris is currently sunny and 18°C.`

Without `tools` in the request, Chat Completions does not run the tool parser. If the model writes a tool invocation anyway, `content` returns each complete one with its framing (`<|message_model|>`, `<|content_invoke_tool_json|>` and `<|end_message|>` around the JSON payload). Send `tools` to get the calls in `tool_calls`; the Responses API removes the framing either way.

### Image Input

Send images as `image_url` content parts, as URLs or base64 data URLs; the chat template places each one where it appears in the message. A request may carry several images.

```shell
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
    "model": "thinkingmachines/Inkling-2-Small",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"}},
        {"type": "text", "text": "What animal is in this image?"}
    ]}],
    "max_tokens": 1024,
    "chat_template_kwargs": {"reasoning_effort": "none"}
}' -w "\n"
```

The image is not resized: it is padded to whole tiles of 40x40 pixels, and each tile becomes one prompt token, so a 1920x1080 image costs 1,296 tokens and a 4K image about 5,200. Budget `max_seq_len` for them, and downscale large images on the client when the detail is not needed. An image's side is at most 4,096 pixels, the top of the range the model card gives for a side. The server refuses a larger image, so downscale it on the client. The vision tower runs on every GPU of the tray, in BF16; it takes about 0.6 GiB of each GPU's memory. A deployment that never receives images can set `disable_mm_encoder: true` in the YAML file to skip it, and then refuses requests with images.

The server pastes an image with transparency (for example a PNG with an alpha channel) onto a white background before the model reads it. The LLM API does not: it composites a PIL image that has an alpha channel onto a gray checkerboard, as the model's transformers processor does. Remove the transparency on the client if both paths must read the same pixels.

Through the LLM API, put one `<|unused_200054|>` placeholder in the prompt per image, in the order of `multi_modal_data["image"]`, or render the prompt with the chat template, which writes the placeholders itself. With the `llm` of the [LLM API](#llm-api) example:

```python
from PIL import Image

from tensorrt_llm import SamplingParams

prompt = llm.tokenizer.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}],
    tokenize=False,
    add_generation_prompt=True,
    reasoning_effort="none",
)
output = llm.generate(
    {"prompt": prompt, "multi_modal_data": {"image": [Image.open("photo.jpg")]}},
    SamplingParams(max_tokens=256),
)
```

## Accuracy

Measured on one GB300 tray with this target (TP4/EP4, eager), against the model's SGLang implementation (`lmsysorg/sglang:dev-inkling-2-small`, TP4/EP4) with the same client:

| | SGLang | TensorRT LLM |
|---|---|---|
| GSM8K, InferenceX protocol (chat template, strict-match) | 97.50 ± 0.43 | 97.73 ± 0.41 |
| GSM8K, 8-shot raw completions (strict-match) | 93.71 ± 0.67 | 92.95 ± 0.71 |
| Long-context retrieval, 5 prompts of 2K to 17.8K tokens | 5/5 | 5/5 |

The InferenceX protocol sends each problem through the chat template at the default reasoning effort, with a budget of 12,288 tokens.

GSM8K under the InferenceX protocol scores 97.80 through the LLM API with decode CUDA graphs, the overlap scheduler and chunked prefill. That run uses the [configuration](#configuration) above with 512-token steps, so every prompt is chunked.

## Troubleshooting Tips

* **Startup fails with `'Inkling2ForConditionalGeneration' has no built-in fallback, and no modeling_v2 target matches this deployment`:** the deployment differs from the validated one, so the Modeling V2 target declined it, and TensorRT LLM has no other implementation of this model. The rest of the message names the unmet conditions; with `attn_backend: FLASHINFER`, for example:

  ```text
  the inkling2 target is Inkling-2-Small on sm_103 (validated on GB300) with attention TP4 and MoE EP4; this deployment lacks: the TRTLLM attention backend (attn_backend TRTLLM) (...)
  ```

  With `modeling_v2: require` in the YAML file, the error reads `modeling_v2='require', but no target fits 'Inkling2ForConditionalGeneration': ...`, with the same conditions.
* **A request fails with `The prompt length (...) should not exceed max_num_tokens (...)`:** set `enable_chunked_prefill: true`, or raise `max_num_tokens`.
* **`content` is empty and `finish_reason` is `length`:** the reasoning used up `max_tokens`. Raise `max_tokens` or lower the reasoning effort.
* **A request with images fails with `the prompt holds N image placeholders (<|unused_200054|>) for M images`:** through the LLM API, the prompt needs one placeholder per image in `multi_modal_data`; the chat template writes them for chat requests.
* **A request with images fails with `are an image as [H, W, C] and as [C, H, W]`:** through the LLM API, uint8 pixels of that shape can be read in two layouts. Send the image as a PIL image.
* **A request with images fails with `an image's side is at most 4096 pixels`:** downscale the image on the client until neither side is over 4,096 pixels.
* **A request with images fails with `This worker runs no multimodal encoder (disable_mm_encoder=True)`:** the server runs with `disable_mm_encoder: true`, so the model has no vision tower.
* **Tool calls or reasoning content not parsed:** pass `--tool_parser inkling` and `--reasoning_parser inkling` on the `trtllm-serve` command line; `auto` resolves to `inkling` only for a local checkpoint directory.
* **CUDA out-of-memory errors:** reduce `kv_cache_config.free_gpu_memory_fraction`, `max_batch_size`, or `max_seq_len`, or capture fewer `cuda_graph_config.batch_sizes`.
