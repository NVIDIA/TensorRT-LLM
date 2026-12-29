<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Prompt Embeddings

> **Prototype.** The prompt embedding inputs may change in later releases.

`LLM.generate`, `LLM.generate_async` and `LLM.preprocess` accept precomputed input embeddings for some or all prompt positions, on the PyTorch backend. The rows replace the token embeddings at those positions; everything after the embedding layer is unchanged. Use this to feed embeddings produced outside the model (for example soft prompts or a separate encoder) without writing a custom model.

If your rows come from the image or video encoder of a vision-language model that accepts attached embeddings (such as Qwen2.5-VL, Qwen3-VL or Qwen3.5), use `multi_modal_embeddings` instead (see [Precomputed image and video embeddings](#precomputed-image-and-video-embeddings)): the model then expands the placeholders and computes multimodal positions itself. Attached embeddings work with speculative decoding, which `prompt_embeds` takes only as one-model MTP-Eagle; the rows must still be in the range of the model's dtype.

| Rows you have | LLM API input | `trtllm-serve` | Speculative decoding |
|---|---|---|---|
| Output of the input embedding layer (soft prompts, a custom encoder, a whole prompt) | `prompt_embeds` | `prompt_embeds` (see [trtllm-serve](../commands/trtllm-serve/trtllm-serve.rst)) | One-model MTP-Eagle on Qwen3-Next and Qwen3.5 only |
| Output of the image or video encoder of Qwen2.5-VL, Qwen3-VL or Qwen3.5 | `multi_modal_embeddings` | `image_embeds`, `video_embeds` chat parts | Supported (checked with MTP on Qwen3.5) |

## Usage

A prompt given entirely as embeddings:

```python
import torch
from tensorrt_llm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-8B")
rows = torch.load("prompt_rows.pt")  # [num_tokens, hidden_size], fp16/bf16/fp32
out = llm.generate({"prompt_embeds": rows}, SamplingParams(max_tokens=32))
```

Embeddings for some positions of a token prompt: `prompt_embeds_mask` marks, in order, the positions that take the next row. The ids at those positions are placeholders.

```python
item_rows = torch.load("item_rows.pt")  # [num_item_rows, hidden_size], e.g. from a product encoder
prefix = llm.tokenizer.encode("Describe the product:")
suffix = llm.tokenizer.encode(" in one sentence.", add_special_tokens=False)
ids = prefix + [0] * len(item_rows) + suffix  # 0 is the placeholder id at the item positions
mask = [False] * len(prefix) + [True] * len(item_rows) + [False] * len(suffix)
out = llm.generate(
    {"prompt_token_ids": ids, "prompt_embeds": item_rows, "prompt_embeds_mask": mask},
    SamplingParams(max_tokens=32),
)
```

On Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5 and Qwen4-Exp the same keys combine with `multi_modal_data`. The mask then indexes the ids before the image or video placeholder expands, and must not select a placeholder.

## Precomputed image and video embeddings

Qwen2.5-VL, Qwen3-VL and Qwen3.5 accept attached encoder output as `multi_modal_embeddings`, one item per placeholder in prompt order (LLaVA-NeXT also accepts image embeddings, as the same items or bare tensors; Llama 4 needs further item keys, which only the LLM API can carry). The prompt keeps one image or video placeholder per item, as the chat template renders it. Each item is a dict holding the encoder rows as `mm_embeddings` plus the grid and timing the encoder saw:

```python
item = {
    "mm_embeddings": rows,              # [num_rows, width] from this checkpoint's vision encoder
    "video_grid_thw": [t, h, w],        # from the model's video processor
    "fps": 30.0,                        # Qwen3-VL / Qwen3.5: source frame rate of the indices
    "frames_indices": [0, 7, 15, ...],  # Qwen3-VL / Qwen3.5: sampled source frames
}
out = llm.generate({"prompt": prompt, "multi_modal_embeddings": {"video": [item]}}, sampling_params)
```

Images take `{"image": [{"mm_embeddings": rows, "image_grid_thw": [1, h, w]}]}`. Qwen2.5-VL video items take `second_per_grid_ts` instead of `fps` and `frames_indices`; Qwen3-VL and Qwen3.5 accept `video_timestamps` (one per temporal patch) in place of both `fps` and `frames_indices`; an item may not carry both forms. The row width is the text model's `hidden_size` for Qwen2.5-VL and Qwen3.5, and `hidden_size * (1 + len(deepstack_visual_indexes))` for Qwen3-VL, with the deepstack levels concatenated after the main embedding along the last dimension, as TensorRT-LLM's vision encoder emits them.

The rows must come from the vision encoder of the same checkpoint; only the shape is checked, not where the rows come from. With rows from TensorRT-LLM's encoder and the grid and timing of the raw-media request, the model sees the same inputs as for the raw-media request, and greedy output typically matches it; chunked prefill and KV cache reuse can still change a token where two candidates are nearly tied. Rows from another implementation of the same encoder are numerically close but not bit-identical. Attached embeddings work with `LLM.preprocess` and speculative decoding, and on Qwen2.5-VL and Qwen3-VL with chunked prefill and KV cache reuse (keyed on the rows and their metadata); Qwen3.5 keeps KV cache reuse off unless a Mamba state snapshot policy is configured. For these Qwen models, `trtllm-serve` takes the same metadata keys in `image_embeds` and `video_embeds` chat parts, with the rows sent as a base64-encoded `torch.save` tensor in `data` instead of `mm_embeddings` (see [trtllm-serve](../commands/trtllm-serve/trtllm-serve.rst)). The sections below describe `prompt_embeds` only.

## HTTP serving

Start an aggregated server for a [supported model](#supported-models) with `trtllm-serve MODEL --enable_prompt_embeds`. The server rejects embedding payloads by default. The HTTP endpoints below require aggregated serving. The disaggregated workflow in [Limitations](#limitations) applies to the Python LLM API.

Encode each tensor as a base64 string containing a `torch.save` archive. Each tensor must have shape `[num_tokens, hidden_size]` and dtype `float16`, `bfloat16`, or `float32`.

```python
import base64
import io

buffer = io.BytesIO()
torch.save(rows.contiguous().clone(), buffer)  # rows from the Python example above
payload = base64.b64encode(buffer.getvalue()).decode("ascii")
```

- **`POST /v1/completions`** takes a top-level `prompt_embeds` string or list of strings. Each string represents one complete prompt, so the `prompt` field can be omitted. If you also supply text prompts, the server processes them as separate prompts after the embedding prompts.
- **`POST /v1/chat/completions`** takes embedding rows in a message's `content` list. Use `{"type": "prompt_embeds", "prompt_embeds": {"data": payload}}` at the desired position alongside `text` parts. This requires the default text input processor and a chat template that preserves the position of each part. For models with a custom input processor, send whole-prompt embeddings to `/v1/completions`.

The server caps the total decoded archive size per request at 16 MiB by default. Set `TRTLLM_PROMPT_EMBEDS_MAX_BYTES` before startup to change that limit. `/v1/responses` rejects `prompt_embeds`.

## Supported models

A model accepts prompt embeddings when its class sets `supports_prompt_embeds = True`; the request is rejected on any other model, and the error names the reason. Opted-in models include the Llama, Mistral and Mixtral, Qwen2 to Qwen3.5 (dense, MoE and VL), Gemma3 and Gemma4 families. They also include the DeepSeek-V3, DeepSeek-V4 (without Engram), Qwen4-Exp, GLM, GPT-OSS, Nemotron and Phi-3 families. DeepSeek-V4.1 does not accept prompt embeddings in any deployment. `modeling_v2` implementations do not accept them yet. When the default `modeling_v2="auto"` routes a deployment to one, for example Qwen4-Exp on B300 or gpt-oss-120b on B200, set `modeling_v2="off"`. This works only for an architecture that also has a built-in implementation. Models that run only through `modeling_v2`, such as Nemotron Shortcut, do not accept prompt embeddings.

## Behaviour

- Rows replace the input embedding layer's output at their positions, so they must be in that layer's output space, including any scaling it applies. They are copied when the request is submitted. `LLM.generate` rejects a view larger than its backing storage, such as an `expand()` result; pass `rows.contiguous()`.
- Placeholder ids still feed repetition penalties, prompt logprobs, DeepSeek-V4 hash routing and Qwen4-Exp per-layer embeddings. A prompt given only as embeddings schedules id 0 at every position. On DeepSeek-V4 and Qwen4-Exp, such a prompt routes and hashes every row as id 0. When the rows stand for known tokens, pass those ids as placeholders. Set them in `prompt_token_ids` and select the rows with `prompt_embeds_mask`.
- KV cache blocks are reused only across identical ids and rows. With the V2 KV cache manager and no KV connector, blocks before the first row are shared with plain-token prompts; otherwise the whole request is scoped by a salt derived from the rows. KV cache events from the V2 manager report embedding positions as hexadecimal row keys in `token_ids`.
- `LLM.preprocess` copies the rows and places them on the final prompt ids; `generate_async` copies and hashes the rows of the `PreprocessedInputs` again, on its calling thread.
- Gemma4 per-layer embeddings read the token id after the embedding layer; at embedding positions they see the pad id, so the output can depend on that choice.

## Limitations

Prompt embeddings need a decoder-only generation model: the request is rejected on an encoder-decoder model and on an LLM started with `mm_encoder_only`. Speculative decoding accepts prompt embeddings only as one-model MTP-Eagle: `MTPDecodingConfig` without `use_mtp_vanilla`. The model's MTP layer must read the rows, which Qwen3-Next and Qwen3.5 do. The draft model then sees the same rows as the target. The request is rejected with `use_dynamic_tree`, `sa_config`, `use_relaxed_acceptance_for_thinking` or pipeline parallelism. It is also rejected when the drafter shares the target's KV cache. The same holds when the draft KV cache manager keys blocks by token ids while the target's keys them by rows. Every other speculative decoding mode rejects the request. The request is also rejected with attention data parallelism or context parallelism. A model that does not support prompt embeddings rejects it. Rows whose hidden size differs from the model's are rejected, and so are rows outside the range of a float16 or bfloat16 model's dtype. Positions index the submitted `prompt_token_ids`. Without multimodal data, a request whose ids input processing changes is rejected, for example with `truncate_prompt_tokens`. Pass the final ids instead. Disaggregated serving requires `kv_cache_config.use_kv_cache_manager_v2=True`. The context result's `disaggregated_params` carries the identity of the rows, so the generation-only request needs only the prompt token ids; rows it passes anyway must match. With `schedule_style` `generation_first` the generation request arrives before any context result, so it must carry the same rows as the context request, in the same dtype and with the same `prompt_embeds_mask`, or neither carries any. The context worker compares the two before writing any KV cache; when they differ, both requests fail, the generation request with `Error in kv cache transfer for generation requests`, and the context worker logs which side carries prompt embeddings. Such a request asks for a single sequence (`n=1`, no `best_of` or beam search). With one-model MTP-Eagle, it cannot ask for logprobs. One-model speculative decoding does not hand the first token's logprob to a `generation_first` request. CSA2 remote-tail replay (DeepSeek-V4.1 disaggregated serving) does not take prompt embeddings. `LLM.encode` does not accept prompt embeddings.
