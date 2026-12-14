<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Decision APIs

An aggregated generation service and an embedding service serving a checkpoint with a decision head answer yes/no, choice and score questions about shared text. Each instance serves one loaded model, and both endpoints return its ID. A generation service offers the endpoints when it has a Hugging Face tokenizer with an answer-position chat template that renders plain-text user and assistant turns and is not configured with disaggregated context/generation roles, encoder-decoder models, passthrough input-processor-rendered models (such as VILA/NVILA), Harmony or channel-framed models (such as gpt-oss and Muse Spark), reasoning-only or default-reasoning chat templates (such as Nemotron-Nano-9B-v2 and Nemotron-Nano-12B-v2), one-model speculative decoding (including `AUTO`), `num_postprocess_workers > 0`, or `max_beam_width > 1`. Providing a `--chat_template` that renders plain-text user and assistant turns restores the endpoints for checkpoints whose bundled template requires structured content parts. Models that emit an escaped control marker as their top next token at the answer position (for example, reasoning openers such as `<think>` on Phi-4-reasoning-plus or non-special `<seed:think>` on Seed-OSS) keep both endpoints mounted and fail requests with HTTP 500 (`x-should-retry: false`, which suppresses automatic retries in the OpenAI Python SDK; configure `RetryPolicy(max_retries=0)` in the TypeSafe Python SDK to avoid retrying 500s) naming the token; BOS/EOS/PAD/UNK and model/generation EOS tokens are excluded, and plain-text reasoning openers are not detected. An embedding service offers the endpoints only for a checkpoint with a decision head.

TypeSafe System One accepts text, a JSON object or an array as the shared state and returns answers keyed by question ID. OpenAI Decisions accepts text or a sequence of user messages with text content and returns answers in the order of the questions.

| Question | TypeSafe System One | OpenAI Decisions | Answer fields |
| --- | --- | --- | --- |
| Yes/no | `noul` | `predicate` | `noul` is the probability of yes in System One. `probability` is the probability of true in Decisions. |
| Choice | `choice` | `choice` | Winning `choice`, per-candidate `probabilities` and `confidence` |
| Score | `score` (1–10 levels) | `score` (2–10 levels) | Expected zero-based level index (`score`), per-level `probabilities` and `confidence` |

## TypeSafe System One

TypeSafe offers Jev only through its hosted API. The TypeSafe Python SDK sends `model="jev-latest"` by default. TRT-LLM accepts `jev-latest` and `jev-preview` as aliases for the model loaded on the local instance. For example, a Qwen instance answers requests for either alias with Qwen and returns Qwen's model ID. Clients can also pass the served model ID directly. [TypeSafe enterprise FAQ](https://typesafe.ai/enterprise) · [TypeSafe model aliases](https://docs.typesafe.ai/models#aliases)

For choice and score answers, `probabilities` maps each choice key or level index to its probability. A score answer also includes a `legend` mapping each index to its description. System One computes `confidence` from the candidate distribution. [System One API reference](https://docs.typesafe.ai/api/system-one) · [TypeSafe confidence definitions](https://docs.typesafe.ai/confidence)

```bash
curl -fsS http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "jev-latest",
    "state": {"headline": "Acme signed an agreement to acquire Beta."},
    "questions": {
      "event": {
        "type": "choice",
        "instructions": "Classify the headline.",
        "criteria": {"acquisition": "One company buys another", "earnings": "Financial results"}
      }
    }
  }'
```

Read the winning label from `answers.event.choice` and its distribution from `answers.event.probabilities`.

System One follows the TypeSafe request rules. A request body can be up to 32 MiB, sent uncompressed or with a single `gzip`, `x-gzip` or `zstd` content encoding. The 32 MiB limit applies to both the wire body and the decompressed body, and a zstd window can be at most 8 MiB. Like other `trtllm-serve` endpoints, the decision routes are an inference backend intended for trusted or authenticated traffic; deployments exposed to untrusted clients should enforce authentication, rate limits, and decompressed-body bounds at the ingress gateway (proxy wire-size limits count compressed bytes). Each serving frontend also caps concurrent worker tokenizations of prompts longer than 1 MiB characters to two at a time, releasing a slot only when the worker finishes. The JSON must be UTF-8 without a byte order mark, contain only finite numbers, and nest at most 64 levels in `state`, `instructions` and `criteria`. The TypeSafe Python SDK compresses larger requests with zstd when zstd is available, and the service accepts them. [TypeSafe request rules](https://docs.typesafe.ai/api/errors) · [TypeSafe Python SDK](https://github.com/typesafe-ai/typesafe-sdk-python)

## OpenAI Decisions

`POST /v1/decisions` accepts 1–400 questions in an uncompressed JSON body up to 32 MiB. Each question's `instructions` can be a string or a nonempty array of `input_text` parts. The shared `input` can be a string or an ordered array of user messages with text content. The service passes the string (or each message's text separated by blank lines) as evidence, escaping special, reasoning and chat-template control markers so client text cannot inject control tokens while leaving ordinary non-special markup tokens untouched. Answers retain repeated or omitted names. Success and error responses carry a server-generated `x-request-id`. Each entry in `probabilities` includes the original string or boolean value for a choice, or the level index and label for a score. [OpenAI API reference for creating a decision](https://developers.openai.com/api/reference/resources/decisions/methods/create)

Replace `MODEL_ID` with the ID served by your instance. If you need to look it up, `GET /v1/models` returns it in `data[0].id`. An unknown ID returns HTTP 404.

```bash
curl -fsS http://localhost:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "MODEL_ID",
    "input": "Acme signed an agreement to acquire Beta.",
    "questions": [{"type": "predicate", "instructions": "Has a deal been signed?"}]
  }'
```

The probability is in `answers[0].probability`. OpenAI Python SDK 3.26.0 and later expose the same endpoint through `client.decisions.create`. [OpenAI Python SDK 3.26.0](https://github.com/openai/openai-python/releases/tag/v3.26.0)

## Model execution and limits

Generation LLMs supporting decisions can be deployed with `trtllm-serve serve MODEL` (no special frontend count or block-reuse flags are required). The service reads next-token logits for the candidate answer labels, combining casing variants for yes/no questions. Checkpoints declaring `modeling_overrides.attention.full_attention: "block_bidirectional"` with `readout: "slot_lm"` (such as `baselabs/mammoth-1`) also deploy with `trtllm-serve serve MODEL`: the service renders their two-block prompt (`<state>` prefix block plus per-question suffix block), enforces their 16,384-token trained limit, applies block-bidirectional attention on full-attention layers while keeping linear-attention layers causal, computes `lm_head` logits in FP32, and attaches a per-state `cache_salt` so prefix KV/recurrent state is reused only across identical states (within a multi-question request or across requests when KV block reuse is enabled). Embedding models with a decision head (such as PPLX-Decider v1.1-27B) can be deployed with `trtllm-serve embeddings MODEL`. Their trained prompt, ordered answer codes, last-position classification head and checkpoint temperature determine each distribution. Both services enforce the configured model context and prompt token limits. Each question is submitted as soon as its input is ready. The backend batches reads across requests, and the service returns answers in request order.

System One accepts 1–255 choices and OpenAI Decisions accepts 2–255. Both OpenAI Decisions and System One accept up to 400 questions per request (a TRT-LLM serving limit on System One), and each question is a separate model read. On the embedding service, setting `--max_queue_size` below a request's question count can cause large requests to return HTTP 529 (System One) or HTTP 429 (Decisions). For generation models, each answer label must encode as a distinct single token at the answer position; if a model cannot encode the labels for a question type, or if a chat template toggles reasoning on for a question's text (for example, text containing `/think` on Nemotron-Nano-12B-v2-VL or `/think` / `</think>` on Nemotron-3-Nano-Omni, whose templates also strip `/think` and `/no_think` from scored text), the service returns HTTP 400. The text profile excludes media, `box`, `input_json`, tool histories, per-question refusal and explicit cache controls. The optional cache key, options and input-text breakpoint can be omitted or set to JSON `null`.

A question whose prompt exceeds `max_seq_len` (or `max_num_tokens` when chunked prefill is disabled) returns HTTP 400. The error names the question and carries `max_tokens_exceeded` in System One or `context_length_exceeded` in Decisions. When the embedding service's request queue is full, System One returns HTTP 529 and Decisions returns HTTP 429. Retry both after a short delay.

Usage sums the prompt and output tokens consumed by each question. Decision-head embedding reads consume zero output tokens. OpenAI `cached_tokens` sums generation executor hits, and `cache_write_tokens` is zero because the executor does not report prefix writes. For OpenAI choice and score answers, `confidence` is the winning candidate's probability. On a generation model, it is additionally weighted by the total vocabulary probability assigned to the candidates.
