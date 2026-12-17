<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Ergo

`ErgoForCausalLM` (`Amazon-FMR/Ergo`): a 64-layer text decoder with 1.1T parameters, of which
about 55B are active per token (hidden 8192, 256 routed experts, top 8, one shared expert).

## What the architecture needs

* **An fp32 residual stream.** The embedding, every norm weight and every residual scale are
  fp32 in the checkpoint. Each sublayer reads `rmsnorm(h)` rounded to bf16, and its output is
  normalized again before it joins the stream through a learned gate:
  `h = sigmoid(s) * rmsnorm(branch) + g(s) * h`, with `g(s) = sqrt(1 - sigmoid(s)^2)`.
  `rms_norm_eps` is 1e-12.
* **Local and global attention.** 64 query heads and 8 KV heads of dimension 128, with a
  per-head RMS norm on q and k. Layer `i` is global when `(i + 1) % 4 == 0`: full causal
  attention and no position encoding. The other 48 layers are local: adjacent-pair RoPE
  (theta 1e6) and the newest 512 keys.
* **Feed-forward.** Layer 0 is one dense block `(relu(x @ up^T))^2 @ down^T` of width 32768.
  Every other layer routes each token to 8 of 256 experts and adds one shared expert of width
  8192. The router scores are `sigmoid(x @ gate_kernel)`; `router_bias` is added to choose the
  experts and is not part of the weights, which are the unbiased scores renormalized and
  scaled by `moe_routed_scaling_factor`. An expert is `(relu(x @ up^T))^2 @ down^T` of width
  4096, and its output is RMS-normalized with its own per-channel scale before the weighted
  sum. That norm is why an expert cannot be split across ranks.
* **Expert formats.** Only the routed experts are quantized. `Amazon-FMR/Ergo` stores them in
  MXFP4 (E2M1 values packed two per byte, one UE8M0 scale per 32 values); `Ergo-mxfp8` and
  `Ergo-bf16` store the same model in MXFP8 and BF16.

## Layout

```text
ergo/
├── routing.py              # route(): the layouts below, or NoTarget with the reason
├── ops/
│   ├── residual/           # the pre-norm, and the gated residual join with the next pre-norm
│   ├── attention/          # the per-head q and k norm, in place on the qkv projection
│   ├── activation/         # relu(x)^2, squared in fp32, in place
│   ├── gemm/               # FlashInfer's small-batch bf16 GEMM, for a captured decode step
│   ├── comm/               # the plain sum over multi-node NVLink
│   └── moe/                # router (logits of a few rows; scores -> ids, weights); MXFP4
│                           # experts on FlashInfer's trtllm-gen fused MoE, with the
│                           # per-expert output norm and the sum over a token's routes
└── ergo_mxfp4__sm_103__default/
    ├── weights.py          # weight table: TP heads, EP experts, kernel layouts
    └── modeling.py         # the 64-layer forward, and the shell that builds DSpark
```

`ErgoConfig` (`tensorrt_llm/_torch/configs/ergo.py`) derives `layer_types` and
`sliding_window` from the checkpoint's config, which is what the KV cache manager reads to
keep 512 tokens on the local layers.

## ModelCore `ergo_mxfp4__sm_103__default`

The MXFP4 checkpoint with the experts split over an EP group of every rank, a BF16 or FP8 KV
cache, and either no speculative decoding or DSpark with the `Ergo-dspark` drafter. The
sharding is derived from the engine's `Mapping`. On four-GPU GB300 trays:

* attention TP, one tray: 16 query and 2 KV heads, and 64 experts, per rank;
* attention TP, two trays of one NVLink domain: 8 query heads, 1 KV head and 32 experts per
  rank;
* attention DP, one, two or four trays: every rank holds whole attention weights and its own
  requests, and 64, 32 or 16 experts.

On an eight-GPU B300 node, attention TP or attention DP over four or eight of its GPUs: the
shares of one tray and of two, with every collective inside the node.

Set the expert parallelism to the rank count: `trtllm-serve --tp_size N --ep_size N`, or
`tensor_parallel_size` and `moe_expert_parallel_size` in the LLM API. Add
`--enable_attention_dp` for attention DP. With `--tp_size N` alone the engine splits the
experts over an MoE TP group, which `route()` declines.

Attention TP over two trays admits `max_num_tokens` up to 65408. The feed-forward message of
`2 T` rows travels through the multi-node NVLink workspace, whose size is a 32-bit count. A
longer prompt needs `enable_chunked_prefill`.

No CI stage runs the sum over two trays on its own. Its test matrix,
`_ergo_mnnvl_sum_op_matrix.py` under `tests/unittest/_torch/modeling_v2/models/ergo/ops/comm/`,
runs by hand with one `srun` task per rank. CI covers that path through `test_gsm8k[tep8]`.

Under attention TP the dense block and the shared expert are split over the TP group along
their intermediate dimension and every rank holds every token. Under attention DP they are
whole on every rank, and the routed experts run as an all-gather of the ranks' tokens, the
experts, and a reduce-scatter.

* The routed experts run FlashInfer's `trtllm_fp4_block_scale_routed_moe` with MXFP8
  activations and the ReLU2 activation, without the kernel's finalize step: the op
  normalizes each route's output and sums the routes itself. A step's rows go to the kernel
  in one call, up to 16384: the expert GEMM pads each expert's rows to a 128-row tile, so a
  call of 2048 rows, about 64 an expert on an EP4 rank, spends half of every tile on padding.
* Each chain of elementwise and reduction steps is one Triton kernel of `ops/`, in fp32 and
  rounded where the plain composition rounds. A residual join writes the stream and the
  pre-norm the next sublayer reads, so a layer makes two passes over the fp32 stream.
* A step of at most 16 rows that runs from a CUDA graph projects them with FlashInfer's
  small-batch GEMM; an eager step and a larger one use cuBLAS. A step of at most 15 rows
  computes its router logits as dot products, from a CUDA graph or not; a larger one uses
  cuBLAS.
* Under attention TP a layer has two collectives, both plain sums over the TP group: after
  the attention output projection, and after the feed-forward, where the routed experts'
  partial sums and the shared expert's partial output travel as one message of `2 T` rows.
* The LM head writes fp32 logits by default (`get_model_defaults`). In bf16 the logits of
  distinct tokens tie exactly.
* With `kv_cache_config.dtype: fp8` the pool holds K and V as E4M3 at scale 1.0. A decode
  step attends over the pool, and so does a prefill under chunked prefill or block reuse;
  a prefill without them attends over its own bf16 rows and only writes the pool.
* A prefill CUDA graph is not supported. The forward reads the step's batch arguments on
  the host, so a `prefill_cuda_graph_backend` other than `disabled` is declined before any
  weights load.

### DSpark

Split mode: the ModelCore is the target, and the engine's DSpark worker verifies, accepts and
drafts after its forward. It runs under attention TP and under attention DP, every request
with the same draft length (no confidence scheduling). The drafter checkpoint declares
`block_size` 8, so a step drafts eight tokens and the target verifies nine rows a request.

* The target hands the worker the residual stream after layers 1, 16, 31, 46 and 61 (the
  drafter config's `target_layer_ids`), before any norm. The worker's capture buffer holds
  it in bf16.
* The drafter is the engine's GQA DSpark drafter, with causal attention inside the draft
  block. The drafter config declares no `is_causal`; the engine reads that as non-causal,
  the serving stack the drafter was trained against as causal. On six prompts (246 tokens)
  a verify step yields 2.32 tokens non-causal. Causal, it yields 3.84 to 4.39 over repeated
  runs, 3.90 in most of them, against 3.62 for the reference serving stack.
* The shell sets `is_causal` on the drafter's config where the checkpoint leaves it
  undeclared, then builds the drafter and the worker itself (`_build_dspark`): the steps
  `SpecDecOneEngineForCausalLM` takes for a standalone drafter, through the engine's
  `get_draft_model` and `get_spec_worker`. The drafter's embedding and LM head are the
  target's.
* The drafter's KV pool is its own and holds bf16, also when the target's holds FP8.
* Set `max_draft_len` to 8, the drafter's block size. The worker refuses any other value at
  its first step.
* Set `max_batch_size` below the default of 2048. The KV cache manager sizes the scratch
  memory of the drafter's sliding-window layers by it, and at 2048 that scratch needs 69 GiB.
  The tested setting is `max_batch_size` 32 with attention TP 4 on one GB300 tray, an FP8 KV
  cache and `free_gpu_memory_fraction` 0.7. Other layouts are not measured.

```yaml
max_batch_size: 32
speculative_config:
  decoding_type: DSpark
  max_draft_len: 8
  speculative_model: /path/to/Ergo-dspark
```

Validation, on the checkpoint's 246 reference positions (teacher forcing on six prompts),
as the mean absolute difference of the token logprob from a plain-PyTorch forward of the
dequantized checkpoint: 0.016 for this ModelCore, the same as the reference serving stack. The
remaining differences flip greedy decoding only between tokens whose logprobs are within
about 0.1 of each other.

### Chat serving

* The `ergo` reasoning and tool parsers read the control tokens of the chat template.
  `--reasoning_parser auto --tool_parser auto` selects them from the `config.json` of a local
  checkpoint directory. For any other model argument, pass `--reasoning_parser ergo
  --tool_parser ergo`.
* A named `tool_choice` is rendered with `enable_thinking=False` and its reply is constrained to
  one whole call, `<ctrl3>{"name":"X","arguments":...}<ctrl4>`, so the reply holds no reasoning
  and the call follows a closed reasoning block as the model writes one. The constraint is a
  structural tag: set `guided_decoding_backend: xgrammar`.
* A thinking budget is not supported. A request with `thinking_token_budget`, or an Anthropic
  Messages request with `thinking.budget_tokens`, is rejected: the model can open a tool call
  inside the reasoning block, and the forced `<ctrl2>` would land inside the call. Send
  `thinking` as `adaptive` instead.
* The reasoning parser declares thinking bad words: tokens that must not follow the `<ctrl1>`
  that opens the reasoning block. The server adds them to a request on
  `/v1/chat/completions`, on `/v1/messages`, which runs the same handler, and on
  `/v1/responses`. `/v1/completions` takes a raw prompt and gets none. It adds them only
  when speculative decoding runs in one engine and `speculative_config.enable_penalty` is
  true. `enable_penalty` is off by default.
* The words guard the first token of a reply with thinking on. With thinking off the prompt
  ends in `<ctrl1><ctrl2>`, so they do not guard that reply. `<ctrl1>` itself is banned in
  the whole reply.
