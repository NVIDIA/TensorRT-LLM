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
├── kernels/                # kernels and launch plans for the model's ops
├── ops/
│   ├── residual/           # the pre-norm, and the gated residual join with the next pre-norm
│   ├── attention/          # QKV projection, per-head q and k norm, and sliding attention
│   ├── activation/         # relu(x)^2, squared in fp32, in place
│   ├── gemm/               # BF16 projections and decode weight prefetch
│   ├── comm/               # multi-node NVLink sums and fused residual joins
│   └── moe/                # router, MXFP4 experts, per-expert output norm and route sum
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
* attention TP, four trays of one NVLink domain with aggregate DSpark and global E4M3 KV
  storage only, with 4 query heads, 1 replicated KV head and 16 experts per rank;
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

* The routed experts use MXFP8 activations and squared ReLU. Each call handles up to
  16384 rows. Small steps can use a dedicated expert plan. Otherwise FlashInfer runs
  the expert GEMMs without finalization. The op normalizes each route's output before
  summing the routes.
* A residual join writes the FP32 stream and the pre-norm the next sublayer reads.
  Each layer makes two passes over the stream.
* By default, captured steps of at most 16 rows use FlashInfer's small-batch GEMM.
  Eager steps and larger steps use cuBLAS. The router uses dot products through
  15 rows and cuBLAS above that. See [single-request TP16](#single-request-tp16)
  for the prefill and verification paths.
* Under attention TP a layer sums across ranks after the attention output projection
  and after the feed-forward. The routed and shared partial outputs travel together.
  Small decode steps can fuse the sums with the residual joins.
* The LM head writes fp32 logits by default (`get_model_defaults`). In bf16 the logits of
  distinct tokens tie exactly.
* With `kv_cache_config.dtype: fp8` the pool holds K and V as E4M3 at scale 1.0. A decode
  step attends over the pool, and so does a prefill under chunked prefill or block reuse;
  a prefill without them attends over its own bf16 rows and only writes the pool.
* The default BF16 pool uses BF16 queries for both global and sliding-window attention.
* BF16 standalone DSpark supports `breakable` prefill on two four-GPU trays with
  attention TP8. Other ordinary BF16 deployments require `prefill_cuda_graph_backend: disabled`.

### Load-time cache policy for disaggregated workers

With both worker controls unset, a disaggregated worker uses BF16 KV on every layer
and does not declare any recoverable layers. The loader reads the controls for each model it resolves, not on a
forward, graph replay or request. Set them consistently on every rank of a worker.

* `TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8` requests unit-scale E4M3 **storage only on
  full-attention layers**. Keep `kv_cache_config.dtype: auto` with a BF16 checkpoint KV
  default. Queries, sliding-window KV and the drafter's separate KV pool remain BF16;
  split attention uses FP32 partials. Unset or `auto` selects the ordinary path.
  A uniform FP8 KV configuration does not express this layout.
* `TRTLLM_KV_SWA_WARMUP=1` requests optional recovery of sliding-window target and draft
  layers on a mixed-storage **context** worker with partial block reuse and no scheduler
  overlap. Leave this unset or `0` on all-required context workers and on every generation
  worker. Recovery uses the loaded drafter's projection order; it does not change KV dtype.

For separate Dynamo workers, set `TRTLLM_DISAGG_SHARED_DRAFT_KV=1` on all context
and generation ranks. Set `TRTLLM_DISAGG_ROLE=context` on prefill ranks and
`TRTLLM_DISAGG_ROLE=generation` on decode ranks. Both workers must split the
same target and draft KV heads evenly. The TP4 worker stores two heads per rank.
The TP8 worker receives one head per rank. Window recovery is optional for this transfer.

The mixed-storage route is limited to SM103 disaggregated Python NIXL workers with the
native V2 manager, 32-token pages and standalone eight-token DSpark with block rejection
and ancestral sampling. Use a single beam and a fixed draft length. Omit
`draft_len_schedule` and keep the sequence length within the checkpoint limit.

| Worker | Attention | Expert parallel size | GB300 trays | Prefill graph | Maximum local batch |
| --- | --- | --- | --- | --- | --- |
| Context | TP4 | 4 | 1 | Breakable | 64 |
| Generation | TP8 | 8 | 2 | Disabled | 128 |
| Context | DP8 | 8 | 2 | Disabled | 32 |
| Generation | DP16 | 16 | 4 | Disabled | 16 |

An attention DP rank holds all eight KV heads for its own requests. Keep window
recovery disabled for attention DP. Use the existing KV-aware routing policy on
the context worker and size its host cache per rank.
The loader selects the worker by role. An incompatible
explicit request is rejected rather than silently falling back. These controls are scoped
to Ergo: revisit them when the loader represents per-layer storage and recovery directly,
or when matched serving, precision and accuracy results establish a common default.

### Multi-turn serving on GB300

Use the [context](../../../../../examples/configs/curated/ergo-gb300-agentic-prefill.yaml)
and [generation](../../../../../examples/configs/curated/ergo-gb300-agentic-decode.yaml)
profiles for long conversations with mixed global KV storage. Start three context workers
and two generation workers on the same NVLink domain. Give each context worker one
four-GPU tray and each generation worker two trays. Use the same target and draft
checkpoints on all ranks. Set `speculative_model` to the local drafter path when offline.

For native disaggregated serving, use the worker profiles with `trtllm-serve --config`.
Set the worker addresses in the [frontend configuration](../../../../../examples/disaggregated/ergo-gb300-agentic.yaml).
Start the frontend with `trtllm-serve disaggregated --config <frontend-file>`.
Send a stable `x-correlation-id` for each conversation.
The context router keeps related requests together to reuse prefixes.
The generation router assigns each request to an available worker.

With Dynamo, use the profiles as the engine arguments. Set the session affinity
timeout only on the prefill workers. Pass `--router-mode least-loaded` and
`--router-session-affinity-ttl-secs 14400` together on those workers.
Keep the frontend and generation workers in least-loaded mode without a session timeout.
Send a stable `x-dynamo-session-id` for each conversation.

Each context rank uses 192 GiB of host memory for KV offload. Check the available
host memory before launch. The two profiles use different GPU cache budgets.
`pool_ratio` gives byte shares in layer group order, starting with the sliding layers,
then the global layers and finally the drafter. The target window pattern excludes
the drafter. Keep the full-attention entry equal to `max_seq_len`.

For a different GPU KV budget, divide each window pool's required bytes by the
available bytes per rank. Give the remaining share to global attention.
Keep enough blocks for all active windows and one prefill chunk.
Verify the resulting capacity on each worker before increasing the batch size.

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
  cache and `free_gpu_memory_fraction` 0.7.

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

## Static expert replicas on two or four GB300 trays

By default each EP rank loads only its own experts. A TP8/EP8 deployment can trade
about 67 GiB of additional weights per rank for shorter decode steps. Request the
existing `moe_config.load_balancer` in `standard` mode with `num_slots: 512`, zero
`layer_updates_per_iter`, and explicit `initial_global_assignments` for every MoE
layer (1 through 63). Each list is in global slot order: for rank `r = 0..7`,
append experts `32*r..32*r+31`, then the 32 experts of rank `(r-1) % 8`.
For TP16/EP16, use the same 512 slots and layer range. Each rank now stores
16 of its own experts followed by the previous rank’s 16 experts. For each
rank `r = 0..15`, append `16*r..16*r+15` followed by the corresponding block
for `(r-1) % 16`. Both layouts require fixed placement and attention TP.

On decode steps of at most 36 rows, ranks independently choose the same copy for
each selected expert using the step's route counts. Prefill and larger decode
steps use the original owners. The expert weights and activation formats do not
change. Moving a route can change which contributions are summed before each
rank's BF16 rounding, so the final routed sum need not be bitwise identical.

### Global target KV storage for aggregate DSpark

The default cache uses BF16. Set `TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8` at
load time to store global target K/V in unit-scale E4M3. Queries, sliding-window
K/V, draft K/V and draft weights stay BF16. Prefill stages cached K/V as BF16.
Decode reduces split outputs and log-normalizers in FP32.

Use standalone eight-token DSpark with breakable prefill, the TRTLLM attention
backend for target and draft, and a fixed V2 cache with 32-token pages and
`kv_cache_config.dtype: auto`. Aggregate workers have no cache transceiver or
disaggregated role. Sliding-window recovery requires a context worker.

On four-GPU trays, the 64 query heads and eight KV heads map as follows.

| TP and EP size | Trays | Query heads per rank | KV heads per rank |
| --- | --- | --- | --- |
| 4 | 1 | 16 | 2 |
| 8 | 2 | 8 | 1 |
| 16 | 4 | 4 | 1 shared by each pair of adjacent ranks |

At TP16, each rank loads its own copy of the complete KV head. Ranks `2r` and
`2r + 1` serve the first and second four queries for KV head `r`, respectively.

### Single-request TP16

These paths use the four-tray aggregate DSpark layout above with attention TP16,
EP16 and `max_batch_size: 1`. A single active request in a larger batch does
not select them.

* **Prefill.** The router uses dot products for one or two rows and cuBLAS from
  three rows up. One kernel selects the eight experts, normalizes their weights
  and applies squared ReLU to the shared projection in place. The residual join
  also writes MXFP8 inputs for the routed experts.
* **Experts.** Prefill calls through 144 rows reuse the decode expert plan.
  Larger calls use FlashInfer. At 256 rows and above, the expected rows per
  expert determine the token tile. With `TRTLLM_ENABLE_PDL` enabled, eligible
  prefill joins, routing and FlashInfer calls use programmatic dependent launch
  (PDL) through 512 rows. Larger steps use stream ordering for these calls.
* **Decode.** For a captured nine-row verification block, a separate stream
  prefetches the router and shared expert weights, then the next layer's QKV
  and output weights. The QKV projection fuses Q/K normalization with local
  RoPE or a global E4M3 KV append. Sliding attention writes BF16 KV for the
  512-token window. Eager steps and other row counts use the regular projections
  and attention. Unsupported projection layouts fall back independently.
* **DSpark.** The worker binds draft projections and KV updates for the eight-token
  drafter. With penalties enabled, it can fuse logit edits and gather FP32 logits
  through peer memory. The gather falls back to NCCL without peer access.
  Fused verification requires a fixed linear block, block rejection sampling and
  `advanced_sampling_mode: full`. Other sampling modes use the regular verifier.
  Fused ancestral drafting also requires a Markov head.
