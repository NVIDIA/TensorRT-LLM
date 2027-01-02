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
├── routing.py                 # selects a ModelCore before loading weights
├── core.py                    # shared layer computations and DSpark integration
├── weights.py                 # TP heads, EP experts and kernel layouts
├── cache_layout.py            # mixed-precision KV layers
├── cache_manager.py           # global E4M3 and sliding-window KV storage
├── context_plan.py            # prefill batches and global attention head distribution
├── paged_attention.py         # E4M3 global pages and BF16 attention
├── prefill_attention.py       # attention bindings for breakable prefill
├── placement.py               # expert replica assignments
├── dp_generation.py           # the attention-DP generation worker of DEP16 and DEP32
├── comm_timeout.py            # communication timeouts for warmup and serving
├── speculative/               # ErgoDSparkWorker, draft projections, sampling and verification
├── kernels/                   # kernels and launch plans
├── ops/                       # attention, projections, MoE, residuals and collectives
├── ergo_mxfp4__sm_103__default/
│   └── modeling.py            # single-node deployments and the TP4 context worker
├── ergo_mxfp4__sm_103__tep8/  # two-tray attention TP8 with EP8
├── ergo_mxfp4__sm_103__tep16/ # four-tray attention TP16 with EP16
├── ergo_mxfp4__sm_103__dep8/  # two-tray attention DP8 with EP8
├── ergo_mxfp4__sm_103__dep16/ # four-tray attention DP16 with EP16
└── ergo_mxfp4__sm_103__dep32/ # eight-tray attention DP32 generation worker with EP32
```

`ErgoConfig` (`tensorrt_llm/_torch/configs/ergo.py`) derives `layer_types` and
`sliding_window` from the checkpoint's config, which is what the KV cache manager reads to
keep 512 tokens on the local layers.

## ModelCores and deployments

The router selects a ModelCore from the GPU layout and KV policy.
Each directory contains its own `modeling.py`. All six ModelCores use
the MXFP4 checkpoint and expert parallelism across every rank.
Each GB300 tray contains four GPUs. Attention TP across trays requires one NVLink domain.

| ModelCore suffix | Deployment | Attention | Query / KV heads per rank | Experts owned per rank |
| --- | --- | --- | --- | --- |
| `default` | One GB300 tray or four GPUs on one B300 node | TP4 or DP4 | 16 / 2 or 64 / 8 | 64 |
| `default` | One eight-GPU B300 node | TP8 or DP8 | 8 / 1 or 64 / 8 | 32 |
| `tep8` | Two GB300 trays | TP8 | 8 / 1 | 32 |
| `tep16` | Four GB300 trays, aggregate DSpark or a single-request generation worker with mixed KV | TP16 | 4 / 1 replicated per rank pair | 16 |
| `dep8` | Two GB300 trays | DP8 | 64 / 8 | 32 |
| `dep16` | Four GB300 trays | DP16 | 64 / 8 | 16 |
| `dep32` | Eight GB300 trays, a mixed-KV generation worker | DP32 | 64 / 8 | 8 |

The `tep8` ModelCore serves aggregate deployments and the mixed-KV TP8 generation worker.
The `tep16` ModelCore serves aggregate DSpark and the single-request mixed-KV TP16 generation worker.
The `dep8` and `dep16` ModelCores serve aggregate deployments and the mixed-KV
context and generation workers, respectively. The TP4 context worker uses `default`.
The `dep32` ModelCore serves only the mixed-KV generation worker. It runs the DP16 generation
worker's paths over eight trays (`dp_generation.py`), with eight routed experts per rank.

Set the expert parallelism to the rank count: `trtllm-serve --tp_size N --ep_size N`, or
`tensor_parallel_size` and `moe_expert_parallel_size` in the LLM API. Add
`--enable_attention_dp` for attention DP. With `--tp_size N` alone the engine splits the
experts over an MoE TP group, which `route()` declines.

On two GB300 trays with attention TP8 or four trays with attention TP16, set
`max_num_tokens` to at most 65,408. The multi-node NVLink workspace uses a
32-bit byte count for two rows per token. Enable `enable_chunked_prefill`
for longer prompts. This workspace limit does not apply to single-node TP8.

The TEP8 `test_gsm8k` accuracy case covers sums across two trays.
For standalone checks, run `_ergo_mnnvl_sum_op_matrix.py` with one `srun`
task per rank. The script is in `tests/unittest/_torch/modeling_v2/models/ergo/ops/comm/`.

The collective residual join, distributed Markov sampler, DP16 pair exchange
and native routed-expert exchanges use the engine's communication timeout
guard. `TRTLLM_MOE_COMM_WARMUP_TIMEOUT_SEC` sets the
warmup timeout in seconds. `TRTLLM_MOE_COMM_TIMEOUT_SEC` sets the serving timeout.
The engine sets the warmup state automatically. In standalone tests, call
`set_moe_comm_warmup(True)` before the first compilation and warmup.
Call `set_moe_comm_warmup(False)` before graph capture and timed execution.

Under attention TP the dense block and the shared expert are split over the TP group along
their intermediate dimension and every rank holds every token. Attention DP keeps the
dense block on each rank. On DEP16 generation workers with CUDA graphs and NVLink,
adjacent ranks can split the shared expert's intermediate channels. Each pair gathers its
input rows. The shared expert and the four-way draft MLP send BF16 partial results
to the request owner, which sums them in FP32 before rounding to BF16.
The same weights serve graph replay, eager execution and mixed batches. Other layouts
retain a full shared expert on each attention-DP rank. Routed experts normally gather
tokens across ranks and compute local contributions. Aggregate DEP4, DEP8 and DEP16
return the sums with the catalog BF16 reduce-scatter. For mixed-KV DEP8 context and
DEP16 generation workers, the gathered path sums in FP32 before rounding to BF16.
MPI workers exchange BF16 rows with the request owners, who sum them locally.
Workers using a c10d process group widen the input to FP32 before reduce-scatter.

* Routed experts use MXFP8 activations and squared ReLU. Each expert normalizes its
  output before the weighted sum over routes. Gathered batches run in chunks of
  up to 16,384 rows. Small steps can use a dedicated expert plan.
* A residual join writes the FP32 stream and the pre-norm the next sublayer reads.
  Each layer makes two passes over the stream.
* By default, captured steps of at most 16 rows use FlashInfer's small-batch GEMM.
  Eager steps and larger steps use cuBLAS. The router uses dot products through
  15 rows and cuBLAS above that. See [single-request TP16](#single-request-tp16)
  for the prefill and verification paths.
* Under attention TP a layer sums across ranks after the attention output projection
  and after the feed-forward. The routed and shared partial outputs travel together.
  On the TP8 generation worker, batch sizes that the joint shared and router projection
  serves send the shared partial ahead of the routed partial. Of these, batches of one to four
  requests also multicast each rank's routed partial to all ranks. This reserves about 13.5 MiB
  more per rank.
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

By default, workers use the engine's uniform BF16 or FP8 KV cache.
The loader reads these controls at model selection. Use the same settings on all ranks of a worker.

* `TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8` stores only the target's global layers in
  unit-scale E4M3. Queries, sliding-window KV and draft KV remain BF16.
  Keep `kv_cache_config.dtype: auto` with a BF16 checkpoint default. Unset or
  `auto` selects uniform storage. [Aggregate DSpark](#global-target-kv-storage-for-aggregate-dspark)
  also supports mixed storage, with different layout requirements.

Disaggregated mixed storage requires SM103, TRTLLM attention, Python NIXL
and fixed native V2 pools with 32-token pages. Use standalone DSpark with
`block_size: 8` and `max_draft_len: 8`. Under `speculative_config`, set
`use_rejection_sampling: true`, `rejection_sample_method: block` and
`use_ancestral_draft_sampling: true`. Use a single beam. Omit
`draft_len_schedule` and keep the sequence length within the checkpoint limit.

| Worker | Attention | Expert parallel size | GB300 trays | Prefill graph | Maximum local batch |
| --- | --- | --- | --- | --- | --- |
| Context | TP4 | 4 | 1 | Breakable | 64 |
| Generation | TP8 | 8 | 2 | Disabled | 128 |
| Generation | TP16 | 16 | 4 | Disabled | 1 |
| Context | DP8 | 8 | 2 | Disabled | 32 |
| Generation | DP16 | 16 | 4 | Disabled | 16 |
| Generation | DP32 | 32 | 8 | Disabled | 16 |

The TP16 generation worker runs the [single-request TP16](#single-request-tp16) decode paths.
Ranks `2r` and `2r + 1` each receive KV head `r` of the target and drafter layers.

**Separate TP4 and TP8 workers.** Start one MPI job per worker, with
four ranks per GB300 tray. The combined `trtllm-serve disaggregated_mpi_worker`
launcher requires equal attention TP sizes for explicit draft sharing.
The TP4 context worker stores two KV heads per rank. The TP8 generation
worker receives one per rank. Both managers must support resharding the draft KV layers.

In both `context.yaml` and `generation.yaml`, set `gpus_per_node: 4`
and choose a `max_batch_size` within the worker's limit above.
Under `cache_transceiver_config`, set `backend: NIXL` and
`transceiver_runtime: PYTHON`. Keep `kv_transfer_timeout_ms` positive.
Set `prefill_cuda_graph_backend` to `breakable` for TP4 context and `disabled`
for TP8 generation. Pass `--server_role` so the server forwards the role
to MPI workers during model selection.

Set `MODEL` to the local checkpoint directory. Run the following commands in
separate Slurm allocations with access to the checkpoint and drafter.

```bash
# Context, one tray
TRTLLM_DISAGG_SHARED_DRAFT_KV=1 TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8 \
  srun -N1 -n4 --ntasks-per-node=4 --mpi=pmix trtllm-llmapi-launch trtllm-serve "$MODEL" \
  --server_role CONTEXT --tp_size 4 --ep_size 4 --host 0.0.0.0 --port 8001 --config context.yaml

# Generation, two trays
TRTLLM_DISAGG_SHARED_DRAFT_KV=1 TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8 \
  srun -N2 -n8 --ntasks-per-node=4 --mpi=pmix trtllm-llmapi-launch trtllm-serve "$MODEL" \
  --server_role GENERATION --tp_size 8 --ep_size 8 --host 0.0.0.0 --port 8002 --config generation.yaml
```

Point the [disaggregated frontend](../../../../../docs/source/features/disagg-serving.md#trtllm-serve)
at the two server URLs. Start it with `trtllm-serve disaggregated --config disagg.yaml`.
For separate Dynamo workers, set `TRTLLM_DISAGG_ROLE` to `context` or
`generation` and apply the same KV settings to all ranks of each worker.

**Attention DP.** Set `enable_attention_dp: true` and
`prefill_cuda_graph_backend: disabled` on DP8 context and DP16 or DP32 generation
workers. Each rank holds all eight KV heads for its requests.
Size the host cache per rank.

With `disable_overlap_scheduler: false`, the DP8 context worker schedules each
batch shortly before the batch in flight ends, so requests that arrive during
a forward join the next batch. The next forward finishes the batch in flight
after its first three decoder layers. The next batch gets its pages while the
batch in flight still holds its sliding-window chunk pages. If
`kv_cache_config.pool_ratio` gives the sliding-window pool little room, idle
windows are evicted sooner and prefix reuse drops.

For KV-aware routing on the DP8 context worker, use these settings in `context.yaml`.

```yaml
kv_cache_config:
  enable_block_reuse: true
attention_dp_config:
  enable_kv_cache_aware_routing: true
```

Leave `attention_dp_config.kv_cache_routing_conversation_affinity` disabled.
Conversation affinity takes precedence over KV-aware routing.

With a 512-token sliding window, DP8 can round a partial prefill chunk's
length down to a multiple of 32 tokens. The minimum budget stays at 256 tokens.
After a partial prefix hit, the chunk can start and end inside a page.
Prompt ends and explicit snapshot points retain their own boundaries.

For transfers from DP8 to DP16, the workers use the fabric batch writer
when the receiving pools can be mapped and the transfer is eligible.
NIXL handles setup, notifications and ineligible copies. Large, fragmented
histories benefit most. Small contiguous writes can take longer and the
first peer mapping adds startup work. Set `TRTLLM_KV_FABRIC_WRITE=0` on
both workers to disable this path.

With `all_reusable`
block reuse and a positive `swa_endpoint_rewind_tokens`, the DP8 context worker
retains the last two windows of a continuing prefix. A retry at the same
committed block keeps the previous window. A fork protects the shared window
from retirement as either branch grows. The metadata limit and cache pressure
can still evict these windows.

The DP8 context worker also pins the sliding and drafter windows at the depths
where context requests fork from a shared prefix. The pins need a host or disk
cache level below the GPU. A pinned page can move down to that level, but
eviction does not drop it. A request that waits for, or claims, the prefix of a
prefilling request pins the windows of that request at the shared depth. A
request whose first claim stops at least 64 blocks (`MIN_GAIN_BLOCKS`) short of
its match pins the windows that it computes at its fork. At most 16 pins
(`_MAX_FORK_PINS`) hold at most 1/8 (`_FORK_PIN_SHARE`) of the slots of each KV
cache life cycle on the levels below the GPU, so a pinned page can always move
down. Each prefix wait pass releases the pins unused for the last 60 seconds
(`_FORK_PIN_GRACE_S`). These passes run only while context requests wait to be
scheduled, so an idle worker keeps its pins. A failed allocation releases all
pins before it retries, and so does a failed remote cache level.

The DP8 KV-aware router tries explicit ranks and optional cold-start warmup
first. For remaining requests without children, a rank needs a free slot.
Its prefix match must be at least 1,024 tokens long and within 4,096 tokens
of the longest match. Its match rate must exceed
`kv_cache_routing_match_rate_threshold`. The router minimizes
`active_tokens - matched_tokens`. A match gets priority only when it saves
at least as many tokens as the extra work queued on that rank compared with
the least loaded rank with space. The subsequent pass uses
`kv_cache_routing_fair_share_multiplier` and `kv_cache_routing_load_balance_weight`.

On a two-tray DP8 context worker with MPI and multi-node NVLink,
`max_num_tokens` up to 16,384 permits shared global attention. The
scheduler moves whole KV heads of long requests from the ranks that would
finish last to the ranks that would finish first. It takes the largest
eligible request of the slowest rank that has one. It gives each KV head of
that request to the rank that would then finish first. The owner can keep
some heads. The estimate counts causal query-key pairs, page and row
transfers, and a fixed cost for each request and each head. A step shares
at most 16 requests. The scheduler leaves all requests local if the plan
does not lower the estimated time of the slowest rank by at least 1/32.

Each rank attends its assigned heads before its local requests. A head of a
query of at most 3,072 tokens over at least 262,144 keys runs alone on
FlashAttention-4 (FA4). The keys before the query form a non-causal
rectangle on two-CTA clusters, split over the keys to fill whole waves.
The query's own keys form one causal split. FA4 merges the FP32 partial
outputs and log-sum-exps of the splits into BF16.
The rank attends its other heads together, with one cuDNN call for each
group that fits in its scratch buffers. A group of one short head also runs
on FA4. An owner stages the E4M3 pages of the heads that it sends at
the top of its staging buffer. It stages its local requests in smaller
groups below these pages. The scheduler shares a request only if the other
local requests of the owner fit in one group.
With a 1,048,576-token limit, each rank can send up to 61,440 pages across
requests. Queries and returned outputs stay BF16. The owner reassembles the
heads before the output projection.

DP8 context workers reserve exchange buffers and compile the FA4 kernels
before sizing the KV cache, even if no batch uses them. With
`max_num_tokens: 8192` and 512 MiB multicast alignment, shared attention
adds about 833 MiB per rank over local staging at `max_seq_len: 131072`
or 1,281 MiB at `max_seq_len: 1048576`. Of this, 129 MiB holds the FP32
split partials.

DP8 context workers stage each global history as token-major BF16 rows and
attend whole local requests with one cuDNN call per run of adjacent requests.
The cuDNN graphs reserve 64 MiB per rank.

With programmatic dependent launch (PDL) on one NVLink fabric, DP8 context
workers can send MXFP8 rows directly to expert owners. This requires
`cuda_graph_config: null` and at least one row on each rank.

* With `max_num_tokens` from 8,192 to 16,384, the SM103 DEP8 native library
  can fuse routing communication, both expert projections, squared ReLU and
  per-expert normalization. The rank of an expert adds the partial squared
  norms of each route row and sends one sum to the token owner. The same
  launch runs the BF16 shared expert of the rank's own rows. Its up
  projection runs before the routed experts. Its down projection runs after
  them, or before them when the rank has little routed work or one wave
  holds it.
  Each rank requests an additional 4.44 GiB of symmetric memory (4.5 GiB
  with 512 MiB multicast alignment).
  The kernel reads the existing MXFP4 expert weights. When all ranks accept
  the layout, it runs for 1 to 8,192 rows per rank, including idle ranks
  padded with a single row. If the busiest rank holds more rows, each MoE
  layer runs as two launches. Each rank splits its rows into two contiguous
  halves, one for each launch. A rank with one row sends it again in the
  second launch and drops that output. Larger steps spread the fixed cost of
  an iteration over more rows, but delay the first token of short requests.
  KV sizing and serving use the same exchange.
  Every 64 exchange steps, the ranks sum the routed tokens of each layer.
  They swap experts between the busiest rank and less busy ranks, and move
  the swapped weights through the exchange workspace. Routing and outputs
  do not change.
* When the native exchange is unavailable and `max_num_tokens` is between
  4,096 and 16,384, FlashInfer can process up to 4,096 rows per source rank
  in each communication round. This requires at most 8,192 rows on the
  busiest rank, at least 32,768 total rows and at least five times as many
  total rows as the busiest rank holds.
  Each rank participates even after sending all its rows. The exchange
  requests about 1,026 MiB per rank, including when the native kernel is available.

On DP8 context workers, `TRTLLM_FORCE_COMM_METHOD=ALLGATHER` skips both
expert workspaces and still allows head sharing. Setting `max_num_tokens`
above 16,384 disables both direct expert exchange and head sharing.

If neither direct exchange applies, the ranks gather the rows and use
reduce-scatter to return the expert sums. Workers without the native exchange
and with `max_num_tokens` up to 8,192 also run FlashInfer during KV sizing to
account for its temporary buffers.

**Generation.** TP8 and DP16 share a transposed attention kernel for
nine-row verification. It reads E4M3 pages, keeps queries in BF16 and
accumulates in FP32. The order of the reductions can affect rounding.

With `attention_dp_config.enable_kv_balanced_admission: true`, paged DP16
generation workers can account for each request's maximum output length.
In `kv_cache_config`, set `host_cache_size: 0`, `enable_block_reuse: false`
and `enable_kv_pool_rebalance: false`. Disable other cache tiers. Leaving
`host_cache_size` unset can create a host tier automatically. If any rank cannot
use the completion budget, the worker logs a warning and routes by prompt length.

The budget covers the E4M3 full-attention pool. It assumes the BF16 sliding
window and DSpark draft pools can serve the active batch. When customizing
`pool_ratio`, size those pools for the maximum concurrent batch, especially
for short prompts. Either pool can run out of pages before the global pool.
The planner reserves space for speculative steps, padding and the free pages
required to resume a request. Setting `max_util_for_resume: 1.0` removes the resume
reserve. The planner admits requests in queue order. It places each request
on the rank where the decode step cost increases least. A step waits for the
rank with the most requests and for the rank with the most KV. When that
plan would exceed the budget, the planner first prefers ranks that keep the
padded batch small and then the rank with the least KV. The planner also
places the benchmark disaggregated fill, with at most an equal share on each
rank. If the reserved KV cannot hold the rest of a stage, the fill admits
those requests without the planner, as for other models. The planner leaves
requests queued when no rank can fit them. Set realistic output limits
because large limits can reduce concurrency. If any request in the admission
window specifies a rank or has multiple return sequences, the whole window
uses the default routing path.

DP16 generation workers reserve BF16 staging for global K/V before sizing
the KV cache. With `enable_chunked_prefill: true`, a short chunk can attend
to the entire cached prefix. Each rank reserves 4 KiB per token up to
`max_seq_len` (512 MiB at 131,072 tokens or 4 GiB at 1,048,576 tokens).
Without chunking, the reservation is capped at `max_num_tokens`.
Both limits round up to whole 32-token pages.

With `TRTLLM_ENABLE_PDL=1`, the following paths can run during captured
verification. Batch sizes count requests per rank after graph padding.

* **TP8.** One kernel can compute the router logits and the shared
  expert's up projection. It serves 1–16 requests without replicas or with
  online replicas, and 5–16 requests with static replicas. `max_batch_size`
  sets the upper limit, from ten to sixteen requests.
  One launch then projects the shared expert down and routes the tokens.
  Static replicas can balance expert tiles for 5–16 requests, and online
  replicas for 1–16 requests. SM103 kernels project QKV for 2–4 requests
  and the attention output for 2–16 requests.
* **DP16.** For uniform batches of 1–12 requests on one NVLink fabric,
  each rank can send MXFP8 rows directly to the expert owners.
  Paired shared experts support up to 16 requests when the exchange
  has space for all nine rows per request on each rank. In these uniform
  verification batches, the target normalizes four rows per thread block
  and applies rotary positions on local layers. On global layers, the same
  launch appends the E4M3 K and V rows to their pages.
  The owners return BF16 partial sums for an FP32 reduction.
  Local routing can change the order of nearly tied experts.
  It sends the rows of CUDA-graph padding requests to no expert.
  Other batches use the gathered path. The residual kernel can prepare the
  MXFP8 inputs from seven requests, or six with paired shared experts.
  For 6–10 requests with paired shared experts, the kernel can use a
  four-CTA cluster per row. The cluster adds the attention output to the
  residual and prepares the MXFP8 expert inputs. Other layouts use the
  Triton kernel.
  With paired shared experts, the residual join sums both BF16 contributions
  in FP32 for all batches on this path. It then rounds the sum to
  BF16 before normalization.
  For 9–14 requests, band kernels project QKV and the attention output.
  Each SM sums the whole K of one band of output channels in FP32 and
  rounds once to BF16.

On DP16, uniform verification with 6–16 requests per rank can run a single
cooperative kernel for routed experts. The worker reserves its workspace only
if a CUDA graph batch size can use the kernel. It reads MXFP4 weights and MXFP8
activations. Pairs of ranks exchange BF16 rows for the shared expert through
the same workspace. The same launch runs this rank's half of the shared expert
over the rows of both ranks. Its up projection runs before the routed experts,
and its down projection runs between and after them. The down projection writes
the rows of the partner rank to the workspace of that rank, so no exchange follows
the launch. The residual join sums the two BF16 contributions in FP32.

This path requires the SM103a native library and the native PyTorch allocator.
Each GPU must have 152 SMs and support 76 resident two-block clusters.
All ranks check support before they reserve the workspace. It uses about
320 MiB per GPU before multicast alignment.
With 512 MiB alignment the allocation and pointer tables use about 514 MiB.
The exchange for other graph sizes remains available. A DP16 rank group that
cannot use the cooperative kernel keeps the standard exchange.

With the cooperative kernel and the overlap scheduler, DP16 generation
workers move experts between ranks to follow the routed load. The router
writes the slot that holds each chosen expert and counts the routes of
the local rows. Every 64 executor iterations, each rank adds its counts to
a decayed history. Every 256 iterations, the ranks sum their histories and
swap up to eight experts per layer between the busiest rank and less busy
ranks. All ranks compare a digest of the plan before they move the swapped
weights through the expert workspace. The moves pause the executor between
steps and use no additional memory. Cooperative steps compute the same
results bit for bit. Steps of up to five requests can round differently,
because each owner rank sums the BF16 partial results of other routes.
Routing declines DP16 deployments that set `moe_config.load_balancer`.

DP32 generation workers run these DP16 paths over 32 ranks on eight trays: the
cooperative expert kernel with eight routed experts per rank, the paired shared
expert, the online placement, the vocabulary shards (all 32 ranks for 1–4 requests
per rank, one tray for 5–12), the tray-split draft MLP and tray sampling.

Each DP32 rank also holds one replica slot per routed layer, about 2.1 GiB of
expert weights. The placement
copies hot experts that other ranks own into these slots. The router reads a copy
table: row `t` of rank `r` goes to copy `(t + r) mod n` of an expert with `n`
copies. A rebalance repacks a layer once its busiest rank has drifted by twice the
minimum gain since the layer's last packing. The packing gives copies to the
experts with the most routes per copy, at most four copies an expert, and places
every copy and primary on the least loaded rank with room. A rebalance moves at
most 4,096 primaries and copies. Cooperative steps compute the same results bit for
bit. Steps of up to five requests route to the primaries. If a rank cannot run the
launch with replica slots, loading stops with the reason.

DP32 has no fallback to the standard exchange or to a launch without replica
slots. Routing declines a DP32 deployment that lacks any of these and names
each one it lacks:

* aarch64 hosts, GPUs with 152 SMs (GB300) and MPI.
* Programmatic dependent launch (`TRTLLM_ENABLE_PDL` unset or 1), the overlap
  scheduler and the native CUDA allocator.
* A decode CUDA graph of 6–16 requests per rank.
* No deterministic or fault-tolerance mode, and `TRTLLM_FORCE_COMM_METHOD` unset.
* `TRTLLM_NVLINK_ONE_SIDED_A2A_SYNC_PROTOCOL` unset, `auto` or `sentinel`, and
  `TRTLLM_NVLINK_ONE_SIDED_A2A_WORKSPACE_MB` unset.
* `TRTLLM_NVLINK_ONE_SIDED_A2A_SENTINEL_MAX_TOKENS` unset or at least
  `9 * min(max(12, max_batch_size), 16)`, the rows of the largest verification step.
* `moe_config.tactic` unset and `use_low_precision_moe_combine` off.
* A checkpoint with `shared_intermediate_size` 8192 and `moe_intermediate_size` 4096.

The two layouts share a kernel for 512-token sliding attention. TP8 uses
it for 1–16 requests per rank and DP16 for 2–9. For 1–10 requests, TP8 passes
the raw QKV rows, and the sliding kernel applies the local q/k norm and RoPE
itself. For 10–16 requests per rank, DP16 uses one Triton launch and the native
trtllm-gen decode FMHA. The launch writes BF16 K and V rows to their window
pages and dense queries for the FMHA. In uniform verification batches, it first
normalizes and rotates the raw q and k rows. Other batch sizes keep the regular
attention path.

### DSpark

Split mode: the ModelCore is the target, and the engine's DSpark worker verifies, accepts and
drafts after its forward. It runs under attention TP and under attention DP, every request
with the same draft length (no confidence scheduling). The drafter checkpoint declares
`block_size` 8, so a step drafts eight tokens and the target verifies nine rows a request.

* The target hands the worker the residual stream after layers 1, 16, 31, 46 and 61 (the
  drafter config's `target_layer_ids`), before any norm. The worker's capture buffer holds
  it in bf16.
* If the GQA drafter omits `is_causal`, the shell enables causal attention
  inside each draft block.
  `_build_dspark` builds the drafter with `get_draft_model` and asks
  `get_spec_worker` to use `ErgoDSparkWorker`. The drafter shares the target's embedding and LM head.
* The drafter uses BF16 KV, including with FP8 target KV. A unified cache keeps
  separate BF16 draft layers.
* On paged TP8 generation workers, ranks exchange sampled draft blocks in
  full sampling mode. Single-token steps after the acceptance-rate gate and
  the DFlash block-sampler fallback still sample independently on each rank.
* On TP16, each rank samples its own draft block. The ranks do not exchange
  these samples.
* On DP8 context workers, the drafter proposes the first block of each
  context-only request after its last prompt chunk. It starts from the sampled
  first token and picks each draft token greedily through the Markov head. The
  block goes to the generation worker with the first token. The first
  generation step verifies the block against point masses at its tokens, so
  rejection sampling stays exact.
* On mixed-KV TP8 and DP16 generation workers, set `advanced_sampling_mode: full`
  and `enable_penalty: true` under `speculative_config` for batched verification.
  The verifier can read proposal slots directly for up to 12 requests per
  rank on TP8 and 16 on DP16.
  During logit editing, a low-temperature request can compute its row maximum
  from the edited tiles. The worker subtracts only finite maxima.
  In full sampling mode, TP8 can batch Markov draws for up to 10 requests
  and DP16 for up to 16 requests per rank. TP8 also splits the input
  projection of the drafter and can fuse its reductions with normalization.
  For up to 16 requests, its five draft layers share one expanded page table
  per step, and generation-only steps verify the target rows in place. One
  launch each builds the drafter's inputs and its paged indices, and the
  first draft layer keeps its residual in the step's noise block, not a copy.
  On captured CUDA graph steps with a `max_batch_size` of at most 16, TP8
  verifies and drafts batches of unseeded temperature-only requests on each
  rank's vocabulary shard. Eager steps use the replicated chain. One exchange
  round draws each draft position and the emitted token.
  Accepted prefixes and greedy rows match the replicated path, and sampled
  tokens follow the same distributions. Beside the
  verification, side streams check the verify rows for non-finite values and
  decode the draft page table. Once the verification's exchange kernels are
  launched, a side stream projects the captured target rows and their context
  K/V for the drafter. Beside the drafter layers, it computes the Markov bias of
  the first draft position. Other sampled batches
  stay replicated and first gather their requests' proposal columns from every
  rank. Guided decoding, `watermark_config`, deterministic mode
  (`FORCE_DETERMINISTIC=1` or deterministic PyTorch algorithms) and a
  `cuda_graph_config.sampling_variants` list without `temperature_only` keep
  every TP8 step on the replicated path.
* DP16 can shard projections for uniform captured batches with direct
  expert exchange. It splits the draft MLP within each tray for 1–16
  requests per rank. For these batches with multiple requests,
  one batched matrix multiplication computes the gate and up projections
  from views of the same weights.
  For up to 16 requests, the five draft layers can share one expanded page
  table per step when their block layouts match. One launch each builds the
  drafter's inputs and its paged indices, and the first draft layer keeps its
  residual in the step's noise block, not a copy.
  With penalties enabled and `acceptance_rate_window_size` unset or zero,
  the target and drafter can also split the vocabulary projection.
  Batches of 1–4 requests use all 16 ranks. Batches of 5–12 use one tray per group.
  With peer memory on SM103, the tray projections run a kernel of persistent CTA
  pairs that gives cuBLAS's FP32 logits bit for bit.
  With peer memory and the Markov sampler, captured steps of 1–12 unseeded
  temperature-only requests per rank verify and draft on the tray. Each member
  works on its quarter of the vocabulary for all four members' requests. The
  logits stay where they are projected. Requests can carry up to eight bad words,
  whose tokens each member bans in its quarter. Penalties, logit biases, more bad
  words, logprobs or logits post-processors keep the step on the request owners.
  A request whose latest proposals the tray does not hold is verified against
  point masses at its drafted tokens, which keeps the target distribution.
  Accepted prefixes and greedy rows match the owners' chain, and sampled tokens
  follow the same distributions. At its first step the tray allocates about
  0.3–0.5 GB per rank, depending on the slot count, for its proposal store,
  probabilities and Markov bias. With a guided decoder, every step stays on the
  request owners.
  On one NVLink fabric, the split projections exchange their rows, vocabulary
  shards and partial sums through peer memory: about 230 MB per rank for the
  vocabulary projection and 17 MB for the draft MLP. Without peer memory, they
  use NCCL, and the draft MLP splits only for 1–10, 14 or 16 requests.
  While the target logits move between ranks, a side stream projects the
  captured target rows and their context K/V for the drafter. While the
  draft logits move, it computes the Markov bias of the first draft position.
  Leave `TRTLLM_FORCE_COMM_METHOD` unset to allow these MPI paths.
* Set `max_draft_len` to 8, the drafter's block size. The worker refuses any other value at
  its first step.
* Set `max_batch_size` below the default of 2,048 to limit the drafter's
  sliding-window scratch memory.
  Use the following example for aggregate TP4. For disaggregated workers,
  follow the [local batch limits](#load-time-cache-policy-for-disaggregated-workers).

```yaml
max_batch_size: 32
speculative_config:
  decoding_type: DSpark
  max_draft_len: 8
  speculative_model: /path/to/Ergo-dspark
```

On TP8 and DP16 mixed-KV generation workers, `FORCE_DETERMINISTIC=1` or
deterministic PyTorch algorithms disable direct slot verification, batched
DP16 Markov sampling and DP16 projection sharding. Routing declines DP32 in
these modes. The single-request TP16 worker keeps its slot verification.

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

### Static expert replicas on two or four GB300 trays

By default, each EP rank loads only its own experts. On TP8/EP8,
replicas require about 67 GiB of additional weights per rank.
Use the following configuration with TP8/EP8 or TP16/EP16.

```yaml
moe_config:
  load_balancer:
    mode: standard
    num_slots: 512
    layer_updates_per_iter: 0
```

The loader derives the placement for each of the 63 MoE layers.
Each rank loads its own contiguous expert window, then the window of its
left neighbor in the ring. Each window contains 32 experts at EP8 or 16
at EP16. If you specify `initial_global_assignments`, all 63 layers must
match this order.

Aggregate decode selects a copy of each expert for steps of up to 36 rows.
On paged TP8 generation workers with CUDA graphs and PDL enabled, decode
steps of up to 36 rows select a copy by counting eight-row tiles. Captured
verification batches of five to sixteen requests use 16-row tiles. For these
batches, the router moves experts only if it decreases the maximum tile count.
Each rank uses the same route counts to choose between the owner and its
neighbor's copy. Other steps, including prefill, use the original owners.
The TP8 generation worker requests whole-row joins only when its eight ranks
form the full MPI session. On 152-SM GPUs with PDL and CUDA graphs enabled,
each verification row can use one block for the projection sum and residual update.
After the experts, that block also normalizes, weights and sums the row's expert routes.
When a join's rows leave too few blocks for separate reductions, the block of each row's
owner rank reduces that row. This occurs above 117 rows in a MoE join and above 135 rows in
an attention join. The two exchange buffers cover the largest verification step that
`max_batch_size` allows: about 11.6 MiB per rank at ten requests or fewer, and 18 MiB at sixteen.

With `FORCE_DETERMINISTIC=1`, repeat the same batch for
reproducibility. Changing the batch can change kernel selection, replica
routing and BF16 rounding. Greedy output can therefore change with the other
requests in the batch.

### Online expert replicas on TP8 generation workers and TP16

Online replicas copy fewer experts than static replicas and follow the live traffic.
Use the following configuration on a paged TP8/EP8 generation worker or on TP16/EP16,
aggregate or a single-request generation worker. The deployment must keep the overlap
scheduler and run under MPI. The TP8 worker must also capture CUDA graphs and enable PDL.
Deterministic mode (`FORCE_DETERMINISTIC=1` or deterministic PyTorch algorithms) declines
online replicas, because a rebalance can change the rounding of a repeated batch.

```yaml
moe_config:
  load_balancer:
    num_slots: 384
    layer_updates_per_iter: 1
```

Each rank holds `num_slots / ep_size` slots: its own window of 32 experts at EP8 or 16 at
EP16, then replica slots for experts of its left neighbor's window. The replica count must
be even and smaller than the window. With 384 slots, each TP8 rank holds 16 replicas and
each TP16 rank holds 8. Each replica adds about 2.1 GiB of weights per rank. Any positive
`layer_updates_per_iter` selects online replicas. The ModelCore moves them on its own
schedule, and the engine creates no load balancer for them.

The slots first hold the last experts of the left neighbor's window. If you specify
`initial_global_assignments`, all 63 layers must match this order. The decode balancers
count the route tiles of each expert on every rank. Every 64 executor iterations, the
ranks add these counts to a decayed history. Every 256 iterations, the ranks replace a
replica with an expert of the same window that the history shows at least 25% busier.
All ranks compare a digest of the plan before they move weights. The owner copies an
expert through a 512 MiB multicast buffer, and its right neighbor reads it into the slot.
The copies pause the executor between steps, usually for a few milliseconds.

The balancers move only replicated experts, so routing does not change, and each copy
computes the same rows as its owner. A route on another rank can change the BF16 rounding
of the partial sums, as with static replicas. On TP8, steps of one to four requests route
from the joint shared and router projection, then assign replicas by counting eight-row
tiles. Steps of five to sixteen requests count 16-row tiles, as with static replicas. On TP16,
the replica router assigns replicas by counting eight-row tiles for steps of up to 36 rows.
Larger steps and prefill use the owners.

### Global target KV storage for aggregate DSpark

The default cache uses BF16. Set `TRTLLM_ERGO_GLOBAL_KV_CACHE_DTYPE=fp8` at
load time to store global target K/V in unit-scale E4M3. Queries, sliding-window
K/V, draft K/V and draft weights stay BF16. Local prefill stages cached K/V as BF16.
The shared-head path transfers global pages in E4M3 and widens them to BF16 before attention.
Decode reduces split outputs and log-normalizers in FP32.

Use standalone eight-token DSpark with breakable prefill, the TRTLLM attention
backend for target and draft, and a fixed V2 cache with 32-token pages and
`kv_cache_config.dtype: auto`. Aggregate workers have no cache transceiver or
disaggregated role.

On four-GPU trays, the 64 query heads and eight KV heads map as follows.

| TP and EP size | Trays | Query heads per rank | KV heads per rank |
| --- | --- | --- | --- |
| 4 | 1 | 16 | 2 |
| 8 | 2 | 8 | 1 |
| 16 | 4 | 4 | 1 shared by each pair of adjacent ranks |

At TP16, each rank loads its own copy of the complete KV head. Ranks `2r` and
`2r + 1` serve the first and second four queries for KV head `r`, respectively.

### Single-request TP16

These paths use the four-tray aggregate DSpark layout above, or the TP16 generation worker,
with attention TP16, EP16 and `max_batch_size: 1`. A single active request in a larger batch does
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
