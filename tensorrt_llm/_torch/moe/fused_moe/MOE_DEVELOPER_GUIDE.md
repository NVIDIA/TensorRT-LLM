<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Developer Guide

## Architecture

### MoE Layer in Model

```text
Input Hidden States
       │
       ├──────────────────────┐
       │                      │
       ▼                      ▼
   fc_gate (Router)     Shared Expert (optional)
       │                      │
       ▼                      │
  Fused-MoE                   │
  ┌─────────────────────┐     │
  │ Routing (topK, etc) │     │
  │         │           │     │
  │         ▼           │     │
  │   MoE Backends      │     │
  │  (FC1→Act→FC2)      │     │
  │         │           │     │
  │   Apply Weights     │     │
  └─────────────────────┘     │
       │                      │
       ▼                      ▼
    Combine Outputs (sum) ◄───┘
       │
       ▼
  Final Hidden States
```

### ConfigurableMoE: The Orchestrator

`ConfigurableMoE` composes independent components via composition (not inheritance) and **owns module lifecycle** (backend construction, weight loading, comm-strategy creation, `repeat_idx` advancement, DWDP record). Forward-time execution is delegated to a **scheduler**:

```text
ConfigurableMoE
├── Backend           (pure computation: routing → quantize → FC1 → act → FC2)
├── Communication     (distributed, optional: dispatch tokens → compute → combine)
├── EPLB              (optional: dynamic expert migration across GPUs)
├── DWDP              (optional: bind composite-VA weights; no EP communication)
└── MoEScheduler      (forward-execution strategy: chunking, EPLB hook ordering,
                       comm orchestration; selected by backend.scheduler_kind)
```

`forward_impl` is thin — it resolves `output_dtype`, delegates to `self.scheduler.forward(...)`, then runs wrapper-level bookkeeping that both schedulers share:

```python
def forward_impl(self, x, router_logits, ...):
    if self.enable_dwdp:
        self.dwdp_manager.wait_and_bind(self.backend, self.layer_idx)
    outputs = self.scheduler.forward(x, router_logits, ...)
    if self.enable_dwdp:
        self.dwdp_manager.finish_layer(self.layer_idx)
    self.repeat_idx = (self.repeat_idx + 1) % self.repeat_count
    return outputs
```

### Scheduler Selection (`MoESchedulerKind`)

Each backend declares one of two scheduler kinds via the `scheduler_kind` class attribute (defined on `MoE` base, default `EXTERNAL_COMM`):

| Kind | Scheduler class | Used by | Cross-rank EP exchange |
|------|-----------------|---------|------------------------|
| `EXTERNAL_COMM` | `ExternalCommMoEScheduler` | Cutlass, DeepGemm, CuteDSL, DenseGEMM, TRTLLMGen, Marlin | Host issues `Communication.dispatch` / `.combine` outside the MoE kernel; supports per-chunk EPLB hooks and multi-stream chunk overlap |
| `FUSED_COMM` | `FusedCommMoEScheduler` | DeepgemmCudaW4a8Mxfp4Mxfp8Impl, TrtllmCutedslMegaMoeNvfp4Impl, TrtllmCutedslMegaMoeBf16Impl | Comm is fused into the backend kernel via SymmBuffer / NVSHMEM-equivalent peer-pointer mapping; no host comm; lockstep chunk launches; EPLB stats AllReduced by the load balancer, joined before the kernel launch |

The two paths have *deliberately opposite* invariants (`use_dp_padding` honored vs ignored, ADP padding kept vs stripped, empty-chunk substituted vs zero-token kernel launch, multi-stream overlap allowed vs forbidden). See `moe_scheduler.py` class docstrings and `MOE_SCHEDULER_DESIGN.md` for the full contract.

### DWDP execution boundary

DWDP is wrapper-owned lifecycle, not a scheduler or backend variant:

```text
Executor construction
  → ConfigurableMoE decides, once its backend exists, whether DWDP manages
    the layer (CuTeDSL, NVFP4, no locality domain): a managed layer is sized
    to this rank's ExpertPartition range and registered; any other layer
    keeps the full expert table and is recorded with the manager, whose
    setup logs the count per reason (the first layer of each backend and
    reason warns at once). No layer of a DWDP mapping
    (moe_tp_size = moe_ep_size = 1) exchanges tokens: each rank computes
    its own
  → after weight loading: DwdpManager.setup
      → dense DWDP first (models with dense roots): setup collective #1 on
        every rank, which compares enable_dense; with it on, #2-#6 follow
        and the commit frees the replicated dense weights
      → then expert DWDP: partition handshake, VMM transport + composite VA
        + page pool (the prefetch ring), on the copy stream dense DWDP runs
        on, weight manager, then the vote that exchanges the small expert
        parameters (_exchange_expert_scalars) and the backend fixup
      → the committed dense runtime goes to the attached DenseDwdpManager

PyExecutor forward start
  → DwdpManager.start_forward(): the dense weights of the first two layers,
    then the experts of the first MoE layers, unless the previous pass
    already prefetched them
  → ConfigurableMoE.wait_and_bind(composite VA)
  → MoEScheduler.forward(... ordinary CuTeDSL kernel ...)
  → main stream joins scheduler auxiliary work
  → DwdpManager records current-slot consumption
  → prefetch the next MoE layer in the cyclic sequence whose slot is now free
    (the last layers of a pass prefetch the first layers of the next pass)

Control action (weight update, sleep/wakeup)
  → DwdpManager.invalidate_prefetch()

Executor shutdown or construction rollback
  → release dense DWDP (zero-size dense weights, slots and row store)
  → detach model references
  → synchronize outstanding device work
  → release composite VA, page pool, transport, and MPI sub-communicator
```

`modules/dwdp/` owns the shareable CUDA VMM transport, MNNVL fabric
allocations on GB200, composite mappings, page pool, copy stream, and event
protocol. `ConfigurableMoE` owns wait/bind/record placement so those calls
happen once per layer rather than once per scheduler chunk. Schedulers must not
perform DWDP lifecycle calls.

`ExpertPartition` (`modules/dwdp/specs.py`) is the only source of every
rank's expert range `[start, end)`. `DwdpManager.expert_partition` computes it
from `DwdpConfig`, `dwdp_size` and the layer's expert count;
`MoE._init_dwdp_expert_layout` sets a managed layer's `slot_start`,
`slot_end` and `expert_size_per_partition` from it before the backend sync and
`create_weights`, and `setup_dwdp` and the transport read the same table. Ranks
may store different counts: the balanced default stores `floor` or `ceil` of
`num_experts / dwdp_size` experts per rank. `ConfigurableMoE._decide_dwdp`
makes the decision, since eligibility needs the backend; `MoE.__init__` leaves
every layer with the full table. After setup, `fixup_moe_backends` widens a
managed layer to the composite-VA view (`ep_size = 1`, `[0, num_experts)`).

Dense DWDP (`dwdp_config.enable_dense`, which row-shards the replicated dense
weights of the MoE decoder layers the same way) is owned by `DenseDwdpManager`
(`modules/dwdp/dense/manager.py`), which the model's decoder-layer hooks reach
through `get_global_dense_dwdp_manager()`. With expert DWDP, `DwdpManager`
builds the dense manager and drives it: dense DWDP shards over the DWDP group,
and the hooks enqueue each layer's dense weights on the same copy stream two
layers ahead, and those of the first two layers of the next pass at the end of
a pass, as the expert prefetch does. `DwdpManager.start_forward` enqueues the
dense weights of the first two MoE layers before it starts the expert
prefetch, unless the previous pass already enqueued them; after an aborted
forward it leaves both to the model's forward entry
(`DenseDwdpManager.ensure_primed`). That entry does the same in every forward,
also those the executor loop does not start (warmup, KV-cache estimation);
after an aborted forward it first resets the dense slots, then the expert
prefetch restarts its sequence. Without expert DWDP
(`dwdp_config.enable_experts: false`), dense DWDP runs standalone on an
attention-DP instance (`tp_size > 1`): the executor creator builds the dense
manager, which shards over the attention-DP group on its own copy stream. The
non-overlap executor loop primes it before each forward, and the model's
forward entry primes any forward the loop did not, so the overlap scheduler,
whose loop does not prime, is allowed there. In both modes `ConfigurableMoE`
is unaware of dense DWDP: with expert DWDP it keeps the wait/bind/finish
protocol above unchanged; standalone it runs without DWDP (expert-parallel
experts, no wait/bind/finish).

The composite mapping exposes the full expert table through the backend's
ordinary weight attributes, so DWDP returns `None` from
`_create_comm_strategy_auto` and continues through the `EXTERNAL_COMM`
CuTeDSL scheduler without dispatch/combine. `DwdpConfig.contention_opt=True`
changes only remote-copy submission: it uses a cached, peer-interleaved
`cudaMemcpyBatchAsync` plan instead of the default per-peer tensor copies.

The currently supported activation path is NVFP4 + CuTeDSL, TP=1 per context
worker, an MPI worker launch, overlap scheduling disabled, and no EPLB on the
same MoE path. Rubin SM107 also requires `use_fused_finalize`. Treat these as
supported-path constraints; the CuTeDSL/NVFP4 activation predicate is not a
comprehensive early-validation layer for every incompatible feature.

### External-comm execution flow (most backends)

`ExternalCommMoEScheduler._forward_chunk_impl` runs per chunk:

```text
[EPLB start_wait_gpu] → routing (or backend.try_route_with_sort) → [EPLB done_wait_gpu + update_statistic + route]
  → [comm.prepare_dispatch (NVLink2-sided)] → quantize/dispatch (adaptive order)
  → backend.run_moe → [EPLB start_set_cpu] → [unfinalized_combine_fn]
  → comm.combine → [EPLB done_set_cpu]

Adaptive quantize/dispatch order (gated by comm.supports_post_quant_dispatch()):
  Post-quant flow: quantize_input() → comm.dispatch()   (send quantized data)
  Pre-quant flow:  comm.dispatch() → quantize_input()   (send raw, quantize locally)
```

EPLB hooks fire only at the first/last chunk of the first/last `repeat_idx`. Multi-stream chunk overlap is enabled when `not enable_alltoall and aux_stream is not None`, unless the backend declares `input_requirement.run_moe_reuses_buffers`: its `run_moe` returns a view of a buffer the next call overwrites and keeps scratch across calls (the B12x leaves, whose `B12xMoEWrapper` output buffer is also shared across layers). `ExternalCommMoEScheduler` then runs its chunks on one stream and copies every chunk but the last out before the next chunk runs — the trailing `torch.cat` copies the last one. `FusedCommMoEScheduler` copies every chunk but the last, so it refuses a backend that declares the field because the caller receives the last chunk uncopied. A backend that declares `input_requirement.run_moe_requires_coresident_grid` (the MXFP8 fused FC12 leaf, a persistent grid whose FC2 tiles wait on FC1 tiles of the same launch) also runs its chunks on one stream, without the copies: two such grids in flight on different streams could each hold part of the GPU and deadlock.

Routing may come from one kernel that also writes the backend's `moe_sort` tables. `ConfigurableMoE.sort_routing_applies` decides once whether that can happen: the routed ids reach the rank unchanged (no comm strategy, EPLB or `apply_router_weight_on_input`) and the backend `consumes_sort_tables()` (`TrtllmCutedslGroupedGemmNvfp4Impl` and `TrtllmCutedslFusedFc12Nvfp4Impl`, both without a slot remap). Then, for forwards without `routing_aux`, the scheduler routes through `backend.try_route_with_sort(router_logits)`, which forwards to `routing_method.apply_with_sort(...)` for the backend's expert range; the tables reach `run_moe` as `MoERunContext.sort_tables` and the backend runs on them when their tile is the tuned one. `DeepSeekV3MoeRoutingMethod` serves ungrouped fused top-16 routing with `trtllm::noaux_tc_route_sort` (`moe/kernels/blackwell/kimi_k3_routing.py`: up to 256 tokens, any multiple of 128 experts up to 1024, SM100/SM103/SM107, bitwise `noaux_tc_op` + `moe_sort`)

A staged routing override (e.g. the layer-wise benchmark's balanced replacement) must cover `apply_with_sort` as well: while `sort_routing_applies` lets it, the scheduler routes through that method, so replacing only `apply` leaves the override unexercised — `tools/layer_wise_benchmarks/runner.py`'s `replace_routing_method_ctx` patches `apply_with_sort` to decline and thereby routes every forward through the replaced `apply`.

`MoESortTables` is the decode-time hand-off to a backend's `run_moe` (the sorting kernel wrote the tables for the ids it produced). `PreroutedRouting` is the other hand-off — routing a *caller* computed for one `run_moe` of an impl that declares `supports_prerouted_routing` (the TRT-LLM-Gen decode front): eager, stricter (one chunk, no comm) and table-format-specific. They are not interchangeable; folding them into one hand-off (covering `PreroutedRouting`, `MoESortTables` and the `MoERoutingTables` hand-off proposed in #21438) is tracked as TRTLLM-17649, under the TRTLLM-14607 MoE refactor epic — for now a producer that owns the whole front builds `PreroutedRouting` and a backend-side sorting forward builds `sort_tables`..

`EngineRouting` (a `PreroutedRouting` subtype) is the decode MoE engine's hand-off: with `candidates` (the router GEMM's per-128-expert top-k keys, `[num_tokens, num_experts / 128, top_k]` int32) the routing is not done yet. Only the decode MoE engine (`trtllm_gen.decode_moe`, `ENGINE`) consumes it: it routes the call itself and writes `tables`, `topk_ids` and `topk_weights` before it reads them, and the FP4 op raises for any other kernel; `decode_moe.engine_routes` is the condition under which the decode front builds one. Nothing may read those tensors before the op returns.

`MoERunContext.lamport_fc2_out` is the hand-off to a caller whose all-reduce polls the un-finalized FC2 rows (the MNNVL MoE-output fold). It is passed only to one un-finalized chunk without communication of a backend that declares `takes_lamport_fc2_out` (`TrtllmTrtllmGenNvfp4Impl`). Such a `run_moe` may write its FC2 rows into the buffer and then returns that buffer as the rows (the `ENGINE` and `CUTE_FC2` decode kernels); otherwise it returns rows of its own and leaves the buffer untouched (`CUBIN`), and `decode_moe.rows_in_lamport` tells the two apart. `decode_moe.LamportFc2Buffer` owns the protocol: the buffer holds 0xFFFFFFFF wherever FC2 has not written, the kernels write each word of a real row exactly once with a value that is never 0xFFFFFFFF, and the all-reduce resets each word it reads. Because a custom-op output may not alias an input, the FP4 op returns an empty first output for rows it wrote into the buffer and `moe_op_backend` substitutes the buffer.

`MoEDecodeOptions` (`impl_contract.py`) is how a model declares MoE decode kernels at construction, through `model_config.extra_attrs[MOE_DECODE_OPTIONS]`: decode-step tuning buckets and the decode kernels of the TRTLLM-Gen FP4 op (`fp4_block_scale_moe_decode_runner`, `decode_moe.select`: `ENGINE`, `CUTE_FC2`, `CUBIN`), the engine's early release rows, the CuTe DSL evict-first FC2 rows, the TRTLLM-Gen BF16 decode MoE engine (`bf16_decode_engine`), `cute_fc2_rows` (without `tuning`, un-finalized attention-TP calls of up to that many rows run the CuTe FC2 alone, `decode_moe.cute_fc2_opt_in`, on the NVFP4 op's routing-table entries too; the MXFP4 x MXFP8 op `mxe4m3_mxe2m1_block_scale_moe_runner_ext` takes it from its caller, `moe_lowm_fc2` in `mx` mode), `one_cluster_route` (the TRTLLM-Gen NVFP4 leaf routes table launches of the shapes `dsv4_route_one.applies` takes in one cluster), and the SM103 native low-M options (`sm103_lowm_moe_rows` for native SM103 tcgen05 FC1/FC2 up to that many rows, `sm103_lowm_route_quant` for native Split-K route+quant, and `sm103_fast_shared_fc1` for swap-AB FP8 shared-expert FC1+SwiGLU). The SMs the decode engine leaves to a shared expert are not an option: the model asks for them per forward through the hook below. The defaults are the stock paths, which every model that declares nothing keeps.

A model that orders work around the routing asks `ConfigurableMoE.routes_with_sort_tables(num_tokens)` instead of re-deriving these conditions. Likewise, a producer that can emit the routed experts' NVFP4 input (e.g. from a GEMM epilogue) asks `ConfigurableMoE.nvfp4_input_scale(num_tokens)`: the global scale of an `Fp4QuantizedTensor` input (linear scale factors) that the forward takes as is, or `None` when the forward needs an unquantized input (the backend declares no `MoEImplBase.prequantized_nvfp4_input_scale()`, or a comm strategy, EPLB, `apply_router_weight_on_input` or more than one chunk). `ConfigurableMoE.quantize_nvfp4_input(x)` quantizes as the backend would.

A model that runs other work on a side stream while the routed experts run (e.g. a shared expert) asks the backend, once per forwards's launch, to keep SMs free of its persistent grid: `backend.reserve_sms_for_concurrent_kernels(num_sms)` returns the SMs applied to that launch (default 0: declined). Ask for the shared work's count only while it runs beside the routed grid (multi-stream); an in-order launch hands 0 so the grid keeps every SM. The paired confinement is torch's SM carveout, which only GEMM launches issued through torch's cuBLAS (`F.linear`) honor — a CuTe DSL shared GEMM ignores it, and a model whose shared projections take those paths must not reserve SMs for them. `TrtllmCutedslFusedFc12Nvfp4Impl` applies the count to the fused FC12 kernel (`reserved_sms` of `trtllm::cute_dsl_nvfp4_fc12_fused_rubin`, alongside `cute_dsl_utils.sm_reserve()`). The TRTLLM-Gen NVFP4 leaves apply it to the decode MoE engine's persistent grid (`decode_spare_sms` of `trtllm::fp4_block_scale_moe_decode_runner`, ceiling `decode_moe.ENGINE_SPARE_SMS`, only where the model declares the decode kernels); the engine and the CuTe FC2 also leave out `cute_dsl_utils.sm_reserve()`.

`unfinalized_combine_fn` is a constructor argument (`create_moe(..., unfinalized_combine_fn=...)`) for a model that needs a per-`(token, expert)` transform applied to each expert output *before* the top-k sum. Once registered it runs on **every** `do_finalize=False` forward, with or without a comm strategy, so the forward's return type (dense tensor vs. unfinalized triple) depends only on static config. Under a comm strategy the scheduler runs it on the dispatched rows and the combine reduces already-finalized partials — equal to finalizing after the combine, because each term depends on one row alone and non-local slots contribute exact zeros. That reordering is only sound for a combine that is an unweighted row sum over a dense per-token tensor; `DeepEPLowLatency.combine` is not one (it consumes expert-major rows and applies the routing weights itself), which is what `Communication.supports_finalize_before_combine()` declares. `ConfigurableMoE.validate_backend` rejects at construction: a backend without `supports_unfinalized_output()`, a comm without `supports_finalize_before_combine()`, and `apply_router_weight_on_input`. With no hook registered, `do_finalize=False` plus a comm strategy stays a named runtime refusal instead of a crash inside the comm layer.

### Fused-comm execution flow (MegaMoE-style)

`FusedCommMoEScheduler._forward_chunk` runs per chunk:

```text
[EPLB start_wait_gpu]
  → backend.set_adaptive_launch_tokens(max(all_rank_num_tokens), output_dtype=...)
  → routing (or the fused route+quant, which writes the launch bucket)
  → [EPLB done_wait_gpu + update_statistic + route]
  → backend.quantize_input (skipped after the fused route+quant and under supports_fused_prepare)
  → [EPLB wait_for_statistic_allreduce, for a backend without takes_before_launch]
  → backend.run_moe (CuteDSL: staging → MoERunContext.before_launch: join the EPLB statistic AllReduce;
                     → fused dispatch+GEMM+act+GEMM+combine)
  → [EPLB start_set_cpu + done_set_cpu]
```

No external `Communication.dispatch` / `.combine`. Zero-token chunks still launch the kernel so peer EP ranks can cross the in-kernel NVLink barrier.

With `TRTLLM_ENABLE_DUMMY_ALLREDUCE=1`, `_run_chunks` inserts a dummy NCCL
all-reduce before and after each chunk's `_forward_chunk` (routing, quantization
and `backend.run_moe`), including zero-token chunks. It brackets the chunk, not
`run_moe`, so a `_forward_chunk` override that launches the kernel itself (the
GLM Rubin direct stage) issues the same collectives as its idle peers. Set the
variable consistently on all ranks before constructing the model. This profiling
switch aligns ranks around the whole fused dispatch/compute/combine; it cannot
isolate dispatch and combine inside the kernel. It is off by default and adds
synchronization overhead when enabled. The dummy all-reduce always uses NCCL,
whatever `allreduce_strategy` the model sets.

Padding rows: the decoder runner writes how many of a forward's requests are real into a live-row word (`moe/live_rows.py`). Every MegaMoE CuteDSL path that stages a bucket reads it on the device and stages the rows after them as expert -1 with weight 0: the default one-launch staging (`trtllm::megamoe_stage_inputs`), the route staging of the copy path (`trtllm::megamoe_stage_routes`) and the DeepSeek-V4 fused route+quant (`dsv4_route_nvfp4_quant(live_row_word=...)`), for buckets whose kernel's top-k reduce masks such routes (`masks_invalid_combine_slots`, the SM100/SM103 kernel): the kernel neither routes nor computes those rows, a fused shared expert (`megamoe_fuse_shared_expert`) included, since it reads the same word, and writes them zero. The word holds only for a launch over the rank's whole forward, rows request-major with padding last. A launch over part of a forward runs inside `live_rows.part_of_the_forward()` (the scheduler does this for every chunk when a forward splits into several), and under Helix CP + attention DP, where each CP rank's MoE runs on a slice of the rows, the engine registers no word. EPLB statistics still count the dropped rows. For debugging, `TRTLLM_MEGAMOE_KEEP_PADDING_ROWS=1` (read when the engine is built) registers no word either, so every row is kept without a rebuild.

`run_moe` may return a view of a persistent workspace that later MoE launches rewrite. The MegaMoE CuteDSL leaves return rows of their adaptive bucket's combine region, which at EP > 1 every layer with the same layout shares and a zero-token launch may rewrite whole. So `_run_chunks` copies every chunk's output except the last before the next chunk launches, and `forward` concatenates the chunks after the last launch. The copy needs no event or host sync: local writers queue behind it on the stream, and peers write the region only for tokens this rank has published, which each launch does in its first kernel, a non-PDL token-comm kernel that starts after the copy. The only chunk of a single-chunk forward is not copied, so the caller must consume the output before the next MoE launch.

The DeepGEMM kernel's in-kernel barriers trap when a peer is late; their timeout is relaxed during warmup, see [Communication timeouts](#communication-timeouts).

### Communication timeouts

Several MoE communication kernels wait for their peers inside the kernel and trap once a peer is late by more than a device-side timeout. The trap is a sticky CUDA error, so every waiting rank dies. During warmup, one-time per-rank work (kernel JIT, autotuning, module loading) can delay a healthy rank by minutes with no collective in between, so these timeouts are relaxed while the engine warms up:

- `moe_comm_timeout_guard.py` owns the process-wide `MoECommTimeoutGuard`. It resolves two budgets, `TRTLLM_MOE_COMM_WARMUP_TIMEOUT_SEC` (default 1800 s) and `TRTLLM_MOE_COMM_TIMEOUT_SEC` (default: each library's native timeout), and on each transition pushes the current one to every registered `MoECommTimeoutProxy`. `CommunicationFactory.create_strategy` resolves the budgets before it tries any strategy, so an invalid value fails there instead of reading as an unavailable backend. The NVLinkOneSided-only names `TRTLLM_MOE_A2A_[WARMUP_]TIMEOUT_SEC` and `TRTLLM_NVLINK_ONE_SIDED_A2A_[WARMUP_]TIMEOUT_SEC` are deprecated aliases that now apply to every backend.
- The model engine's outermost `warmup_scope()` calls `set_moe_comm_warmup` on entry and on exit. Captured graphs keep the timeouts that were current at capture, so every decode graph is captured with the serving timeouts: the decoder passes `moe_comm_serving_timeouts(quiet=True)` as `capture_scope` to `CUDAGraphRunner.capture()` (no scope by default), which enters it before each stream capture begins and leaves the eager forwards before it outside, and the two-pass capture also runs its whole capture pass inside `moe_comm_serving_timeouts()`. Switching while a CUDA graph is being captured raises.
- With `TLLM_CUDA_GRAPH_SKIP_WARMUP_PASS=1` the decoder captures in one pass: each shape's eager forward (its first in that executor) keeps the warmup timeouts, each capture switches to the serving ones (logged at DEBUG), and the ranks line up before each replay that follows a capture, since that replay waits for its peers under the serving timeouts.
- One backend raises its bound locally inside the serving-timeout capture: per-layer dynamic EPLB with `planner: halo_r` under breakable prefill graphs. The breakable runner warms each bucket up eagerly (two forwards) before capturing it, inside the serving-timeout pass, and a peer's one-time work on that path (JIT compilation, module loading) can delay the first of them by minutes. So the first eager launch of each HALO-R layer at each routed-token count waits at least the warmup bound (`HaloRRelayEndpoint.submit_fused`, which takes the bound from `SchedulerSpinBound.warmup_cycles`). Captured launches, and so every replay, keep the serving bound, and launches outside a breakable region keep the guard's value. A change to the guard's capture pass or to the breakable runner's warmup must keep this exception in step.
- Each backend with such a timeout registers a proxy when it is constructed. The guard holds proxies weakly, so the backend must keep its proxy alive:

| Backend | Proxy applies the timeout through | Native serving timeout |
|---------|-----------------------------------|------------------------|
| NVLinkOneSided | `torch.ops.trtllm.moe_a2a_set_timeout`; copied into launch arguments | 300 s |
| DeepGEMM MegaMoE | `deep_gemm.set_barrier_timeout_seconds` (`3rdparty/patches/deepgemm_configurable_barrier_timeout.patch`); a kernel argument | 60 s, or `DG_JIT_BARRIER_TIMEOUT_SECONDS` |
| DeepEP normal kernels | `deep_ep.set_timeout_seconds` (`3rdparty/patches/deep_ep_runtime_timeout.patch`); a device variable read at execution | ~100 s |
| NcclEP | `nccl.ep.Group.set_timeout_ns`, one proxy per group (`3rdparty/patches/nccl_ep_group_timeout.patch`); copied into launch arguments | `NCCL_EP_TIMEOUT_MS`, else `GroupConfig.timeout_ns`, else ~100 s |

Timeouts are nominal: NVLinkOneSided, DeepGEMM and DeepEP convert seconds at an assumed 2 GHz SM clock, while NcclEP uses the device's clock rate.

### Communication checkpointing

A strategy whose native workspace must follow executor sleep/wakeup implements
the runtime-checkable `CheckpointableCommunication` protocol (`base.py`).
`checkpoint_resource_key()` identifies wrappers that share one workspace, so the
executor calls `checkpoint_prepare()` / `checkpoint_restore()` once per
resource. Discover strategies through the protocol, never through concrete
strategy checks or private workspace attributes. The executor request queue
owns admission around the checkpoint and reopens it only after a complete
wakeup.

### Core Design Principles

1. **Composition over inheritance** — Backend, Communication, EPLB, and Scheduler are independent, composable components
2. **Any Backend × Any Communication × EPLB On/Off** — All valid combinations should work (subject to `can_implement` and `scheduler_kind`)
3. **Backend = pure computation** — No communication logic, no EPLB logic inside backends
4. **Communication is pluggable** — `EXTERNAL_COMM` backends pick a strategy via `CommunicationFactory` based on hardware/workload; `FUSED_COMM` backends bypass external comm entirely
5. **Backend declares capabilities** — `can_implement(p, d)` is the single source of truth for what a backend supports, and it is a **pure function** of its two arguments (see [Backend Selection](#backend-selection)); the resolver holds no capability knowledge of its own
6. **Backend declares scheduler** — `scheduler_kind` class attribute selects the forward path; lifecycle code stays generic, forward path stays specialized
7. **One class per identity** — a registered implementation is one `provider.technique.kernel_name.quant` id serving one quantization format for the life of the layer (see [Canonical Examples](#canonical-examples))

## Architecture Transition (IMPORTANT)

The codebase is transitioning between two architectures:

| | Old Path | New Path |
|---|---|---|
| Entry | `XXFusedMoE` (e.g., `TritonFusedMoE`) | `ConfigurableMoE` + `XXBackend` + `MoEScheduler` |
| Communication | Embedded inside each backend | Separated into `communication/` (or fused into kernel for `FUSED_COMM`) |
| Forward execution | Inline in backend | `MoEScheduler` (`moe_scheduler.py`) |
| EPLB | Not supported | Available on EPLB-capable backends |
| Status | Being replaced | Active development |

ConfigurableMoE currently supports these backends (`create_moe.py`):
- the `CutlassFusedMoEBase` leaves, the `TrtllmGenFusedMoEBase` leaves,
  `DeepgemmCudaFp8BlockScalesImpl`, the `CuteDslFusedMoEBase` leaves, the two
  B12x leaves, `TrtllmCutedslFusedFc12Nvfp4Impl`,
  `TrtllmCutedslDenseGemmNvfp4Impl`, `DeepgemmCudaW4a8Mxfp4Mxfp8Impl`,
  `TrtllmCutedslMegaMoeNvfp4Impl`, `TrtllmCutedslMegaMoeBf16Impl`, the
  `MarlinFusedMoEBase` leaves

Still on old path (standalone, with embedded communication):
- `TritonFusedMoE`, `VanillaMoE`

**Rule: All new features should target ConfigurableMoE + Backend + Scheduler architecture.**

## File Map

This map says where each kind of MoE code lives, so that new code lands next to
its kind. It names directories, and a file only where the rest of this guide
refers to it or its name does not say what it owns, so a new file needs no
entry here unless it starts a new kind of code. The implementations themselves,
with their ids, families and priorities, are the catalog generated into
`docs/source/developer-guide/moe-perf-guide.md` (see
[Backend Selection](#backend-selection)). Paths are under
`tensorrt_llm/_torch/moe/fused_moe/` unless they start at the repository root.

| Kind of code | Where it lives |
|------|------|
| Selection and identity | `moe_resolution.py`, the one selection entry point (`resolve_moe_impl`, `moe_impl_request`, `IMPL_PRIORITY`, `BACKEND_FAMILY`). Beside it: `impl_contract.py` (`MoEProblem`, `MoEDeployment`, `MoEEnvironment`, `MoEEligibility`, `MoERejectReason`, `MoEResolutionReport`), `impl_identity.py` (ids, descriptors and the registry), `impl_environment.py` (the only place that probes the machine, and freezes the result) and `impl_catalog.py` (renders the catalog) |
| Building and running a layer | `create_moe.py` builds the layer once `moe_resolution` has named the class; `configurable_moe.py` is the orchestrator that wires backend, communication, EPLB and scheduler and owns `forward_impl`; `moe_scheduler.py` holds the forward-execution strategies |
| What implementations build on | `interface.py` (the complete-layer base `MoE`, `MoEWeightLoadingMode`, `MoESchedulerKind`), `impl_base.py` (the execution unit `MoEImplBase`, and `apply_moe_impl_construction_state()`, which every execution unit must call), `impl_blocks.py` (`MoEExecutionContractMixin`, and `MoEWeightOwnerMixin` with the `_weights_created` / `_weights_transformed` guards declared before any weight load), `weight_owner.py` (whether a module owns expert weights), `activation.py` (the activation vocabulary, and the only place a semantic constant becomes a kernel register), `quantization.py` (the per-format weight methods), `routing.py` |
| Implementations | One package per family, laid out as in [Inside a family package](#inside-a-family-package): `cutlass/`, `trtllm_gen/`, `cutedsl/`, `marlin/`, `mega_moe/`. The rest are modules beside them: `fused_moe_deepgemm.py`, `fused_moe_cute_dsl_b12x.py` (both B12x leaves), and the legacy standalone layers `fused_moe_triton.py` and `fused_moe_vanilla.py`. A `fused_moe_<family>.py` module above a package holds only the family's name and re-exports. What each family is and how it is built: [Implementation Families](#implementation-families) |
| Communication | `communication/`: the strategies, the `Communication` ABC in `base.py`, and `communication_factory.py`, which picks a strategy at runtime from hardware and configuration (`FUSED_COMM` backends skip it); see [Communication checkpointing](#communication-checkpointing). Beside it, the expert-parallel helpers (`deep_ep_utils.py`, `nccl_ep_utils.py`, `ep_group_health.py`, `wide_ep_ft.py`) and `moe_comm_timeout_guard.py` (see [Communication timeouts](#communication-timeouts)) |
| EPLB | `moe_load_balancer.py`; per-layer dynamic EPLB in `per_layer_dynamic_eplb/`, created by `maybe_create_moe_load_balancer`: the model-level `manager`, the per-layer handle `layer`, the live-weight `arena` and the HALO-Q/TMA `planner` |
| Python-side kernels and ops | `tensorrt_llm/_torch/moe/kernels/` (CuTe DSL kernels by architecture, and the MegaMoE sources) and `tensorrt_llm/_torch/moe/custom_ops/`; the MoE ops among `tensorrt_llm/_torch/custom_ops/`; the Triton kernels some leaves call, at the top of this directory (`fused_moe_triton_fp8_block_scale.py`, `triton_dequant_nvfp4.py`) |
| C++ kernels, ops and gtests | `cpp/tensorrt_llm/kernels/moe/`, `cpp/tensorrt_llm/thop/moe/`, `cpp/tests/unit_tests/kernels/moe/`; see [C++](#c-cpp) |
| Python tests | `tests/unittest/_torch/moe/`; see [Tests](#tests) |

### Inside a family package

A family package has one layout, so a new leaf has an obvious place:

- `identity.py`: the family's values of the identity types (the segment
  constants, the contracts its leaves share, the descriptor factory).
- `base.py`: the abstract root the family's leaves subclass.
- `eligibility.py`: the checks the leaves' `can_implement` compose, as free
  functions. `cutedsl/` keeps these two per kernel that has several leaves
  (`grouped_gemm/base.py`, `grouped_gemm/eligibility.py`).
- One module per registered leaf, named after what tells it from its siblings:
  the `quant` segment in `cutlass/` and `marlin/`, provider and `quant` in
  `trtllm_gen/` (`trtllm_nvfp4.py`, `trtllm_bf16.py`), and in `cutedsl/`,
  which holds several kernels, the kernel first (`grouped_gemm/nvfp4.py`,
  `fused_fc12/nvfp4.py`).
- Modules several leaves share, named for what they hold: a kernel ABI
  (`trtllm_gen/fp4_block_scale.py`), shared inputs (`kernel_inputs.py`),
  autotune runners (`cutedsl/runners.py`), a mixin leaves of different kernels
  take (`cutedsl/locality_domain.py`).

The package's `__init__.py` imports every leaf module, which registers the
leaves, and exports a lookup by format (`cutlass_leaf`, `trtllm_gen_leaf`,
`marlin_leaf`, `cutedsl_grouped_gemm_leaf`, each with a `find_` form that returns
`None` instead of raising). `mega_moe/` holds one module per fused-communication
implementation instead.

### C++ (`cpp/`)

The C++ side mirrors this layout inside each link layer: `kernels/moe/`
(`libtensorrt_llm.so`), `thop/moe/` (`libth_common.so`) and
`tests/unit_tests/kernels/moe/`. Backend directories own their CMake targets;
semantic directories compile into `kernels_src`.

| Path | What lives there | Build target |
|------|------------------|--------------|
| `cpp/tensorrt_llm/kernels/moe/cutlass/` | CUTLASS fused-MoE runner (`CutlassMoeFCRunner`), grouped-GEMM launchers, LoRA helpers; public headers under `include/` | `moe_gemm_src` (+ per-arch OBJECT libraries, defined in `kernels/cutlass_kernels/CMakeLists.txt`) |
| `cpp/tensorrt_llm/kernels/moe/trtllmGen/` | TRTLLM-Gen block-scale MoE runner and device kernels; `routing/` holds its routing kernels | `trtllm_gen_fp8_block_scale_moe`, `trtllm_gen_fp8_block_scale_moe_routing` |
| `cpp/tensorrt_llm/kernels/moe/cuteDsl/` | Host-side utilities for the CuTe DSL MoE backends | `cute_dsl_src` |
| `cpp/tensorrt_llm/kernels/moe/communication/` | MoE all-to-all, all-reduce fusion, fused-comm and prepare kernels | `kernels_src` |
| `cpp/tensorrt_llm/kernels/moe/loadBalance/` | EPLB device kernels (host side: `runtime/moeLoadBalancer/`) | `kernels_src` |
| `cpp/tensorrt_llm/kernels/moe/routing/` | Custom routing kernels | `kernels_src` |
| `cpp/tensorrt_llm/kernels/moe/sm103LowM/` | SM103-only (`103a-real`) low-M tcgen05 FC1/FC2, tile-8 table builder, Split-K route-quant, and swap-AB shared-expert FC1 kernels (placeholder on non-SM103 builds) | `moe_sm103_lowm_src` (in `kernels_src`) |
| `cpp/tensorrt_llm/kernels/moe/utils/` | `moe_align_block_size` and other small helpers | `kernels_src` |
| `cpp/tensorrt_llm/thop/moe/{cutlass,trtllmGen,cuteDsl,marlin,sm103LowM}/` | `torch.ops.trtllm` MoE ops grouped by the backend they serve; `cutlass/moeOp.cpp` holds the primary `TORCH_LIBRARY(trtllm)` block. `marlin/` exists only here: the op is MoE-only, its kernel stays in `kernels/marlin/` | `th_common` |
| `cpp/tensorrt_llm/thop/moe/{communication,loadBalance,routing,utils}/` | `torch.ops.trtllm` MoE ops grouped by role, same names as the `kernels/moe/` directories they wrap | `th_common` |
| `cpp/tensorrt_llm/runtime/moeLoadBalancer/`, `nanobind/runtime/moeBindings.*` | EPLB host runtime and its Python binding | `runtime_src`, nanobind module |
| `cpp/tests/unit_tests/kernels/moe/` | gtests (`mixtureOfExpertsTest`, `routingKernelsTest`, ...) | per-test executables |

Deliberately outside `moe/`: the shared headers
`kernels/{moeCommKernelsCommon.h,moeTopKFuncs.cuh,moe_utils.cuh}` (they have
non-MoE consumers), the MoE files inside mixed directories (`marlin/`,
`llama4MinLatencyKernels/`, `dsv3MinLatencyKernels/`,
`cutlass_kernels/fp8_blockscale_gemm/sm120_*`), `trtllmGenKernels/batchedGemm/`
(shared GEMM backend), `internal_cutlass_kernels/` (prebuilt; mirrors
`moe/cutlass/include/`), `deep_ep/` and `deep_gemm/`.

### Tests

The Python tests of `tensorrt_llm/_torch/moe/` live in `tests/unittest/_torch/moe/`.
Place new tests according to the behavior they assert. ModelingV2 MoE tests
follow the [ModelingV2 MoE test rules](#modelingv2-moe-test-rules) below.

| Layer | File |
|-------|------|
| Selection and identity: what a resolution can get wrong (see the Identity Tests row under [Canonical Examples](#canonical-examples)) | `test_moe_impl_identity.py` |
| The generated catalog in the MoE performance guide | `test_moe_impl_catalog.py` |
| Contracts shared by multiple implementations, such as weight loading or numerical correctness | `test_moe_impl.py` |
| Behavior specific to one implementation, such as its kernel dispatch or tuning. Group its quantization variants in the same file. | `impls/test_<provider>_<technique>_<kernel_name>.py` |
| `ConfigurableMoE` integration (Impl × Comm × EPLB) | `test_moe_module.py` |
| Communication strategies | `test_moe_comm.py` |
| Routing | `test_moe_routing.py` |
| Load balancer | `test_moe_load_balancer.py` |
| CuteDSL MoE ops, including the MXFP8 fused FC12 op (Rubin full-GPU and locality-domain, and the Blackwell port) against an fp32 reference | `kernels/parallel/test_cute_dsl_moe.py` |
| The MXFP8 fused FC12 workspace reset: in-launch input quantization against `mxfp8_quantize`, output zeroing, CUDA-graph replay ordering | `kernels/parallel/test_mxfp8_input_quant.py` |
| Multi-GPU EP and all-to-all | `multi_gpu/` |

Implementation tests construct the registered class named by its full
`provider.technique.kernel_name.quant` ID. Module tests that pin an ID call
`create_moe` and verify which implementation it selected. `moe_test_utils.py` and
`quantize_utils.py` share input preparation and skip policies. Some older
implementation-specific tests remain in `test_moe_impl.py` or `fused_moe/`.
Move them to `impls/` when reorganizing tests for that implementation. A feature with its own
suite keeps a file such as `test_per_layer_dynamic_eplb.py` or
`test_mxfp8_moe_partial_refit.py` beside the framework.
`test_fused_moe.py` holds legacy tests being replaced: do not add tests there.

When moving a test, update affected CI selectors and preserve its `cpu_only` marker
status, GPU platforms, device count, serial or parallel execution, and CI stage.
Mark new CPU-only tests with `cpu_only`. Choose CI stages and hardware for new
GPU tests according to the coverage they add and their cost, following the
[test placement guidance](../../../../tests/AGENTS.md#test-value-and-ci-placement).

Choose pre-merge representatives for `test_moe_module.py` from non-CUTLASS
cases using `NVFP4`, `W4A8_NVFP4_FP8`, `W4A8_MXFP4_MXFP8`, or
`W4A8_MXFP4_FP8`. Schedule CUTLASS cases, other formats, and unquantized
BF16/FP16 cases post-merge by default. Keep cases that cover a relevant NVBug
from the past three months. Apply this rule to new `_PremergeCase` rows and
the single-GPU `-k` filters in `l0_b200.yml` and `l0_b300.yml`.
The B200 CUTLASS TTP NVFP4 case stays pre-merge because it exercises the same
topology as NVBug 6843482 (the case uses BF16 and the bug involved FP16).
The B300 single-GPU CuTeDSL filter selects the whole backend, including MXFP8.

Before merge, the DGX stages run `test_moe_multi_gpu_premerge` instead of the
per-impl `test_configurable_moe_multi_gpu` entries, which run post-merge. It reruns
the matrix cases that `_MULTI_GPU_PREMERGE_CASES` in `test_moe_module.py` lists
per SM for DEP communication, TTP sharding, and MegaMoE. Each listed case
has two node IDs, `test_configurable_moe_multi_gpu[<id>]` and
`test_moe_multi_gpu_premerge[tier=<tier>-<id>]`, and a waive must name both. A
new implementation or format runs before merge on the DGX stages only through a new
`_PremergeCase` row. A listed case that the matrix stops generating fails as
`tier=<tier>-missing-...`, unless the node lacks its communication capability.

Selection as a model configures it is tested outside this directory, under
`tests/unittest/_torch/`: `test_model_config.py` (the literal a tactic settles,
`ModelConfig.copy_with`), `modeling/test_modeling_speculative.py` (draft
selection), `modeling_v2/test_modeling_v2_routing.py` (`moe_impls_honored`),
and the tests of the models that re-point layers
(`models/test_qwen3_next_moe_quant.py`,
`modeling/test_musespark_open_moe_finalize_hook.py`).

#### ModelingV2 MoE test rules

Apply these rules when developing or reviewing ModelingV2 MoE code and tests,
including model execution steps involving MoE, helpers and CI selection.
All paths in these rules are relative to
`tests/unittest/_torch/modeling_v2/`.

Determine behavior and ownership from the call path and assertions, not
filenames, imports or op registration alone.

- **ST-MOE-01 — Mirror the source layout.** Model-owned tests belong under
  `models/<family>/` or `models/<family>/<model_core>/`, mirroring the tested
  component without requiring an extra `moe/`. Keep ModelCore-specific matrices
  with the ModelCore, even when calling family-shared code.
- **ST-MOE-02 — Reuse shared-op coverage.** Keep cross-family MoE op/wrapper
  contracts in `moe/ops/`. Extend existing tests and parameters; test additional
  wrapper behavior at its owning scope. Shared-op tests do not replace
  model-specific usage tests.
- **ST-MOE-03 — Place helpers and mixed tests by ownership.** Keep cross-family
  MoE helpers and their CPU tests in `moe/` and family/ModelCore setup local;
  determine ownership from consumers. Classify mixed files by case; independent
  components retain their own test directories.
- **ST-MOE-04 — Cover changed behavior.** MoE behavior changes need direct test
  coverage. Existing tests may provide this coverage. Whole-model accuracy
  alone is insufficient.
- **ST-MOE-05 — Ensure CI execution.** Register new test directories in CI.
  Ensure CI selects the intended tests and runs them with the required hardware,
  device/rank count and execution mode. Avoid missed or duplicate runs.

## Implementation Families

A `moe_backend` literal names one family (`BACKEND_FAMILY`); a tactic can pin
an implementation of any family. This section says what each family is for and
how its package is built; which leaves it holds is the catalog's job.

| Family | Code | Hardware | Scenario | Scheduler |
|------|------|----------|----------|-----------|
| `CUTLASS` | `cutlass/` | SM80+ | High throughput, the widest quant support; the fallback family. FP8 block scales run DeepGEMM on SM90 and a Triton GEMM on SM120/121 (see [CUTLASS leaves](#cutlass-leaves-fused_moecutlass)) | `EXTERNAL_COMM` |
| `TRTLLM` | `trtllm_gen/` | SM100/SM103/SM107 | Min-latency and high-throughput on Blackwell/Rubin; also serves unquantized BF16 (`§` under [Quantization Support](#quantization-support)) | `EXTERNAL_COMM` |
| `DEEPGEMM` | `fused_moe_deepgemm.py` (`DeepgemmCudaFp8BlockScalesImpl`, aliased as `DeepGemmFusedMoE`) | SM100/SM103/SM107 | FP8 Block Scales on Blackwell/Rubin | `EXTERNAL_COMM` |
| `DENSEGEMM` | `cutedsl/dense_gemm.py` | SM100/SM103 | NVFP4 min-latency; CuTe DSL dense GEMM packs all experts into one matrix (vs Cutlass per-expert scatter), efficient for small token counts | `EXTERNAL_COMM` |
| `CUTEDSL` | `cutedsl/grouped_gemm/`, the MXFP8 fused-FC12 leaf in `cutedsl/fused_fc12/mxfp8.py`, and the B12x leaves in `fused_moe_cute_dsl_b12x.py` | Grouped GEMM: SM100/SM103/SM107, NVFP4_PLUS and BF16 SM107 only. MXFP8 fused FC12: SM100/SM103/SM107. B12x: SM120/SM121 | High throughput NVFP4, generally faster than Cutlass; NVFP4_PLUS (MXFP4 checkpoints, UE5M3 scales) and unquantized BF16 SwiGLU on Rubin; MXFP8 through the fused FC1+FC2 kernel on Rubin and its SM100/SM103 port, the only CuteDSL leaf serving MXFP8 (see [Rubin MXFP8 fused FC12](#rubin-mxfp8-fused-fc12-moekernelsrubin) and [Blackwell MXFP8 fused FC12](#blackwell-mxfp8-fused-fc12-moekernelsblackwell)); B12x on RTX PRO 6000 and DGX Spark (see [CuteDSL leaves](#cutedsl-leaves-fused_moecutedsl)) | `EXTERNAL_COMM` |
| `CUTEDSL_FC12` | `cutedsl/fused_fc12/nvfp4.py` | SM107 (Rubin) | NVFP4 fused FC1+FC2 in one persistent kernel (`cute_dsl_nvfp4_fc12_fused_rubin`) with a trace-time SwiGLU or SiTU epilogue, keeping the FC1→FC2 intermediate on-chip; shares the grouped-GEMM NVFP4 leaf's weight layout and autotune runner; needs `MoEDep.CUTEDSL_RUBIN`; non-uGPU | `EXTERNAL_COMM` |
| `MEGAMOE_DEEPGEMM` | `mega_moe/mega_moe_deepgemm.py` | SM100/SM103/SM107 | W4A8_MXFP4_MXFP8 via DeepGEMM `fp8_fp4_mega_moe` fused dispatch+GEMM+act+GEMM+combine kernel; requires `hidden_size % 512 == 0` | `FUSED_COMM` |
| `MEGAMOE_CUTEDSL` | `mega_moe/mega_moe_cute_dsl.py` (the abstract `MegaMoECuteDslBase`; leaves `TrtllmCutedslMegaMoeNvfp4Impl` and `TrtllmCutedslMegaMoeBf16Impl`) | SM100/SM103/SM107; BF16 SM100/SM103 only | NVFP4 or unquantized BF16 fused dispatch+FC1+act+FC2+combine; internally selects one of its per-architecture kernel variants. Requires CUDA 13 Cutlass DSL and a symmetric-memory provider. Uses uniform activation constants and applies routing weights before FC2 quantization for DeepSeek-V4, after FC2 for other models | `FUSED_COMM` |
| `MARLIN` | `marlin/` | SM89-SM99 | W4A16 NVFP4 on Ada/Hopper (BF16 activations + FP4 weights, single-launch `marlin_nvfp4_moe_gemm`); attention-DP + EP via external comm (plain BF16 dispatch payload); non-NVFP4 layers (e.g. unquantized MTP draft layers) degrade to Cutlass, recorded in the `MoEResolutionReport`; no dynamic EPLB | `EXTERNAL_COMM` |
| `TRITON` | `fused_moe_triton.py` (`TritonFusedMoE`) | SM90 only | GPT-OSS on Hopper (requires `swiglu_gptoss_style=True`) | (legacy path) |
| `VANILLA` | `fused_moe_vanilla.py` (`VanillaMoE`) | All devices | Reference / debugging only | (legacy path) |

### CUTLASS leaves (`fused_moe/cutlass/`)

Everything CUTLASS lives in this package. `fused_moe_cutlass.py` above it
defines the family name `CutlassFusedMoE` (the abstract `CutlassFusedMoEBase`,
parent of every leaf) and re-exports `raise_moe_lora_multichunk_unsupported`.
Every leaf but the two Triton FP8 block-scale ones runs the single
`torch.ops.trtllm.fused_moe` call in `base.py` (`_run_fused_moe_op`); the SM90
one runs it above its row threshold. Only
the `none` and `fp8` leaves mix in routed-expert LoRA (`CutlassMoeLoraMixin`),
the two the op can fuse it for. Most formats differ from the base only in how
they quantize the input: a static per-tensor e4m3 one for `fp8` and
`w4a8_mxfp4_fp8`, a dynamic MXFP8 one for `mxfp8` and `w4a8_mxfp4_mxfp8`, and
NVFP4 inside the op for `nvfp4`. `w4a16_nvfp4` dequantizes the weights every
forward, then runs unquantized; `w4a16_mxfp4` rounds hidden and intermediate up
to 128 at construction, and `run_moe` pads the activation to match.

- **A leaf declares; the base derives.** A leaf states its `descriptor`, its
  SM and dtype sets, gpt-oss support and `FUSED_MOE_OP_FLAGS`, and implements
  `can_implement` / `_get_quant_method`. `MoEImplBase.__init_subclass__`
  copies `scheduler_kind`, `capabilities` and `input_requirement` off the
  descriptor, so the contract has one source, and nothing in the base branches
  on `quant_config`.
- **FP8 block scales splits by SM.** Its three leaves carry the providers and
  techniques of the kernels they run: on SM90
  `deepgemm.cuda.hopper_grouped_gemm.fp8_block_scales`, where
  `CutlassMoeFCRunner` hands FC1/FC2 to the vendored DeepGEMM; also on SM90,
  opt-in (`TLLM_MOE_ENABLE_SM90_TRITON_FP8_DECODE=1`, else it declines with
  `PATH_NOT_ENABLED`), `trtllm.triton.fp8_act_grouped_gemm.fp8_block_scales`
  (`fp8_block_scales_hopper_triton.py`), a subclass of the DeepGEMM leaf for
  SwiGLU without expert bias. Its `run_moe` runs Triton FP8-activation GEMMs
  (`run_triton_fp8_block_scale_moe_fp8_act`) when it receives at most
  `TRITON_FP8_ACT_MAX_TOKENS` rows after dispatch, no `moe_output` buffer (so
  never under NVLinkOneSided), BF16 input and a clamp uniform across experts
  (`_takes_triton_path`), and the parent's fused op otherwise; on SM120/121,
  with BF16 activations, `trtllm.triton.grouped_gemm.fp8_block_scales`, a Triton
  grouped GEMM that never enters C++ (`issues_fused_moe_op = False`, so no build
  gate) and runs SwiGLU/GeGLU only, with no expert bias and no activation
  constant but a uniform pre-SiLU SwiGLU clamp. All stay in the family because
  the `CUTLASS` literal serves FP8 block scales on SM90 and SM120/121. The two
  SM90 leaves overlap: the opt-in Triton FP8-activation leaf ranks first and
  declines unless its `opt_in_flag` is set.
  `find_cutlass_leaf(quant_algo, *, sm=None)` (and `cutlass_leaf`, which
  raises instead of returning `None`) is a lookup, not an eligibility check, and
  reads the SM, and a leaf's `opt_in_flag`, only to choose among those leaves.

### TRTLLM-Gen leaves (`fused_moe/trtllm_gen/`)

Everything TRTLLM-Gen lives in this package. `fused_moe_trtllm_gen.py` above it
holds no code: it defines `TRTLLMGenFusedMoE` (the abstract
`TrtllmGenFusedMoEBase`) and re-exports `trtllm_gen_leaf` and
`find_trtllm_gen_leaf`. The base reads both axes, provider and format, as
leaf-declared attributes and overridable hooks, never as a branch on
`quant_config` or the provider string. Each kernel ABI is a module of its own:
`fp4_block_scale.py` serves NVFP4, W4A16_MXFP4 and W4A8_MXFP4_MXFP8, each format
supplying only its weight/input preparation, its SiTu alignment and its scale
group size; `fp8_block_scale.py` serves DeepSeek-style FP8 with 1x128 block
scales, with a narrowed activation ABI (scalar clamp) and shared-expert fusion.
The two share nothing, which is why they sit side by side rather than under a
common quant layer.

#### The leaves

Module names carry the `provider` segment — the in-tree `trtllm` ops, for
every leaf — and the `quant` one. Technique and kernel are `trtllm_gen` /
`fused_moe` for every leaf, which the package name says once. Each format has
exactly one leaf.

Ids follow the class names (`trtllm.trtllm_gen.fused_moe.nvfp4`,
`trtllm.trtllm_gen.fused_moe.none`), keeping the technique and kernel
segments so a future non-TRTLLM-Gen kernel from the same provider stays
distinguishable. The three formats on runner ops of their own (`none`,
`w4a8_nvfp4_fp8`, `w4a8_mxfp4_fp8`) subclass the family base directly: a
per-quant parent implementing three methods for one subclass buys nothing.
Because the `quant` segments are disjoint, the order of the TRTLLM-Gen leaves
within `IMPL_PRIORITY` does not matter. `TrtllmTrtllmGenBf16Impl` runs the
native BF16 cubins; see the `§` footnote under
[Quantization Support](#quantization-support).

Only a registered class may be resolved to, and importing the package is what
registers, which `moe_resolution` guarantees. `trtllm_gen_leaf` sits at the
bottom of `__init__.py` because the lookup is only correct once every leaf
module has been imported. `create_moe_backend` dispatches with `issubclass`,
not `==`.

### Marlin leaves (`fused_moe/marlin/`)

Same shape as the TRTLLM-Gen package, one size smaller: two leaves, `nvfp4` and
`w4a16_nvfp4`. `fused_moe_marlin.py` above it defines `MarlinFusedMoE` as a
module-level alias of `MarlinFusedMoEBase` and re-exports `marlin_leaf` /
`find_marlin_leaf`; the implementation lives in the package.

Unlike TRTLLM-Gen there is no per-kernel-ABI layer between base and leaves,
because Marlin has exactly one: `marlin_nvfp4_moe_gemm` is W4A16 and reads the
weights the same way whichever algorithm the checkpoint declared. So `run_moe`
and the weight method sit on the base and a leaf is an identity plus a
`can_implement`. They are still two identities because the `quant` a leaf
publishes has to be the `quant` the request named — `check_quant_matches_identity`
(in `impl_contract.py`, shared with TRTLLM-Gen) is the gate that enforces it.

`marlin` is the provider and `cuda` the technique: the kernel is vendored into
this repo but its lineage is upstream's, which the device code still says
(`MARLIN_NAMESPACE_NAME marlin_moe_wna16` in
`cpp/tensorrt_llm/kernels/marlin/marlin_nvfp4_moe_gemm.cu`).

### CuteDSL leaves (`fused_moe/cutedsl/`)

The CuteDSL implementations that share code. An id here is
`trtllm.cutedsl.<kernel>.<quant>`, and the layout follows it: one subpackage or
module per kernel, one module per quant where a kernel serves several. The
kernel segment says how much of the expert MLP one launch covers:
`grouped_gemm` runs FC1 and FC2 as two grouped GEMMs, `fused_fc12` runs both in
one persistent kernel, and `dense_gemm` packs every expert into one dense matrix
for small token counts. Inheritance stays inside a kernel; kernels share only the
package-level modules, which may include a mixin such as
`CuteDslLocalityDomainMixin` that leaves of different kernels take (never a
kernel root). `fused_moe_cute_dsl.py`, `fused_moe_cute_dsl_fc12.py` and
`fused_moe_densegemm.py` above it hold no code: they define `CuteDslFusedMoE`,
`CuteDslFc12FusedMoE` and `DenseGEMMFusedMoE`. The grouped-GEMM lookups,
`cutedsl_grouped_gemm_leaf` / `find_cutedsl_grouped_gemm_leaf`, are exported by
the package.

The grouped-GEMM NVFP4 leaf wraps `quantize_input_nvfp4` to supply an
import-time default from `TRTLLM_MOE_TRITON_FP4_QUANT` (off unless set to `1`).
Callers can override that default with `enable_triton`. The fused-FC12 and
dense-GEMM NVFP4 leaves bind the helper directly and do not read this switch.

The opt-in Triton path requires contiguous CUDA BF16 activations `[T, H]`,
`T > 0`, a positive `H` divisible by 1024, 16-element scaling blocks, and a
one-element float32 global scale on the same device. The backend's device ISA
requirements still apply. Eligibility is checked after AWQ/ARC pre-scaling;
ineligible unquantized inputs use the CUDA quantizer. An unswizzled
`Fp4QuantizedTensor` bypasses both quantizers when `fc31_act_scale` is `None`;
prequantized inputs with an activation scale remain rejected.

`trtllm.cutedsl.mega_moe.nvfp4` and `trtllm.cutedsl.mega_moe.none` are CuteDSL
too but live in `mega_moe/`: they are a fused-communication kernel that shares
its scheduler with the DeepGEMM MegaMoE and no code with this package. The B12x leaves, which the `CUTEDSL` backend
literal also selects, run FlashInfer's kernels, so their provider is
`flashinfer` and their kernel segment `b12x`; they descend from the CUTLASS
family and stay in `fused_moe_cute_dsl_b12x.py`, under the shared mixin
`CuteDslB12xFusedMoEBase` (aliased as `CuteDslB12xFusedMoE`).
`FlashinferCutedslNvfp4Impl` runs NVFP4 (CUTLASS prefill, FlashInfer b12x
decode) and `FlashinferCutedslW4a16Nvfp4Impl` W4A16 NVFP4 (b12x for every call);
`CuteDslB12xNvfp4FusedMoE` and `CuteDslB12xW4a16Nvfp4FusedMoE` are aliases of the
two. They head the `CUTEDSL` family, so they win on SM120/121 when flashinfer is
present and yield to the grouped-GEMM leaves otherwise. BF16 activations only
(`B12xMoEWrapper` reads and writes bfloat16), so a float16 layer falls back to
Cutlass. The NVFP4 leaf also declines `force_dynamic_quantization`
(`DYNAMIC_QUANT_UNSUPPORTED`): b12x quantizes decode activations against
load-time scales, so such a layer falls back to Cutlass too. Single-GPU-shaped
topology only: with no dispatch/combine kernel they reject `ep_size > 1` and
attention-DP.

### MegaMoE (`fused_moe/mega_moe/`)

One module per fused-communication implementation: `mega_moe_deepgemm.py` wraps
DeepGEMM's `fp8_fp4_mega_moe` (`DeepgemmCudaW4a8Mxfp4Mxfp8Impl`, aliased as
`MegaMoEDeepGemm`), and `mega_moe_cute_dsl.py` the architecture-specific CuteDSL
MegaMoE: the abstract `MegaMoECuteDslBase` (buffers, symmetric memory, launch)
and its leaves over NVFP4 (`TrtllmCutedslMegaMoeNvfp4Impl`, aliased as
`MegaMoECuteDsl`) and unquantized BF16 (`TrtllmCutedslMegaMoeBf16Impl`,
SM100/SM103).

The exported CuteDSL kernel sources for both MegaMoE CuteDSL leaves live under
`tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe/`, a copy of the upstream
cutedsl_megamoe sources maintained in-tree; update it by copying newer upstream
code in. `moe/kernels/megamoe_kernels.py` exposes the `KernelClass` entry
points. The runner constructs
`ProblemDesc` and `ImplDesc` and dispatches internally; the public backend
remains `MEGAMOE_CUTEDSL`, and the layer's quantization picks the leaf. The
leaf's `_quant_kind` reaches the kernel as its `QuantKind`: `nvfp4`, or `bf16`,
which dispatches bf16 tokens with no scale-factor leg, runs the `kind::f16`
mainloop at MMA tile K 64, and has no SM107 kernel. The layer's `ActivationType`
reaches it as the op's `activation_type`, which the op maps onto the kernel's
`ExpertActivation` (`swiglu`, `situ`, or the non-gated `relu2`, which has a
`bf16` kernel only) and checks against the FC1 extent and the activation
constants before any kernel is built. The `bf16` `QuantKind` (its `kind::f16`
mainloop and bf16 FC1 store), the `ExpertActivation` descriptor and the
non-gated FC1 epilogue are in-tree additions to the upstream export (the bf16
token-comm wire is upstream's), so a re-import of the package has to carry them
forward. Rubin's
smaller token buckets use the genphase
kernel when supported, otherwise the generic kernel. During warmup, the
default multi-rank path primes its adaptive buckets with zero-token launches.

`shared_expert.py` owns the fused shared expert's weight layout and MXFP8 input buffers.

With `moe_config.megamoe_fuse_shared_expert` on SM100/SM103 under attention DP with MoE TP 1
for DeepSeek-V4 models (one shared expert, FP8 block-scale weights with power-of-two scales, bf16
combine, plain SwiGLU), `TrtllmCutedslMegaMoeNvfp4Impl.fuse_shared_expert` takes
the shared `GatedMLP`'s weights and the persistent kernel runs the shared expert
as extra MXFP8 work tiles: gate/up tiles before the routed tiles (they need only
local tokens), down tiles after them; `TopkReduce` adds the shared output in
FP32. The DeepSeek-V4 route + quantize launch also writes the MXFP8 input.
`fuse_megamoe_shared_experts` (modeling_deepseekv4.py) calls it once for the
target's, the one-model MTP and the draft's layers, which fuse all or none,
before the Linear transforms and drops the `GatedMLP`; `DeepseekV4MoE` then
skips the shared expert and the add. Fused and
unfused kernels of one bucket share its symmetric workspace, whose barrier fence
cannot switch between them inside a CUDA graph, so every MEGAMOE_CUTEDSL MoE of a
process takes the same path (drafters inherit the field). Anything else keeps the
separate shared expert.

### Rubin MXFP8 fused FC12 (`moe/kernels/rubin/`)

`rubin_contiguous_grouped_blockscaled_gemm_fused_fc12_mxfp8.py` (+ its
`manual_mma_128dp_mxfp8.py` helper) is a copy of the dynamic-kernel-generator
Rubin fused FC12 kernel at a revision that supports MXFP8 operands. It sits
next to the NVFP4-only `rubin_contiguous_grouped_blockscaled_gemm_fused_fc12.py`
that `TrtllmCutedslFusedFc12Nvfp4Impl` runs; the two are separate copies of one
kernel and are updated independently. It fuses the token gather, FC1 GEMM,
SwiGLU, block-scaled requantization of the intermediate, FC2 GEMM and the top-k
finalize (scatter-add) into one persistent kernel, driven through
`trtllm::cute_dsl_mxfp8_fused_fc12_moe_inplace_rubin`
(`Sm107Mxfp8FusedFc12MoeRunner` in `custom_ops/cute_dsl_custom_ops.py`) from
`TrtllmCutedslFusedFc12Mxfp8Impl.run_moe`. Kernel ABI facts the adapter relies on:

- Activations: e4m3 `[tokens, hidden]` plus **linear** UE8M0 scales
  `[tokens, hidden/32]` (`mxfp8_quantize(..., swizzled=False)`); the gather
  warps read 16-byte scale chunks per row, hence `hidden % 512 == 0`. When
  `quantize_input` is called with `post_quant_comm=False` (no communication,
  or after a pre-quant dispatch), raw BF16/FP16 inputs up to
  `FUSED_INPUT_QUANT_MAX_ELEMENTS` are passed through unquantized, with
  `x_sf=None`, and quantized inside the op's workspace-reset launch
  (`fused_fc12_mxfp8_workspace.py` / `mxfp8_input_quant.py`, bit-compatible
  with `mxfp8_quantize` for finite inputs; a 32-element block holding a NaN
  gets scale 0xFF and its finite values quantize to zero), saving the
  separate quantize launch. Raw and prequantized inputs share one tuner key at
  both levels (the leaf's tile choice and the op's kernel tactic): the
  quantization costs the same for every candidate, so a warmup that sees only
  one input dtype tunes the lookups of the other.
- Weights: e4m3 `[E, 2I, H]` / `[E, H, I]` with block scales in the 128x4
  swizzled layout produced by `block_scale_interleave` (int32-packed storage,
  viewed as bytes). FC1 weight and scales are gate/up interleaved at
  granularity 64 (`MXFP8CuteDslFusedMoEMethod`). The weight is written in that
  layout at load time, each projection through a strided view of its slot, so
  a refit of one projection overwrites only its own rows. The scales of a slot
  whose two projections both arrive are interleaved on the raw rows and then
  swizzled once at finalize; a refit of one projection's scales first returns
  a finalized slot to the parent's layout, and the next finalize reapplies the
  interleave to the whole slot.
- Per-expert `fc1_alpha` / `fc2_alpha` and the FC1 `norm_const` are 1.0 for
  MXFP8 (all scaling lives in the block scales).
- The output is accumulated into, so it must be zero on entry. In the dense
  case (no all-to-all, or `ep_size <= top_k`) the op clears it inside its
  workspace-reset launch (`zero_output`), up to the reset kernel's Int32
  element count; otherwise the backend runs the sparse
  `moe_output_memset_inplace` first. The readiness/scheduler counters and the
  fused input-quantization scratch are allocated per call (uninitialized; the
  same launch clears the counters): the caching allocator is stream-ordered,
  so calls in flight on different streams, such as overlapped chunks, never
  share them. The two locality-domain shards of one call each get their own
  counters, but both read the one input-quantization scratch the parent reset
  writes before the fork.
- Tactic = `(mma_tiler, mma_inst_shape, cluster_shape_mn, scheduler,
  stream_weights)` with
  `mma_tiler_m == routing tile_size in {128, 256}`, `mma_n in {128, 256}`,
  `mma_tiler_k in {128, 256}`, cluster `(cta_group, 1)`, scheduler
  `l2_atomic` / `static`, and L2 evict-first weight loads for both GEMMs
  (`stream_weights`); a tactic of any other length raises. The op profiles
  with a 256 MiB L2 flush before every run (`cold_l2_flush_bytes`), so the
  weights come from HBM as in serving. The FC1 A gather variant (sparse for
  mostly padded tiles, static otherwise) is decided at the shape of the
  tuning bucket, so every row count in a bucket runs the kernel that tuning
  and priming compiled for it.
  The outer `CuteDslFusedMoEMxfp8Runner` tunes the routing tile with its
  power-of-two buckets anchored to `moe_tune_max_num_tokens` (so a small
  warmup still profiles the larger buckets, up to that cap), and the comb
  checker pins the inner `mma_tiler_m` to it.
- **Locality domains** (`enable_locality_domains`, `plan_moe` op
  `mxfp8_moe`, opt-in with `TRTLLM_LOCALITY_DOMAIN_MXFP8_MOE=1`):
  `trtllm::cute_dsl_mxfp8_fused_fc12_moe_locality_domain_inplace_rubin`
  runs the fused kernel on two compute partitions, each holding half of every
  expert's inner channels (FC1 weights/scales sliced along N as whole gate/up
  pairs and 128-row scale atoms, FC2 weights/scales along K; together one copy
  of the weights). One parent reset launch on the caller's stream clears both
  partitions' synchronization workspaces, the shared output (`zero_output`,
  dense case) and quantizes raw BF16/FP16 input once before the fork, so the
  split pays the same single reset as the full-GPU op and the shards launch
  GEMM-only. Both shards scatter-add into the shared output, so the split is
  not bitwise equal to the full-GPU kernel. Unlike the NVFP4 and BF16 paths,
  `mxfp8_moe` is not in the default `allowed_ops`: with the opt-in set the
  split is a static planner decision and every shape of the layer runs it.
  The planner declines it under the balanced split
  (`TLLM_LOCALITY_DOMAIN_STREAM_CREATE_METHOD=balanced`), and the leaf vetoes
  it when a partition cannot hold whole 2-CTA clusters, because the fused
  kernel needs its whole persistent grid resident. `transform_weights`
  shards the weights and releases the full parameters and block scales
  (`_locality_domain_full_scale_params`), so the shards are the only copy. A
  refit (RLHF) re-creates the full parameters from the shards in
  `pre_reload_weights`, so a partial refit keeps the untouched experts and
  projections, and the next `transform_weights` refreshes the shard tensors
  in place, so captured CUDA graphs stay valid. Between `begin_weight_update`
  and the finalize, the layer therefore holds the re-created full weights next
  to the shards, about one extra copy of its expert weights; that copy is what
  lets a partial refit keep the untouched experts. The split helps decode and
  hurts prefill: TEP8 gains from 16-32 tokens and DEP from 2-4 tokens/rank,
  it is 7-15% slower at TEP8 4-8 tokens and 10% slower at DEP4 1 token/rank,
  and about 20% slower at prefill-sized rows (16K rows/rank). Enable it on
  decode (generation) engines.
- **DSL build requirement.** The kernel needs a newer CuTe DSL build (the
  `nvidia-cutlass-dsl` version pinned in `requirements.txt`, 4.8.0) than the
  bare `rubin_helpers` probe guarantees. `cute_dsl_utils.py` exposes
  `IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE` (true when `cutlass.memory` and
  `cutlass.tensor_utils` are importable, as in `nvidia-cutlass-dsl` 4.8.0),
  which the op registration and `MoEDep.CUTEDSL_MXFP8_FUSED_FC12_RUBIN` read.
  An older build (e.g. `0.3.0+20260518`, which compiles the kernel but
  miscomputes its MXFP8 path) degrades the layer to Cutlass.

### Blackwell MXFP8 fused FC12 (`moe/kernels/blackwell/`)

`blackwell_contiguous_grouped_blockscaled_gemm_fused_fc12_mxfp8.py` (+
`fused_fc12_mxfp8_blackwell_compat.py`) is the SM100/SM103 port of the Rubin
MXFP8 kernel above and the maintained copy in this repository. It keeps the
Rubin kernel's `__call__` ABI and every adapter fact listed above (linear
activation scales, swizzled weight scales, gate/up interleave at 64, unit
alphas / norm const, pre-zeroed accumulated output, routing tile == MMA tile
M), so
`TrtllmCutedslFusedFc12Mxfp8Impl` dispatches by SM to
`trtllm::cute_dsl_mxfp8_fused_fc12_moe_inplace_blackwell`
(`Sm100Mxfp8FusedFc12MoeRunner`). The leaf's SM table
(`TrtllmCutedslFusedFc12Mxfp8Impl.sm_specs`, built from the
`MXFP8_FUSED_FC12_{RUBIN,BLACKWELL}_SM_VERSIONS` the runners check) gives
each SM its full-GPU op, its CuTe DSL dependencies and whether the op fuses
the input quantization; `sm_support`, `can_implement`, the full-GPU dispatch
and the tests' `mxfp8_fused_fc12_skip_reason` gate all read it. The
locality-domain split op has no row: it is Rubin-only, and
`is_locality_domain_enabled()` is false off SM107. Differences:

- The Rubin-only 128-datapath SFA descriptor is replaced by standard SM100
  block-scaled MMA with a shared-memory SFA repack; MXFP8 only.
- Tile shapes 1CTA 128x128 / 128x256 and 2CTA 256x128 / 256x256 (K tile 128
  in the tactic space; 256 measured slower on GB300). For the 2CTA 256x256
  tile FC2 runs 128-wide sub-tiles on a two-stage accumulator so its MMA
  overlaps the epilogue.
- The tactic is `(mma_tiler, mma_inst_shape, cluster_shape_mn, scheduler,
  stream_weights, fc1_prefetch_ktiles, fc2_prefetch_ktiles, sparse_gather)`:
  the last four are GB300-measured policies (weight L2 evict_first
  streaming, TMA-warp L2 weight prefetch distances, padded-group skipping in
  the A gather) that the autotuner picks per token bucket. Decode buckets
  favour `(True, 2, 2, True)` with 128-wide tiles (5-18% faster than the
  unpoliced kernel on GB300); prefill favours `(False, 0, 0, False)` with the
  2CTA 256x256 tile (-24% at 16k tokens/rank vs the decode tile).
- The op accepts the Rubin op's `zero_output` flag and raw BF16/FP16 input,
  but the Blackwell kernel's workspace reset fuses neither: the op clears
  the output with a plain memset and quantizes raw input with
  `mxfp8_quantize` in separate launches. The leaf therefore keeps the native
  quantizer on SM100/SM103 (`Mxfp8FusedFc12SmSpec.fuses_input_quant` is true
  only on SM107), and there is
  no locality-domain variant.
- **DSL build requirement.** `IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE`
  (true when `cutlass.memory`, `cutlass.tensor_utils`,
  `cutlass.utils.blackwell_helpers` and `cutlass.utils.blockscaled_layout` are
  importable; no `rubin_helpers` needed; the `nvidia-cutlass-dsl==4.8.0`
  pinned in `requirements.txt` has them) gates the op registration and
  `MoEDep.CUTEDSL_MXFP8_FUSED_FC12_BLACKWELL`. If any of them, or anything
  else the kernel module imports, is missing, the op stays unregistered and
  the dependency probe reports the failed import.

## Backend Selection

One function decides which implementation runs: `moe_resolution.resolve_moe_impl`.
It holds no capability knowledge: it orders candidates, asks each one, and
returns the first that accepts. So "which impl will run" has one answer no
matter who asks, and the factory cannot admit something a backend rejects.

```python
report = resolve_moe_impl(model_config, layer_idx=layer_idx)
impl_cls = impl_class_for(report)      # raises, with the full trail, if nothing fits
```

`MoeConfig` has two user-facing selectors. `backend` names a family; `tactic`
pins an identity, full or partial (`cutedsl.grouped_gemm`), and is refused next
to any `backend` other than `AUTO`. A selection is either a pin (a tactic) or
auto (neither set); `backend` literals other than `AUTO` are planned for
deprecation (see [Pin or auto](#pin-or-auto-what-a-selection-promises)).
Validation is split in two. Parsing a
config refuses what the registry would refuse for any checkpoint (a malformed
or unknown segment, a field set twice, only `*`, no registered id matching),
and under per-layer dynamic EPLB a tactic none of whose matches declares
`supports_per_layer_dynamic_eplb`. `llm_args` asks `moe_impl_request` itself,
importing `moe_resolution` inside the validator: the implementations import
`llm_args` through `ModelConfig`, so a module-level import would be circular.
What depends on the checkpoint or the machine (a match serving the layer's
format, its gates, one backend family) is checked once the model is loaded.
The value travels as `ModelConfig.moe_tactic`,
which `resolve_moe_impl` reads when no `impl_id` argument is given, so every
caller that resolves a layer honours it; a caller that must measure one
implementation can still pass `impl_id=` directly.

Users find the values in the MoE performance guide
(`docs/source/developer-guide/moe-perf-guide.md`): the matching rules and
examples are written there by hand, and the catalog of ids, shortest tactics
(`MoEImplRegistry.shortest_query`), families, priorities and segment values
below them is rendered from the registry by
`impl_catalog.moe_impl_catalog_markdown`, with each descriptor's `doc` as its
row's description. A new, renamed or removed implementation, or one that
changes its `doc`, regenerates the catalog with
`python3 scripts/generate_moe_impl_catalog.py`; `test_moe_impl_catalog.py`
fails while it is stale. One that brings a new segment value also changes the
serve schemas' tactic pattern, built from `MOE_IMPL_REGISTRY.known_tokens()`,
so it regenerates them too (`python3 scripts/generate_trtllm_serve_schemas.py`,
checked by `test_trtllm_serve_config_schemas.py`). The hand-written examples name implementations and
priorities too, and no test reads them, so such a change rereads them. A run
logs once per implementation the class and id `resolve_moe_cls` builds layers
from, so running without a tactic shows what to pin.

A tactic that does not fit the checkpoint fails with an error that says how to
fix it. One whose implementations span several backend families for the
checkpoint's formats is told, for each family, the tactics made by adding the
fewest segments that name that family alone (`cutedsl` on an NVFP4 checkpoint:
`cutedsl.b12x` or `cutedsl.grouped_gemm`, `cutedsl.mega_moe`,
`cutedsl.fused_fc12`, `cutedsl.dense_gemm`). One that names no implementation of
a layer's format is told the implementations of that format and the tactics
made by dropping the fewest segments that name it too within one family
(`trtllm.trtllm_gen.fused_moe.nvfp4` on a bf16 layer: `trtllm_gen.fused_moe`),
or that none does. One whose implementations all decline a layer is told the
config field that set it.

Both selectors are spellings of one request. `moe_resolution.moe_impl_request`
is the only place either is turned into implementations. It takes exactly one
of them and refuses both, and it returns a
`MoEImplRequest`: the implementations asked for, in `IMPL_PRIORITY` order, and
the `fallback` tried after them. A tactic is its registry matches and no
fallback. A `moe_backend` literal is its `BACKEND_FAMILY` entry, followed by
`FALLBACK_IMPLS` unless the family already holds them (`CUTLASS`) or must not
degrade (`VANILLA`). `resolve_moe_impl`, `ModelConfig.pinned_moe_backend` and
the MXFP4 format rule below all read that request, so the literal is translated
once; retiring the literal means deleting that one branch.

A tactic never degrades, and that includes the layer's format: a layer whose
`identity_quant` none of the tactic's implementations publishes makes
`resolve_moe_impl` raise, because selecting it by the `moe_backend` literal
would run something the tactic does not name. An `impl_id` argument is a
caller's measurement and pins every layer; a layer it cannot serve gets a
failed report rather than an exception. That holds for a layer whose experts
the checkpoint excludes from quantization too: the tactic must cover its bf16
format as well, within one family, and the refusal names the tactics of one
family that serve every format the checkpoint's layers run as on the GPU
(`_family_tactics_serving`), or says that only `moe_config.backend` can.
Model code may re-point layers it knows are special, and warns that the tactic
does not apply there: Qwen3-Next's excluded (bf16) target expert layers run on
CUTLASS (`modeling_qwen3_next`), and MuseSpark Open's on the model's literal,
TRTLLM under a MegaMoE family, which has no bf16 implementation
(`modeling_musespark_open`). An excluded MTP layer is a draft layer, so
Qwen3-Next keeps its `speculative_config.moe_tactic`.

A checkpoint's quantization is not uniform across the target and its draft:
the MTP layer of an NVFP4 DeepSeek-R1 checkpoint is unquantized (its
`exclude_modules` lists `model.layers.61*`), and an `nvfp4` tactic has nothing
to run there. So `moe_config.tactic` reaches the target only, and drafts select
for themselves (`modeling_speculative._draft_moe_selection`):
`speculative_config.moe_tactic` pins, else `speculative_config.moe_backend`
selects, else the draft inherits the target's resolved backend, or resolves
`AUTO` for its own weights when a tactic pins the target. Replacement-head MTP
selects like any other draft: `_replacement_mtp_model_config` parses its quant
metadata for its own selection, and its weights load through its own mapper.
Nemotron-H embedded MTP goes through the target's checkpoint weight mapper
(`nemotron_h_weight_mapper.py`), which lays out expert weights for `VANILLA`
alone differently, so it must run `VANILLA` exactly when the target does; the
default never breaks this, since `AUTO` never resolves to `VANILLA` and no
tactic names it. Drafts that register into the target's load balancer (MTP
layers, the embedded DSpark draft, the Mistral Eagle3 draft) resolve `AUTO`
under per-layer dynamic EPLB to `MEGAMOE_CUTEDSL`, as `MoeConfig` does for the
target (`llm_args.auto_moe_backend_for_load_balancer`).

Model code outside selection still branches on the `moe_backend` literal, and
checkpoint parsing picks some quant formats by it, so a tactic has to settle
that literal too, before any layer is resolved.
`MoEImplRequest.backend_for` does so from the registry alone, and
`ModelConfig.pinned_moe_backend` applies it for `from_pretrained` and the
Mistral config loader (`ModelConfig._moe_backend_for`): the tactic's request
is narrowed to the formats the MoE experts run as
(`MoEImplRequest.narrowed_to`), and the families of what is left
(`MoEImplRequest.families`) must be one. Only the experts' formats count
(`ModelConfig._declared_moe_quants`, which takes the architecture): each
`quant_config_dict` experts module, read as model code reads it
(`layerwise_moe_quant_config`), else the format model code runs experts
without an entry as, which is `KIMI_K3_DEFAULT_ROUTED_QUANT_ALGO` on Kimi K3
whatever its global format, and the global format elsewhere. So DeepSeek-V4's
FP8 block-scale attention does not keep `deepgemm` from settling on
`MEGAMOE_DEEPGEMM` for its MXFP4 experts, and `mega_moe` settles on it for Kimi
K3's W4A16_MXFP4-parsed checkpoint too. `mega_moe` is `MEGAMOE_CUTEDSL` on
an NVFP4 checkpoint and `MEGAMOE_DEEPGEMM` on an MXFP4 one; a full id always
qualifies; a tactic still naming several families (`grouped_gemm.nvfp4` names
a CUTLASS and a CuteDSL leaf, or `mega_moe` over NVFP4 and MXFP4 experts) is
refused at load, because which family runs would depend on each layer while
the model code around them is built for one. A tactic naming no implementation
of those formats but several families (`mega_moe` on a bf16 or dense model)
implies no family; the model is built for the literal `AUTO` resolves to, with
a warning, and `resolve_moe_impl` refuses each MoE layer of those formats, so
only a model without one loads. This is a checkpoint-level
approximation, so `resolve_moe_impl` checks it per layer: a model-level tactic
whose winner falls outside the literal's family is an error, while a caller's
`impl_id` only warns. Settling the family per layer instead needs every
`moe_backend` reader to move to the resolved implementation. A literal's
request is its own family, as the families are disjoint. Checkpoint parsing runs before that literal
exists, on an architecture-only backend hint, which cannot know the family a
tactic settles on once the formats are parsed. So the public parsers turn the
backend and the tactic into one request, and the parsers behind them read only
that request and the architecture: the MXFP4 format follows the request, and the
modelopt FP8 block-scale default exclusions follow the literal
`_moe_backend_for` derives from the parsed formats. Removing
`moe_backend` then changes only those public entries and the literal branch of
`moe_impl_request`.

The configured choice itself travels as one value, `model_config.MoESelection`:
a `moe_backend` literal (`AUTO` included) or a tactic, never both
(`MoESelection.of(moe_backend, moe_tactic)`: the tactic when set, else the
literal). It is the configured counterpart of `MoEImplRequest`, which cannot
stand in for it because `AUTO` names no implementation until the architecture
and the checkpoint's quantization are known. `request()` is the request the
parsers read (None for an unresolved `AUTO`), `resolve_backend` the literal
model code is built for (`resolve_moe_backend` for a literal,
`pinned_moe_backend` for a tactic), and `loader_kwargs()` the two fields the
config loaders still take. A draft's own selection (`_draft_moe_selection`) is
one, or None when it inherits the target's, and is resolved against the draft's
weights by
`_copy_mtp_model_config_with_moe_selection` (MTP layers),
`_copy_model_config_with_moe_selection` (the Mistral Eagle3 draft) and DSpark's
`_derive_draft_model_config`, which reads only the draft stages'
`quant_config_dict` entries. The pair of fields remains only at the boundaries:
`ModelConfig` itself, the loader kwargs, and `llm_args`. The draft copies above
and the bf16 expert layers of Qwen3-Next and MuseSpark Open re-point the
selection with `ModelConfig.copy_with`, which changes `moe_backend` and
`moe_tactic` together and refuses one without the other.

An MXFP4 checkpoint does not fix the format its experts run as: the weights run
as `W4A8_MXFP4_MXFP8`, `W4A8_MXFP4_FP8` or `W4A16_MXFP4`, which differ in how
activations are quantized. `moe_resolution.mxfp4_quant_algo(request, sm)` picks
the SM's most preferred of the formats the request's candidates publish
(MXFP8 activations first from SM100, 16-bit activations first below it), so a
tactic naming one MXFP4 format, by its `quant` segment or by matching only one
(`deepgemm.mega_moe`), runs as that format. A literal reaches the CUTLASS leaves,
which serve all three, so it gets the SM's first choice; there is no
per-backend exception. `ModelConfig.get_mxfp4_quant_algo` applies the rule
lazily, once an MXFP4 checkpoint is detected, so loading other checkpoints does
not read the SM; an `AUTO` literal not resolved yet (`llm_utils`) names no
implementation and takes the SM's first choice. `OVERRIDE_QUANT_ALGO` still
takes precedence. Checkpoint parsing writes the target selection's format for
the MTP layers too, so an MTP copy that selects for itself picks the format
again (`_mxfp4_run_quant_config`) in a `quant_config_dict` of its own. The
embedded DSpark draft loads the target checkpoint, whose expert map describes
the main layers, so `external_drafter_config_kwargs` loads it without the
draft tactic, and `_derive_draft_model_config` picks the stages' format the
same way before resolving the tactic against the stages alone.

A modeling_v2 target declares the implementation ids it honors, since routes
read no tactic: `moe_impls_honored` for `moe_config.tactic` and
`draft_moe_impls_honored` for `speculative_config.moe_tactic`, each a
`frozenset` of ids; `"*"` (`_router_index.ANY_MOE_IMPL`) honors any, for experts
that `create_moe` builds and only that module runs, and undeclared means none. A
target whose own kernels read the built expert buffers lists only the id whose
layout they read: GLM-5.2 sm107 lists `trtllm.trtllm_gen.fused_moe.nvfp4`, the
Kimi K3 targets `trtllm.trtllm_gen.fused_moe.w4a8_mxfp4_mxfp8`.
`modeling_v2_resolve` declines a target (`require` raises) unless every
implementation the tactic can resolve to, narrowed to the formats the experts
run as on the architecture (`_declared_moe_quants`), is listed. So
`trtllm_gen` reaches the Kimi K3 targets, and `cutlass` does not.

A config copy that re-points `moe_backend` at one literal (a draft's own
backend, Qwen3-Next's bf16 expert layers, MuseSpark Open's bf16 layers,
DSpark's draft stages) clears
`moe_tactic`, or the pin would override the literal it just set. A draft copy
pinned by `speculative_config.moe_tactic` sets `moe_tactic` to that tactic and
`moe_backend` to the family `pinned_moe_backend` reads from the draft layer's
own format.

### `can_implement` must be pure

```python
@classmethod
def can_implement(cls, p: MoEProblem, d: MoEDeployment) -> MoEEligibility:
    if d.env.sm not in (100, 103):
        return _reject(MoERejectReason.SM_UNSUPPORTED, f"... got SM{d.env.sm}")
    if not d.env.has_dep(MoEDep.FLASHINFER):
        return _reject(MoERejectReason.DEP_MISSING, "... requires flashinfer")
    return MoEEligibility.ok()
```

Read `p` and `d`, nothing else. Specifically: **no** `get_sm_version()`, **no**
`import` to test whether a wheel exists, **no** `os.environ`. Those probes happen
once in `impl_environment.collect_moe_environment()` and arrive frozen as
`d.env`. A gate that probes the host instead answers a different question on
every machine, which is exactly the irreproducibility the frozen environment
exists to remove.

The same rule is why a gate reads `d.eplb_enabled` and `d.moe_lora_enabled`
instead of `self._supports_load_balancer()` — a predicate on `self` can only be
consulted after the object it might have to reject already exists.

Unknown is not false. A shape field can be `None` when the caller does not know
it yet, and a gate that reads `None` must abstain rather than reject, or a
missing `pretrained_config` attribute turns into a backend downgrade.

Abstaining has no state of its own: `MoEEligibility` is two-valued, so a gate
abstains by skipping its check and returning `MoEEligibility.ok()`. Read that
literally — `resolve_moe_impl` counts the candidate as eligible and may pick it
without the shape constraint ever having been proven. That is the accepted cost:
rejecting on absent information downgrades a backend that would have been
perfectly legal, and a caller who wants the constraint checked has to supply the
shape.

### Adding a new probe

Add a member to `MoEDep` or `MoEEnvFlag` and a probe function to the table in
`impl_environment.py`. Both enums are closed on purpose: a name not declared
there cannot be read during selection, which is what keeps the environment an
explicit input instead of a growing set of implicit ones.

### Pin or auto: what a selection promises

A MoE selection is a pin or auto, and the two make opposite promises. A
`moe_backend` literal is a legacy third kind (below).

- **Pin** (`moe_config.tactic`, `speculative_config.moe_tactic`): the user's
  choice is honoured exactly. Each layer runs one of the implementations the
  tactic names, or the model fails to build with every candidate's reason.
  Nothing is substituted, because running another implementation would answer
  a question the user did not ask. A tactic whose implementations do not run on
  the GPU, or decline the layer, is a configuration error to fix, not something
  to route around. The exception is a layer that model code re-points and
  warns the tactic does not apply to: Qwen3-Next's excluded (bf16) target
  expert layers run on CUTLASS, and MuseSpark Open's on the model's literal
  (see Backend Selection).
- **Auto** (no tactic, `backend` left at `AUTO`): the code chooses. The goal
  is that auto always ends on an implementation that runs, because production
  depends on it: an unquantized MTP draft layer in a MIXED_PRECISION checkpoint
  must not take down a model whose other layers are NVFP4. The code does not
  meet that goal yet. `ModelConfig.resolve_moe_backend` turns `AUTO` into one
  backend literal from the architecture, format and SM, and each layer is then
  resolved as that literal is: its family first, then `FALLBACK_IMPLS` (the
  CUTLASS leaves). That falls short in two ways:
  - The fallback is the CUTLASS leaves alone, and an `AUTO` that resolves to
    `CUTLASS` has none. A layer that the preferred family and the CUTLASS
    leaves both decline fails to build, even when another family could serve
    it. Under per-layer dynamic EPLB, for example, `AUTO` means
    `MEGAMOE_CUTEDSL` (`auto_moe_backend_for_load_balancer`) and every CUTLASS
    leaf is turned down as `EPLB_UNSUPPORTED`, so a layer MegaMoE CuteDSL does
    not serve has nothing to fall back to.
  - Model code is built for the resolved literal before any layer is resolved
    and still branches on it: the gate's bias dtype and the routing output
    dtype, the post-MoE finalize fusion, and TRTLLM-Gen weight preloading. A
    layer that degrades to a CUTLASS leaf runs under model code built for
    another family. `resolve_moe_impl` refuses that mismatch for a tactic, but
    on the auto path it only logs the degradation warning. The preferences in
    `resolve_moe_backend` do not check that their family runs on the GPU
    (Kimi K3 resolves to `TRTLLM` on every SM), so on a GPU outside the
    family's SM range every MoE layer takes this path.

A `moe_backend` literal other than `AUTO` and `VANILLA` (see below) is
neither. It reads like a choice, but when its family cannot serve a layer it
degrades to the CUTLASS leaves, so a user who asked for `TRTLLM` can get
CUTLASS with only a warning. That is a
legacy behavior, not a design to extend: the literals are planned for
deprecation in favour of tactics, `MoEImplRequest.fallback` exists only for
them and for auto, and new request kinds leave it empty, so that what is
configured is what runs.

The embedded MTP layers of a model make their own selection
(`speculative_config.moe_tactic`, else `speculative_config.moe_backend`). With
neither they inherit the target's literal, or resolve auto for their own
weights when a tactic pins the target. For example, the MTP block of an NVFP4
DeepSeek-V4 checkpoint keeps MXFP4 experts, which the NVFP4-only
`MEGAMOE_CUTEDSL` kernel cannot serve. With the body on that kernel and the MTP
layers on auto (a tactic on the target, or `moe_backend: AUTO` on the draft),
which resolves to `TRTLLM` for DeepSeek-V4 on SM100-SM119, that layer runs on
the TRTLLM-Gen leaf for its format while the other layers stay on MegaMoE.
Under the `MEGAMOE_CUTEDSL` literal with no draft selection, the layer inherits
the literal and degrades to the CUTLASS leaves.

Tests that pin a tactic keep its promise and do not rely on a fallback
(`tests/test_common/moe_tactics.py`):

- A case whose tactic names implementations of the SM100 family only
  (`SM100F_ONLY_MOE_TACTICS`, which a CPU test checks against their
  `can_implement`) runs only on that family. Elsewhere it skips when its name
  or id names the implementation, or when a cutlass case covers those GPUs, and
  otherwise runs CUTLASS (`sm100f_moe_tactic_or_cutlass`). FP8 block-scale
  experts set no tactic there instead (`sm100f_moe_tactic_or_auto`): their SM90
  and SM120/121 leaves are in the CUTLASS family, but `cutlass` names neither.
  The helpers gate no other tactic, so a case pinning one gates itself (the
  `b12x` cases carry `skip_no_sm120`).
- A tactic reaches the target only, so a case whose draft has to stay on the
  target's implementation pins it as well (`speculative_config.moe_tactic`),
  for the draft's own format: bf16 MTP layers under a `trtllm_gen` target pin
  `trtllm_gen`, and FP8 block-scale MTP layers pin
  `fp8_block_scales_moe_tactic()`. A draft stays unpinned when the target's
  tactic cannot serve its experts on the case's GPUs (the CuTe DSL grouped GEMM
  runs bf16 on SM107 only).
- A deployment that a modeling_v2 target serves keeps its backend literal
  unless the target honors the tactic (`moe_impls_honored`) and, when its draft
  has to stay on the target's implementation, a draft tactic as well
  (`draft_moe_impls_honored`). Under the default `modeling_v2='auto'` an
  unhonored tactic makes the target decline and the built-in model run, so the
  case would still pass without covering the target. A draft left unpinned
  under a target tactic resolves `AUTO` for its own weights instead of following
  the target (CUTLASS for the MTP layers of the GLM-5.2 SM107 low-latency
  target).

What is never allowed is substituting quietly. Every resolution returns a
`MoEResolutionReport` naming the winner, every rejected candidate, its
`MoERejectReason`, and the environment fingerprint; a degradation additionally
logs a warning once per layer. `report.degraded_from` is the answer to "why did
my `moe_backend` not take effect". It is taken from the requested
implementations' rejections only (the fallback candidates are asked after
them): the highest-priority one that declined for a reason other than the
layer's format or the SM. On SM100 the SM120-only b12x leaves lead the `CUTEDSL`
family, so without the SM exclusion their `SM_UNSUPPORTED` would stand in for
the CuteDSL grouped-GEMM leaf's rejection. The same exclusion means a leaf that
serves the format but not a deployment setting must not answer
`QUANT_UNSUPPORTED`, or the report blames another candidate: the B12x NVFP4
leaf declines `force_dynamic_quantization` as `DYNAMIC_QUANT_UNSUPPORTED`.

Two things fail hard, and they fail in different places. An unknown or retired
backend literal raises `ValueError` before any candidate is considered, so there
is no report to inspect — a misspelled backend is a config error to fix, not
something to route around. Nothing being able to serve the layer is the opposite:
`resolve_moe_impl` still returns a full report, with `winner is None` and every
rejection recorded, and `impl_class_for` is what raises. Catch the first, read
the second.

`NO_FALLBACK_BACKENDS` lists the literals that never degrade, and `VANILLA`
is its only member. Vanilla exists to produce reference numerics, so a
caller comparing a kernel against it is not helped by getting Cutlass back with a
warning — that silently answers a different question than the one asked. A
`VANILLA` request whose gates reject therefore takes the `winner is None` path and
raises with the whole rejection trail.

The report is diagnostic rather than pinnable: `_legacy_backend_name` fills
`winner`, `eligible` and `rejected[].legacy_backend` from `__name__`, so the
report (including the `to_dict()` artifact a tuning result is replayed from)
records class names. `TritonFusedMoE` and `VanillaMoE` publish no `MoEImplId`,
so no tactic reaches them. A class name is not an identity: read
`descriptor.identity`.

### Cross-rank agreement

Every rank resolves independently, so a wheel installed on some nodes and not
others makes ranks pick different impls. The symptom is a hang, not an error:
the ranks allocate differently shaped expert weights and then wait for each
other in a collective that no longer matches.

Selection does not police this itself. `MoEEnvironment.fingerprint()` is recorded
in every `MoEResolutionReport`, so comparing two ranks' reports names the
divergence immediately — but that is a diagnosis after the fact, not a guard.
An automatic check has to be a collective, and selection is the wrong place to
start one: `resolve_moe_impl` runs per MoE layer, so its participants are
"the ranks that happen to build a MoE layer", which under pipeline parallelism
is not every rank (a stage holding only dense layers never calls it). A
collective entered by that set on the world group deadlocks. If such a check is
added later it belongs at an initialization point every rank reaches
unconditionally, not here.

### A layer's format is fixed when it is built

Resolution picks an implementation from the quantization the layer has when
`create_moe` runs, and a leaf *is* one format: its weight method, input
quantization and kernel flags do not change afterwards. So a model whose
experts can end up in another format than the model-level `quant_config`
(MIXED_PRECISION checkpoints, `exclude_modules`) passes the layer's final
quantization to `create_moe` as `override_quant_config`.
`modeling_utils.moe_experts_quant_config(model_config, experts_prefix)` computes
it the way the `__post_init__` passes would (the `quant_config_dict` entry, by
the match `apply_layerwise_quant_config` uses, then the `exclude_modules`
match); every MoE model without a lookup of its own passes it at its
`create_moe` call. The `exclude_modules` patterns must already name TRT-LLM
modules by then, so GptOss translates its checkpoint names before it builds
its layers.

The model's `__post_init__` passes (`apply_layerwise_quant_config`,
`apply_quant_config_exclude_modules`) can still rewrite a layer's
`quant_config` before its weights are allocated. The CUTLASS, TRTLLM-Gen, B12x
and CuteDSL grouped-GEMM leaves check the final value in `create_weights`
through `impl_contract.require_layer_quant_format` and raise if it no longer
matches the format they were resolved for, instead of allocating weights the
checkpoint cannot fill.

## Backend Capability Matrix

### Quantization Support

Each backend's `can_implement(p, d)` classmethod declares what it supports. Source of truth: the `can_implement` classmethod in each backend file.

| Quantization | Cutlass | TRTLLMGen | DeepGemm | DenseGEMM | CuteDSL | MegaMoE-DG | MegaMoE-CuteDSL | Triton | Marlin | Vanilla |
|---|---|---|---|---|---|---|---|---|---|---|
| Unquantized (BF16/FP16) | Y (SM80+) | Y (SM100/103/107, BF16)§ | N | N | Y (SM107, BF16, SwiGLU only)¶ | N | Y (SM100/103, BF16; SwiGLU, bias-free SwigluBias, SiTU and the non-gated Relu2, no expert bias; `top_k` <= 32; `hidden_size` and `intermediate_size` % 64 == 0) | Y (SM90, BF16) | N | Y |
| FP8 QDQ | Y (SM89+) | N | N | N | N | N | N | Y (SM90) | N | Y |
| FP8 Block Scales | Y (SM90, SM120) | Y (SM100/103/107) | Y (SM100/103/107) | N | N‡ | N | N | N | N | Y |
| NVFP4 | Y (SM100/103/107/120/121) | Y (SM100/103/107) | N | Y (SM100/103) | Y (SM100/103/107/120/121)¶ | N | Y (SM100/103/107, cu13 cutlass-dsl + symmetric-memory provider; per-expert alpha/norm_const + SwiGLU clamp; gated activations only (SwiGLU, bias-free SwigluBias, SiTU); `top_k` <= 16) | N | Y (SM89-SM99) | Y |
| NVFP4_PLUS (E2M1, UE5M3 per 32, no global scale) | N | N | N | N | Y (SM107, SwiGLU)※ | N | N | N | N | N |
| W4A16 NVFP4 | Y (SM80+, dequant-on-the-fly) | N | N | N | Y (SM120/121, BF16, via `FlashinferCutedslW4a16Nvfp4Impl`, needs flashinfer) | N | N | N | Y (SM89-SM99, BF16) | Y |
| W4A8 NVFP4 FP8 | N | Y (SM100/103) | N | N | N | N | N | N | N | N |
| W4A16 MXFP4 | Y (SM90) | Y (SM100/103/107) | N | N | N | N | N | Y (SM90) | N | N |
| W4A8 MXFP4 FP8 | Y (SM100/103/107) | Y (SM100/103/107) | N | N | N | N | N | Y (SM90) | N | N |
| W4A8 MXFP4 MXFP8 | Y (SM100/103/107/120/121) | Y (SM100/103/107) | N | N | N | Y (SM100/103/107, requires `hidden_size % 512 == 0`) | N | N | N | N |
| W8A8 MXFP8 MXFP8 | Y (SM100/103/107) | N | N | N | Y (SM100/103/107, fused FC1+FC2 kernel, needs the `MoEDep.CUTEDSL_MXFP8_FUSED_FC12_RUBIN` / `_BLACKWELL` probe of that SM, `hidden_size % 512 == 0`, `intermediate_size_per_partition % 128 == 0`, no EPLB) | N | N | N | N | N |
| W4A8 AWQ | Y (SM89/90) | N | N | N | N | N | N | N | N | N |
| W8A16 | Y (SM80+) | N | N | N | N | N | N | N | N | N |
| INT4 WoQ (W4AFP8) | N | N | N | N | N | N | N | N | N | N |

§ The unquantized TRTLLM-Gen leaf is `TrtllmTrtllmGenBf16Impl`: BF16
activations and weights on the `Bmm_Bfloat16_Bfloat16Bfloat16` batched-GEMM
cubins through `trtllm::bf16_moe_runner`, with the weights in the shuffled
BlockMajorK layout `BF16TRTLLMGenFusedMoEMethod` produces. It is the only
TRTLLM-Gen leaf reachable on a host with no quantization configured at all. Its
cubins ship gated SwiGLU and Relu2 gemm1 epilogues and take no expert bias or
activation constants. Its shape gates are kernel requirements: every BF16 cubin
has tileM 128 and tileK 128 (or 64), so `hidden_size` and
`intermediate_size_per_partition` both have to be multiples of 128. A
non-aligned layer is `SHAPE_UNALIGNED` and falls back to Cutlass rather than
failing at warmup — Qwen3.5-35B BF16 TP8 shards 512 → 64 and takes that path.
More than 2048 expert slots or `top_k` above 32 is `ROUTING_UNSUPPORTED`. The
kernel routes from the logits, except while something reads the host top-k
(Router Replay, ExpertStatistic, the layer-wise benchmark calibrator,
`ENABLE_PERFECT_ROUTER=expert_ids`): then the leaf routes on the host.

¶ On SM107 both CuteDSL grouped-GEMM leaves need `MoEDep.CUTEDSL_RUBIN` (the
installed CuTe DSL exposes the Rubin helpers), and the family carries three
constraints the other SMs do not:

- **Fused finalize is mandatory.** There is no unfused FC2 — NVFP4 has no plain
  grouped GEMM there, and the BF16 op fuses finalize unconditionally. Disabling
  finalize fusion, explicitly or by configuring LoRA, is
  `FINALIZE_FUSION_REQUIRED` rather than a late `NotImplementedError`.
- **Unquantized is SwiGLU-only, without a clamp.**
  `cute_dsl_bf16_gather_grouped_gemm_swiglu_rubin` takes no activation argument
  or constant, so another activation or a clamped SwiGLU is
  `ACTIVATION_UNSUPPORTED`; NVFP4 forwards `activation_type` and the clamp, and
  serves Relu2 and SiTU too.
- **Locality domain excludes EPLB and DWDP.** Localized weight shards are built
  once from the loaded weights, so they cannot follow expert migration
  (`EPLB_UNSUPPORTED`) or parameter rebinding. DWDP is not an error: with
  `uses_locality_domain` true, `_dwdp_ineligibility` names the reason and DWDP
  leaves the layer unmanaged.
  Both locality-domain kernels also fuse SwiGLU, so `plan_moe` declines any other
  activation: an NVFP4 Relu2 layer runs unpartitioned rather than being rejected.

※ `NVFP4_PLUS` stores the E2M1 values of NVFP4 with one UE5M3 scale per 32
values and no global scale, which SM107's block-scaled MMA reads natively. Its
weights load from MXFP4 checkpoints of bias-free SwiGLU experts, such as the
DeepSeek-V4 routed experts; GPT-OSS-style experts, with biases and a custom
SwiGLU, are declined. `NVFP4PlusCuteDslFusedMoEMethod` turns every E8M0 scale
into the UE5M3 code of the same power of two, which is exact from 2^-17 to
2^16: smaller scales become 0 (their blocks are below 6 * 2^-18 in magnitude),
and larger ones raise `ValueError`. Such a checkpoint has no `weight_scale_2`,
`input_scale` or `pre_quant_scale`, so the alphas and input scales stay 1, and
the loader rejects a checkpoint that has them. `OVERRIDE_QUANT_ALGO=NVFP4_PLUS`
selects the format; a checkpoint's own quantization config cannot name it.
Under the override `moe_config.backend: AUTO` resolves to `CUTEDSL`, and any
other backend is rejected while the config loads. The leaf needs `hidden_size`
to be a multiple of 512 (the FC1 kernel gathers each token's scales in 16-byte
copies) and `intermediate_size_per_partition` a multiple of 128 (FC2 reads its
input scales in whole 128x4 tiles), and declines other shapes as
`SHAPE_UNALIGNED`. It runs the Rubin NVFP4 grouped-GEMM kernels with UE5M3
scales through the `cute_dsl_nvfp4_plus_*_rubin` ops, quantizes its input with
the CuTe DSL `nvfp4_plus_quantize`, and has no locality-domain, DWDP or
count-native DeepEP path.

Cutlass covers `W4A16 NVFP4` on a wider SM range than plain `NVFP4` because the
two run different kernels: `W4A16NVFP4CutlassFusedMoEMethod` dequantizes the FP4
weights into the activation dtype each forward and then calls the unquantized
kernel, so it inherits that path's `SM80+` floor instead of needing NVFP4
tensor cores. This is what makes Cutlass the landing spot when a W4A16 NVFP4
layer finds no specialized backend — the B12x W4A16 leaf without flashinfer
or with float16 activations, or any SM outside Marlin's 89-99 and B12x's
120/121.

‡ No CuteDSL leaf publishes `fp8_block_scales`; the DeepGEMM and TRTLLM-Gen
leaves own the format on SM100/103/107 and Cutlass on SM90/SM120/SM121. Because a
`CUTEDSL` request considers only the CuteDSL family plus the Cutlass fallback,
an explicit `moe_backend="CUTEDSL"` on an FP8-block checkpoint at SM100 fails
resolution; request `DEEPGEMM` or `TRTLLM` for that checkpoint instead.

### Activation Support

Activation is **declared, never inspected**: no factory or selection code asks
what class a backend is in order to decide whether it can run a checkpoint's
activation. Three types in `activation.py` carry that instead.

| Layer | Type | Written by |
|-------|------|------------|
| Carrier | `MoEActivation` = `SwigluActivation` \| `SwigluBiasActivation` \| `SiTuActivation` \| `SimpleActivation` | The **model**, passed as `create_moe(activation=...)`; the default `DEFAULT_MOE_ACTIVATION` is plain SwiGLU. One frozen dataclass per kind, so a kind and its constants cannot disagree, and a constant the kind does not have cannot be written down at all |
| Declaration | `MoEActivationSupport` — `kinds`, an `ActivationParamShape` for `alpha_beta` and `limit`, plus `clamp_after_silu` | The **backend**, as an `activation_support` class attribute. Every backend declares one; `resolve_activation_support` raises if a module does not |
| Adapter | `install_activation_params` → `materialize_activation_params` | Not the backend: the `apply_moe_impl_construction_state()` every execution unit already calls installs the slots, and `ConfigurableMoE` re-installs after the EPLB sync and inside `create_weights`. A complete layer that owns kernels directly (`TritonFusedMoE`, `VanillaMoE`) calls it itself — `MoE.__init__` deliberately does not, because a wrapper's declaration is the backend's |

The carrier names constants **semantically**, per kind; only the declaration and
the adapter speak the ABI. `SwigluActivation` has `clamp` and the
`clamp_after_silu` mode (false by default, preserving the historical
pre-activation clamp);
`SwigluBiasActivation` has `gate_sigmoid_scale` / `linear_offset` / `clamp`;
`SiTuActivation` has `gate_softcap` / `linear_softcap` and no clamp at all;
`SimpleActivation(kind)` covers the kinds that take no constants. `constants()`
is the single seam where those become the functor's `alpha` / `beta` / `limit`
registers — and it has to be a seam, because the registers are borrowed for
unrelated jobs: `SwigluBias` reads `alpha` as a scale inside the sigmoid and
`beta` as an additive offset (neutral `0.0`), while `SiTu` reads both as tanh
soft-cap magnitudes the kernel divides by, so they must be positive (neutral
`1.0`). A single nullable `beta` has no coherent default without first finding
the kind, which is exactly the lookup this split removes.

`kinds` is what the kernels **execute**, not what the gate tolerates — several
backends quietly narrow an accepted kind to SwiGLU or SiLU, and those kinds must
stay out of the declaration.

The adapter assigns the three constant slots — `act_alpha`, `act_beta`,
`act_clamp` — plus the scalar `act_clamp_after_silu` mode, and those are the
only names a forward path or a quantization method reads. The
op schemas keep their historical spelling, so a backend passes
`torch.ops.trtllm.fused_moe(swiglu_alpha=self.act_alpha, ...)`; only the Python
plumbing was renamed. The slots' *types* come from the backend's declaration,
never from the checkpoint:

- `PER_EXPERT_TENSOR` → `float32[expert_size_per_partition]`. A scalar is
  broadcast; a caller tensor of the right length is cloned, because
  `quantization.py` divides these buffers in place by the FC31 scale.
- `UNIFORM_SCALAR` → one `float`. A per-expert tensor whose values are not
  *exactly* equal is rejected rather than averaged: the kernel bakes one value,
  so a tolerance here would discard the experts that differ instead of
  approximating them.
- `UNSUPPORTED` → the candidate is declined during resolution
  (`MoERejectReason.ACTIVATION_UNSUPPORTED`) whenever the layer's activation
  fills that register, so a backend that can serve it is still reachable.

`W4A8_MXFP4_FP8` rebuilds its non-persistent activation registers from
`module.activation` in `cache_derived_state`, including after meta-device
materialization and runtime-weight transfer. Beta and clamp are divided by
the FC1 dequant scale, so repeated cache-state rebuilds do not compound the
conversion. FC1 and FC2 biases are converted during checkpoint loading using
their respective dequant scales.

`clamp_after_silu=True` is a separate execution capability rather than a
register shape. The resolver declines a backend unless its declaration opts in,
and materialization enforces the same contract. The CUTLASS grouped-GEMM leaves
opt in because their SwiGLU adaptor consumes the mode. The SM120
FP8-block-scale leaf runs a Triton kernel that clamps before the SiLU only and
takes the clamp by value, so it declares `kinds={Swiglu, Geglu}` with
`limit=UNIFORM_SCALAR` and nothing else.

With `USING_OSS_CUTLASS_MOE_GEMM=OFF`, the Torch runner uses the bundled
internal kernel archive's legacy interfaces. That build supports pre-SiLU
SwiGLU clamping and rejects post-SiLU clamping, SiTu, Relu2, routed-expert LoRA,
MXFP8 activations or weights, NVFP4 weight-only MoE, FP8-input W4A8,
dynamic FC2 scaling, per-expert W4A8 activation scales,
all-to-all, unpadded output, a separate valid-token count, and unswizzled
input scales. These features require the open-source kernels. The shared
MoE kernel tests use the public quantization utilities with either runner;
post-SiLU, unpadded output, and MXFP8 x MXFP4 cases skip for the internal runner.
The FP8-input W4A8 fixture and all-to-all variants require the OSS build. The Torch
boundary translates public activation IDs to the internal enum values.
When SwiGLU parameters are present, it supplies missing alpha/beta defaults
as tensors so the legacy archive consumes the clamp limit.
Public routing helpers remain available in either build.
The build mode is collected once into `MoEEnvironment.oss_cutlass_moe` and
included in its fingerprint. Libraries without the build-mode query preserve
the OSS default. One family gate, `cutlass/eligibility.check_oss_cutlass_build`,
runs after the support gates in every CUTLASS leaf that issues
`torch.ops.trtllm.fused_moe` (`issues_fused_moe_op`; not the SM120 Triton leaf)
and rejects SiTu and Relu2,
the formats whose leaf sets `requires_oss_cutlass_build` (`MXFP8`,
`W4A8_MXFP4_MXFP8`, `W4A16_MXFP4`, `W4A8_AWQ`), dynamic FC2 scaling on the leaf
that sets `uses_dynamic_fc2_scale` (`NVFP4`), post-SiLU clamping, and
routed-expert LoRA. The B12x NVFP4 leaf runs the same gate for the prefill
chunks it routes through CUTLASS; it declines dynamic quantization before
that gate on any build, because its decode route cannot honour it. W4A8 AWQ
uses per-expert activation-scale buffers and is unavailable in the legacy build. `CutlassFusedMoEBase` exposes
`supports_alltoall` before communication selection; it is False only for a
leaf that issues the op on a legacy build. Unsupported auto-selection
falls back to AllGather/ReduceScatter, and
explicit all-to-all requests fail before allocation. Construction validation
retains an all-to-all backstop. Input layout and token-count options supplied
to native operators directly retain runtime guards.
The neutral SwiGLU tensors are cached by device, expert count and CUDA stream;
warm eager forwards reuse them without allocations or fill kernels. During CUDA
graph capture, each forward creates its own defaults and records their fills in
that graph instead of retaining graph-pool tensors in the runner cache.

The CPU resolution tests run in `l0_cpu.yml`; routing and activation numerics
run in the H100 single-GPU list before merge and in the B200 one post-merge. The
H100 C++ kernel stage discovers
both OSS and bundled-internal MoE variants through CTest. With OSS kernels
disabled, `mixtureOfExpertsTest` exercises the bundled runner directly.

Declare `limit_when_absent` only when the ABI has no encoding for "no clamp":
`TrtllmCutedslGroupedGemmNvfp4Impl` passes `float("inf")` because its epilogue
always applies the clamp functor. It is substituted *before* coercion, so a
`PER_EXPERT_TENSOR` backend gets it broadcast like any other scalar, and
`MoEActivationSupport` rejects it outright next to `limit=UNSUPPORTED`.

TRTLLM-Gen is the one exception, and it is a per-class one: its clamp is a
per-expert tensor for the FP4 fused-activation cubins but a by-value `float`
for the FP8 block-scale kernel (`DevKernel.h`, `float swigluLimit`), so
`TRTLLMGenFp8BlockScalesBase` overrides `resolve_activation_support` to narrow
the shape while the rest of the family falls through to the class attribute.
`resolve_activation_support` is probed with `getattr` for exactly that reason.
`ConfigurableMoE.create_weights` installs the slots ahead of each allocation,
guarded so a pass that is not allocating does not re-run the in-place division
`NVFP4TRTLLMGenFusedMoEBaseMethod` applies to `beta` and `clamp`.

Selection keeps both halves of the picture in the tuning key —
`MoEProblem.activation` (the kind), `MoEProblem.activation_constants` (which
registers the carrier actually fills), and `MoEProblem.clamp_after_silu` (the
clamp order) — because the kind alone does not separate a clamped layer from an
unclamped one or distinguish the two clamp orders, and those compile to
different kernels.

**gpt-oss / MiniMax SwiGLU** is a separate axis: a backend can execute the kind
and still reject the format it arrives with. The gpt-oss package (per-expert
bias plus filled `alpha` / `beta` / `limit`, summarized as
`MoEProblem.swiglu_gptoss_style`) is declined by every specialized backend whose
`kinds` omit `SwigluBias` (the CuteDSL grouped-GEMM leaves, the B12x leaves,
`DeepGemmFusedMoE`, `TrtllmCutedslDenseGemmNvfp4Impl`, the Marlin leaves). The
TRTLLM-Gen and CUTLASS leaves admit it per format through
`supports_gptoss_style` (on CUTLASS: unquantized, MXFP8, NVFP4 and the three
MXFP4 formats). The kernel takes the three constants for every format; what
limits the set is the weight methods. W8A16 and W4A8_AWQ keep a bias shape that
is wrong for their transposed layouts, and NVFP4 sets
`rejects_gptoss_expert_bias` because its weight pad assumes 2-D, so MiniMax-M3
(no expert bias) is in and a 1-D gpt-oss bias is out. Each way of getting the
set wrong has a test that catches it:

- `ModelConfig.get_mxfp4_quant_algo` maps gpt-oss to `W4A16_MXFP4` below SM100
  and to the `W4A8_MXFP4_*` pair at SM100+, so a gate on `W4A8_MXFP4_MXFP8`
  alone leaves gpt-oss unservable on Hopper (Cutlass is the fallback and every
  other backend abstains).
- Dropping the gate un-skips the `test_configurable_moe_single_gpu` gpt-oss ×
  CUTLASS matrix, which then fails inside weight loading.
- Leaving out the unquantized leaf rejects `test_gpt_oss_trtllmgen[cutlass]`.
- Excluding NVFP4 as "gpt-oss bias" rejects `TestMiniMaxM3::test_nvfp4`.

### Scheduler / EPLB Constraints

- `FUSED_COMM` backends (`DeepgemmCudaW4a8Mxfp4Mxfp8Impl`, `TrtllmCutedslMegaMoeNvfp4Impl` and `TrtllmCutedslMegaMoeBf16Impl`) **must not** layer host-side `Communication.dispatch` / `.combine` on top of the fused kernel — `ConfigurableMoE._create_comm_strategy_auto` returns `None` for them.
- `FusedCommMoEScheduler` calls `backend.quantize_input(...)` for every chunk, zero-token chunks included (so peer ranks can cross the in-kernel NVLink barrier), except after the fused route+quant and for a backend that `supports_fused_prepare` (it quantizes inside `run_moe`). Each fused-comm backend therefore MUST make `quantize_input` tolerate `x.shape[0] == 0` and return its own empty tensor layout; the scheduler does NOT synthesize backend-specific empty tensors.
- Dynamic EPLB requires backend and quantization-method support; backends gate wrapper-level constraints in `validate_configurable_moe`. `MegaMoEDeepGemm` routes to slot IDs and migrates the transformed DG weights its quantization method registers (`num_slots % ep_size == 0`). `TrtllmCutedslMegaMoeNvfp4Impl` declares `supports_eplb=True`; its quantization method registers the MegaMoE-format derived params and `fc1_norm_const` with the load balancer alongside the raw NVFP4 family, so per-slot migration stays byte-consistent. `TrtllmCutedslMegaMoeBf16Impl` declares it too: its kernel reads `w3_w1_weight` / `w2_weight` directly, and for gated activations `UnquantizedMegaMoECuteDslMethod` interleaves FC1 rows on the routed weights and the EPLB host staging alike, so migrated slots arrive in kernel layout. Relu2's FC1 rows are read as loaded, so its slots migrate as loaded. It does not declare `supports_per_layer_dynamic_eplb`: the live kernel planes and the HALO-Q/TMA copy come from `NVFP4MegaMoECuteDslMethod`, so per-layer dynamic EPLB resolution declines it.
- Online EPLB migrates an expert from a host copy, so an EPLB-supporting
  quantization method keeps one for every per-expert tensor its kernels read,
  scales and alphas included. The copy covers
  `layer_load_balancer.get_load_expert_ids()` and is indexed by position in that
  list, which on a multi-node run can be longer than the local slots, and it is
  registered in the `weight_fns` passed to
  `register_all_parameter_slot_and_to_fix_weight_fns`. A tensor left out keeps
  the previous expert's values after a migration, with no error; extend
  `tests/unittest/_torch/moe/test_w4a16_nvfp4_eplb.py` for a new one.
- `FUSED_COMM` backends call the EPLB statistic update with `ignore_allreduce=False`: the fused kernel has no side channel for an external statistics gather, so the load balancer runs its own EP-wide AllReduce, on its auxiliary stream under multi-stream (CUDA graph warm-up and capture) and inline otherwise. The fused kernel launch waits for it (`wait_for_statistic_allreduce`), in eager forwards and captured graphs alike, because the fused kernel fills the GPU and synchronizes across ranks inside the kernel: run alongside the AllReduce, which of the two kernels becomes resident first can differ between ranks and every rank hangs. For any backend `FusedCommMoEScheduler` waits right before `run_moe`, so routing overlaps the AllReduce, and so does quantization where the scheduler runs `quantize_input`. `MegaMoEDeepGemm` keeps that wait; under `supports_fused_prepare` its quantization moves into `run_moe` (`megamoe_prepare`, after the wait), so only routing overlaps. A backend that declares `takes_before_launch` (only `TrtllmCutedslMegaMoeNvfp4Impl`) gets the wait as `MoERunContext.before_launch` and issues it after its route and activation staging and before its first fused launch, bucket priming included: routing, the activation quantization (the scheduler's `quantize_input`, or the one-launch staging under `supports_fused_prepare`) and the staging all overlap the AllReduce.
- Warmup expert placement (`MoeLoadBalancerConfig.warmup_placement`, standard mode only; `moe_warmup_placement.py`) learns the placement of the static balancer layers from the live rows of real requests: each round swaps at most `max_moved_fraction` of a layer's slots between heavy and light ranks and moves their per-slot tensors GPU to GPU in place (captured CUDA graphs stay valid); opt-in `step_ema` and `drift_alpha` on `MoeWarmupPlacementConfig` (both `0.0` by default, forwarded via `OnlineDriftConfig`) enable rank-0 per-round increment EMA and round-to-round routing-distribution drift extrapolation before freezing after `max_migrations` rounds. With extra slots (`num_slots > num_experts`) a layer keeps copies of experts, which hold the same bytes, so outputs are unchanged; each round also moves the copies towards hot experts (cold experts take the extra slots a layer does not need). A backend that `counts_routes` adds the picks in its routing launch; otherwise the schedulers issue a separate count launch. Only a backend that implements `on_expert_placement_changed` is re-placed: `TrtllmCutedslMegaMoeNvfp4Impl` applies a static placement itself (`maps_expert_slots`), so `FusedCommMoEScheduler` hands it expert ids and its route + quantize launch writes slots into the launch bucket. Layers on other backends keep their configured placement, and a model whose MoE layers all run other backends is rejected at load.
- A MegaMoE CuteDSL launch stages its routes under the forward's live-row word (see [Fused-comm execution flow](#fused-comm-execution-flow-megamoe-style)): a new launch over part of a forward (another split, a model fast path) must enter `live_rows.part_of_the_forward()`, or it drops real rows.
- Per-layer dynamic EPLB uses `MoeConfig.load_balancer.mode=per_layer_dynamic` with
  `num_slots` greater than the model expert count. Backend resolution selects
  `MEGAMOE_CUTEDSL` when no concrete backend is requested and rejects an
  incompatible explicit backend before model construction.
- Per-layer dynamic EPLB requires `CUDA_SCALE_LAUNCH_QUEUES=4x` before CUDA context
  initialization. TensorRT-LLM applies the setting before `TorchLlmArgs`
  validation and CUDA initialization/device probes, and propagates it to MPI,
  direct, and Ray workers. Applications that initialize CUDA before TensorRT-LLM
  must set it at process startup.
- HALO-Q and the in-switch TMA copy run as one kernel on the higher-priority
  copy stream, one CTA per auxiliary SM. Each CTA raises a device route epoch
  once its routes are written. The main stream may enqueue shared-expert work
  and input quantization before its first routed-expert use, where a stream
  memory wait on that epoch orders it after the routes. Each layer binds one
  main stream, the executor's execution stream, on which warmup and serving
  submit from their own threads; the path does not require a CUDA green
  context or a steady-state host wait.
- HALO-Q waits for every EP rank inside the kernel and traps once a peer is
  later than its spin bound. Each launch passes the bound, which
  `SchedulerSpinBound` takes from the MoE communication timeout guard: the
  warmup timeout during warmup and AutoTuner profiling, the native bound
  otherwise.
- `helper_slot_mode=shared_banks`, HALO-Q's default, has all layers alternate
  between two shared helper banks and copies every helper expert in every
  forward pass. `helper_slot_mode=per_layer_resident`, HALO-R's default
  (`validate_planner_auxiliary_sms` resolves an unset value per planner),
  gives each layer its own
  helper-slot set, and the copy keeps a per-layer table of the expert each
  helper slot holds so that it skips experts a whole team already holds. Any
  other writer of those helper rows would invalidate the table. Beyond EP8,
  HALO-Q's `per_layer_resident` needs a rank hierarchy that ends in rank pairs
  (EP16); other sizes are rejected when the slot pool is built, because their
  pair and team multicast objects exceed the binding budget
  (`geometry.per_layer_helper_sets_supported`). So does a model with more MoE
  layers than `geometry.per_layer_helper_set_limit` (63 at EP8, 119 at EP16).
  HALO-R's helper sets bind no multicast object, so neither limit applies to it.
- `planner: halo_r` swaps HALO-Q and the TMA copy for HALO-R
  (`per_layer_dynamic_eplb/halo_r_planner.py`). Its scheduler and unicast
  relay copy run as one kernel on the `auxiliary_sms` CTAs
  (`moeRebalanceHaloR.cu`; the planner is in `moeRebalanceHaloRPlanner.h`, the
  relay device body in `moeRebalanceRelay.cuh`). It reuses the count exchange,
  ordinal and route passes of `moeRebalanceHaloQKernel.cuh`, the plan field
  layout and the `CudaPhysicalSlotScheduler` buffers. Its group subclasses
  `RebalanceSlotSchedulerGroup`, so generations, the route hold, the deferred
  route wait, the lent routes, the lease and `SchedulerSpinBound` are HALO-Q's;
  `HaloRRelayEndpoint` replaces the TMA endpoint. `registry.py` maps each
  `planner` value to its group builder and capabilities
  (`PER_LAYER_DYNAMIC_PLANNERS`); the manager reads it, and `llm_args`
  keeps the `planner` `Literal` and the `auxiliary_sms` bounds and imports
  the map lazily.
  HALO-R's helper sets get no multicast object (`helper_multicast=False` on
  `SharedSlotArenaProvider`): the relay writes peers' helper rows through
  `peer_helper_bases`, and the provider returns the layer's base
  `LiveWeightArena`, whose helper planes have `mc_view=None` and no HALO
  levels; the pool creates no pair or team objects for it and maps no peer's
  helper chunk into the layer views. Only the record pages keep their
  multicast objects: they hold the READY cells and the small fp32 scale
  planes, whose views keep their `mc_view`. Contract tests in
  `test_halo_r_contracts.py` pin the attributes HALO-R sets for HALO-Q's
  methods and the methods it overrides. Each CTA checks every status word and
  then raises the route counter; a failure traps before that, so MegaMoE never
  reads routes of a failed launch. With `per_layer_resident`, a per-layer
  residency table (updated by the last CTA before READY, reset on a weight
  rebind) lets the relay skip receivers that hold their expert and keeps a
  resident expert in its slot. Breakable prefill graphs capture HALO-R's layer
  calls in the runner's own segments, not in HALO-Q's parent MoE graph: its
  registry entry clears `uses_parent_moe_graph`, so its manager offers no
  `validate_breakable_prefill_graph` and the runner keeps its own capture
  stream. There the READY value and the route target a layer call hands the
  device are constant
  (its spin bound is too, except for the first-launch bound described under
  [Communication timeouts](#communication-timeouts)): READY is 1, drained and
  reset by the next launch before its count exchange; the route wait waits for
  the launch's completion event (nominally, every CTA has begun), which makes it a graph
  successor of the kernel so that no schedule runs it first, then for
  `auxiliary_sms`, and resets the counter in one batched stream memory
  operation; MAIN may change between layer calls behind a MAIN-to-MAIN fence;
  and `finish` joins COPY into MAIN. The fence sees only host layer calls:
  after a capture the host's MAIN stays the capture stream while replays run on
  the execution stream, so an eager call on the capture stream after a replay
  must be ordered after it by the caller, as the breakable runner's
  `wait_stream` before each warmup does.
  `forget_helper_residency` is an EP collective that raises when the ranks
  differ in which layer they reset or how often.
- HALO-Q and TMA follow the native-operator path under
  `cpp/tensorrt_llm/kernels/moe/loadBalance/dynamicEplb` and
  `cpp/tensorrt_llm/thop/moe/loadBalance`. The scheduler accepts the original
  contiguous CUDA `int32` route tensor; do not restore route staging, tail
  fills, or a host-generated copy plan.
- Rebalance resources are model-scoped. Worker shutdown and construction
  rollback must release the scheduler, TMA bindings, shared-slot mappings,
  and fabric allocations collectively. Forward execution must not retain
  activation tensors after their consumer has been enqueued.
- Per-layer dynamic EPLB lives in `per_layer_dynamic_eplb/` (`manager`,
  `layer`, `arena`, `planner`) and reuses the EPLB seams.
  `maybe_create_moe_load_balancer` builds `PerLayerDynamicMoeLoadBalancer`,
  which shares the `BaseMoeLoadBalancer` lifecycle with `MoeLoadBalancer`, and
  `add_layer` returns a `PerLayerDynamicMoeLayerLoadBalancer` with
  `produces_replica_plan = True`. In every chunk `_load_balancer_route` plans,
  the backend reads `MoERunContext.replica_plan`, and the post-`run_moe` hook
  releases the plan. `FusedCommMoEScheduler` gives such a layer the backend's
  fused route + quantize launch only when the backend declares
  `replica_plan_fuses_route_quant`, as MegaMoE CuteDSL does: the launch returns
  the expert IDs for the planner, and `run_moe` stages the planner's slots over
  the IDs the launch wrote and keeps its weights, activation and scales. Any
  other backend routes and quantizes such a layer separately, leaving the
  plan's SMs to the copy kernel. The planner consumes logical routes, so the expert
  statistics and the layer-wise calibrator record (or replay) them before the
  route; standard EPLB records the slots after it. When the forward raises,
  `MoeLoadBalancerIterContext` calls `abort_iter`, which releases the pending
  plans. Plans run during warmup too, so there is no warmup switch; only the
  HALO-Q spin bound changes, as described above. Model code passes independent
  main-stream work such as shared experts through
  `MoE.load_balancer_overlap(fn)`; the route runs it once, after submitting the
  copy stream. Kimi K3 routes from the block input, so its overlap also runs
  latent_down, into the routed input it preallocated: a layer that routes in a
  launch of its own reads that input only after the route.
- HALO-Q plans a layer of up to 1024 experts
  (`MEGAMOE_TMA_GPU_PLAN_MAX_EXPERTS`) and replicates at most 384 of them per
  plan (`MEGAMOE_TMA_GPU_PLAN_MAX_BROADCASTS`, at least `min(EP * S, experts)`).
- The quant method owns the seven live kernel planes. Its `create_weights`
  allocates them from its plane spec through the layer handle's
  `allocate_arena` and binds them; its `cache_derived_state` checks them and
  calls the handle's `bind_backend`, which builds the HALO-Q/TMA producer. The
  backend only declares `supports_per_layer_dynamic_eplb`, uses
  `compute_slot_count` (H + S, with S from the layer handle) for the planes,
  symmetric workspace, and launch geometry while `expert_size_per_partition`
  stays H, and consumes the replica plan, including the SMs its input
  quantization leaves to the copy kernel. `bind_backend` reads the backend's
  `ep_process_group` and `max_tokens_per_rank_capacity`.
- DeepSeek-V4 selects the fused shared FC12 kernel when the routed backend
  declares per-layer dynamic support, the final projection quantization and
  hardware (SM100 family) support that kernel, and `cuda_graph_config` is
  `null`. With per-layer dynamic EPLB, FC12 leaves the copy kernel its auxiliary
  SMs. With `planner: halo_r` and `prefill_cuda_graph_backend: breakable`,
  breakable prefill graphs capture the kernel with the rest of the MoE layer.
- With HALO-Q, DeepSeek-V4 NVFP4 on SM100/103 supports breakable prefill with an 8192-token
  bucket and attention DP, in either helper slot mode. The parent segment
  captures the COPY producer, the route wait, and the MAIN consumers. Replay
  writes the current READY generation on MAIN, and the lease is released
  after submission. `PerLayerDynamicMoeLoadBalancer.validate_breakable_prefill_graph`
  rejects a deployment whose engine drops or clamps that bucket, whose MoE
  chunking splits it, or whose shared expert is fused into the MoE kernel
  (`moe_config.megamoe_fuse_shared_expert`), since the fused path routes
  outside the layer's `load_balancer_overlap` scope.

## Canonical Examples

When adding new components, use these reference implementations:

| Task | Reference | Key methods to implement |
|------|-----------|--------------------------|
| New `EXTERNAL_COMM` Backend | One format: `fused_moe_deepgemm.py` (`DeepgemmCudaFp8BlockScalesImpl`). Several formats: `cutlass/` (`CutlassFusedMoEBase` and a leaf such as `cutlass/nvfp4.py`) | Declare `MoEImplBase`; implement `capabilities`, `activation_support`, `can_implement`, `_get_quant_method`, `quantize_input`, `run_moe`; call `apply_moe_impl_construction_state()` in `__init__` (`create_weights` / `load_weights` come from `MoEWeightOwnerMixin` — override only if allocation needs more); then add the class to `moe_resolution.IMPL_PRIORITY` and `BACKEND_FAMILY`, and add a branch in `create_moe_backend`. Declare the `descriptor` and `@register_moe_impl` on the class that runs (for a family, the leaf). Split an abstract parent out of it only when several quantization formats are planned — see the one-class-per-identity note below |
| New `FUSED_COMM` Backend | `mega_moe/mega_moe_deepgemm.py` (`DeepgemmCudaW4a8Mxfp4Mxfp8Impl`), `mega_moe/mega_moe_cute_dsl.py` (`TrtllmCutedslMegaMoeNvfp4Impl`) | Same as above + override `scheduler_kind = MoESchedulerKind.FUSED_COMM` and `validate_configurable_moe` for backend-specific constraints. For NVFP4 CuteDSL specifically, mirror the `TrtllmCutedslMegaMoeNvfp4Impl` pattern: capability probe for the CUDA 13 Cutlass DSL runtime, JSON-friendly tactic dict, lazy kernel imports from `moe/kernels/cutedsl_megamoe/`, and `quantize_input` that short-circuits zero-token input. |
| New Quantization Method | `quantization.py` → `FP8QDQFusedMoEMethod` | Subclass `FusedMoEMethod`, implement quant/dequant ops |
| New Communication Strategy | `communication/nvlink_one_sided.py` (`NVLinkOneSided`) | Subclass `Communication`, implement `prepare_dispatch`, `dispatch`, `combine`; also implement `CheckpointableCommunication` when native workspace mappings must follow executor sleep/wakeup |
| New Scheduler | `moe_scheduler.py` (`ExternalCommMoEScheduler` / `FusedCommMoEScheduler`) | Subclass `MoEScheduler`, implement `forward`; add new `MoESchedulerKind` value and wire into `create_moe_scheduler` factory |
| Implementation Tests | [Tests](#tests) | Parameterize shared contracts by full implementation ID. |
| Identity Tests | `test_moe_impl_identity.py` | Test what selection can get wrong: the backend literal or a pinned id reaches the intended leaf, a leaf declines what its kernel does not run, a pin fails rather than degrades, and a leaf refuses a layer whose format moved after it was picked. Do not restate a declaration (an id string, a support set, a family's membership) across tests; a family with several leaves pins its leaves' declarations once, in one hand-written table (`test_cutlass_leaf_declarations`, `test_cutedsl_leaf_declarations`). For tests of implementation behavior, see [Tests](#tests). |
| Integration Tests | `test_moe_module.py` | Test Impl × Communication × EPLB combinations |

**Note on backend inheritance:** new execution units inherit `MoEImplBase` (in
`impl_base.py`), never `MoE` and never another implementation for its
constructor. `MoE` is the complete-layer type (`ConfigurableMoE`,
`TritonFusedMoE`). Implementations have no `forward`, so they only run as
`ConfigurableMoE.backend`; anything that needs a callable layer wraps one
(`Llama4MinLatencyFusedMoE` extends `ConfigurableMoE` and picks its leaf with
`cutlass_leaf`). A family's leaves inherit `MoEImplBase` through its
abstract root (`CutlassFusedMoEBase`, `TrtllmGenFusedMoEBase`,
`MarlinFusedMoEBase`, `CuteDslFusedMoEBase`).

The B12x pair is the one exception. `FlashinferCutedslNvfp4Impl`
inherits the CUTLASS NVFP4 leaf because its prefill chunk *is* that grouped
GEMM, reached through `super()`. `FlashinferCutedslW4a16Nvfp4Impl` takes only
`CutlassFusedMoEBase`, for construction and the CUTLASS branch of
`create_moe_backend`, because W4A16_NVFP4 never leaves the b12x kernel. Each
leaf declares its own `descriptor`, so the NVFP4 leaf publishes
`flashinfer.cutedsl.b12x.nvfp4` rather than the identity it inherits, and the
format checks read that identity. Their shared mixin, which carries
`descriptor = None` and answers `NOT_AN_IMPL`, countermands the rest of what
the parents hand over: its gate checks the layer's format against the leaf's
identity, and declines EPLB although the inherited
`_supports_load_balancer()` says True. That
gate replaces the parent's, so it restates the one parent check both leaves
depend on, because both consume the FC1 buffer the CUTLASS NVFP4 weight pipeline
padded: the FC1 row alignment (`nvfp4_fc1_row_alignment_rejection`).

**Note on one class per identity:** an identity and the code it names belong on
the same class. That class declares the `descriptor`, takes `scheduler_kind` /
`capabilities` / `input_requirement` off it, carries `@register_moe_impl`, and
is concrete: the four abstract methods of `MoEImplBase` (`can_implement`,
`_get_quant_method`, `quantize_input`, `run_moe`) are implemented on it, or on
its family parent where formats share them. `DeepgemmCudaFp8BlockScalesImpl`,
`TrtllmCutedslMegaMoeNvfp4Impl` and `TrtllmCutedslDenseGemmNvfp4Impl` implement
all four themselves. One identity may still
fan out to several kernels as long as the four id segments stay the same:
`TrtllmCutedslMegaMoeNvfp4Impl` picks a per-architecture kernel inside one
class, because architecture is not an id segment.

Split an abstract parent out only once several quantization formats share an
implementation. The parent holds what they share, leaves at least
`can_implement` to the leaves, stays abstract, and carries no `descriptor`,
because a descriptor is exactly one identity. How much else it implements
follows how much the formats share: `TrtllmGenFusedMoEBase` implements none of
the four (its formats differ in kernel ABI, so each leaf gets its methods
through a per-ABI layer), `CuteDslFusedMoEBase` none either (its three formats
share construction, the locality-domain plan and the weight lifecycle, but run
different ops), `MarlinFusedMoEBase` three (one ABI serves both formats), and
`CutlassFusedMoEBase` defaults for `quantize_input` and `run_moe` that most
leaves keep.

Such a parent must not branch on the axis its subclasses divide: an
`if self.<quant or provider flag>:` is a subclass difference expressed as data,
and belongs in an override or a leaf-declared attribute. `TrtllmGenFusedMoEBase`
keeps only flags read off the class at resolution (`supports_gptoss_style`,
`supports_situ`) and turns the rest into hooks; `CutlassFusedMoEBase` takes its
per-format kernel configuration as `FUSED_MOE_OP_FLAGS`, its padding as
`pad_hidden_and_intermediate_to`, and its build requirements as
`requires_oss_cutlass_build` / `uses_dynamic_fc2_scale`; `CuteDslFusedMoEBase`
reaches what only one format needs through its `_init_format_state` hook and,
from `CuteDslLocalityDomainMixin`, the `_locality_domain_scale_shard` hook and
the leaf-declared `_locality_domain_full_scale_params`.

**Note on implementation class names:** the name is derived from the identity
as `<Provider><Technique><Quant>Impl`. The kernel segment enters when two ids
differ in that segment alone: the class that would otherwise collide spells it
out between technique and quant, in id order
(`DeepgemmCudaHopperFp8BlockScalesImpl` next to
`DeepgemmCudaFp8BlockScalesImpl`, `TrtllmTritonFp8ActGroupedGemmFp8BlockScalesImpl`
next to `TrtllmTritonFp8BlockScalesImpl`). The `trtllm.cutedsl.*.nvfp4` ids
(`mega_moe`, `fused_fc12`, `dense_gemm`, `grouped_gemm`) differ in
`kernel_name` alone, so their classes spell the kernel out;
`TrtllmCutedslGroupedGemmBf16Impl` and `TrtllmCutedslMegaMoeBf16Impl` keep it
to match their NVFP4 siblings. Quant
`none` is `Bf16` on a BF16-only kernel (`TrtllmTrtllmGenBf16Impl`,
`TrtllmCutedslGroupedGemmBf16Impl`, `TrtllmCutedslMegaMoeBf16Impl`) and `Unquantized` on
`TrtllmCutlassUnquantizedImpl`, which also takes FP16. A bare `cutedsl` token
matches several leaves; name the kernel segment to pin one. A partial pin can
also span techniques: `grouped_gemm.nvfp4` matches the CUTLASS and the CuteDSL
grouped GEMM. As an `impl_id` argument it resolves to the CuteDSL leaf by
`IMPL_PRIORITY`; as `moe_config.tactic` it is refused at load, because the two
leaves belong to different families. Name the technique to pin either.
`FlashinferCutedslNvfp4Impl` leaves `b12x` out, as no other
`flashinfer.cutedsl` id shares its quant.

**Note on family names:** the `XXFusedMoE` names are module-level aliases.
`CutlassFusedMoE`, `TRTLLMGenFusedMoE` and `MarlinFusedMoE` name a family's
abstract root, the parent of every leaf (the B12x leaves also descend from
`CutlassFusedMoE`); `CuteDslFusedMoE` names the root of the two grouped-GEMM
leaves only, not of the `CUTEDSL` family, which also holds the B12x leaves
and the MXFP8 fused FC12 leaf;
`CuteDslB12xFusedMoE` names the B12x mixin; `DeepGemmFusedMoE`,
`DenseGEMMFusedMoE`, `CuteDslFc12FusedMoE`, `MegaMoEDeepGemm`,
`MegaMoECuteDsl`, `CuteDslB12xNvfp4FusedMoE` and
`CuteDslB12xW4a16Nvfp4FusedMoE` name single leaves. `MegaMoECuteDsl` names the NVFP4 leaf,
because callers construct and query it as the NVFP4 backend; the root of both
MegaMoE CuteDSL leaves is `MegaMoECuteDslBase`, which is what
`create_moe_backend` dispatches on. A family name publishes no descriptor,
and every gate against it must be `issubclass` / `isinstance`: resolution hands
over a leaf, so `type(x) is TRTLLMGenFusedMoE` matches nothing. Classes without
an identity (`TritonFusedMoE`, `VanillaMoE`) carry the `XXFusedMoE` form as
their real class name.

## Anti-Patterns

- **Do NOT add communication logic inside backends** — Communication belongs in `communication/`, backends do pure computation (exception: `FUSED_COMM` backends own the SymmBuffer collective inside their fused kernel)
- **Do NOT add forward-execution policy inside backends** — chunking, EPLB hook ordering, dispatch/combine sequencing belong in `MoEScheduler`
- **Do NOT modify old `XXFusedMoE` files for new features** — Use ConfigurableMoE + Backend + Scheduler architecture
- **Do NOT add new tests to `test_fused_moe.py` or `test_moe.py`** — Choose the destination from the [Tests](#tests) table.
- **Do NOT skip `can_implement()` checks** — Every backend must declare what it supports; an unsupported combination returns `MoEEligibility.no(MoERejectReason.<CODE>, detail)`, never a bare `False` and never a free-form string a test would have to pattern-match
- **Do NOT probe the machine inside `can_implement()`** — No `get_sm_version()`, no `import` as a presence test, no `os.environ`. Read `d.env`; add the probe to `impl_environment.py` if it does not exist yet
- **Do NOT gate an activation on a class name** — No `isinstance`, no `moe_cls in [...]`, no ad-hoc `swiglu_gptoss_style` branch in a factory. A backend states what its kernels execute in `activation_support`; `_reject_unsupported_activation` reads that declaration for every candidate, and `materialize_activation_params` enforces it again at construction
- **Do NOT add a second selection entry point** — `resolve_moe_impl` is the only one; `resolve_moe_cls` just returns the class of its winner. A helper that picks a class on the side is how `get_moe_cls` and an earlier `resolve_moe_cls` drifted apart in the first place
- **Do NOT branch new model code on the `moe_backend` literal** — Under a tactic the literal is only the family the tactic settles for the whole checkpoint, not what a given layer runs, and settling it per layer needs every reader to move to the resolved implementation (see [Backend Selection](#backend-selection)). Ask `resolve_moe_cls` with the arguments the layer passes to `create_moe`, and test a family with `issubclass`
- **Do NOT substitute a backend without recording it** — A degradation must be visible in the `MoEResolutionReport`, not only in a log line
- **Do NOT pick `scheduler_kind` opportunistically** — Use `EXTERNAL_COMM` (default) unless your backend's fused kernel genuinely owns cross-rank exchange via SymmBuffer / equivalent in-kernel collective; `FUSED_COMM` brings hard invariants (no host comm, lockstep launches, no multi-stream overlap)
- **Schedulers MUST NOT write `moe.repeat_idx`** — `repeat_idx` is wrapper state advanced once per `forward_impl` regardless of chunk count
- **Do NOT set a communication kernel's timeout directly or through environment variables at runtime** — A backend whose kernels wait for peers under a timeout registers a `MoECommTimeoutProxy` with the timeout guard when it is constructed and unregisters it before releasing what the proxy controls; only the guard decides the value, apart from the documented first-launch bound of HALO-R under breakable prefill graphs (see [Communication timeouts](#communication-timeouts)). Writing environment variables at runtime races with NCCL threads that read them
- **Do NOT allocate symmetric memory from `run_moe` in `FUSED_COMM` backends** — Symmetric-memory rendezvous is a build-time collective and is unsafe under PP / layer-skip or CUDA graph capture; allocate from `create_weights()` after `ConfigurableMoE` has synchronized EPLB-derived attributes. See `mega_moe/mega_moe_deepgemm.py` for the DG pattern and `mega_moe/mega_moe_cute_dsl.py:_alloc_symm_provider` for the NVSHMEM-equivalent provider.
- **Do NOT add a new `FUSED_COMM` backend without a zero-token `quantize_input` regression test** — `FusedCommMoEScheduler` calls `quantize_input` for every chunk (including zero-token chunks) so each backend must return its own empty-tensor layout.
- **Do NOT use a dataclass for an autotuner tactic without a tested `__repr__` round-trip** — `AutoTuner` serializes tactic values through `json.dumps`/`json.loads` and `eval(repr(tactic))`; a plain dataclass fails the `eval(repr(...))` check. Prefer a JSON-friendly **tuple of primitives or lists of primitives** (lists are JSON-friendly; tuples round-trip via `eval(repr(...))`). See the tactic-representation comment block in `tensorrt_llm/_torch/moe/custom_ops/cute_dsl_megamoe_custom_op.py` for the canonical 12-field tactic pattern (with legacy 11-, 10- and 8-field compatibility), including token-back READY granularity and combine dedup; `_unpack_tactic` is the single source of truth for field order and compatibility defaults. The fallback tactic is the token-aware `default_megamoe_tactic(num_tokens)` helper, selected by `Sm100MegaMoENvfp4Runner.forward(tactic=-1)`, not a separate `fallback_tactic()` method.
- **Use `distributed_tuning_strategy=DistributedTuningStrategy.MERGE` on a multi-rank `FUSED_COMM` backend's `TuningConfig`** — Every EP rank must converge on the same compiled tactic for every chunk, otherwise the in-kernel NVLink dispatch barrier deadlocks. `PARALLEL` can profile different tactics on different ranks and is unsafe for fused collectives. Reference: `Sm100MegaMoENvfp4Runner.get_tuning_config`.

### CUTLASS eager scratch reclamation

The scheduled decoder engine supplies a `CutlassWorkspaceReclaimer` scope around
one complete model forward, including warmup. Each decoder runner keeps one
reclaimer for its lifetime, including repeated warmups. Dummy forwards, including
KV-capacity profiling, enter the scope as warmup and contribute to its capacity floor.
The Python scope enters and exits
a native `EagerMoeWorkspaceScope`; inference calls discover runners directly in
C++, after autotuning, without per-layer Python registration or stream queries.
The native scope retains each runner and groups calls by runner/device/stream.
Cleanup restores each allocation stream, including after model or cleanup errors.
Scopes are thread-local and reject overlapping or cross-thread use. If warmup
finds no runners, subsequent serving forwards bypass native scopes; later warmup
can still discover runners. The native
`EagerMoeWorkspace` accumulates exact workspace requirements across layers and
chunks and replaces excess backing after three successful forwards using at most half
the retained capacity. The replacement retains the larger of the window demand and the capacity
established by successful warmup. This warmup floor is never reduced by serving
forwards; at the floor, the shrink-window checks are bypassed.
The engine also supplies its host token count. Known runners on the current
stream begin before the model executes, reserving a previously observed demand
before embedding/attention intermediates can split a released burst-sized block.
This reservation is opportunistic: exact kernel sizes still determine the demand
window, and a failed reservation does not reject a smaller actual allocation. Routing pointers are rebound by
`getWorkspaceInfo` on the next call. A new runner/stream without warmup does not
reclaim; capture, another engine owner or unscoped use disables reclamation for
that workspace. Graph storage and LoRA-specific persistent scratch are excluded.
`TRTLLM_RECLAIM_WORKSPACE=0`, set before engine initialization, disables both
attention and CUTLASS MoE reclamation scopes. All cleanup runs on each
allocation's original CUDA stream; no device synchronization or payload copy is
needed for pure scratch. The replacement is allocated before releasing the old
block so a small allocation does not split and pin the burst-sized segment;
on allocation OOM, release the old scratch and retry without requiring extra
headroom. Do not count individual layer/chunk calls as forwards.
