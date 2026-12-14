<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Developer Guide

TensorRT-LLM PyTorch MoE has **two execution surfaces** with separate ownership boundaries:

- **Modeling V1 (`tensorrt_llm/_torch/moe/fused_moe/`)**: `ConfigurableMoE` + `MoEImplBase` leaves + `MoEScheduler` + `FusedMoEMethodBase` for dynamic backend selection (`resolve_moe_impl`), `nn.Module` weight lifecycle, two-stage partial refit, external `communication/`, and the V1 fallback leaves.
- **Modeling V2 (`tensorrt_llm/_torch/modeling_v2/`)**: deployment-specific `ModelCore`s (`models/<family>/<model_core>/`) own their packed expert weights at load time and invoke per-step kernels through stateless `OpWrapper`s (`catalog/moe/` or family/ModelCore `ops/`), never `ConfigurableMoE`, `create_moe`, `MoEImplBase`, or `MoEScheduler` (`modeling_v2/README.md`, `CODE_RULES.md`).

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

### Modeling V1 vs Modeling V2 Execution Boundaries

| Surface | Location | Owns | Must NOT do |
|---|---|---|---|
| **Modeling V1** | `tensorrt_llm/_torch/moe/fused_moe/` | `ConfigurableMoE`, `MoEImplBase` leaves, `MoEScheduler`, `FusedMoEMethodBase`, `moe_resolution`, `communication/` | Reverse-import `modeling_v2.*` |
| **Modeling V2** | `tensorrt_llm/_torch/modeling_v2/` | Stateless `OpWrapper`s in `catalog/moe/` (or family/ModelCore `ops/`), `ModelCore` load-time weight packing + `post_load_weights` operand binding, flat `Target.forward` | Call `create_moe` / `ConfigurableMoE`, subclass `MoEImplBase` / `MoEScheduler`, or allocate/validate wrapper state on the `forward` hot path |
| **Legacy Standalone V1** | `fused_moe_triton.py` (`TritonFusedMoE`), `fused_moe_vanilla.py` (`VanillaMoE`) | Compatibility (SM90 GPT-OSS) and numerical reference | Receive new features |

- **One-way dependency rules**: `moe/fused_moe/` never imports `modeling_v2.*`. New `modeling_v2/` code calls stateless `OpWrapper`s on every forward step (`modeling_v2/README.md`, `CODE_RULES.md`), adding no new `moe.fused_moe.*` imports or `nn.Module` shells mimicking `MoEImplBase` (only `_router_index.py` tactic checks and the not-yet-extracted `communication/` and `routing` classes remain as legacy exceptions).
- **Refit and CUDA-graph pointer stability**: V1 preserves two-stage `allow_partial_loading=True` single-projection refits and captured CUDA graph `data_ptr()` addresses via in-place updates (`copy_`). Any V1 leaf that reshapes, shards (e.g. locality domain), or frees raw parameters in `transform_weights()` must record `replace_parameter_and_save_metadata` and rebuild untouched projections in `pre_reload_weights()` before refreshing shards in place.
- **`LoadFormat.GMS` read-only safety**: under GPU Memory Service shared pools (`gms/model_loading.py`), the RW writer runs `transform_weights()` inside the pool, while RO readers map read-only pages zero-copy, skip `transform_weights()`, and call `cache_derived_state()` only — `cache_derived_state()` must perform **zero in-place tensor writes** (`copy_`, `div_`).
- **Parameter ownership vs pre-bound operands**: V1 `MoEImplBase` leaves read `self.w3_w1_weight`, `self.fc31_alpha`, etc. directly rather than maintaining duplicate parameter caches that `_apply`, `load_state_dict(assign=True)`, or `replace_parameter_and_save_metadata` could leave stale (only CuteDSL leaves maintain their existing `NvFp4WeightView`, rebuilt on `cache_derived_state`, DWDP `fixup_moe_backends`, and reload). A V2 `ModelCore` prepares its packed operands and final scales once in `post_load_weights()` (e.g. checkpoint `input_scale = 0.25` gives quant multiplier `4.0 = 1.0 / input_scale`, while `fc1_alpha` uses `0.25 * weight_scale_2`), closing over them across `eager_on_graph` or custom-op breaks.
- **Modeling V2 MoE op granularity (`modeling_v2/CODE_RULES.md`)**: every per-step GPU kernel runs through a stateless `OpWrapper` (`__call__` reads nothing off `self`; `is_valid` rejects silent-wrong physical layouts such as `2 * gemm1_weights.shape[-1] % 256 != 0` or non-contiguous tensors on `fp4_block_scale_moe_runner`; `reference` runs under `true_fp32_matmul()` over unpacked operands), while one-time load helpers stay plain functions. One op wraps one kernel, or one fixed routed-experts sequence whose intermediates nothing outside reads; keep routing / `moe_sort`, shared input quantization, and post-FC2 reductions / norms outside the op.

### ConfigurableMoE: The Orchestrator (Modeling V1)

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

`forward_impl` stays thin — no backend, routing, chunking, communication, or EPLB branches live here:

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

Each V1 backend declares `scheduler_kind` (default `EXTERNAL_COMM` on `MoEExecutionContractMixin`, copied off `MoEImplDescriptor` by `MoEImplBase.__init_subclass__`):

| Kind | Scheduler class | Used by | Cross-rank EP exchange |
|------|-----------------|---------|------------------------|
| `EXTERNAL_COMM` | `ExternalCommMoEScheduler` | Cutlass, DeepGemm, CuteDSL, CuteDSL-FC12, DenseGEMM, TRTLLMGen, Marlin | Host issues `Communication.dispatch` / `.combine` outside the MoE kernel; supports per-chunk EPLB hooks and multi-stream chunk overlap |
| `FUSED_COMM` | `FusedCommMoEScheduler` | DeepgemmCudaW4a8Mxfp4Mxfp8Impl, TrtllmCutedslMegaMoeNvfp4Impl | Comm is fused into the backend kernel via SymmBuffer / symmetric peer-pointer mapping; no host comm; lockstep chunk launches; EPLB stats AllReduced by the load balancer and joined before launch |

The two paths have *deliberately opposite* invariants (`use_dp_padding` honored vs ignored, ADP padding kept vs stripped, empty-chunk substituted vs zero-token kernel launch, multi-stream overlap allowed vs forbidden). See `moe_scheduler.py` class docstrings.

### External-comm execution flow (most V1 backends)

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

- **Multi-stream chunk overlap**: enabled when `not enable_alltoall and aux_stream is not None`, unless `input_requirement.run_moe_reuses_buffers` (copies non-final chunks out on one stream; e.g. B12x) or `input_requirement.run_moe_requires_coresident_grid` (runs on one stream without copies to avoid persistent-grid deadlock; e.g. MXFP8 fused FC12).
- **Pre-sorted / pre-routed hand-offs**: `MoESortTables` (`try_route_with_sort` / `consumes_sort_tables`, checked via `ConfigurableMoE.routes_with_sort_tables`) is backend-side fused routing+sort; `PreroutedRouting` / `EngineRouting` (`supports_prerouted_routing`, `trtllm_gen/decode_moe.py`) is caller-side routing for one unchunked, non-comm `run_moe`. Any V1 path bypassing `routing_method.apply` must honor or explicitly decline `ExpertStatistic`, Router Replay (`route_capture`), `ENABLE_PERFECT_ROUTER`, and `replace_routing_method_ctx`.
- **Decode FC2 selection**: On eligible unfinalized attention-TP calls, `MoEDecodeOptions.cute_fc2_rows` opts the NVFP4 runner into CuTe FC2 up to that row count without decode tuning, including calls with routing tables. For MXFP4 × MXFP8, the caller passes the same row limit to `mxe4m3_mxe2m1_block_scale_moe_runner_ext`, which runs `moe_lowm_fc2` in `mx` mode when eligible.
- **SM103 low-M decode**. Models opt in through `MoEDecodeOptions`. On eligible unfinalized attention-TP calls, `sm103_lowm_moe_rows` sets the maximum row count for native tcgen05 FC1/FC2. `sm103_lowm_route_quant` enables native Split-K route+quant for table-less DS-V4 calls. `sm103_fast_shared_fc1` enables swap-AB FP8 shared-expert FC1+SwiGLU for 1–8 rows at hidden size 5120.
- **Concurrent side-stream SMs**: models running side-stream work (e.g. a shared expert) request `backend.reserve_sms_for_concurrent_kernels(num_sms)` per multi-stream launch (`0` when in-order), honor the returned count (`0` = declined), and confine only cuBLAS (`F.linear`) GEMMs — CuTe DSL GEMMs ignore torch's SM carveout.
- **Unfinalized combine hook**: `create_moe(..., unfinalized_combine_fn=...)` runs on every `do_finalize=False` forward and requires `supports_unfinalized_output()`, `comm.supports_finalize_before_combine()`, and `not apply_router_weight_on_input`.

### Fused-comm execution flow (MegaMoE-style)

`FusedCommMoEScheduler._forward_chunk` runs per chunk:

```text
[EPLB start_wait_gpu]
  → backend.set_adaptive_launch_tokens(max(all_rank_num_tokens), output_dtype=...)
  → routing (or fused route+quant)
  → [EPLB done_wait_gpu + update_statistic + route]
  → backend.quantize_input (skipped after fused route+quant and under supports_fused_prepare)
  → [EPLB wait_for_statistic_allreduce, when not backend.takes_before_launch]
  → backend.run_moe (staging → [before_launch EPLB join] → fused dispatch+GEMM+act+GEMM+combine)
  → [EPLB start_set_cpu + done_set_cpu]
```

No external `Communication.dispatch` / `.combine`. Zero-token chunks still launch `quantize_input` and `run_moe` so peer EP ranks cross the in-kernel NVLink barrier. Launches over part of a forward (multi-chunk splits or model sub-batches) must enter `live_rows.part_of_the_forward()` (`moe/live_rows.py`) so device live-row masking does not drop real rows (`TRTLLM_MEGAMOE_KEEP_PADDING_ROWS=1` disables padding-row dropping for debug; `TRTLLM_ENABLE_DUMMY_ALLREDUCE=1` brackets each chunk with NCCL all-reduces for profiling). Standard and per-layer dynamic EPLB statistics still count the dropped rows; adaptive EPLB's route op stages the routes itself under the word the backend hands out with the bucket's staging (`route_staging`) and leaves the dropped rows out of its statistics.

NVLink tail barrier mode (`TRTLLM_MEGAMOE_NVLINK_BARRIER_MODE`): on SM100/SM103 with `world_size <= 32`, MegaMoE CuteDSL defaults to `lockfree_double_buffered` (also accepted as `auto` or `v6`), which uses a lock-free 32-byte-strided per-rank epoch NVLink barrier, one-way CTA-0 grid gather, double-buffered local tail counters, 64 ns grid-sync polling, and relaxed `spin_wait` polling. Accepted values are `auto`/`lockfree_double_buffered`/`v6`, `lockfree`/`v5` (lock-free barrier with CTA-0 local tail reset, also selected automatically when `topk_reduce_persistent=True`), and `standard`/`0`/`off`/`false` (rollback to the sense-reversing `red.add.relaxed.sys` barrier, 0 ns grid-sync polling, and acquire-loop `spin_wait`). SM107 ignores the variable and always uses `standard`; `world_size > 32`, internode, `combine_dedup`, and ring-workspace configurations also fail closed to `standard`. The variable is read at symmetric-memory provider initialization and kernel construction and must match on every rank in the EP group (verified by a fixed-width `int64` `all_reduce` before `torch_symm_mem.empty`/`rendezvous` and at the one-time eager workspace fence). Router memory ordering and 32-byte inbox stride (`world_size <= 32`), FC2 read-only bulk waits, `TopkReduce` fast paths, and DEP32 tactic defaults stay active in all modes; PDL launches follow `TRTLLM_ENABLE_PDL`.

Adaptive EPLB counts the routed experts of a call on one of two paths, never both. On the dispatch path the MegaMoE dispatch router maps the expert ids to slots and counts them in the same launch, after the fused route+quantization (`try_fused_route_quant(adaptive_route=...)`) or on the expert ids that `run_moe` stages into the launch bucket (`set_adaptive_route_launch`): DeepSeek-V4 layers 3 and up take the fused route+quantization, every other route (Kimi K3.1's sigmoid router, the hash layers 0 to 2 of DeepSeek-V4) the staged ids. The scheduler then calls neither `update_statistic` nor the route op. The standalone path (`update_statistic` and the route op) serves a bucket whose kernel has no adaptive route (the combine dedup communication rejects it), a rank without rows and a balancer that does not record routed rows. `MEGAMOE_TACTIC_AUTOTUNE=1` keeps the router path off. What a launch counts has two separate switches: the recording flag (the `enabled` word of the `router_route` bundle: set while a statistics window records and under CUDA graph capture, where it gates every replay) and the live-row word, the padding mask. On a generation server a batch with context requests maps every row on the dispatch path without counting (`router_route(first, records_rows=True)`); the scheduler passes the expert ids to `record_routed_rows` once, right after the stage wait and before `run_moe`, which counts the generation rows apart. On an aggregated server such a batch runs on the installed placement and counts nothing. The Kimi K3.1 SM107 dep16 target, which launches MegaMoE itself, counts in its routing launch instead when that launch has no context request (`1 <= M <= 2048` rows, except `M = 32` where `_MOE_ROUTE_SKIP_M` takes the staged dispatch-router path): the routing kernel maps the expert ids to slots and counts them with the dispatch routers' device code (`route_slot_map`), and the MegaMoE launch takes the slot ids without the adaptive route.

### DWDP execution boundary

DWDP is wrapper-owned lifecycle (`modules/dwdp/`, `pyexecutor/dwdp.py`), not a scheduler or backend variant:

```text
Executor construction → ConfigurableMoE._decide_dwdp sizes managed layers (CuTeDSL, NVFP4,
                        no locality domain) to this rank's ExpertPartition [slot_start, slot_end)
After weight loading  → DwdpManager.setup builds MNNVL VMM composite VA + prefetch ring,
                        exchanges expert scalars, and runs fixup_moe_backends (ep_size=1, [0, E))
PyExecutor forward    → start_forward() → wait_and_bind() [per layer] → scheduler.forward()
                        → finish_layer() [records slot & prefetches ahead]
Control / shutdown    → invalidate_prefetch() on weight update / sleep; collective release on exit
```

`ExpertPartition` (`modules/dwdp/specs.py`) is the single source of every rank's `[slot_start, slot_end)` range. Supported expert-DWDP path: NVFP4 + CuTeDSL, TP=1 per context worker, MPI launch, overlap scheduling disabled, eager mode only, and mutually exclusive with MoE EPLB (SM107 also requires `use_fused_finalize`). Dense DWDP (`DenseDwdpManager` in `modules/dwdp/dense/`) runs outside `ConfigurableMoE`.

### Communication timeouts and checkpointing

Kernels that wait for peers inside the device trap on timeout (a sticky CUDA error). `moe_comm_timeout_guard.py` owns the process-wide `MoECommTimeoutGuard`, resolving `TRTLLM_MOE_COMM_WARMUP_TIMEOUT_SEC` (default 1800 s, active inside `warmup_scope()`) and `TRTLLM_MOE_COMM_TIMEOUT_SEC` (active during serving and `moe_comm_serving_timeouts()` CUDA-graph capture). Each backend registers a `MoECommTimeoutProxy` at construction and keeps a strong reference to it:

| Backend | Proxy applies timeout through | Native serving timeout |
|---------|-------------------------------|------------------------|
| NVLinkOneSided | `torch.ops.trtllm.moe_a2a_set_timeout` (launch arg) | 300 s |
| DeepGEMM MegaMoE | `deep_gemm.set_barrier_timeout_seconds` (kernel arg) | 60 s (`DG_JIT_BARRIER_TIMEOUT_SECONDS`) |
| DeepEP normal | `deep_ep.set_timeout_seconds` (device variable) | ~100 s |
| NcclEP | `nccl.ep.Group.set_timeout_ns` (per-group launch arg) | `NCCL_EP_TIMEOUT_MS` / `GroupConfig.timeout_ns` / ~100 s |

A communication strategy whose native workspace must follow executor sleep/wakeup implements `CheckpointableCommunication` (`communication/base.py`, keyed by `checkpoint_resource_key()`) and overrides `checkpoint_blocked_reason()` when a configuration blocks checkpointing. Discover strategies via the protocol, never via concrete class checks.

### Core Design Principles

1. **Explicit V1 / V2 separation** — V1 (`ConfigurableMoE`) owns `nn.Module` lifecycle and dynamic scheduling; V2 (`ModelCore` + stateless `OpWrapper`) owns flat per-deployment execution without calling V1 MoE layers.
2. **Composition over inheritance** — V1 Backend, Communication, EPLB, and `MoEScheduler` compose independently (`Any Backend × Any Communication × EPLB On/Off`, gated by `can_implement` and `scheduler_kind`).
3. **Backend = pure computation + weight lifecycle** — no host communication or chunking/EPLB policy inside backends; `run_moe` is the sole scheduler compute target.
4. **Capabilities are pure declarations** — `can_implement(p, d)` and `activation_support` are pure functions/declarations; the resolver holds zero capability knowledge.
5. **One concrete class per identity** — each registered V1 implementation serves one `provider.technique.kernel_name.quant` ID for the life of the layer.

## File Map

Bare paths below are under `tensorrt_llm/_torch/moe/fused_moe/`; paths outside `fused_moe/` start at `tensorrt_llm/` or the repository root.

| Kind of code | Where it lives |
|------|------|
| Selection and identity | `moe_resolution.py` (`resolve_moe_impl`, `moe_impl_request`, `IMPL_PRIORITY`, `BACKEND_FAMILY`), `impl_contract.py` (`MoEProblem`, `MoEDeployment`, `MoEEnvironment`, `MoEEligibility`, `MoERejectReason`, `MoEResolutionReport`), `impl_identity.py` (`MoEImplId`, `MoEImplDescriptor`, `MOE_IMPL_REGISTRY`), `impl_environment.py` (sole host/env prober), `impl_catalog.py` |
| Building and running a V1 layer | `create_moe.py`, `configurable_moe.py`, `moe_scheduler.py` |
| V1 implementation building blocks | `interface.py` (`MoE`, `MoEWeightLoadingMode`, `MoESchedulerKind`), `impl_base.py` (`MoEImplBase`, `apply_moe_impl_construction_state`), `impl_blocks.py` (`MoEExecutionContractMixin`, `MoEWeightOwnerMixin`, `MoEEplbWeightLayoutMixin`), `weight_owner.py`, `activation.py`, `quantization.py` (`FusedMoEMethodBase`), `routing.py` |
| Shared kernel layout & launch | `tensorrt_llm/_torch/moe/core/trtllm_gen/` (NVFP4 weight packing, final scale references, regular launcher; weight ownership, routing, scheduling, and specialized decode dispatch belong to callers) |
| Modeling V2 MoE ops | `tensorrt_llm/_torch/modeling_v2/catalog/moe/` (`trtllm_gen_nvfp4_moe.py`, `fp4_block_scale_moe_runner.py`, `eplb.py`); family/ModelCore-private ops live under `modeling_v2/models/<family>/` |
| V1 implementations | Family packages `cutlass/`, `trtllm_gen/`, `cutedsl/`, `marlin/`, `mega_moe/`; standalone modules `fused_moe_deepgemm.py`, `fused_moe_cute_dsl_b12x.py`; legacy `fused_moe_triton.py`, `fused_moe_vanilla.py`. Thin `fused_moe_<family>.py` shims hold only family aliases and re-exports |
| Communication & EPLB | `communication/` (`base.py`, `communication_factory.py`, strategies), `moe_comm_timeout_guard.py`, `moe_load_balancer.py`, `moe_warmup_placement.py`, `per_layer_dynamic_eplb/` |
| Python kernels & custom ops | `tensorrt_llm/_torch/moe/kernels/` (upstream copy in `cutedsl_megamoe/kernel_src/` imports nothing from `tensorrt_llm`), `tensorrt_llm/_torch/moe/custom_ops/`, `tensorrt_llm/_torch/custom_ops/`, `tensorrt_llm/_torch/moe/workspace.py` (`CutlassWorkspaceReclaimer`) |
| `adaptive_eplb/` | Adaptive EPLB, created by `maybe_create_moe_load_balancer`: `balancer` (model-level and per-layer), `policy` (decisions), `runtime` (statistics windows and installs), `transport` (expert weights in MNNVL memory) and `calibrate` (time-model costs measured on the GPUs). A backend opts in with `supports_adaptive_eplb`, the methods of `transport.AdaptiveEplbBackend` (a Modeling V2 target that launches its own MoE kernels subclasses `AdaptiveEplbBackendModule` of `modeling_v2/catalog/moe/eplb.py` instead of `MoEImplBase`) and `decode_time_model`, the structure of its kernels' decode time; usage in the [Adaptive EP Load Balancer](../../../../examples/wide_ep/ep_load_balancer/README.md#adaptive-ep-load-balancer) guide |

### Inside a family package (`CuteDSL leaves` and siblings)

A family package (`cutlass/`, `trtllm_gen/`, `marlin/`, `cutedsl/`) uses one layout:

- `identity.py`: segment constants, shared contracts, descriptor factory.
- `base.py`: abstract family root (carries **no** `descriptor`, leaves at least `can_implement` to leaves, and never branches on `self.<quant or provider>` — express leaf differences as leaf attributes or overridable hooks).
- `eligibility.py`: pure check functions composed by leaves' `can_implement`.
- One module per registered leaf: by `quant` in `cutlass/` and `marlin/`, `<provider>_<quant>.py` in `trtllm_gen/`, and kernel-first in `cutedsl/` (`trtllm.cutedsl.<kernel>.<quant>` -> `grouped_gemm/`, `fused_fc12/`, `dense_gemm.py`; inheritance stays within a kernel, sharing cross-kernel mixins such as `CuteDslLocalityDomainMixin` at package level).
- `__init__.py`: imports every leaf module (performing `@register_moe_impl` registration) and exports `<family>_leaf` / `find_<family>_leaf` format lookups. `mega_moe/` holds one module per `FUSED_COMM` implementation instead.

### C++ (`cpp/`)

| Path | What lives there | Build target |
|------|------------------|--------------|
| `cpp/tensorrt_llm/kernels/moe/cutlass/` | CUTLASS fused-MoE runner (`CutlassMoeFCRunner`), grouped-GEMM launchers, LoRA helpers | `moe_gemm_src` (+ per-arch OBJECT libs in `kernels/cutlass_kernels/CMakeLists.txt`) |
| `cpp/tensorrt_llm/kernels/moe/trtllmGen/` | TRTLLM-Gen block-scale MoE runner, device kernels, and `routing/` kernels | `trtllm_gen_fp8_block_scale_moe`, `trtllm_gen_fp8_block_scale_moe_routing` |
| `cpp/tensorrt_llm/kernels/moe/cuteDsl/` | Host-side utilities for CuTe DSL MoE backends | `cute_dsl_src` |
| `cpp/tensorrt_llm/kernels/moe/sm103LowM/` | SM103-only (`103a-real`) low-M tcgen05 FC1/FC2, tile-8 table builder, Split-K route-quant, and swap-AB shared-expert FC1 kernels (placeholder on non-SM103 builds) | `moe_sm103_lowm_src` (in `kernels_src`) |
| `cpp/tensorrt_llm/kernels/moe/{communication,loadBalance,routing,utils}/` | All-to-all/fused-comm/prepare, EPLB device kernels (`dynamicEplb/`), routing, `moe_align_block_size` | `kernels_src` |
| `cpp/tensorrt_llm/thop/moe/{cutlass,trtllmGen,cuteDsl,marlin,sm103LowM,communication,loadBalance,routing,utils}/` | `torch.ops.trtllm` MoE ops (`cutlass/moeOp.cpp` holds primary `TORCH_LIBRARY(trtllm)`) | `th_common` |
| `cpp/tensorrt_llm/runtime/moeLoadBalancer/`, `nanobind/runtime/moeBindings.*` | EPLB host runtime and Python nanobind module | `runtime_src`, nanobind module |
| `cpp/tests/unit_tests/kernels/moe/` | C++ gtests (`mixtureOfExpertsTest`, `routingKernelsTest`, ...) | per-test executables |

### Tests

Place Python MoE tests under `tests/unittest/_torch/moe/` (or `tests/unittest/_torch/modeling_v2/` for Modeling V2):

| Layer | File |
|-------|------|
| Selection, identity, and leaf declaration tables | `test_moe_impl_identity.py` (pin each multi-leaf family's declarations once; do not restate declarations across tests) |
| Generated catalog in `moe-perf-guide.md` | `test_moe_impl_catalog.py` |
| Shared `MoEImplBase` contracts (weight loading, numerical parity) | `test_moe_impl.py` |
| Single-implementation kernel dispatch or tuning | `impls/test_<provider>_<technique>_<kernel_name>.py` |
| `ConfigurableMoE` integration (Impl × Comm × EPLB) | `test_moe_module.py` |
| Communication, routing, CuteDSL ops, multi-GPU | `test_moe_comm.py`, `test_moe_routing.py`, `kernels/`, `multi_gpu/` |
| Load balancer, host expert sharing and EPLB weight migration | `features/test_moe_load_balancer.py` (including W4A16 block scales), `test_bf16_trtllm_gen_eplb_host_copy.py` (TRTLLM-Gen BF16 host and slot weight layouts) |

Place independent feature tests in `features/`, including four-rank tests for per-layer dynamic EPLB, HALO and warmup placement. Keep helpers with their callers, such as `features/halo_r_reference.py` for the HALO planner and relay tests.

`test_mxfp8_moe_partial_refit.py` and `test_trtllm_gen_bf16_moe_inplace_refit.py` cover weight loading and layout conversion during refit. Both stay at the MoE test root until the weight-loading tests are reorganized.

Do **not** add new tests to legacy `tests/unittest/_torch/moe/test_fused_moe.py`; keep shared matrices/skips in `moe_test_utils.py` and `quantize_utils.py` aligned with `can_implement()`. Mark CPU-only tests with `cpu_only`. For `test_moe_module.py` and single-GPU `-k` filters in `l0_b200.yml` / `l0_b300.yml`, keep pre-merge representatives to non-CUTLASS `NVFP4`, `W4A8_NVFP4_FP8`, `W4A8_MXFP4_MXFP8`, or `W4A8_MXFP4_FP8` cases (plus NVBug regressions from the past 3 months); schedule CUTLASS, unquantized, and other formats post-merge. Pre-merge DGX stages run `test_moe_multi_gpu_premerge` from `_MULTI_GPU_PREMERGE_CASES` in `test_moe_module.py`; waiving a listed case must name both `test_configurable_moe_multi_gpu[<id>]` and `test_moe_multi_gpu_premerge[tier=<tier>-<id>]`.

#### ModelingV2 MoE test rules

Paths below are relative to `tests/unittest/_torch/modeling_v2/`. Determine ownership from the call path and assertions, not filenames or imports alone:

- **ST-MOE-01 — Mirror the source layout.** Model-owned tests belong under `models/<family>/` or `models/<family>/<model_core>/`, mirroring the tested component without an extra `moe/`. Keep `ModelCore`-specific matrices with the `ModelCore`.
- **ST-MOE-02 — Reuse shared-op coverage.** Keep cross-family MoE op contracts in `moe/ops/` (`CELLS` on the `OpWrapper`, `TARGET_CELLS` in the op test, `true_fp32_matmul()` unpacked `reference()` with non-unit scales and asymmetric `w1`/`w3` values, and `is_valid` physical layout rejection cases). Shared-op tests do not replace model-specific usage tests.
- **ST-MOE-03 — Place helpers and mixed tests by ownership.** Keep cross-family MoE helpers and their CPU tests in `moe/` and family/`ModelCore` setup local.
- **ST-MOE-04 — Cover changed behavior.** MoE behavior changes need direct unit/op test coverage; whole-model accuracy alone is insufficient.
- **ST-MOE-05 — Ensure CI execution.** Register new test directories and selectors on the required hardware, GPU count, and execution mode without missed or duplicate runs.

## Implementation Families

A `moe_backend` literal names one family (`BACKEND_FAMILY`); a `tactic` can pin an implementation of any family. Per-leaf IDs, priorities, and shortest tactics are auto-generated into `docs/source/developer-guide/moe-perf-guide.md` (`scripts/generate_moe_impl_catalog.py`).

| Family | Code | Hardware | Scenario | Scheduler |
|------|------|----------|----------|-----------|
| `CUTLASS` | `cutlass/` | SM80+ | High throughput, widest quant support, default fallback (`CutlassMoELoraMixin` on `none`/`fp8`; FP8 block scales run DeepGEMM/Triton on SM90 and Triton on SM120/121) | `EXTERNAL_COMM` |
| `TRTLLM` | `trtllm_gen/` | SM100/SM103/SM107 | Min-latency and high-throughput on Blackwell/Rubin (`fp4_block_scale.py`, `fp8_block_scale.py`, and native BF16 cubins) | `EXTERNAL_COMM` |
| `DEEPGEMM` | `fused_moe_deepgemm.py` (`DeepgemmCudaFp8BlockScalesImpl`) | SM100/SM103/SM107 | FP8 Block Scales on Blackwell/Rubin | `EXTERNAL_COMM` |
| `DENSEGEMM` | `cutedsl/dense_gemm.py` | SM100/SM103 | NVFP4 min-latency; packs all experts into one dense GEMM for small token counts | `EXTERNAL_COMM` |
| `CUTEDSL` | `cutedsl/grouped_gemm/`, `cutedsl/fused_fc12/mxfp8.py`, `fused_moe_cute_dsl_b12x.py` | Grouped GEMM: SM100/103/107 (`NVFP4_PLUS` and BF16 SM107 only). MXFP8 fused FC12: SM100/103/107. B12x: SM120/121 | High-throughput NVFP4; Rubin `NVFP4_PLUS` and BF16 SwiGLU; MXFP8 fused FC1+FC2 (`sm_specs` per SM); FlashInfer B12x on SM120/121 (single-GPU-shaped topology, BF16 activations) | `EXTERNAL_COMM` |
| `CUTEDSL_FC12` | `cutedsl/fused_fc12/nvfp4.py` | SM107 (Rubin) | NVFP4 fused FC1+FC2 persistent kernel (`cute_dsl_nvfp4_fc12_fused_rubin`, SwiGLU/SiTU) keeping intermediate on-chip; shares grouped-GEMM NVFP4 weight layout | `EXTERNAL_COMM` |
| `MEGAMOE_DEEPGEMM` | `mega_moe/mega_moe_deepgemm.py` | SM100/SM103/SM107 | `W4A8_MXFP4_MXFP8` fused dispatch+GEMM+act+GEMM+combine (`fp8_fp4_mega_moe`, `hidden_size % 512 == 0`) | `FUSED_COMM` |
| `MEGAMOE_CUTEDSL` | `mega_moe/mega_moe_cute_dsl.py` | SM100/SM103/SM107 | NVFP4 fused dispatch+FC1+act+FC2+combine (`moe/kernels/cutedsl_megamoe/`, optional DeepSeek-V4 `megamoe_fuse_shared_expert` on SM100/103) | `FUSED_COMM` |
| `MARLIN` | `marlin/` | SM89-SM99 | W4A16 NVFP4 on Ada/Hopper (`marlin_nvfp4_moe_gemm`, BF16 activations, no dynamic EPLB) | `EXTERNAL_COMM` |
| `TRITON` | `fused_moe_triton.py` (`TritonFusedMoE`) | SM90 only | GPT-OSS on Hopper (`swiglu_gptoss_style=True`) | (legacy standalone) |
| `VANILLA` | `fused_moe_vanilla.py` (`VanillaMoE`) | All devices | Reference / debugging only (`NO_FALLBACK_BACKENDS`) | (legacy standalone) |

## Backend Selection

One function decides which V1 implementation runs: `moe_resolution.resolve_moe_impl`. It holds no capability knowledge — `moe_impl_request` translates `MoeConfig.backend` or `MoeConfig.tactic` (never both) into a `MoEImplRequest`, orders candidates by `IMPL_PRIORITY`, asks each leaf's `can_implement(p, d)` and `activation_support`, and returns a `MoEResolutionReport`:

```python
report = resolve_moe_impl(model_config, layer_idx=layer_idx)
impl_cls = impl_class_for(report)      # raises, with the full trail, if winner is None
```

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

- **Read `p` and `d` only**: **no** `get_sm_version()`, **no** `import` presence tests, **no** `os.environ`, and **no** `self.*` predicates. Host/import/env facts are probed once in `impl_environment.collect_moe_environment()` into closed `MoEDep` / `MoEEnvFlag` enums on `d.env`.
- **Structured rejections and abstention**: reject with `MoEEligibility.no(MoERejectReason.<CODE>, detail)`. A shape field that is `None` means unknown — abstain (`MoEEligibility.ok()`), never reject.
- **Cross-rank agreement**: every rank resolves independently; `MoEEnvironment.fingerprint()` is recorded in `MoEResolutionReport` for diagnosis. Never start a world collective inside per-layer `resolve_moe_impl`, because dense-only PP stages never call it.

### Pin, auto, and per-layer format rules

- **Pin (`moe_config.tactic`, `speculative_config.moe_tactic`, or caller `impl_id`)**: never falls back, including on unquantized/excluded `bf16` layers. Because model code and checkpoint parsers still read one `moe_backend` family literal, `ModelConfig.pinned_moe_backend` (`MoEImplRequest.backend_for`) narrows the tactic's matches to `_declared_moe_quants` and requires a single `BACKEND_FAMILY`.
- **Auto (`backend=AUTO`, no tactic)**: `ModelConfig.resolve_moe_backend` picks a preferred family, tried before `FALLBACK_IMPLS` (`CUTLASS` leaves). Any substitution sets `report.degraded_from` and logs a warning (`VANILLA` is in `NO_FALLBACK_BACKENDS` and never degrades). Non-`AUTO` `moe_backend` literals are legacy and planned for deprecation in favor of tactics (`tests/test_common/moe_tactics.py` helpers keep pinned tests off fallbacks).
- **A layer's format is fixed at `create_moe`**: models with `quant_config_dict` or `exclude_modules` pass `override_quant_config=moe_experts_quant_config(model_config, experts_prefix)` to `create_moe`; leaves verify the final `quant_config` in `create_weights` via `require_layer_quant_format`. MXFP4 checkpoints resolve their activation format lazily through `moe_resolution.mxfp4_quant_algo(request, sm)`.
- **Drafts and special layers**: `moe_config.tactic` governs the target model only; drafts/MTP select for their own weights (`modeling_speculative._draft_moe_selection`). Model code that re-points a known special layer (e.g. excluded `bf16` layers) updates `moe_backend` and `moe_tactic` atomically via `ModelConfig.copy_with` and logs a warning.
- **Modeling V2 routing**: `models/<family>/routing.py` checks `AUTO`, explicit `moe_config.backend`, and topology; `modeling_v2_resolve` checks explicit `tactic` / `speculative_config.moe_tactic` against `moe_impls_honored` / `draft_moe_impls_honored` (`"*"` honors any; undeclared honors none).
- **Generated files**: run `python3 scripts/generate_moe_impl_catalog.py` whenever an implementation ID or `descriptor.doc` changes (`test_moe_impl_catalog.py`), `python3 scripts/generate_trtllm_serve_schemas.py` when a new ID segment token is introduced, and `python3 scripts/generate_llm_args_golden_manifest.py` on `MoeConfig` changes.

## Backend Capability Matrix

### Quantization Support

Source of truth: each backend's `can_implement(p, d)` classmethod (and the generated per-leaf catalog in `docs/source/developer-guide/moe-perf-guide.md`). Keep this table in sync when changing `can_implement`:

| Quantization | Cutlass | TRTLLMGen | DeepGemm | DenseGEMM | CuteDSL | CuteDSL-FC12 | MegaMoE-DG | MegaMoE-CuteDSL | Triton | Marlin | Vanilla |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Unquantized (BF16/FP16) | Y (SM80+) | Y (SM100/103/107, BF16)§ | N | N | Y (SM107, BF16, SwiGLU)¶ | N | N | N | Y (SM90, BF16) | N | Y |
| FP8 QDQ | Y (SM89+) | N | N | N | N | N | N | N | Y (SM90) | N | Y |
| FP8 Block Scales | Y (SM90, SM120/121) | Y (SM100/103/107) | Y (SM100/103/107) | N | N‡ | N | N | N | N | N | Y |
| NVFP4 | Y (SM100/103/107/120/121) | Y (SM100/103/107) | N | Y (SM100/103) | Y (SM100/103/107/120/121)¶ | Y (SM107)¶ | N | Y (SM100/103/107) | N | Y (SM89-SM99) | Y |
| NVFP4_PLUS (E2M1, UE5M3/32) | N | N | N | N | Y (SM107, SwiGLU)※ | N | N | N | N | N | N |
| W4A16 NVFP4 | Y (SM80+, dequant) | N | N | N | Y (SM120/121, BF16, B12x) | N | N | N | N | Y (SM89-SM99, BF16) | Y |
| W4A8 NVFP4 FP8 | N | Y (SM100/103) | N | N | N | N | N | N | N | N | N |
| W4A16 MXFP4 | Y (SM90) | Y (SM100/103/107) | N | N | N | N | N | N | Y (SM90) | N | N |
| W4A8 MXFP4 FP8 | Y (SM100/103/107) | Y (SM100/103/107) | N | N | N | N | N | N | Y (SM90) | N | N |
| W4A8 MXFP4 MXFP8 | Y (SM100/103/107/120/121) | Y (SM100/103/107) | N | N | N | N | Y (SM100/103/107, `H % 512 == 0`) | N | N | N | N |
| W8A8 MXFP8 MXFP8 | Y (SM100/103/107) | N | N | N | Y (SM100/103/107, fused FC12, `H % 512 == 0`, `I_part % 128 == 0`, no EPLB) | N | N | N | N | N | N |
| W4A8 AWQ | Y (SM89/90) | N | N | N | N | N | N | N | N | N | N |
| W8A16 | Y (SM80+) | N | N | N | N | N | N | N | N | N | N |
| INT4 WoQ (W4AFP8) | N | N | N | N | N | N | N | N | N | N | N |

- **§ `TrtllmTrtllmGenBf16Impl`**: BF16 SwiGLU/Relu2 without expert bias or activation constants; requires `hidden_size % 128 == 0`, `intermediate_size_per_partition % 128 == 0`, `num_slots <= 2048`, and `top_k <= 32` (else falls back to Cutlass).
- **¶ SM107 CuteDSL**: requires `MoEDep.CUTEDSL_RUBIN` and fused finalize (`FINALIZE_FUSION_REQUIRED`); BF16 grouped GEMM is unclamped SwiGLU-only; locality domains exclude EPLB and leave DWDP unmanaged (`TRTLLM_LOCALITY_DOMAIN_MXFP8_MOE=1` opts in Rubin MXFP8 decode locality domains). On SM120/121, `CUTEDSL` NVFP4 / W4A16_NVFP4 resolve to the FlashInfer B12x leaves (`flashinfer` dep, BF16 activations, single-GPU-shaped topology, no dynamic quant).
- **※ `NVFP4_PLUS`**: selected via `OVERRIDE_QUANT_ALGO=NVFP4_PLUS` on bias-free SwiGLU MXFP4 checkpoints (converts E8M0 scales in `[2^-17, 2^16]` to UE5M3); requires `hidden_size % 512 == 0` and `intermediate_size_per_partition % 128 == 0`.
- **‡ `FP8 Block Scales`**: owned by `DEEPGEMM` and `TRTLLM` on SM100/103/107 and `CUTLASS` on SM90/SM120/121; an explicit `moe_backend="CUTEDSL"` on SM100 fails resolution because Cutlass has no SM100 FP8-block-scale leaf.

### Activation Support

Activation is **declared, never class-inspected** (`activation.py`):

| Layer | Type | Written by |
|-------|------|------------|
| Carrier | `MoEActivation` = `SwigluActivation` \| `SwigluBiasActivation` \| `SiTuActivation` \| `SimpleActivation` | **Model** via `create_moe(activation=...)` (default plain SwiGLU); `constants()` maps semantic fields to functor `(alpha, beta, limit)` registers |
| Declaration | `MoEActivationSupport` (`kinds`, `alpha_beta`, `limit`, `clamp_after_silu`) | **Backend** class attribute `activation_support` (`kinds` lists only what the kernel actually executes; override `resolve_activation_support` when a subclass narrows register shapes per kind) |
| Adapter | `install_activation_params` → `materialize_activation_params` | Installed by `apply_moe_impl_construction_state()` and `ConfigurableMoE.create_weights` into `act_alpha`, `act_beta`, `act_clamp`, `act_clamp_after_silu` (`PER_EXPERT_TENSOR`, `UNIFORM_SCALAR`, or `UNSUPPORTED`) |

- **`SwigluBias` / `supports_gptoss_style`**: admitted per format on `TRTLLM` and `CUTLASS` (`NVFP4` sets `rejects_gptoss_expert_bias` for 1-D bias while admitting bias-free MiniMax-M3).
- **`USING_OSS_CUTLASS_MOE_GEMM=OFF`**: `MoEEnvironment.oss_cutlass_moe` becomes `False`; `cutlass/eligibility.check_oss_cutlass_build` rejects post-SiLU clamp, SiTu, Relu2, routed-expert LoRA, `MXFP8` / `W4A8_MXFP4_MXFP8` / `W4A16_MXFP4` / `W4A8_AWQ`, dynamic FC2 scaling, and sets `supports_alltoall = False`.

### Scheduler / EPLB Constraints

- **Selection vs runtime predicates**: selection gates check `d.eplb_enabled` and `capabilities.supports_eplb`, never instance `_supports_load_balancer()` (which TRTLLM-Gen overrides to indicate separated routing). Quant methods declare explicit `eplb_support_status` (`SUPPORTED`, `NOT_SUPPORTED`, `NOT_VERIFIED`).
- **`FUSED_COMM` rules**: never attach host `Communication` (`_create_comm_strategy_auto` returns `None`); make `quantize_input` accept `x.shape[0] == 0`; allocate symmetric memory in `create_weights()` (never in `run_moe` or under graph capture); use `DistributedTuningStrategy.MERGE` and JSON/`eval(repr)`-safe primitive-tuple tactics; run EPLB stats with `ignore_allreduce=False` and join `wait_for_statistic_allreduce` (or `MoERunContext.before_launch` when `takes_before_launch=True`) before the fused launch.
- **Online EPLB host staging**: dynamic expert migration reads host copies registered via `register_all_parameter_slot_and_to_fix_weight_fns`. Every per-expert parameter, block scale, and scalar (`alpha`, `scale_c`, `weight_scale_2`, bias) must have a CPU staging buffer sized and indexed by `layer_load_balancer.get_load_expert_ids()` — on multi-node runs `len(get_load_expert_ids())` can exceed `expert_size_per_partition`, so reconcile/compute helpers must accept explicit destination tensors rather than indexing `module.<param>.data` directly.
- **Static warmup placement** (`MoeLoadBalancerConfig.warmup_placement`, `moe_warmup_placement.py`): swaps slots in place on GPU during warmup (CUDA-graph safe) for backends implementing `on_expert_placement_changed` (`TrtllmCutedslMegaMoeNvfp4Impl`).
- **Per-layer dynamic EPLB** (`MoeConfig.load_balancer.mode=per_layer_dynamic`, `per_layer_dynamic_eplb/`, `PER_LAYER_DYNAMIC_PLANNERS`: `halo_q` TMA multicast vs `halo_r` unicast relay): selects `MEGAMOE_CUTEDSL` under `AUTO`; requires `CUDA_SCALE_LAUNCH_QUEUES=4x` before CUDA context init; quant methods allocate the seven live planes via `allocate_arena` (`compute_slot_count = H + S`, while `expert_size_per_partition` stays `H`) and bind via `bind_backend`; concurrent main-stream work runs through `MoE.load_balancer_overlap(fn)`; device spins take bounds from `MoECommTimeoutGuard`; model-scoped resources must release collectively on worker shutdown or construction rollback.

## Canonical Examples

| Task | Reference | Key contract |
|------|-----------|--------------|
| Modeling V2 MoE `OpWrapper` | `tensorrt_llm/_torch/modeling_v2/catalog/moe/fp4_block_scale_moe_runner.py` | Stateless `OpWrapper`: `__call__` reads nothing off `self`; `is_valid` guards silent-wrong physical layouts and contiguity; `reference` computes FP32 output under `true_fp32_matmul()` over unpacked operands |
| V1 `EXTERNAL_COMM` Backend | Single format: `fused_moe_deepgemm.py`. Family: `cutlass/base.py` + `cutlass/nvfp4.py` | Subclass `MoEImplBase`; declare `descriptor` + `@register_moe_impl` on the concrete leaf; implement `can_implement`, `_get_quant_method`, `quantize_input`, `run_moe`; add to `IMPL_PRIORITY`, `BACKEND_FAMILY`, and `create_moe_backend` |
| V1 `FUSED_COMM` Backend | `mega_moe/mega_moe_deepgemm.py`, `mega_moe/mega_moe_cute_dsl.py` | Same as above + `scheduler_kind = MoESchedulerKind.FUSED_COMM`, `validate_configurable_moe`, symmetric memory in `create_weights()`, zero-token `quantize_input` |
| Quantization Method / Comm / Scheduler | `quantization.py` (`FusedMoEMethodBase`), `communication/nvlink_one_sided.py` (`Communication`), `moe_scheduler.py` (`MoEScheduler`) | Preserve two-layer EPLB shared-weight staging on `FusedMoEMethodBase`; implement `CheckpointableCommunication` when comm owns native workspaces |

### Identity, inheritance, and naming rules

- **One concrete class per `provider.technique.kernel_name.quant` identity**: the class that runs declares `descriptor` and `@register_moe_impl`. Split an abstract family root (`CutlassFusedMoEBase`, `TrtllmGenFusedMoEBase`, `MarlinFusedMoEBase`, `CuteDslFusedMoEBase`) out only when multiple formats share code; the root carries `descriptor = None` and never branches on format/provider flags.
- **Inherit `MoEImplBase`, never `MoE` and never another leaf for its constructor**: the sole exception is `FlashinferCutedslNvfp4Impl` (`fused_moe_cute_dsl_b12x.py`), which calls `super().run_moe` on the CUTLASS NVFP4 leaf for prefill and explicitly overrides `descriptor`, format checks, and `d.eplb_enabled` rejection.
- **Class names and family aliases**: leaf classes follow `<Provider><Technique>[<Kernel>]<Quant>Impl` (spelling `<Kernel>` when siblings differ only in `kernel_name`, e.g. `trtllm.cutedsl.*.nvfp4`). Module-level `XXFusedMoE` names (`CutlassFusedMoE`, `TRTLLMGenFusedMoE`, `MarlinFusedMoE`, `CuteDslFusedMoE`) are aliases, not concrete leaves — **always match them with `issubclass` / `isinstance`, never `==`, `is`, or `in (...)`**.

## Anti-Patterns

- **Do NOT reverse-import `modeling_v2.*` from `moe/fused_moe/`, or add new `moe.fused_moe.*` imports in `modeling_v2/`** — V2 `ModelCore`s use stateless `OpWrapper`s (`modeling_v2/CODE_RULES.md`), never `ConfigurableMoE`, `create_moe`, or fake `MoEImplBase` shells.
- **Do NOT maintain duplicate parameter caches on V1 `MoEImplBase` modules, or break in-place `copy_()` updates on `allow_partial_loading` refits** — preserves `_apply`/`load_state_dict`, CUDA graph `data_ptr()` stability, and zero-write `cache_derived_state()` under `LoadFormat.GMS` RO.
- **Do NOT construct per-layer operand bundles on the V2 `forward` hot path or pass dataclasses as arguments across `eager_on_graph` / custom-op breaks** — prepare once in `post_load_weights()` and close over them.
- **Do NOT add host communication or forward chunking/EPLB policy inside backends or `ConfigurableMoE.forward_impl`** — external comm lives in `communication/`; forward policy lives in `MoEScheduler`.
- **Do NOT modify legacy `TritonFusedMoE` / `VanillaMoE` for new features, or add new tests to `tests/unittest/_torch/moe/test_fused_moe.py`**.
- **Do NOT probe the machine (`get_sm_version()`, `import`, `os.environ`) inside `can_implement()`, gate activations on class names, add a second selection entry point, branch new V1 model code on the `moe_backend` literal, or degrade silently without `MoEResolutionReport`**.
- **Do NOT write `moe.repeat_idx` from schedulers, mutate comm timeout env vars at runtime, allocate `FUSED_COMM` symmetric memory in `run_moe`, use non-JSON/`eval(repr)` autotuner tactics, or omit `DistributedTuningStrategy.MERGE` and zero-token `quantize_input` tests on `FUSED_COMM` backends**.
