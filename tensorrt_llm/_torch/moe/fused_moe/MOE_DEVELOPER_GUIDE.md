<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# MoE Developer Guide

**Share weight packing and kernel launches, not the MoE schedule.**
In Modeling V1, `ConfigurableMoE` delegates scheduling to `MoEScheduler`.
In Modeling V2, the model schedules the layer and calls stateless ops.

Use [Architecture](#architecture) to follow a token, [Design Principles & Ownership](#design-principles--ownership)
to place a change and [Lifecycle & Correctness](#lifecycle--correctness) to check when it is safe.
[Backend Selection](#backend-selection) explains tactic pins, `AUTO` and fallback.
The [capability matrix](#backend-capability-matrix) narrows the candidates;
the [extension and test rules](#extension--testing) explain how to verify one.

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

For TRTLLM-Gen NVFP4, V1's [quantization method](quantization.py) packs FC1
parameters in place. V2's [DeepSeek R1 loader](../../modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/weights.py)
packs one expert at a time using the [same packing rules](../core/trtllm_gen/nvfp4.py).
At inference, both paths use the [regular launcher](../core/trtllm_gen/launcher.py)
in `moe/core/`. V1's [runner](moe_op_backend.py) also has a separate decode path.

For MegaMoE NVFP4, the [V1 backend](mega_moe/mega_moe_cute_dsl.py) and the
[V2 catalog op](../../modeling_v2/catalog/moe/megamoe_cutedsl_nvfp4.py) use the
[CuTe DSL core](../core/mega_moe/cutedsl.py) for packed operands, staging and
fixed-tactic launches. On SM107, [GLM-5.2 high throughput](../../modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_107__high_throughput/_experts.py),
[Kimi K3 DEP16](../../modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__dep16/modeling.py)
and [MiniMax M3.1 DEP](../../modeling_v2/models/minimax_m3/minimax_m3_1_flash_nvfp4__sm_107__dep/moe.py)
schedule their own calls and use the [workspace helpers](../core/mega_moe/workspace.py)
to select the same launch capacity across ranks. Each layer owns its bucket
views, but layers in the same EP group share symmetric storage. Closing one
workspace drops only its views. The CuTe DSL providers remain cached in the
worker process.

The two DeepGEMM cores currently have V1 callers. The
[FP8 block-scale core](../core/deepgemm_fp8_block_scales.py) computes experts
after dispatch. The [MegaMoE DeepGEMM core](../core/mega_moe/deepgemm.py)
packs MXFP4 weights and launches fused expert-parallel dispatch, computation
and combine with MXFP8 activations.

| When | Modeling V1 (`moe/fused_moe/`) | Modeling V2 (`modeling_v2/`) |
|---|---|---|
| At load | The selected implementation registers parameters it can later refit or rebind | The `ModelCore` binds packed weights and scales and fixes the available paths and thresholds |
| Each step | `MoEScheduler` coordinates the layer's components | The `ModelCore` picks a `Target`. Prefill and decode schedule their own ops over the same weights |
| Each expert call | `run_moe` reads the implementation's current parameters | A stateless [`OpWrapper`](../../modeling_v2/catalog/_op.py) takes step inputs, weights, configuration and any workspace explicitly. `__call__` reads nothing from `self` |

Neither `moe/core/` nor `moe/fused_moe/` may import `modeling_v2`. New V2 code
must not import, subclass or call [V1 model code](../../modeling_v2/README.md#modeling-v1-code),
including private quantization helpers, even at load or for shapes outside
the fast path. Wrapping `create_moe` or a `MoEImplBase` instance in an op
still couples the model to V1.

### Scheduling in `Target.forward` (Modeling V2)

In the [DeepSeek R1 NVFP4 trunk](../../modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/modeling.py),
both Targets launch the shared expert on a side stream. On the main stream,
`_experts` routes and quantizes each chunk and passes the slot IDs and bound
weights to [`trtllm_gen_nvfp4_moe`](../../modeling_v2/catalog/moe/trtllm_gen_nvfp4_moe.py).
The Target joins the streams before adding the outputs. The op sees one chunk.

A shared pure function can compute chunk sizes. Keep the loop, communication
and stream dependencies visible in `Target.forward` and its helpers, in
execution order. The model or runtime owns reusable buffers and expert
load-balancer state.

If token count changes **which ops run**, for example to fuse the top-k
reduction with the next normalization, the Target chooses the sequence.
If input shape only changes **which kernel implements the same op**, the
[op makes that choice](../../modeling_v2/CODE_RULES.md#what-is-decided-where-and-when).

### ConfigurableMoE: The Orchestrator (Modeling V1)

[`create_moe`](create_moe.py) wraps a selected `MoEImplBase` implementation (a
*leaf*) in `ConfigurableMoE`. The wrapper builds the components and owns the
module lifecycle. The scheduler coordinates their work during forward.

```text
ConfigurableMoE
├── Backend           (weights, quantization and routed expert computation)
├── Communication     (optional: dispatch tokens and combine outputs)
├── EPLB              (optional: expert placement and load balancing)
├── DWDP              (optional: bind distributed weights; no EP exchange)
└── MoEScheduler      (forward-execution strategy: chunking, EPLB hook ordering,
                       comm orchestration; selected by backend.scheduler_kind)
```

[`ConfigurableMoE.forward_impl`](configurable_moe.py) brackets `scheduler.forward`
with DWDP binding and completion, then advances `repeat_idx` **once per forward**.
Moving these operations into a chunk loop would repeat them for the same layer.
The standalone `TritonFusedMoE` and `VanillaMoE` bypass the wrapper. Keep them
for compatibility and reference use, not new features.

### Scheduler Selection (`MoESchedulerKind`)

In V1, [`MoEImplBase`](impl_base.py) copies `scheduler_kind` from the leaf's descriptor.
[`create_moe_scheduler`](moe_scheduler.py) uses that value to decide **who
exchanges tokens across expert-parallel (EP) ranks**. The GEMM library alone
does not tell you: DeepGEMM has both kinds of implementation.

| Kind | Scheduler class | Used by | Cross-rank EP exchange |
|------|-----------------|---------|------------------------|
| `EXTERNAL_COMM` | `ExternalCommMoEScheduler` | CUTLASS, DeepGEMM FP8 block scales, CuTeDSL, CuTeDSL-FC12, DenseGEMM, TRTLLM-Gen, Marlin | When needed, the host calls `Communication.dispatch` and `.combine` around the computation |
| `FUSED_COMM` | `FusedCommMoEScheduler` | MegaMoE DeepGEMM and MegaMoE CuTeDSL | The kernel exchanges tokens through symmetric memory. All EP ranks launch chunks in lockstep |

### External-comm execution flow (most V1 backends)

`ExternalCommMoEScheduler._forward_chunk_impl` runs per chunk. Brackets mark optional work.
Expert load balancing (EPLB) can map a logical expert ID to a different physical slot.

```text
[EPLB start_wait_gpu] → routing → [EPLB done_wait_gpu + update_statistic + route]
  → [comm.prepare_dispatch] → quantize/dispatch (adaptive order)
  → backend.run_moe → [EPLB start_set_cpu] → [unfinalized_combine_fn]
  → [comm.combine] → [EPLB done_set_cpu]

Adaptive quantize/dispatch order (gated by comm.supports_post_quant_dispatch()):
  Post-quant flow: quantize_input() → comm.dispatch()   (send quantized data)
  Pre-quant flow:  comm.dispatch() → quantize_input()   (send raw, quantize locally)
```

Dispatch can change the row count. The opt-in [SM90 FP8 decode leaf](cutlass/fp8_block_scales_hopper_triton.py)
checks the rows **after** dispatch against `TRITON_FP8_ACT_MAX_TOKENS`. Even
below the limit, a caller-supplied `moe_output` workspace rules out Triton:
that path returns its own storage. The same leaf then runs DeepGEMM. A
construction log alone cannot identify the GEMMs a step ran. For TRTLLM-Gen
decode, follow `MoEDecodeOptions` into the [runner](moe_op_backend.py).
[DSpark V4.1](../../models/modeling_dspark_v41.py) also sets `sm103_draft_moe`
directly on its MXFP4 draft leaf alongside `cute_fc2_rows`. The SM103 pair
handles unfinalized calls with 8–40 rows, all 128 experts local, top-3
routing and 576 live channels padded to 640. Generation warmup also profiles
the unfinalized runner for CUDA graph capture. Its separate tactic space
includes the native pair and the TRTLLM-Gen tactics. The tuner measures each
candidate with the same synthetic top-k inputs. The winning tile can reuse
a matching routing table at execution. A cache miss retains the native
fallback on supported inputs. Finalized calls keep the standard tactic space.

For `MEGAMOE_DEEPGEMM`, DSpark V4.1 marks draft layers before warmup.
The backend defaults to zero-skip on GB300 EP8 with the patched DeepGEMM API.

The [DeepSeek-V4.1 tep8 ModelCore](../../modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__tep8_moe_tp4_ep2/modeling.py)
declares `sm103_decode_pair` to the TRTLLM-Gen NVFP4 runner at load for the
dynamic EP4 split of its low-latency TP16 decode on SM103. The runner then
sends a six-row unfinalized call on the tables of that split to
[`sm103_decode_pair`](trtllm_gen/sm103_decode_pair.py),
which runs the CuTe DSL FC1 `moe_lowm_fc1` and FC2 `moe_lowm_fc2_k128` in
place of the native SM103 FC1 and FC2. The FC2 launches during the first FC1
wave and loads its weights before its dependency wait. Its rows equal the
rows of the cubins bit for bit. Calls during tuning, and a CUDA graph capture
before the first eager call, keep the native kernels.

With `do_finalize=False`, a registered `unfinalized_combine_fn` consumes the
unfinalized result before combine. It needs `supports_unfinalized_output()`,
the dispatched routing weights (`apply_router_weight_on_input=False`) and, if
communication is present, `comm.supports_finalize_before_combine()`.

### Fused-comm execution flow (MegaMoE-style)

`FusedCommMoEScheduler._forward_chunk` runs per chunk. This shows the standard
EPLB path; [other modes](#scheduler--eplb-constraints) change the routing and
statistics steps.

```text
[EPLB start_wait_gpu]
  → [backend.set_adaptive_launch_tokens using the cross-rank chunk maximum]
  → routing (or fused route + quantization)
  → [EPLB done_wait_gpu + update_statistic + route]
  → [backend.quantize_input unless fused with routing or staging]
  → [join pending statistics AllReduce unless deferred to before_launch]
  → backend.run_moe (staging → [before_launch] → fused dispatch + GEMMs + combine)
  → [EPLB start_set_cpu + done_set_cpu]
```

There is no external `Communication.dispatch` or `.combine`. Even a rank with
no local rows must launch the kernel so its peers can cross the NVLink barrier.
The fused kernel must not overlap the balancer's statistics AllReduce. A backend
with `takes_before_launch` can overlap **staging** with that collective, then
join it via `MoERunContext.before_launch`. Weight migration waits until after
`run_moe` so it cannot overwrite weights the kernel is still reading.

## Design Principles & Ownership

### Construction fixes the layer, not the work of every step

| Decision | Owner | Why here |
|---|---|---|
| Routing semantics, activation, layer format and optional model features | Model | It knows the checkpoint, layer and other consumers of the same inputs |
| Eligibility and rejection reasons | Concrete V1 leaf, its capabilities and `activation_support` | Kernel restrictions differ even within a family |
| V1 candidate order, pinning and fallback | `moe_resolution.resolve_moe_impl` | Loaders and layers need a consistent interpretation of a request |
| Registered parameters, packing and derived scales | V1 backend with its `FusedMoEMethodBase` quantization method | The weight owner must also handle reload and placement changes |
| Chunking, stream order, EPLB hooks and host exchange | V1 `MoEScheduler` with `communication/` or V2 `Target.forward` and its helpers | The caller sees the whole sequence and the distributed layout |
| Executing one routed workload | V1 `run_moe` or a V2 op | The caller supplies the effective inputs; exchange belongs here only for a fused kernel |

Move a decision only if the new owner has the necessary information **before
the first consumer** and can maintain the guarantee for every affected caller.
For example, the model can opt into a decode optimization at load, but the
runner cannot check the post-dispatch row count until the step runs.

The built-in [DeepSeek-V4.1](../../models/modeling_deepseekv41.py) model enables
`sm103_fast_shared_fc1` and `sm103_fast_shared_fc2` through `MoEDecodeOptions`.
For up to eight rows, [the shared expert](../kernels/blackwell/sm103_shared_expert.py)
checks the device, tensor layout and shard dimensions.
On SM103, `SharedFc2FastCtasRunner` tunes the FP8 down projection and the
FC1 release order. Larger batches stay on CuTe and skip the pair lookup.
Each eligible rank profiles independently.
Distributed callers must set `RuntimeHooks.merge_tuned_tactics_across_ranks`
so the executor merges tactics before graph capture.
At TP4/EP4 with attention TP, DSpark with five draft tokens and NVFP4 routed
experts keeps the original FP8 FC2. The GB300 decode graph ran slower with
pair tuning in this configuration. The separate
`modeling_v2` targets use their own shared experts.

### Backend Selection

#### Pin or auto: what a selection promises

In V1, `moe_config.backend="TRTLLM"` **prefers** TRTLLM-Gen.
`moe_config.tactic="trtllm_gen"` **requires** it. Use `tactic` (prototype)
for new pins. Explicit non-`AUTO` backends are planned for deprecation where
a tactic can replace them.

- **Pin:** A tactic names a set of implementations. Each covered layer must
  use one of them or fail to build. Kernel tactics can still be autotuned.
  [`MoeConfig`](../../../llmapi/llm_args.py) accepts a tactic with `backend`
  omitted or explicitly `"AUTO"`, never with a concrete backend.
- **Auto:** Leave `tactic` unset and `backend` at its default, `"AUTO"`.
  `tactic="auto"` is invalid. Unless model defaults or [EPLB](#scheduler--eplb-constraints)
  already chose a family, `ModelConfig.resolve_moe_backend` picks one from
  the architecture, checkpoint quantization and SM.

Whether `AUTO` or the user chose the family, V1 tries its members in
`IMPL_PRIORITY` order, then the CUTLASS leaves in `FALLBACK_IMPLS`, not the
whole registry. `CUTLASS` has no further fallback; `VANILLA` has neither a
fallback nor a tactic. A substitution logs a warning with the reason in
`MoEResolutionReport.degraded_from`. `allow_degradation=False` makes it an error.

The V1 MoE group (MoE TP × EP × cluster size) must fit within the model's TP group. The resolver rejects wider groups for every candidate, including fallbacks. Ulysses splits the TP communicators by CP rank, so the communication factory and direct strategy constructors reject Ulysses before allocating workspaces. Helix layers use `Mapping.repurpose_helix_cp_to_tp()` to fold CP into TP before selection.

[`MoESelection`](../../model_config.py) carries one choice. Pass only the
tactic or the resolved family to [`moe_impl_request`](moe_resolution.py),
the single place that turns a selection into candidates.

#### How a tactic matches

1. **Config:** The [registry](impl_identity.py) matches a full
   `provider.technique.kernel_name.quant` ID or a dotted subset. Each segment
   identifies its field by value, regardless of order or case. All named fields
   must match exactly; omissions and `*` impose no constraint. Unknown segments,
   repeated fields, wildcards alone and queries matching no ID are invalid.
2. **Model load:** `ModelConfig.pinned_moe_backend` narrows matches by the
   declared routed-expert formats. With NVFP4 experts, `trtllm_gen` names the
   technique and leaves `trtllm.trtllm_gen.fused_moe.nvfp4`. `trtllm` alone
   names the provider and still spans multiple families, so loading rejects it.
   The loader derives one `moe_backend` because [Qwen3 MoE](../../models/modeling_qwen3_moe.py)
   and other models still use it to plan weight preloading before building
   the layers. That family cannot widen the pin.
3. **V1 layer:** `resolve_moe_impl` uses the caller's `impl_id` if supplied,
   otherwise `model_config.moe_tactic` for a pinned model. The first match in
   `IMPL_PRIORITY` order that passes capability checks, `can_implement(p, d)`
   and activation support wins. For a model tactic, an uncovered layer format
   or a winner outside the family derived at load is an error.

Use `resolve_moe_cls` when V1 needs the selected class. Read a registered
leaf's descriptor instead of adding a second table keyed by backend strings.
Keep `can_implement` pure: use the problem and deployment, with host facts
collected by [`collect_moe_environment`](impl_environment.py).
Return `MoEEligibility.no` with a `MoERejectReason`
and the offending values. An unknown dimension alone is not a rejection.
Never run a world collective in per-layer resolution: a dense-only pipeline
stage may never call it.

#### Where the pin applies

- **Drafts and MTP:** `MoESelection.for_draft` applies `speculative_config.moe_tactic`
  or `speculative_config.moe_backend`. With neither, the draft inherits an
  unpinned target's resolved family. If a tactic pins the target, the draft instead
  resolves `AUTO` for its own weights. Use the same selection to parse and
  build the experts, including the MXFP4 activation format (`mxfp4_quant_algo`).
- **V1 special layers:** pass the effective quantization to `create_moe` via
  `override_quant_config` and verify it at weight creation. An excluded layer
  is not implicit permission to ignore a pin. If the model explicitly redirects
  one, set both `moe_backend` and `moe_tactic` via `ModelConfig.copy_with` and warn.
- **V2:** The [V2 resolver](../../modeling_v2/_router_index.py) checks pins
  separately from topology and backend. `moe_impls_honored` must cover every
  ID the target pin can resolve to, and `draft_moe_impls_honored` every draft
  match. If the ModelCore cannot honor a pin, `modeling_v2="auto"` can use V1
  where available without dropping the pin; `modeling_v2="require"` fails.

### Computation, state and a V2 op are separate choices

Extract a packing rule or launcher when it has a precise tensor contract.
A weight bundle describes operands; it need not own them. Load-only helpers
need no op. A kernel the V2 model calls in forward goes through an `OpWrapper`.
Trace that call: a layout entry, custom-op registration or test does not
establish model use. Keep private ops with the model or family. Use
`catalog/moe/` for ops that multiple families call directly. Keep ops used
only by EPLB, such as [`EplbRoute`](../../modeling_v2/eplb/eplb_route.py),
in `modeling_v2/eplb/` with their callers.

Prefer one kernel per op. A fixed sequence such as FC1 and FC2 can share an
op if nothing else reads the intermediate. If the shared expert also needs
the quantized input, keep that quantization outside the routed-experts op.
Use `is_valid` to reject inputs that would silently produce wrong results.

## Lifecycle & Correctness

### Loading establishes what a later call may reuse

- **V1 parameters:** read registered `nn.Parameter`s directly. A second cache can
  go stale after `_apply`, `load_state_dict(assign=True)` or rebinding.
  Refresh references to parameters replaced during load or refit. For example,
  [DWDP fixup](../../modules/dwdp/setup.py) rebuilds `quant_scales` after
  replacing `fc31_alpha` and `fc2_alpha`. [CuTeDSL NVFP4](cutedsl/grouped_gemm/nvfp4.py)
  builds `NvFp4WeightView` from the current weights and scales on each `run_moe` call.
- **GPU Memory Service (`LoadFormat.GMS`):** the writer transforms weights.
  A [read-only receiver](../../models/checkpoints/gms/model_loading.py) must
  verify the writer's `SourceIdentity` before mapping. A missing or mismatched
  identity stops the load. After mapping, the reader calls `cache_derived_state()`
  instead of `transform_weights()`. Rebuild local state without writing to the
  mapped weights.
- **V2 operands:** pack weights and compute final scales at load. Bind them
  in `post_load_weights()` where applicable and close over them across
  `eager_on_graph` or custom-op boundaries. Do not rebuild bundles per step
  or pass dataclasses through those boundaries. For TRTLLM-Gen NVFP4, a
  checkpoint `input_scale` of 0.25 gives a quantization multiplier of 4,
  but `fc1_alpha` uses `0.25 * weight_scale_2`.

**Collective workspace.** Allocate the symmetric workspace required for
inference during setup, once the device and dimensions are known. Use the
same allocation order on all EP ranks. The hook depends on the backend:

- [MegaMoE CuTeDSL](mega_moe/mega_moe_cute_dsl.py) creates its symmetric memory
  provider in `create_weights()` for multi-rank EP. A single rank needs no rendezvous.
- [MegaMoE DeepGEMM](mega_moe/mega_moe_deepgemm.py) cannot rendezvous under
  `MetaInitMode`. Its `cache_derived_state()` obtains the `SymmBuffer` after
  materialization. This hook also runs in the read-only reader's module walk.
  Size the buffer by the global slot count, which can exceed the expert
  count under EPLB.

Do not defer inference workspace allocation to `run_moe`. The first forward
may skip a layer on some ranks or run under CUDA graph capture. Sharing a
workspace also requires a compatible group, layout and non-overlapping use.

For multi-rank autotuning, MegaMoE CuTeDSL allocates a separate symmetric
scratch buffer on demand in the [profiling pre-hook](../custom_ops/cute_dsl_megamoe_custom_op.py).
With `DistributedTuningStrategy.MERGE`, all EP ranks enter the hook in
lockstep only when a tuning cache miss requires profiling.
The full sweep uses eager timing. V1 warmup compares plain BF16 schedules on temporary graphs
at EP32 with 416 expert slots and a 256-row bucket. High buckets keep baseline scheduling.
At EP4, EP16 and EP32, the 384-slot layout compares plain and deduplicated BF16 returns
at 512 to 1536 rows without shared fusion.
Each extra bucket consumes staging memory and can add a kernel compilation.
Ranks vote before eager enqueue and replay. They skip a failed candidate together.
An eager or replay submission failure stops tuning. After serving capture, the comparison only reads the cache.
Decoder warmup releases the scratch before it captures inference graphs.

**MegaMoE CuTeDSL combine.** `resolve_megamoe_combine_format` selects BF16 by default and `16e2m1xbf16` when `moe_config.use_low_precision_moe_combine` is true. SM107 uGPU layouts require BF16 and reject explicit quantized overrides.
`MEGAMOE_COMBINE_FORMAT` overrides the target flag. Speculative MegaMoE drafts always use BF16 regardless of either setting. Keep the engine flag for other draft backends.
The built-in SM100/SM103 backend supports shared expert fusion with BF16 and `16e2m1xbf16` combine.
The shared FC2 always writes local BF16 values. Only routed FC2 tiles use the selected wire format.
DeepSeek-V4.1 Modeling V2 on SM103 still requires BF16 combine for shared expert fusion.
Use one format for sizing and launching on every EP rank. Inference and profiling caches key on format to isolate buffers.

### Forward must preserve row identity and storage lifetime

`run_moe_requires_coresident_grid` restricts concurrent launches.
`run_moe_reuses_buffers` limits how long the output is valid. Serializing
calls does not prevent the next call from overwriting the previous result.
The external scheduler copies non-final chunk outputs for a backend that
declares reuse. The fused scheduler retains outputs until `torch.cat` and
rejects that declaration.

The V1 fused scheduler strips attention-DP padding before splitting. The
maximum real token count across EP ranks determines the number of chunks, so
a peer can cause a split even when the local input fits. The live-row count
in [`live_rows.py`](../live_rows.py) describes a whole forward. Applying it
to a slice can discard real rows. The scheduler uses `part_of_the_forward()`
to keep all rows of each chunk. A model that launches its own sub-batches
must also account for their row range.

When a fast path bypasses `routing_method.apply`, honor or explicitly decline
`ExpertStatistic`, Router Replay (`route_capture`), `ENABLE_PERFECT_ROUTER` and
`replace_routing_method_ctx`. Backend-built `MoESortTables` and caller-supplied
`PreroutedRouting` are different contracts. The latter needs a single chunk
without communication or DP padding.

### Refit and placement can change the contents without changing the address

Partial refit (`allow_partial_loading`) may deliver one projection at a time.
If `transform_weights()` replaces or shards a parameter, save its metadata
with `replace_parameter_and_save_metadata` and restore untouched projections
in `pre_reload_weights()`. Refresh the destination in place (`copy_`) so
captured graphs still point at the updated tensors. Check both addresses and
values: an unchanged `data_ptr()` cannot detect stale scales.

Some kernels read packed copies that another library owns. A `copy_` into the
source tensors does not change these copies. Write the new data into the copies
too. For example, [b12x refit](b12x_refit.py) updates the copies of FlashInfer.

For EPLB migration from host copies, register each migrating weight, block
scale, scalar and bias via `register_all_parameter_slot_and_to_fix_weight_fns`.
Size and index host staging by `get_load_expert_ids()`, not the rank's GPU
slots. The load list can be longer. Write the reconciled weights to the
intended destination and refresh derived views when placement changes.

### DWDP execution boundary

Distributed Weight Data Parallelism (DWDP) binds weights once per layer.
The wrapper coordinates with `modules/dwdp/` and `pyexecutor/dwdp.py`:

```text
Executor construction → ConfigurableMoE._decide_dwdp sizes managed layers (CuTeDSL, NVFP4,
                        no locality domain) to this rank's ExpertPartition [slot_start, slot_end)
After weight loading  → DwdpManager.setup builds MNNVL VMM composite VA + prefetch ring,
                        exchanges expert scalars, and runs fixup_moe_backends (ep_size=1, [0, E))
PyExecutor forward    → start_forward() → wait_and_bind() [per layer] → scheduler.forward()
                        → finish_layer() [records slot & prefetches ahead]
Control / shutdown    → invalidate_prefetch() on weight update / sleep; collective release on exit
```

[`ExpertPartition`](../../modules/dwdp/specs.py) defines each rank's slot range.
Expert DWDP requires a complete model replica per rank: TP=1 per disaggregated
context worker or attention DP across the full TP group in aggregated serving.
Ranks rendezvous via MPI by default. Independently launched context workers
can use a [`TCPStore`](../../modules/dwdp/rendezvous.py) instead.

Expert DWDP requires NVFP4 CuTeDSL, eager execution, no overlap scheduling
and no MoE EPLB. SM107 also requires `use_fused_finalize`. Dense DWDP runs
outside `ConfigurableMoE` and requires TP=1 when paired with expert DWDP.

### Communication timeouts and checkpointing

[`MoECommTimeoutGuard`](moe_comm_timeout_guard.py) separates warmup and serving
timeouts. Capture graphs under `moe_comm_serving_timeouts()` even during
warmup: replay keeps the captured timeout. The guard holds weak references.
Register and retain the backend's `MoECommTimeoutProxy` instead of changing
environment variables at runtime. All ranks must agree on the MegaMoE CuTeDSL
[NVLink barrier mode](../custom_ops/cute_dsl_megamoe_custom_op.py) before rendezvous.

Strategies whose native workspaces follow executor sleep and wakeup implement
[`CheckpointableCommunication`](communication/base.py). Identify shared resources
by `checkpoint_resource_key()` and report unsupported configurations through
`checkpoint_blocked_reason()`. Discover these capabilities through the protocol,
not a list of classes. Release model-scoped collective resources on construction
rollback as well as worker shutdown.

## Backend Capability Matrix

### Implementation Families

These tables group implementations by `BACKEND_FAMILY`, not by tactic.
See the [generated catalog](../../../../docs/source/developer-guide/moe-perf-guide.md#how-to-pin-an-implementation-with-tactic-prototype)
for IDs, priorities and shortest tactics. Check [eligibility](#how-a-tactic-matches)
for the actual layer and deployment.

| Family | Code | Hardware | Scenario | Scheduler |
|------|------|----------|----------|-----------|
| `CUTLASS` | `cutlass/` | SM80+ | High throughput, widest quant support, default fallback (`CutlassMoELoraMixin` on `none`/`fp8`; FP8 block scales run DeepGEMM/Triton on SM90 and Triton on SM120/121) | `EXTERNAL_COMM` |
| `TRTLLM` | `trtllm_gen/` | SM100/SM103/SM107 | Min-latency and high-throughput on Blackwell/Rubin (`fp4_block_scale.py`, `fp8_block_scale.py`, and native BF16 cubins) | `EXTERNAL_COMM` |
| `DEEPGEMM` | [`DeepgemmCudaFp8BlockScalesImpl`](fused_moe_deepgemm.py), [FP8 core](../core/deepgemm_fp8_block_scales.py) | SM100/SM103/SM107 | FP8 Block Scales on Blackwell/Rubin | `EXTERNAL_COMM` |
| `DENSEGEMM` | `cutedsl/dense_gemm.py` | SM100/SM103 | NVFP4 min-latency; packs all experts into one dense GEMM for small token counts. The default FC2 requires `intermediate_size_per_partition % 256 == 0` | `EXTERNAL_COMM` |
| `CUTEDSL` | `cutedsl/grouped_gemm/`, `cutedsl/fused_fc12/mxfp8.py`, `fused_moe_cute_dsl_b12x.py` | Grouped GEMM: SM100/103/107 (`NVFP4_PLUS` and BF16 SM107 only). MXFP8 fused FC12: SM100/103/107. B12x: SM120/121 | High-throughput NVFP4; Rubin `NVFP4_PLUS` and BF16 SwiGLU; MXFP8 fused FC1+FC2 (`sm_specs` per SM); FlashInfer B12x on SM120/121 (single-GPU-shaped topology, BF16 activations) | `EXTERNAL_COMM` |
| `CUTEDSL_FC12` | `cutedsl/fused_fc12/nvfp4.py` | SM107 (Rubin) | NVFP4 fused FC1+FC2 persistent kernel (`cute_dsl_nvfp4_fc12_fused_rubin`, SwiGLU/SiTU) keeping intermediate on-chip; shares grouped-GEMM NVFP4 weight layout. V1 requires `hidden_size` and `intermediate_size_per_partition` to be multiples of 256 | `EXTERNAL_COMM` |
| `MEGAMOE_DEEPGEMM` | [V1 backend](mega_moe/mega_moe_deepgemm.py), [MXFP4 core](../core/mega_moe/deepgemm.py) | SM100/SM103/SM107 | `W4A8_MXFP4_MXFP8` fused dispatch+GEMM+act+GEMM+combine (`fp8_fp4_mega_moe`, `hidden_size % 512 == 0`) | `FUSED_COMM` |
| `MEGAMOE_CUTEDSL` | [V1 backend](mega_moe/mega_moe_cute_dsl.py), [NVFP4 core](../core/mega_moe/cutedsl.py), [workspace](../core/mega_moe/workspace.py) | SM100/SM103/SM107 | NVFP4 fused dispatch+FC1+act+FC2+combine (`moe/kernels/cutedsl_megamoe/`, optional DeepSeek-V4 `megamoe_fuse_shared_expert` on SM100/103) | `FUSED_COMM` |
| `MARLIN` | `marlin/` | SM89-SM99 | W4A16 NVFP4 on Ada/Hopper (`marlin_nvfp4_moe_gemm`, BF16 activations, no dynamic EPLB) | `EXTERNAL_COMM` |
| `TRITON` | `fused_moe_triton.py` (`TritonFusedMoE`) | SM90 only | GPT-OSS on Hopper (`swiglu_gptoss_style=True`) | (legacy standalone) |
| `VANILLA` | `fused_moe_vanilla.py` (`VanillaMoE`) | All devices | Reference / debugging only (`NO_FALLBACK_BACKENDS`) | (legacy standalone) |

With `TRTLLM_MOE_FUSED_FC2_ALPHA=1`, DenseGEMM folds the per-expert scales
into FC1 before requantization and uses one FC2 scale. The full `intermediate_size`
must still be a multiple of 256 and divide evenly across MoE TP ranks.
The gated FC1 row count must be a multiple of 128, so each rank needs a multiple of 64 columns.
For example, TP2 with width 768 gives each rank 384 columns.
Only the scalar-alpha path accepts that shape. The two paths can differ numerically.

### Quantization Support

`Y` means a family has a path for the format. It does not guarantee that every
leaf, hardware configuration, activation or load-balancing mode is eligible.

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

- **§ `TrtllmTrtllmGenBf16Impl`**: BF16 SwiGLU/Relu2 without expert bias or activation constants; requires `hidden_size % 128 == 0`, `intermediate_size_per_partition % 128 == 0`, `num_slots <= 2048`, and `top_k <= 32`. Fallback depends on the request and candidate eligibility.
- **¶ SM107 CuteDSL**: requires `MoEDep.CUTEDSL_RUBIN` and fused finalize (`FINALIZE_FUSION_REQUIRED`); BF16 grouped GEMM is unclamped SwiGLU-only; locality domains exclude EPLB and leave DWDP unmanaged (`TRTLLM_LOCALITY_DOMAIN_MXFP8_MOE=1` opts in Rubin MXFP8 decode locality domains). On SM120/121, `CUTEDSL` NVFP4 / W4A16_NVFP4 resolve to the FlashInfer B12x leaves (`flashinfer` dep, BF16 activations, single-GPU-shaped topology, no dynamic quant).
- **※ `NVFP4_PLUS`**: selected via `OVERRIDE_QUANT_ALGO=NVFP4_PLUS` on bias-free SwiGLU MXFP4 checkpoints (converts E8M0 scales in `[2^-17, 2^16]` to UE5M3); requires `hidden_size % 512 == 0` and `intermediate_size_per_partition % 128 == 0`.
- **‡ `FP8 Block Scales`**: owned by `DEEPGEMM` and `TRTLLM` on SM100/103/107 and `CUTLASS` on SM90/SM120/121; an explicit `moe_backend="CUTEDSL"` on SM100 fails resolution because Cutlass has no SM100 FP8-block-scale leaf.

### Activation Support

Activation is **declared, never class-inspected** (`activation.py`):

| Layer | Type | Written by |
|-------|------|------------|
| Carrier | `MoEActivation` = `SwigluActivation` \| `SwigluBiasActivation` \| `SiTuActivation` \| `Relu2Activation` \| `SimpleActivation` | **Model** via `create_moe(activation=...)` (default plain SwiGLU). `constants()` maps semantic fields to functor `(alpha, beta, limit)` registers. |
| Declaration | `MoEActivationSupport` (`kinds`, `alpha_beta`, `limit`, `clamp_after_silu`, `relu2_tanh_clamp`) | **Backend** class attribute `activation_support` (`kinds` lists only what the kernel actually executes; override `resolve_activation_support` when a subclass narrows register shapes per kind) |
| Adapter | `install_activation_params` → `materialize_activation_params` | Installed by `apply_moe_impl_construction_state()` and `ConfigurableMoE.create_weights` into `act_alpha`, `act_beta`, `act_clamp`, `act_clamp_after_silu` (`PER_EXPERT_TENSOR`, `UNIFORM_SCALAR`, or `UNSUPPORTED`) |

- Use `Relu2Activation()` for plain ReLU2. Use `Relu2Activation(tanh_clamp=16.0)` to apply `16 * tanh(x / 16)` before ReLU2.
  Only `trtllm.cutedsl.grouped_gemm.nvfp4` declares `relu2_tanh_clamp=True`.
  Other implementations reject tanh-clamped ReLU2 during backend selection.
- **`SwigluBias` / `supports_gptoss_style`**: admitted per format on `TRTLLM` and `CUTLASS` (`NVFP4` sets `rejects_gptoss_expert_bias` for 1-D bias while admitting bias-free MiniMax-M3).
- **`USING_OSS_CUTLASS_MOE_GEMM=OFF`**: `MoEEnvironment.oss_cutlass_moe` becomes `False`; `cutlass/eligibility.check_oss_cutlass_build` rejects post-SiLU clamp, SiTu, Relu2, routed-expert LoRA, `MXFP8` / `W4A8_MXFP4_MXFP8` / `W4A16_MXFP4` / `W4A8_AWQ`, dynamic FC2 scaling, and sets `supports_alltoall = False`.

### Scheduler / EPLB Constraints

The [loader factory](moe_load_balancer.py) uses [mode selection](../core/moe_load_balancer.py)
to create one load balancer per model on each rank. All modes share the
[load balancer lifecycle](../core/eplb/base.py) and [active context](../core/eplb/context.py).
[Standard EPLB](../core/eplb/standard/) handles both static and online placement.
The factory, warmup placement, per-layer dynamic EPLB and adaptive EPLB live in `fused_moe/`.
The factory module also preserves the existing V1 imports.

Selection checks the deployment and the leaf's declared capabilities, including
`supports_eplb`, `supports_per_layer_dynamic_eplb` and `supports_adaptive_eplb`.
`ConfigurableMoE` checks `_supports_load_balancer()` on the constructed
instance; this cannot replace the resolver's checks. Quantization methods
declare `eplb_support_status` separately.

For `FUSED_COMM`, do not attach host `Communication` or overlap chunks. Support
zero-row `quantize_input` even when some paths fuse quantization into another
launch. For distributed tuning use `DistributedTuningStrategy.MERGE` and
serializable tuples of primitives so ranks agree on the collective launch.

- **Standard EPLB:** for fused communication the [scheduler](moe_scheduler.py)
  calls `update_statistic` with `ignore_allreduce=False`. Join any pending
  AllReduce before the kernel. Standard statistics include rows that MegaMoE
  drops as padding.
- **Static warmup placement:** [the controller](moe_warmup_placement.py) swaps
  GPU slots in place during warmup. A participating backend implements
  `on_expert_placement_changed`.
- **Per-layer dynamic EPLB:** the [layer](per_layer_dynamic_eplb/layer.py)
  plans replicas per chunk and releases the plan after `run_moe` is enqueued.
  The GPU planner (`halo_q` multicast or `halo_r` relay) owns statistics;
  there is no standard CPU migration or statistics AllReduce. `allocate_arena`
  and `bind_backend` expose home and helper slots to the kernel, while
  `expert_size_per_partition` counts only home slots. Use `MoE.load_balancer_overlap`
  for concurrent work. Device waits use `MoECommTimeoutGuard` and trap on
  timeout. Set `CUDA_SCALE_LAUNCH_QUEUES=4x` [before CUDA initialization](../../../executor/_load_balance_env.py).

#### Adaptive EPLB: map to slots once and count each eligible route once

Both per-layer dynamic and adaptive EPLB select `MEGAMOE_CUTEDSL` for an
unpinned target with `backend="AUTO"`. Under adaptive EPLB, omitting the
draft override inherits that choice, whereas explicit draft `AUTO` resolves
for the draft's own weights. If no candidate serves a layer with adaptive
EPLB, V1 retries the same request as plain EP. On success `load_balancer_off`
tells `create_moe` to build just that layer outside the balancer. This can
keep an NVFP4 target balanced while its MXFP4 MTP layer runs plain EP.
The retry cannot relax a tactic.

The [adaptive balancer](adaptive_eplb/balancer.py) separates recording a
statistics window from routing with the installed placement. The recording
flag gates counting on each CUDA graph replay. The live-row mask independently
excludes dropped padding.

- **Dispatch router:** a supported MegaMoE CuTeDSL bucket maps and counts
  expert IDs produced by fused routing and quantization or staged after
  separate routing (`set_adaptive_route_launch`). Skip both `update_statistic`
  and the standalone route op.
- **Standalone:** use `update_statistic` and the route op when the dispatch
  router cannot do that work, for example on an empty rank, in an unsupported
  bucket or with `MEGAMOE_TACTIC_AUTOTUNE=1`.
- **Model-owned routing:** in Kimi K3.1 SM107 DEP16, [`_moe_bucket_rows`](../../modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/modeling.py)
  uses the chunk's local row count to choose between routing directly into
  the bucket and staging expert IDs. On the direct path, when generation
  rows need no separate count, [`route_slot_map`](../../modeling_v2/models/kimi_k31/kimi_k31_pro_nvfp4__sm_107__dep16/adaptive_eplb.py)
  lets the routing kernel map expert IDs to slots and count eligible routes.
  MegaMoE then consumes the slot IDs without a second adaptive route.

On a generation server with a mixed batch, `router_route(records_rows=True)`
maps all rows without counting. Call `record_routed_rows` once with the expert
IDs before `run_moe` to count the generation rows separately. On an aggregated
server, context tokens on any rank suppress counting for the whole step.

To support adaptive EPLB, implement `transport.AdaptiveEplbBackend` and
`decode_time_model` in addition to declaring the capability. A V2 model
launching its own kernels uses
[`AdaptiveEplbBackendModule`](../../modeling_v2/eplb/adaptive_eplb.py).
See [adaptive_eplb/](adaptive_eplb/) for policy, calibration, statistics windows
and replica installs, and the [Adaptive EP Load Balancer guide](../../../../examples/wide_ep/ep_load_balancer/README.md#adaptive-ep-load-balancer)
for configuration.

## Extension & Testing

### Choose the entry point by the behavior that changes

| Change | Start here | Check |
|---|---|---|
| V1 leaf | [Identity](impl_identity.py), [CUTLASS NVFP4](cutlass/nvfp4.py) or [DeepGEMM FP8](fused_moe_deepgemm.py) | Registration on import, `IMPL_PRIORITY`, `BACKEND_FAMILY`, `create_moe_backend`, eligibility and activation |
| V1 format | [Quantization](quantization.py), [weight ownership](weight_owner.py), the leaf's `_get_quant_method` | Checkpoint order, scale meanings, refit and EPLB staging |
| V1 exchange | [Communication factory](communication/communication_factory.py) and [scheduler](moe_scheduler.py) | Host dispatch and combine, or `FUSED_COMM` with `validate_configurable_moe` |
| V2 weights | `weights.py`, e.g. [R1's `MoEWeightsSpec.bind_layer`](../../modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/weights.py) | Validate the packed layout at load and bind views of the final storage |
| V2 schedule | [`Target.forward` and its helpers](#scheduling-in-targetforward-modeling-v2) | Chunk order, stream dependencies, communication and who consumes each intermediate |
| V2 op | [TRTLLM-Gen NVFP4 op](../../modeling_v2/catalog/moe/trtllm_gen_nvfp4_moe.py) and [model caller](../../modeling_v2/models/deepseek_v3/r1_0528_nvfp4__sm_10x__default/modeling.py) | Explicit operands, physical validation, independent numerical reference and actual model use |
| Kernel | [Python kernels](../kernels/), [custom ops](../custom_ops/), [C++ bindings](../../../../cpp/tensorrt_llm/thop/moe/) and [kernels](../../../../cpp/tensorrt_llm/kernels/moe/) | Follow the registration to the launch and the operand reads |

### Native build targets

Backend directories define their CMake targets. Role directories use explicit kernel components.
`kernels_src` selects their archive members for aggregate consumers.
`th_common_moe` compiles the Torch registrations; `th_common` contains their object files.

Native source paths in this table are relative to `cpp/tensorrt_llm/`.

| Native source path | Build target |
|---|---|
| `kernels/moe/cutlass/` | `moe_gemm_src` and architecture-specific OBJECT libraries |
| `kernels/moe/trtllmGen/` | `trtllm_gen_fp8_block_scale_moe`, `trtllm_gen_fp8_block_scale_moe_routing` |
| `kernels/moe/cuteDsl/` | `cute_dsl_src` |
| `kernels/moe/sm103LowM/` | `moe_sm103_lowm_src`; builds without SM103 use placeholders for the NVFP4 ops and omit the MXFP4 draft op and its fake registration |
| `kernels/moe/communication/` | `tllm_kernel_moe_prepare`, `tllm_kernel_moe_communication` |
| `kernels/moe/loadBalance/` | `tllm_kernel_moe_load_balance`, `moe_dynamic_eplb_src` |
| `kernels/moe/routing/` | `tllm_kernel_moe_custom_routing` |
| `kernels/moe/utils/` | `tllm_kernel_moe_prepare` |
| `thop/moe/` | `th_common_moe` |
| `runtime/moeLoadBalancer/` | `runtime_src` |

`kernels/cutlass_kernels/CMakeLists.txt` defines the CUTLASS MoE targets.
Shared headers and mixed kernel directories remain outside `moe/` because other components also use them.
Read the [custom kernel guide](../../../../docs/source/torch/adding_custom_kernels.md#31-kernel-source) and [C++ test README](../../../../cpp/tests/README.md#kernel-components-and-torch-operator-families) for source ownership and archive rules.

### Identity, inheritance, and naming rules

- One concrete class per `provider.technique.kernel_name.quant` identity.
  Declare `descriptor` and `@register_moe_impl` on the class that runs.
  Import the leaf from its package so registration actually happens.
- Derive new leaves from `MoEImplBase` or an abstract family base, not from
  another leaf just to reuse its constructor. Extract a base when multiple
  leaves share behavior. Give it no descriptor or switches on format or
  provider. Keep eligibility checks pure and compose them in `can_implement`.
- Name leaves `<Provider><Technique>[<Kernel>]<Quant>Impl`, including the
  kernel when it distinguishes siblings. Match family aliases such as
  `CutlassFusedMoE` with `issubclass` or `isinstance`, not equality.

#### CuteDSL leaves

Keep siblings on one axis. [`cutedsl/`](cutedsl/) follows
`trtllm.cutedsl.<kernel>.<quant>`: choose `grouped_gemm/`, `fused_fc12/` or
`dense_gemm.py` by kernel, then split formats within the kernel. In contrast,
`cutlass/` separates formats directly. The two fused-communication implementations
live in `mega_moe/` regardless of the language used to write their kernels.

In [`moe/core/cutedsl/`](../core/cutedsl/), put expert computation in
`experts/<kernel>/<format>.py`. Keep kernel-specific packing there, such as
the dense GEMM FC2 layout. Use `weights.py` for shared packing and weight views,
and `autotune/` for profiling inputs, routing tile runners and capture checks.
The caller owns weight binding and scheduling. Rebind cached weight views
when the parameter objects or local expert range change.

For NVFP4 fused FC12, V1 and Kimi K3 share operand binding and the MMA tile K.
V1 calls the torch op and checks the unpadded shard width.
Kimi K3 pads each FC1 half separately and checks the padded width.
Its own kernel supports prezeroed counters and die-local scheduling.

### Tests

**Test design**

Use the smallest test that observes the behavior. A physical layout check
can reject non-contiguous storage but cannot prove the bytes are in the
right order. Use an independent reference and a same-shape negative control,
such as swapped gate and up projections. Conversely, a correct packer does
not prove the loader passed it the right projections or handled optional
bias. Test that through the production caller. Check that the intended
implementation ran, not a fallback.

**Test organization**

For ModelingV2, see [ModelingV2 MoE test rules](#modelingv2-moe-test-rules).
For [Modeling V1 MoE tests](../../../../tests/unittest/_torch/moe/), identify the
behavior from the call path and assertions. Use the first option that fits.

1. **Extend an existing test.** If only the inputs differ, add a parameter combination.
2. **Reuse an existing file.** If the logic or assertions differ, add a test
   function to the file that covers the same component or feature.
3. **Create a new file.** Reuse existing test files, including those added
   in the same PR, whenever possible. Keep related scenarios together.
   Split files only when they cover distinct responsibilities. Use the table
   below to choose the path. If no row applies, use the MoE test root.
   Explain this choice in the PR.

Choose the test directory by the behavior under test, regardless of GPU count.

| Behavior under test | File |
|---------------------|------|
| Backend configuration, selection, identity, rejection and leaf declarations.<br>`ConfigurableMoE` construction and quantization checks with a stubbed backend. | `impls/test_moe_impl_identity.py`. Pin each multi-leaf family's declarations once. Do not repeat them in other tests. |
| Generated catalog in `moe-perf-guide.md` | `impls/test_moe_impl_catalog.py` |
| Shared `MoEImplBase` execution contracts, including numerical parity | `impls/test_moe_impl.py`. Existing staged post-load hook and NVFP4 streaming loader tests remain here. |
| Shared weight loading, refit and quantization format tests | `test_moe_weight_loading.py`. Parameterize across implementations and formats that share the same behavior and assertions. |
| `ConfigurableMoE` integration with real backends (Impl × Comm × EPLB) | `test_moe_module.py` |
| Communication and routing | Put communication tests in `communication/`. Extend the shared matrix in `communication/test_moe_comm.py` when possible. Register new multi-GPU test files in `getMultiGpuFileChanged()` in `jenkins/L0_MergeRequest.groovy`. Use `test_moe_routing.py` for routing tests. |
| Implementation-specific weight layouts, state management, dispatch, input staging and tuning | Group impl IDs that share the first three segments. Use `impls/test_<provider>_<technique>_<kernel_name>.py` by default. Split the file if CPU-only changes trigger GPU CI or single-GPU changes trigger multi-GPU CI. Replace the file with an `impls/<provider>_<technique>_<kernel_name>/` package containing `__init__.py`. Create `test_cpu.py`, `test_single_gpu.py` or `test_multi_gpu.py` as needed. Use `test_<topic>.py` when a topic requires a separate CI stage. |
| Standalone kernels and ops | `kernels/<serial\|parallel>/test_<kernel>.py`. Use `parallel/` for tests that can safely share GPU resources. Use `serial/` for tests that require lower concurrency. Default to `parallel/` for CPU-only files. |
| Independent features, even with one supporting implementation | `features/test_<feature>.py` or `features/<feature>/test_<topic>.py` for multiple topics. This includes four-rank tests for per-layer dynamic EPLB, HALO and warmup placement.<br>Use `features/test_moe_load_balancer.py` for `MoeLoadBalancer` tests. These cover host expert sharing and weight migration, including W4A16 block scales. |
| Modeling V1 configuration, weight adaptation or component integration | `models/<model>/test_<topic>.py`. Use `models/<model>/` only when the test verifies model-specific behavior. |
| Test helpers and references | Keep helpers with their callers, e.g. `features/halo_r_reference.py` for HALO planner and relay tests. In impl packages, use `_<topic>.py` by default. Use `test_<topic>_helpers.py` when CBTS needs to identify direct importers. Keep helper files free of tests. |

**CI test selection**

- Keep single-GPU pre-merge and post-merge filters complementary in the
  [hardware test lists](../../../../tests/integration/test_lists/test-db/).
  Select fast, representative regressions before merge and run broader
  combinations after merge.
- Register each `kernels/serial/decode/` test file explicitly in its target GPU test lists.
- For DGX, add a `_PremergeCase` to `_MULTI_GPU_PREMERGE_CASES` when a
  communication, sharding or fused-kernel path needs a representative that
  the current subset misses. Check that it selects the intended case from
  the full matrix on the target SM. Waiving a listed case requires both
  `test_configurable_moe_multi_gpu[<id>]` and `test_moe_multi_gpu_premerge[tier=<tier>-<id>]`.

### ModelingV2 MoE test rules

Paths below are relative to `tests/unittest/_torch/modeling_v2/`. Determine ownership from the call path and assertions, not filenames or imports alone:

- **ST-MOE-01 — Mirror the source layout.** Model-owned tests belong under `models/<family>/` or `models/<family>/<model_core>/`, mirroring the tested component without an extra `moe/`. Keep `ModelCore`-specific matrices with the `ModelCore`.
- **ST-MOE-02 — Reuse shared-op coverage.** Keep cross-family MoE op contracts in `moe/ops/` (`CELLS` on the `OpWrapper`, `TARGET_CELLS` in the op test, `true_fp32_matmul()` unpacked `reference()` with non-unit scales and asymmetric `w1`/`w3` values, and `is_valid` physical layout rejection cases). Shared-op tests do not replace model-specific usage tests.
- **ST-MOE-03 — Place helpers and mixed tests by ownership.** Keep cross-family MoE helpers and their CPU tests in `moe/` and family/`ModelCore` setup local.
- **ST-MOE-04 — Cover changed behavior.** MoE behavior changes need direct unit/op test coverage; whole-model accuracy alone is insufficient.
- **ST-MOE-05 — Ensure CI execution.** Register new test directories and selectors on the required hardware, GPU count, and execution mode without missed or duplicate runs.

### Keep published capabilities and tests in sync

Update the affected matrix entries when support changes, including the
[V2 support matrix](../../modeling_v2/CODE_RULES.md#support-matrix) where applicable.
Keep shared test matrices and skip conditions aligned with `can_implement()`.
Run `python3 scripts/generate_moe_impl_catalog.py` for implementation ID or
`descriptor.doc` changes. Follow [AGENTS.md](../../../../AGENTS.md) for
`scripts/generate_trtllm_serve_schemas.py` (including new ID tokens) and
`scripts/generate_llm_args_golden_manifest.py` for `MoeConfig` changes.
Follow [the test guides](../../../../tests/AGENTS.md) for registration and
waivers. Mark verified CPU-only tests `cpu_only`. Record what ran, what was
skipped and why.
