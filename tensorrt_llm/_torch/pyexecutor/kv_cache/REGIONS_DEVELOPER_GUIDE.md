<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# KV Cache Regions Developer Guide

A **region** groups persistent buffers that the cache manager allocates and releases together.
Model and attention backend authors declare the planes on each local layer and choose one lifecycle per region.
`KVCacheManagerV2` uses the declaration to size storage and build a native `RegionConfig`.

## Choosing a region

First identify which values the same request needs after its next forward or a suspension.
Then identify which values another request needs to resume from a shared prefix.
Keep temporary workspace with the operation that uses it.

| Allocation | Hand-off | Reuse policy | What a reader needs at token `p` |
|---|---|---|---|
| `REQUEST` | `NEVER` | `PRIVATE` | Its own working slot. The model initializes or rebuilds the contents before reading them. |
| `REQUEST` | `DECLARED_POINTS` | `REQUIRED` | A checkpoint of this region after exactly `p` tokens. |
| `TOKEN_BLOCK` | `BLOCK_BOUNDARIES` | `REQUIRED` | Pages covering the prefix or its live trailing window at `p`. |

These are the combinations that [`lay_out_regions`](regions.py) supports.
Use a separate region when buffers need different allocation, release or checkpoint times.
Two regions can use the same lifecycle parameters and still need independent capacity shares.

For example, Kimi K3 restores its KDA matrix and convolution history together.
On targets with independent replay slots, each request keeps its own draft records.
Kimi declares separate full-history FP4 and FP8 latent regions and a windowed high-precision (HP) ring.

With 128-token blocks and a 19-token ring, a hit at token 256 needs both blocks of each local latent region.
The hit also needs the second HP page and the KDA checkpoint at 256.
The first HP page can be absent. The reader initializes its own replay slot.

## Layer coverage and storage ownership

The model backend selects the layers on each rank and groups their planes by lifecycle.
Keep kernel constraints such as packing, strides and shared slot indices in that backend.
Use the same physical shapes and data types for the budget, the allocation and the kernel views.

| Phase | Owner | Source of layer and buffer information |
|---|---|---|
| Declaration | Model or attention backend | [`Region.layers`](regions.py) specifies the local layers and their planes. `Region.layer_ids` preserves declaration order for kernel views. |
| Coordination | Backend assembling the regions | `RegionLayout.layer_ids(name)` returns sorted local IDs. Omit the name for the union. `roles(name, layer_id)` returns the declared roles. |
| Native configuration | Cache manager | [`lay_out_regions()`](regions.py) validates each layer and role against existing layer buffers. It records each region buffer's owner. |
| Execution | Shared runtime | Resolve each group by layer and role with `get_buffer_group_id()`. Read the group's window from `get_group_life_cycle()`. |

Layer buffers and regions can coexist in one manager. Give each local layer and role pair one owner.
An empty layer configuration identifies the layer and its kind for native validation.
One layer can host several regions. For example, the FP4 latent keeps full history while the HP ring has a window.
Use group lifecycles when a decision depends on the windows in a mixed layout.

Query the declared layer IDs before storage allocation. After layer compaction, use the renumbered layout for all buffer lookups.
For example, compacting local layers `[1, 3]` maps a region's declared order `[3, 1]` to `[1, 0]`.
The sorted set of covered layers is then `[0, 1]`. Bind the kernel views in declaration order.

## Adding a region

The model or backend resolves local layer IDs, tensor dimensions and data types before the provider declares storage.
Keep sharding rules in the code that resolves those values.
A region describes local storage. It does not specify how to transfer state between workers.

This example declares a cursor on one local recurrent layer.
The cursor can take checkpoints independently of the layer's other state.

```python
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.checkpoint import PeriodicCheckpoint
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import (
    AllocationUnit,
    HandOff,
    Region,
    RegionLayer,
    RegionLifeCycle,
    TensorPlane,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

cursor_role = DataRole("cursor")
cursor = Region(
    name="cursor",
    life_cycle=RegionLifeCycle(AllocationUnit.REQUEST, HandOff.DECLARED_POINTS),
    layers=(RegionLayer(model_layer=0, planes=(TensorPlane(cursor_role, (1,), torch.int32),)),),
)
checkpoint_policies = {cursor.name: PeriodicCheckpoint(64)}
```

1. Return the region through `_region_providers()` on ranks that own it. Preserve existing providers.
2. Give each local `(layer, role)` pair one owner. Remove any duplicate layer buffer.
3. Use the same declaration for the cost estimate and allocation. Kimi K3 uses `_checkpoint_regions()` for both.
4. Pass the optional `checkpoint_policies` mapping to the hybrid manager for participating regions.
5. After allocation, bind the cursor with `manager.get_region_buffer(cursor.name, 0, cursor_role)`.
6. Resolve the group once with `(cursor_group,) = manager.get_region_group_ids(cursor.name)` on ranks that own the cursor.
7. Before indexing the view, call `manager.get_request_state_slot(request_id, cursor_group)`. Skip the request if the result is `None`.
   Query the slot again after resume because the physical slot can change.

A `Region` provides itself through `declare_regions()`. A provider can also return a sequence of regions.
The cursor has one logical element. Its physical slot occupies 16 bytes because the copy kernel requires 16-byte alignment.
The model sees only the declared element.

See the [KDA provider](../../modules/kimi_kda/recurrent_region.py) and [Kimi manager](../../modules/kimi_kda/cache_manager.py) for a complete implementation.
The [independent checkpoint test](../../../../tests/unittest/_torch/pyexecutor/kv_cache/test_mamba_cache_manager.py) exercises a second region named `cursor`.

## Vocabulary

| Term | Meaning | Type |
|---|---|---|
| Plane | One tensor or opaque payload per layer and role | `TensorPlane` or `Plane` |
| Region layer | The planes a region stores for one rank-local model layer | `RegionLayer` |
| Life cycle | How the region's memory is allocated, when it is handed off to the prefix index, and the window of a token-block region | `RegionLifeCycle` |
| Region | Planes over a set of model layers with one life cycle, and optionally a fixed slot count | `Region` |
| Provider | Code that declares regions | `RegionProvider` |
| Layout | The declared regions and which region owns each buffer | `RegionLayout` |

## The native contract

| Property | Rule |
|---|---|
| Request slots | Each live cache holds one working slot per beam. Suspension retains its contents. Closing the cache releases the slot. Retained checkpoints consume additional slots. |
| Checkpoint coverage | All required request groups must have a checkpoint at the same token position. The attention pages must cover that position. |
| Identity | The region index distinguishes native lifecycles even when all parameters match. Each region has its own layer group. |
| Numbering | Native groups for layer buffers come first. Region groups follow in declaration order. |
| Ownership | Request regions use `SsmLayerConfig` layers. Token-block regions use `AttentionLayerConfig` layers. A layer config can be empty when regions own all its buffers. |
| Buffer options | All planes inherit the region's reuse policy. Region buffers cannot override the block size or enable sparsity. |
| Fixed slot count | Only a request region can set `fixed_slot_count`. Its dedicated GPU pool keeps this count across resizing, adjustment and rebalancing. |
| Token-block window | `window=None` keeps full history. A positive window keeps trailing tokens. Native attention lifecycles for regions have no sink blocks. |

**The provider computes the fixed slot count.** Include active requests, suspended requests, beams and reserved slots.
For `N` owners, reserve `ceil(N / max_util_for_resume)` slots to allow every owner to resume.
The manager accounts for fixed pools before it divides the remaining quota by ratio.

## Manager hooks

| Hook | When | Use |
|---|---|---|
| `_region_providers()` | `KVCacheManagerV2.__init__`, after the per-layer views and the IndexMapper capacity exist and before the memory budget is costed | Return the providers of this manager's regions |
| `_declare_regions()` | Same point | Collects the providers' regions into `region_layout` |
| `_remove_zero_size_buffers()` | Config build | Keeps every layer a declared region covers, and renumbers the declared regions when it compacts the layer list |
| `_lay_out_regions(config)` | Config build, after `_build_cache_config`, zero-size removal and mixed-precision layers | Adds one native `RegionConfig` per region to `config.regions` |
| `region_layout` | After declaration | The regions and, once laid out, the owner of each buffer |
| `get_region_group_ids(name)` | After construction | The region's layer group, through `KVCacheManager.get_region_group_id`; empty for an undeclared region |
| `get_request_state_slot(request_id, group)` | Before accessing request state | The current slot in the group, or `None` if the request has no active slot there |
| `KVCacheManager.get_group_life_cycle(group)` | After construction | Any layer group's native life cycle: kind, window, sinks, reuse policy and region index. The manager's window readers (KV events, stats, stale masks, the disaggregation extractor, the connector layout) take a group's window from it, so a region's group reports its own window |
| `get_disagg_ignored_roles()` | Disaggregated transfer | Model and backend managers identify locally rebuilt buffers to exclude |
| `mamba_metadata_cls` | Attention metadata creation | The Mamba metadata class the manager's state needs (the model's own class wins); the family classes below carry replay slots and replay work items |

## Replay regions of the model families

Speculative decoding's replay state belongs to its model family. The shared managers
(`KVCacheManagerV2`, `MambaHybridCacheManagerV2`) and the shared Mamba metadata know nothing of it:
each family's provider declares its region and keeps its request slots, and the family's cache
managers compose the provider through the generic hooks above and the recurrent-state ones
(`_setup_model_state`, `_setup_state_indices`, `_reset_context_mamba_slots`, `_update_model_state`,
`_get_recurrent_buffer_configs`, `_estimate_fixed_region_bytes`, `free_resources`, `shutdown`).

| Family | Provider | Managers | Metadata |
|---|---|---|---|
| Mamba2 | `Mamba2ReplayRegion` (`modules/mamba/replay_region.py`) | `NemotronHybridCacheManager` | `ReplayMamba2Metadata` (`modules/mamba/replay_metadata.py`) |
| GDN | `GDNReplayRegion` (`modules/fla/replay_region.py`) | `Qwen35HybridCacheManager`, `Qwen4ExpHybridCacheManager` | `GDNMambaMetadata` (`modules/fla/gdn_metadata.py`) |
| KDA | `KDAReplayRegion` (`modules/kimi_kda/replay_region.py`) | `KimiK3HybridCacheManager`, `Glm5NextCacheManager` | `KimiK3MambaMetadata` |

The family selects storage according to the lifetime of its replay data.

| Case | Storage |
|---|---|
| Private request slots (Mamba2, GDN Triton / CuTe / fused verify, KDA fused and MTP replay) | `replay_state` (`REQUEST`, `NEVER`) over the local recurrent layers, `fixed_slot_count = ceil(IndexMapper capacity / max_util_for_resume)` |
| KDA 2FP4 live rows | [`KDA2Fp4LiveHistory`](../../modules/kimi_kda/replay_region.py) reserves rows outside the pools. Suspension commits pending history into the checkpoint and releases the row. |
| Shared slots (GDN FlashInfer ring, GLM5Next draft records, Kimi K3 SM107 and K3.1 replay, `K3UllCacheManager` checkpoints) | `shared_buffers()` adds the replay buffers to the layer's `SsmLayerConfig`. They use the recurrent state's slot index and lifecycle. |
| Disaggregated context server | The manager omits the replay provider. Only Kimi K3 managers with independent replay slots declare `recurrent_state` on ranks with local KDA layers. |

For pooled replay, the provider calls `bind_replay_pool` before the state's `bind()`.
The manager delegates `replay_layer_group_id`, `get_replay_state_indices` and `cuda_replay_state_indices` to the provider.
The provider resets each new generation slot and passes the generation rows' replay slots to the state's `update()`.
Its `prepare()` runs every step, even when the manager skips the state-index upload.
A replay page can move while the recurrent slot stays fixed.
The family's metadata copies the replay slots into a static buffer the
kernels read (`replay_state_indices`), or aliases `state_indices` when the replay buffers share the
recurrent-state slots. Before the manager exists, the manager's `_estimate_fixed_region_bytes()`
reserves the provider's fixed pool. Replay buffers are never transferred between disaggregated
workers: the manager lists them in `get_disagg_ignored_roles()`.

The Mamba2 and GDN metadata classes extend `Mamba2Metadata` side by side; they share the replay
primitives of `modules/mamba/replay_metadata.py` (the work-item layout and builders,
`ReplaySlotIndices`), and only the GDN class applies the GDN gates (FlashInfer ring replay, the
fused small-batch commit). The models name their family's class as well (`Qwen3NextForCausalLM`,
`Qwen4ExpForCausalLM`, `NemotronHForCausalLM` and their multimodal wrappers), because the V1
managers serve both families and name none.

## The families' other state

The shared hybrid manager and Mamba metadata leave the rest of the families' state to them too,
through hooks that name no family:

| State | Owner | Hooks of `MambaHybridCacheManagerV2` |
|---|---|---|
| FP4 MLA latent-cache layout | `KimiK3HybridCacheManager` selects `Fp4MlaV2CacheLayoutPolicy` for an NVFP4 MLA cache | `_configure_attention_cache_layout()` installs `_attention_cache_layout_policy`, to which the manager forwards attention-layout operations; `_estimate_attention_cache_cost()` gives the cost estimate its pages and rings. The layout is the manager's `fp4_mla_layout` object, which the V2 manager hooks reach through `Fp4MlaLayoutHooks` in the manager's bases |
| A standalone drafter's KV layers | `KimiK3HybridCacheManager` (`accepts_appended_draft_layers`) | `_append_layers()` extends the layer masks, `_bind_appended_layers()` maps them to local layers |
| GDN in-forward snapshots | `Qwen35HybridCacheManager` owns `InforwardSnapshots` (`modules/fla/inforward_snapshot.py`); `GDNMambaMetadata` plans the split | `_setup_model_state()`, `prepare_resources()`, `shutdown()`; the executor and scheduler read `inforward_snapshot_rows` (0 on `KVCacheManagerV2`) |
| GDN mixer state (iteration context, state-reset gate, aligned decode slots) | `GDNMambaMetadata` | `prepare()`, `prepare_steady_gen_step()` |
| KDA 2FP4 history table | `KDA2Fp4LiveHistory` (`modules/kimi_kda/replay_region.py`): one row per resident request, including requests awaiting the PP termination vote on disaggregated workers with block reuse, plus one shared scratch row for context-only requests in disaggregated serving | `_get_reserved_device_bytes()` and its estimate twin `_estimate_reserved_device_bytes()` (see below) |

State beside the pools reaches the memory budget in one of three ways:

| Hook of `KVCacheManagerV2` | Bytes it covers | When they are subtracted |
|---|---|---|
| A declared region | A fixed number of slots inside the native pools | With the fixed region quota (`_fixed_region_quota()`) |
| `_get_external_cache_bytes(cache)` | Storage outside the pools whose size follows the pools' capacity (for example `KDAReplayState.external_gpu_bytes`) | From the capacity the pools are sized for |
| `_get_reserved_device_bytes()` | Storage outside the pools whose size does not depend on their capacity | From the device budget before the pools are sized; `get_kv_cache_stats().allocated_bytes` counts it, so the memory estimate adds it back |

A family picks the hook by how its state scales. For the hybrid managers, the estimate before
construction mirrors them: `MambaHybridCacheManagerV2._estimate_fixed_region_bytes()` for regions and
`_estimate_reserved_device_bytes()` for reserved bytes.

`tests/unittest/_torch/pyexecutor/kv_cache/test_replay_decoupling.py` checks that the shared
modules name none of this state and import none of the families' modules.

## Request planes and checkpoint policies

Use `TensorPlane` for a dense local tensor. Its shape and dtype determine the padded page size and the logical tensor view.
Use `Plane` for an opaque payload with an explicit byte count per request slot or token block.
Layers in a region can declare different planes.

### Checkpoint placement

[`MambaHybridCacheManagerV2`](mamba_cache_manager/mamba_cache_manager_v2.py) accepts an optional `checkpoint_policies` mapping keyed by region name.
Only request regions with `DECLARED_POINTS` accept a policy.
Unbound groups keep the configured snapshot points. Applications can change the policy without changing the region declaration.

A [policy](checkpoint.py) implements `plan(context)`. The context contains the request ID, prompt length and default points.
Return positive token positions up to the prompt length. `CompositeCheckpoint` combines proposals from several policies.
The manager aligns the positions for each group, removes duplicates and gives the scheduler their union.
A branch or a waiting request can require a complete checkpoint at an additional boundary.

A policy can implement `estimate_snapshots(capacity, num_requests)` to estimate retained copies.
Use a nonnegative integer and count only checkpoints. The manager budgets live slots separately.
Without an estimate, the manager uses the configured snapshot rules.

### Commit and restore

The manager passes the selected lifecycle IDs to `commit(tokens, snapshot_groups=...)` at each endpoint.
Omitting the selection saves all eligible request groups. An empty selection saves none.
The single pending page for an in-forward snapshot can serve only one non-private request group.
This limit applies only to the pending page. A manager can have several required request regions.

Suppose the primary state takes checkpoints every 32 tokens and the cursor every 64 tokens.
Both regions use `REQUEST` and `DECLARED_POINTS`. Assume all attention pages remain available.

| Prompt position | Groups that save a checkpoint | Latest reusable prefix |
|---|---|---|
| 32 | Primary state | 0 |
| 64 | Primary state and cursor | 64 |
| 96 | Primary state | 64 |

Prefix matching selects the latest exact checkpoint common to all required groups.
Different offsets within the same block represent different states.
If the cursor loses its checkpoint at 64, this example has no reusable prefix.

## The KDA recurrent region

On targets with independent replay slots, Kimi K3 declares `recurrent_state` on every rank with local KDA layers.
This includes context workers and runs without speculative decoding.
Kimi declares this region before the MLA and replay regions, so its group ID remains stable when replay is absent.

GLM5Next and Kimi managers with shared slots keep their base recurrent state in layer buffers.
`KimiK3Sm107CacheManager`, `K31HybridCacheManager` and [`K3UllCacheManager`](../../modeling_v2/models/kimi_k3_vl/ops/cache/k3_ull_cache_manager.py) set `_replay_shares_state_slot = True`.
On SM107 Helix16, `K3UllCacheManager` uses one slot index for the live KDA state, speculative checkpoints and accepted draft count.

| Property | KDA checkpoint |
|---|---|
| Lifecycle | `REQUEST` with `DECLARED_POINTS` and `REQUIRED` reuse |
| Planes | `SSM_STATE` and `CONV_STATE` on each local KDA layer |
| Capacity | Ratio sizing with a minimum for resident requests and reserved dummy slots |

The estimator and manager call `_checkpoint_regions()` with the resolved geometry and local layer offsets.
[`KDARecurrentRegion`](../../modules/kimi_kda/recurrent_region.py) supplies the same tensor planes to both.
Kimi leaves the corresponding `SsmLayerConfig` buffers empty.
Use `region_layout.storing(MambaRole.SSM_STATE)` to find the regions that declare the matrix before allocation.
The manager resolves `ssm_layer_group_id` through `get_buffer_group_id(layer, MambaRole.SSM_STATE)` after allocation.
It binds the state views with `get_region_buffer()`.

The hybrid manager counts layer buffers and variable checkpoint regions in `_mamba_state_bytes_per_slot()`.
It charges fixed pools separately. Kimi commits checkpoints during prefill.
The matrix and convolution history suffice to resume the prompt. Each reader initializes its private replay state.

### Packed 2FP4 checkpoints

The [KDA backend](../../modules/kimi_kda/cache_manager.py) uses `_kda_2fp4_ssm_plane()` for estimation and allocation.
The SSM plane stores `[local_heads, 1, STATE_BYTES_PER_HEAD]` bytes as `uint8`. The convolution plane keeps its BF16 layout.
Each live slot and each retained checkpoint costs the sum of these planes across the declared layers.

The estimator budgets live history and batch buffers once through `_estimate_reserved_device_bytes()`.
The generation worker reserves these bytes through `_get_reserved_device_bytes()` before it sizes the pools.
A context worker needs only the checkpoint. A prefix hit or a transfer starts with empty history.
Independent replay indices identify rows in the live table even when `replay_layer_group_id` is `None`.
Use `uses_replay_slots` to determine whether the kernels need separate indices.

## The KDA replay region

For fused and MTP replay with independent slots, `KDAReplayRegion` declares `replay_state` using the geometry from `KDAReplayState`.
Kimi K3 and GLM5Next compose this provider in their model-specific cache managers and register it
through `_region_providers()`. The provider declares the planes and capacity. The manager binds the replay views after native pool allocation.

For independent slots, the manager reserves `fixed_slot_count * bytes_per_slot()` once.
The slot count includes resume headroom. The manager applies the utilization margin only to pools that use ratio sizing.
The [Kimi manager](../../modules/kimi_kda/cache_manager.py) uses `resolve_kda_spec_options()` during both estimation and construction.
The helper reads the model settings when the caller omits explicit flags.
This keeps the estimated replay layout consistent with the allocated layout.

| Field | Value |
|---|---|
| Life cycle | `REQUEST`, `NEVER` |
| Layers | The local KDA layers |
| Planes | For fused verification, each layer stores convolution replay windows and either k/g/v/beta caches or draft records (`kda_state_tok`). The first local KDA layer also stores the accepted-draft count. For MTP replay, each layer stores K and U histories in BF16 and cumulative G in FP32, each shaped `[heads, 16 + tokens per step, head_dim]`. The count row stores the accepted history length. |
| Fixed slot count | `KDAReplayState.replay_slot_count()`: `ceil(IndexMapper capacity / max_util_for_resume)`. The IndexMapper capacity bounds the living caches, active and suspended, reserved dummies included. KDA models run at beam width 1. |

Kimi K3 and GLM5Next exclude replay buffers through `get_disagg_ignored_roles()`. The
disaggregation extractor uses that hook to select transferable views. The generation worker
seeds replay from the transferred recurrent state after the transfer completes; the KDA MTP
replay only clears the history length, because the transferred checkpoints are current.

Replay state follows its request through suspend and resume; the physical slot can move. The
provider uploads each request's replay slot; the KDA manager exposes it through
`get_replay_state_indices` and `cuda_replay_state_indices`. The KDA metadata keeps these slots in
`KimiK3MambaMetadata.replay_state_indices`, and the mixer, the kernels and the acceptance update
address the replay buffers by them. The shared `Mamba2Metadata` and `MambaAcceptanceBatch` carry no
replay slots. A replay slot a request acquires for
the first time is reset (`reset_replay_slots`). The provider tracks replay-slot changes independently
of the recurrent-state upload, so a moved replay page refreshes its index even when the recurrent
slot stays fixed. Release clears the request's initialization marker; suspend retains it.

A disaggregated context server declares no replay region. On Kimi K3 targets with independent replay slots, the replay
region holds the drafts' records like any other replay plane, in replay slots independent of the
recurrent-state slots, so retained recurrent snapshots carry no draft payload.

KDA keeps `enable_kv_pool_rebalance` off: its views are bound once to the recurrent-state pool.

## The FP4 MLA regions

With the FP4 MLA cache layout, `Fp4MlaCacheLayout.declare_regions()` declares the MLA
state of the local MLA layers as three token-block regions, all handed off at block boundaries:

| Region | Layers | Planes | Window |
|---|---|---|---|
| `fp4_mla_latent` | Local FP4 MLA layers | `KEY`, `KEY_BLOCK_SCALE`, and the optional `MLA_V_SCALE` and `MLA_V_PACKED` | None |
| `fp8_mla_latent` | Local FP8 fallback layers; omitted on a rank without one | `KEY` | None |
| `mla_hp_ring` | Local FP4 MLA layers | `MLA_HP_TAIL`, one BF16 ring of `fp4_mla_hp_pool_size` tokens per block | `fp4_mla_hp_pool_size` |

The MLA layers hold their region buffers on empty attention layer configs. Kimi registers
its FP4 layout as a region provider between recurrent and replay state when those are present.
The standalone `Fp4MlaKVCacheManagerV2` places its private HP ring on virtual layers.

Kimi reads hot and explicit remote weights in first-local-layer order, followed by the HP ring
and replay. It maps both lists to native lifecycle IDs after laying out the regions.
When the rank has a separate drafter group, the hot list may omit its weight for token parity
with the scarcest full-history target. With independent draft records, a hot list one entry
short combines the recurrent and replay budgets. If both omissions apply, a list two entries
short also infers the drafter. The GPU replay pool keeps its fixed slot count. A combined
remote weight is divided in proportion to the two payloads' bytes per slot. Explicit remote
weights include each distinct drafter group. Startup logging identifies the applied weights
by native ID and region or layer-group description.

The layout finds each group with `get_buffer_group_id(layer, role)`. A disaggregation transfer ID
follows the buffer's role: latent planes map to `2 * L` and the HP ring to `2 * L + 1`, where `L` is
the global model layer, wherever the ring is stored.

## Region names in events, stats and logs

Use `kvCacheLifeCycles` to map each region to its pool group.
Use `region_layout.checkpoint_regions()` to include every region that can save a request checkpoint.
The recurrent status log counts each pool group once across layer buffers and checkpoint regions.
Private replay regions do not contribute their own pool groups to these counters.

| Output | Where the region name is |
|---|---|
| Buffered KV events | `region` on each event of the region's layer group |
| `kvCacheLifeCycles` in the iteration stats | `region` on the region's life cycle. The table lists every life cycle on every iteration with its pool group, kind and window |
| `kvCacheIterationStatsByLifecycle` | `region` on the region's life cycle, in the iterations where it recorded reuse or snapshot activity |
| `kvCacheIterationStatsByPoolGroup`, `kvCacheIterationStatsByColdPoolGroup` | `regions` beside `lifeCycleIds`: the pool group's life cycles and the regions among them |
| Startup role-to-pool mapping log | `region=` on each of the region's buffers |

Pool groups are formed by reuse policy and slot sizes, so two regions with equal slot sizes can share
one, and its block counts then belong to both. `kvCacheIterationStats` and
`num_free_blocks_per_window_size` stay keyed by window: regions without a window report
`max_seq_len` there and are summed together, and request regions are absent. Streamed KV events
describe prefix blocks and carry no region.

### Reading a region's statistics

Set `enable_iter_perf_stats: true`. Read the iteration stats through `GET /metrics` or `LLM.get_stats()`.

| Question | Where to look |
|---|---|
| Which regions exist, and which pool group holds each? | `kvCacheLifeCycles`: one entry per life cycle, with `region` and `poolGroupId` |
| How full is a region? | The `kvCacheIterationStatsByPoolGroup` row whose `regions` lists it: `primaryUsedNumBlocks` of `primaryMaxNumBlocks`, each block `sum(slotSize)` bytes. A row that lists several regions is shared by them |
| Is a region reused? | The `kvCacheIterationStatsByLifecycle` row with its `region`: `iterReusedBlocks` and `iterMissedBlocks` for a token-block region, `snapshotStats` for a `REQUIRED` request region. An iteration without activity has no row, and a `PRIVATE` region never has one |

This example shows selected counters for Kimi K3 with one FP8 fallback layer and `max_seq_len` 512.

```json
{
  "kvCacheLifeCycles": {
    "0": {"lifeCycleId": 0, "poolGroupId": 0, "windowSize": null, "kind": "ssm", "region": "recurrent_state"},
    "1": {"lifeCycleId": 1, "poolGroupId": 2, "windowSize": 512, "kind": "attention", "region": "fp4_mla_latent"},
    "2": {"lifeCycleId": 2, "poolGroupId": 3, "windowSize": 512, "kind": "attention", "region": "fp8_mla_latent"},
    "3": {"lifeCycleId": 3, "poolGroupId": 1, "windowSize": 16, "kind": "attention", "region": "mla_hp_ring"}
  },
  "kvCacheIterationStatsByPoolGroup": {
    "2": {"poolGroupId": 2, "slotSize": [10240, 1280, 1024], "windowSizes": [512], "lifeCycleIds": [1],
          "regions": ["fp4_mla_latent"], "primaryMaxNumBlocks": 204, "primaryUsedNumBlocks": 0},
    "3": {"poolGroupId": 3, "slotSize": [12288], "windowSizes": [512], "lifeCycleIds": [2],
          "regions": ["fp8_mla_latent"], "primaryMaxNumBlocks": 170, "primaryUsedNumBlocks": 0}
  }
}
```

The two latents keep every block, so both report window 512 and `kvCacheIterationStats["512"]`
counts their 374 blocks together.

## Testing a region

- Compare the estimator's bytes with the allocated planes, including padding and any fixed pool.
- Check the cost of live slots and retained checkpoints separately from history that a worker reserves once.
- Check that each local layer and role has one owner after layer compaction.
- Check that a window on one region remains visible when another region on the same layer keeps full history.
- Exercise a rank that omits the region when the model supports that layout.
- Check that suspension preserves values even if the physical slot changes on resume.
- For required regions, remove one checkpoint and verify fallback to the previous common endpoint.
- For private state, reuse a prefix and verify initialization before the first read.
- Check the region name in the lifecycle report. Count a shared pool only once.

[Region layout tests](../../../../tests/unittest/_torch/pyexecutor/kv_cache/test_regions.py)
cover the declaration and native configuration.
[Native checkpoint tests](../../../../cpp/tests/unit_tests/batch_manager/kvCacheManagerV2StatsTest.cpp)
cover selective commits and restoration.
