# KV Cache Connector

The KV Cache Connector is a flexible interface in TensorRT-LLM that enables remote or external access to the Key-Value (KV) cache. It allows developers to implement custom logic for loading, saving, and managing KV cache blocks, extending the capabilities of the standard KV cache manager.

This document explains the KV Cache Connector architecture, common use cases, and provides a detailed walkthrough of the included example.

Connectors see only real requests: CUDA-graph warmup and padding dummy requests never reach a
connector callback.

## Use Cases

The KV Cache Connector is designed to support a variety of advanced serving scenarios:

1. **KV Cache Offloading**: Move KV cache blocks from GPU memory to cheaper/larger storage (CPU RAM, NVMe SSD, or network storage) when they are not immediately needed, and reload them when required.
2. **Custom Disaggregated Serving**: Separate the prefill (context processing) and decode (token generation) phases onto different instances or machines. The connector can be used to transmit the KV cache generated during prefill to the decode instances.
3. **KV Cache Sharing / P2P Transfer**: Share KV cache states between different model instances or across peer-to-peer connections.

## Architecture

The connector architecture is split into two main components:

* **Scheduler (Leader)**: Responsible for orchestration. It decides *what* needs to be loaded or saved and builds metadata instructions. Without attention DP, it runs only on the leader rank (rank 0). With attention DP, each owner rank runs its own scheduler; see [Attention data parallelism](#attention-data-parallelism).
* **Worker**: Responsible for execution. It receives metadata from the scheduler and performs the actual data transfers (loading/saving) on the KV cache tensors. It runs on all ranks.

### API Reference

To implement a custom connector, you must subclass `KvCacheConnectorScheduler` and `KvCacheConnectorWorker`.

#### 1. Scheduler (Leader) Interface (`KvCacheConnectorScheduler`)

These methods drive the connector's behavior. Without attention DP, they run
on the leader process; with attention DP, they run on each owning rank.

* **`build_connector_meta(self, scheduler_output: SchedulerOutput) -> object`**
  * **Description**: The core orchestration method. Called during the scheduling phase. It examines the current requests and decides which blocks need to be loaded from or saved to the external store.
  * **Arguments**: `scheduler_output` contains information about new requests, blocks allocated, current request states, and the cumulative `RequestData.block_hashes` chain. `block_hashes` is read directly from each KV cache block's stored hash, which the KV cache manager commits as soon as a block becomes full so the value matches the hash that KV cache events will subsequently emit for the same block. The chain only covers beam 0; the executor rejects `kv_connector_config` at startup when `max_beam_width > 1`, so connectors may assume beam-width-1 inputs.
  * **Returns**: An arbitrary metadata object (picklable) that describes the tasks for the workers. Without attention DP, this object is broadcast to all workers. With attention DP, metadata stays local to the owning rank.

* **`get_num_new_matched_tokens(self, request: LlmRequest, num_computed_tokens: int) -> tuple[int, bool]`**
  * **Description**: Queries external KV after the compute batch is selected on the legacy path. Connectors that implement the complete reservation protocol use `reserve_prefix` during admission when prefix-aware scheduling and KV cache manager V2 are enabled.
  * **Returns**: A tuple `(num_tokens, is_async)`. `num_tokens` is the number of tokens found in the external cache. `is_async` indicates if the loading will happen asynchronously (background) or requires blocking.

* **`reserve_prefix(self, request: LlmRequest, num_computed_tokens: int, reservation_id: int) -> tuple[int, bool]`**
  * **Description**: Reserves an additional contiguous prefix beginning at `num_computed_tokens` during batch construction. A positive answer protects that source range against mutation and eviction. The query must start no KV transmission or destination writes.
  * **Returns**: `(additional_tokens, is_async)`. The runtime may accept a shorter, block-aligned range and keeps at least the final prompt token for local computation. `is_async=True` parks an accepted request until all workers finish its load.
  * **Identity**: The runtime assigns a fresh `reservation_id` to each attempt. Keep reservation state by this identity, including when the same request is retried.

* **`release_prefix_reservation(self, request: LlmRequest, reservation_id: int, start: int, end: int) -> None`**
  * **Description**: Releases the named reservation's protection for the absolute half-open token interval `[start, end)`. The runtime releases rejected or clipped portions before transmission and the accepted portion after all workers report completion. Overlapping reservations must keep their own protection.
  * **Lifetime**: This callback never asks the connector to interrupt an active transfer. Client cancellation after dispatch drains the load before releasing its source and destination resources.

* **`request_finished(self, request: LlmRequest, cache_block_ids: list[int]) -> bool`**
  * **Description**: Called when a request completes generation.
  * **Returns**: A boolean indicating if an asynchronous save operation is underway. If `True`, the system waits for the operation to complete before releasing the KV cache blocks.
  * **Note**: under sliding-window attention `cache_block_ids` covers the live window, not the whole prompt. See [What a connector can persist under a sliding window](#what-a-connector-can-persist-under-a-sliding-window).

* **`update_state_after_alloc(self, request: LlmRequest, block_ids: list[int])`**
  * **Description**: a callback to update internal state after KV cache blocks have been allocated for the prefill.
  * **Note**: with chunked prefill, `block_ids` covers only the blocks allocated for the first chunk. The remaining blocks arrive as append-deltas in `RequestData.new_block_ids` on later calls to `build_connector_meta`, on the entries under `scheduler_output.cached_requests`. A connector that treats this callback as its only source of block ids will under-plan. Read both lists:

    ```python
    def build_connector_meta(self, scheduler_output):
        for req in scheduler_output.new_requests:      # the first chunk
            self._plan(req.request_id, req.new_block_ids)
        for req in scheduler_output.cached_requests:   # every later chunk
            self._plan(req.request_id, req.new_block_ids)
    ```

    Both example connectors walk `new_requests` only, so neither one demonstrates this.

* **`request_reset(self, request: LlmRequest)`**
  * **Description**: Optional, with a no-op default. The request's allocation has been released and it will run again from the start, unlike `request_finished`, which ends it. Any per-request state held in page indices now describes pages another request may own, so it must be dropped or rebuilt here.
  * **When it fires**: on `KVCacheManagerV2`, from `free_resources`, which is the path a rollback or a failed admission takes. A restart after a failed prefix load (see the worker's `reports_failed_loads` below) takes it too. Direct preemption calls `request_finished` instead, so a connector keying state by request id sees exactly one of the two.

* **`update_state_after_alloc_by_layer_group(self, request: LlmRequest, block_ids_by_layer_group: list[list[int]])`**
* **`request_finished_by_layer_group(self, request: LlmRequest, cache_block_ids_by_layer_group: list[list[int]]) -> bool`**
  * **Description**: the per-layer-group forms of the two callbacks above, indexed by layer group id. Entry `[g][i]` is the page slot of block ordinal `i` in layer group `g`.
  * **When they are called**: whenever the KV cache reports page indices per layer group. A page index is scoped to its group — one group per attention window size — so a cache with more than one group can be described no other way, and the flat `block_ids` / `cache_block_ids` are empty there. With a single layer group the flat lists carry that group's indices as well, so a connector that implements only the flat forms keeps working on those models.
  * **Which form to implement**: implement exactly one complete set.

    | Set | Models it covers |
    |---|---|
    | per-layer-group | single-layer-group models and VSWA with KVCacheManagerV2 |
    | flat | non-VSWA, non-hybrid only |

    A set is complete when both of its methods are defined. An existing flat connector needs no change on the models it already covers: with a single layer group the base per-layer-group implementation folds back to the flat call. Hybrid / linear-attention models are not enabled for the connector yet; the per-layer-group set is the shape their cache will need. See [Running under VSWA](#running-under-vswa).

* **`supports_speculative_prefill: bool`** (class attribute)
  * **Description**: Optional, `False` by default. Declares a scheduler whose offers and saves stay valid for a one-model draft's prompt lookahead. See [Speculative decoding on a disaggregated context server](#speculative-decoding-on-a-disaggregated-context-server).

* **`supports_admission_query: bool`** (class attribute)
  * **Description**: Optional, `False` by default; only an explicit `True` counts. The runtime reads it from the class, so every rank agrees. Declares that the scheduler may call `get_num_new_matched_tokens` while it admits the request; see [Admission-time queries](#admission-time-queries).

##### Running under VSWA

KVCacheManagerV2 supports multiple layer groups with a connector implementing the grouped APIs below. KVCacheManagerV1 registers a single primary pool and cannot describe VSWA to a connector. Single-window SWA remains allowed with either manager.

With V2, a connector that transfers KV rejects requests carrying `KvCacheRetentionConfig` when the cache has multiple layer groups: `RequestData.priorities` is a single list and cannot describe priorities per group. This is a request validation error; the service can start and process requests without an explicit retention config. Capacity-only connectors are exempt from this restriction because they do not transfer KV or emit this priority metadata. Native V2 retention without a connector remains supported across layer groups.

Under variable sliding-window attention the KV cache allocates one pool per attention window size, and a page index only means something inside its own layer group. A single tensor and a single flat block list cannot describe that, so three methods have to be implemented together:

| Method | Replaces |
|---|---|
| `KvCacheConnectorWorker.register_kv_cache_layout` | `register_kv_caches` |
| `KvCacheConnectorScheduler.update_state_after_alloc_by_layer_group` | `update_state_after_alloc` |
| `KvCacheConnectorScheduler.request_finished_by_layer_group` | `request_finished` |

Implementing the per-layer-group form of a pair is enough — the flat method it replaces does not also have to be defined.

The executor checks that both per-layer-group scheduler callbacks are implemented during bring-up for a multi-group cache. The worker then receives the layout through `register_kv_cache_layout`; its default implementation rejects multiple groups if only flat registration is implemented.

`examples/llm-api/llm_kv_cache_connector_vswa.py` is a worked connector for this case. A VSWA connector has to do five things:

1. **Address pages per group.** `layout.groups[g].regions[r]` gives the byte ranges; `region.slot_tensor(i)` is page slot `i` *of that group*. `layout.group_of_layer(layer_id)` maps a model layer back to its group, which is what the per-layer `wait_for_layer_load` / `save_kv_layer` hooks need.
2. **Read the per-group block lists.** `RequestData.new_block_ids_by_layer_group[g]` carries the page slots; the flat `new_block_ids` is empty.
3. **Carry the layer group in the cache key, and in every transfer target.** This one is a correctness requirement, not a convenience. The same token range exists in *every* layer group holding **different** KV, so a key derived from the token sequence alone collides across groups and one group's bytes will overwrite another's — then be loaded back into the wrong group. Mix `layer_group_id` (or the window size, or the layer set) into the identifier, and carry `(layer_group_id, page_slot)` rather than `page_slot` alone as the transfer target.
4. **Filter out-of-window blocks through `valid_page_slots`**, and size the store for the window rather than the prompt. See below.
5. **Serve a block only when every group holds it.** A full-attention group keeps the whole prompt while a sliding group keeps only its window, so the prefix that can be served back is bounded by the smallest window. Stop the lookup at the first block ordinal any group misses.

##### `KvCacheLayout` reference

```python
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import KvCacheLayout
```

The type is passed to `register_kv_cache_layout`; importing it is only needed for a type annotation.

A layout describes the byte ranges that repeat once per page slot. It describes ranges rather than
implying them, which is what lets one type cover MLA (a pool simply has no `value` buffer), block
scales, sliding-window attention and hybrid models without any of them being a special case.

| Attribute | Meaning |
|---|---|
| `layout.tokens_per_block` | Tokens covered by one page. |
| `layout.dtype` | Element type of the KV data, for a typed view over a region. |
| `layout.groups` | The layer groups, as `KvCacheLayerGroupLayout`. |
| `layout.group(layer_group_id)` | One group by id. Raises `KeyError` if absent. |
| `layout.group_of_layer(layer_id)` | The group owning a model layer — what the per-layer hooks route on. |
| `layout.page_codec` | The cache manager's `KvCachePageCodec` when compression provides a named cold-page format and the manager runs no local cold tier, else `None`. Callers serialize calls, pass created CUDA streams only, include `page_codec.encoding(group_id)` in pool keys, and call `close()` before the manager shuts down. `close()` does not wait for enqueued work, so drain every stream passed to the codec before the manager releases its pools. |
| `layout.as_single_pool_tensor()` | The `[num_blocks, num_layers, kv_factor, block_size]` view a single-pool cache hands `register_kv_caches`, or `None` when the cache cannot be described that way. This is what the default `register_kv_cache_layout` calls. |

Each `KvCacheLayerGroupLayout`:

| Attribute | Meaning |
|---|---|
| `group.layer_group_id` | The index page slots are scoped to. Dense, starting at 0. |
| `group.window_size` | Attention window for the group, or `None` for full attention. |
| `group.layer_ids` | Global model layer indices in the group — the same index space `wait_for_layer_load` and `save_kv_layer` receive. |
| `group.regions` | The `KvCacheRegion`s making up one page of this group. |
| `group.bytes_per_page` | Total bytes the group occupies for one page slot. |

Each `KvCacheRegion` is a contiguous byte range that repeats once per page slot:

| Attribute | Meaning |
|---|---|
| `region.base` | Device address of page slot 0. |
| `region.size` | Bytes the region covers within one slot. |
| `region.stride` | Distance between consecutive slots. |
| `region.num_slots` | Number of page slots. |
| `region.buffers` | The `(layer_id, role, expansion)` tuples the region covers, in memory order. `role` is the cache manager's own name, e.g. `"key"` / `"value"`. |
| `region.address_of(slot)` | `base + stride * slot`. Raises `IndexError` outside `[0, num_slots)`. |
| `region.as_tensor(dtype=torch.uint8)` | A strided `[num_slots, size // itemsize]` view; row `i` is page slot `i`. Accepts any subscript, including `-1`. |
| `region.slot_tensor(slot_id, dtype=torch.uint8)` | The bytes of one page slot, raising `IndexError` outside `[0, num_slots)`. The guarded form of `as_tensor(dtype)[slot_id]`. |

`size` is not necessarily `stride`: a region covers one run of adjacent buffers within a slot, and a
slot may hold several runs. For a model with uniform layer shapes the buffers coalesce into a single
region spanning the whole slot, which is the whole-page transfer. A group with more than one region
must be addressed region by region.

The addresses are device addresses, and they stay valid because every cache tier below GPU is
rejected at bring-up while a connector is attached. See [KV cache tiers](#kv-cache-tiers-are-gpu-only-under-a-connector).

##### KV cache tiers are GPU-only under a connector

A connector registers device addresses and holds them across iterations. Evicting a page to another
tier reassigns its GPU slot underneath the connector, so with a connector attached:

* Setting `KvCacheConfig.host_cache_size` or `KvCacheConfig.disk_cache_size` above zero **fails at
  bring-up**, with a message naming both settings.
* Leaving `host_cache_size` unset **drops the host tier** rather than failing, with a log line. That
  tier is provisioned automatically only to give the `MAX_UTILIZATION` scheduler somewhere to spill
  to via suspend/resume, which a connector run does not use.
* `enable_kv_pool_rebalance` is **ignored** — startup and inference continue, and the rebalance
  simply never runs. Rebalance suspends every active request and runs a defragmenting migration that
  reassigns the same page slots a tier eviction would.

The practical consequence is that a KV-exhausted connector deployment has no secondary tier to
fall back on. The remedies are `kv_cache_config.max_tokens`,
`kv_cache_config.free_gpu_memory_fraction`, or lowering `max_num_tokens` to hand memory back to the
KV pool; the scheduler's exhaustion error says so directly when a connector is attached.

##### Block reuse alongside the connector

* Specify `KvCacheConfig.enable_block_reuse=True` alongside a connector. Without it the connector's
  prefix is never honoured: either the combination is rejected at start-up, or the lookup, the reads
  and the device copies are performed and discarded, at no correctness cost but at full latency
  cost.
* The start-up check reads the value the cache resolved, not the one you passed: some quantization
  algorithms, some SM versions and hybrid linear models turn block reuse off on their own, so this
  error can appear without the flag being set anywhere in your configuration.

##### A page slot must not be reassigned underneath the connector

The connector holds page indices across iterations, and `RequestData` reports only the pages appended
since the last call. Anything that hands a slot the connector already knows about to a different
request therefore requires resetting the connector state before replay. The runtime applies the
following configuration limits at bring-up.

| Configuration | Mechanism |
|---|---|
| Speculative decoding, outside the [speculative-prefill-only mode](#speculative-decoding-on-a-disaggregated-context-server) | Rejected draft tokens shrink a request's page list, and the freed slot goes to whichever request allocates next. The connector is never told the tail block moved. |
| A capacity scheduler policy other than `GUARANTEED_NO_EVICT` with KV cache manager V1 | V1 does not reset the connector block delta when a request is destroyed and replayed. V2 resets that state and permits replay; an active connector load retains its allocation until completion. |
| A host or disk cache tier | Tier eviction reassigns the GPU slot. See [KV cache tiers are GPU-only under a connector](#kv-cache-tiers-are-gpu-only-under-a-connector). |

The exact set the runtime refuses depends on your cache configuration; the bring-up error is
authoritative. Outside the speculative-prefill-only mode below, speculative decoding is unsupported
with a connector wherever it is not refused — the same page-list shrink happens there.

##### Speculative decoding on a disaggregated context server

A context-only request never rejects a draft token, so on a disaggregated context server its page
list only grows. There, one-model speculative decoding may run next to a connector
(speculative-prefill-only mode) when all of the following hold:

* The KV cache manager is `KVCacheManagerV2`, and `cache_transceiver_config.backend` is set.
* Speculative decoding is one-model MTP or EAGLE3, and the draft layers share the target KV cache.
* The connector's scheduler and worker both declare `supports_speculative_prefill = True`.

By declaring it, a connector promises that:

* An offer covers the prompt tokens past each block that produced its draft KV. Matching block keys
  alone do not prove this; a backend that cannot tell must decline the offer.
* It saves only blocks the current pass has computed. One-model speculation allocates slots past
  each context chunk before they are computed.
* Loads and saves cover every layer group, including the draft layers. Per-layer hooks run only
  on `DecoderLayer` modules and may run several times per layer in one forward, once per draft step.

The runtime applies the native lookahead backoff to every offer and recomputes the tail, unless
the worker declares `drops_reuse_match_backoff`. Dropping it can lower draft acceptance: strict
acceptance preserves greedy output, but relaxed acceptance and seeded sampling can produce
different text. A request
that is not context-only gets an error response at admission. A generation server should use a
`capacity_only` role; a KV-moving one is rejected at startup when `TRTLLM_DISAGG_ROLE=generation`.
With [attention data parallelism](#attention-data-parallelism), both classes must also declare
`supports_attention_dp`.

The [`mooncake-store`](#mooncake-store) connector declares the mode; see
[its notes](#attention-data-parallelism-and-speculative-prefill).

##### `RequestData` fields that may not be populated

Two `RequestData` fields can be reported empty depending on the cache configuration. A connector must tolerate both.

| Field | When empty | Consequence |
|---|---|---|
| `block_hashes` | `[]` | No block-hash accessor exists on this path. Nothing in the runtime reads the field, and neither example connector uses it — both hash the token sequence themselves. A connector that keys its external store on `block_hashes` gets no key and therefore no hits and no saves; it does not mis-address a transfer. |
| `priorities` | `None` when the request has no explicit `KvCacheRetentionConfig` | Priority metadata is omitted; this does not imply that reused pages have default priority. For a single-group V2 cache, requests with an explicit retention config report native page priorities aligned with `new_block_ids`. Multi-group retention requests are rejected as described above. |

The missing V2 block hashes remain a gap. Omitting priority metadata for requests without an explicit retention config is intentional.

##### Blocks with no page

A block that has no page in a layer group is reported as `-1` (`BAD_PAGE_INDEX`) **in place**, not dropped from the list. This keeps each entry aligned with its block ordinal, so entry `i` always describes tokens `[i * tokens_per_block, (i+1) * tokens_per_block)` and an append-delta over successive calls stays valid.

That alignment is also why the list is not safe to index with directly: `-1` is a valid Python and PyTorch subscript, so it resolves to the *last* page slot of the pool rather than raising — a transfer against another request's KV. Two API points keep a page index from reaching device memory unchecked.

| | |
|---|---|
| `valid_page_slots(page_indices)` | Yields `(block_ordinal, page_slot)` for the entries that address a page. The ordinal is preserved, so the token range a page covers is still recoverable. |
| `region.slot_tensor(slot_id)` | The bytes of one page slot, raising `IndexError` on a slot outside `[0, num_slots)`. |

Build transfer targets with `valid_page_slots` and address them with `slot_tensor`. This covers `block_ids`, `cache_block_ids`, `RequestData.new_block_ids`, and both `*_by_layer_group` forms.

```python
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_layout import valid_page_slots

for ordinal, slot in valid_page_slots(cache_block_ids):
    tokens = all_tokens[ordinal * tokens_per_block:(ordinal + 1) * tokens_per_block]
    store.put(self._key(tokens), region.slot_tensor(slot))
```

Alignment is not the same as stability. Under a sliding window an entry that was reported with a page reads back as `-1` once the window passes its block, and the delta — which carries only the ordinals appended since the last call — does not restate it. Save a block when its tokens complete rather than deferring: a completed block is far inside the window for any usable window size, whereas a deferred save can reach a slot the cache has already reclaimed.

##### What a connector can persist under a sliding window

Under sliding-window attention, a connector can persist **at most `window_size` tokens per sequence**, not `prompt_len`.

The KV cache manager reclaims a block's page once the window has moved past it, so by the time `request_finished` runs there is no readable KV for anything older than the last `window_size` tokens. Those ordinals report no page (see [Blocks with no page](#blocks-with-no-page)), and the page slots offered to save from cover the live window only. A prefix-caching connector on such a model therefore caches a tail rather than a prefix, and the prefix it can serve back on a later request is bounded the same way.

This is a property of the cache, not of the connector: the blocks are gone whether or not a connector is attached. The same bound applies to the KV cache transceiver, which drops the same range before sending.

##### Serving a prefix

A connector that implements only the flat callbacks and `register_kv_caches` runs unchanged on any model with a single *non-sliding* attention window. Where the cache describes itself as pools rather than one tensor it calls `register_kv_cache_layout` instead — but that method's default reconstructs the single-pool tensor, in the same `[num_blocks, num_layers, kv_factor, block_size]` shape and KV dtype, and forwards it to `register_kv_caches`. The same applies to the two block-id callbacks: their per-layer-group forms default to the flat ones when there is a single layer group.

Variable sliding-window attention is the case where that stops working, because the cache then allocates one pool per window size and a page index is scoped to a layer group. See [Running under VSWA](#running-under-vswa).

A model whose layers all share one sliding window stays a single layer group, so the flat callbacks still apply and such a connector is not refused. What differs is that the callbacks cover the **live window only**. Blocks the window has passed report `-1` (`BAD_PAGE_INDEX`) in place — the list stays aligned to block ordinals, so entry `i` still describes tokens `[i * tokens_per_block, (i+1) * tokens_per_block)`, but the up-front blocks carry no page and are not available to load into or save from. Filter with `valid_page_slots`, described in [Blocks with no page](#blocks-with-no-page); without it a `-1` resolves to the last page slot of the pool. A warning naming the window size is logged at start-up when a flat-only connector is attached to such a model.

##### Reserving a prefix during admission

For connector implementers, scheduler participation requires three optional methods together:
`reserve_prefix` and `release_prefix_reservation` on the scheduler, and
`get_finished_prefix_loads` on the worker. Bring-up rejects a partial implementation. KV cache
manager V2 enables this protocol when `SchedulerConfig.enable_prefix_aware_scheduling=True`.
Connectors using the existing methods retain the final-batch query path.

The scheduler charges compute tokens after the local and reserved external prefix. The complete
prefix still needs destination KV pages, so a token-budget hit can remain limited by KV capacity.
After the final admission checks, `SchedulerOutput.prefix_loads` authorizes the exact loads:

| `PrefixLoad` field | Meaning |
|---|---|
| `reservation_id` | The identity supplied to `reserve_prefix`, also returned on completion. |
| `request_id` | The request owning the allocation. |
| `start`, `end` | Absolute half-open token interval to load. |
| `is_async` | Whether the request waits outside the compute batch. |
| `block_ids_by_layer_group` | Complete destination page lists, indexed by group and block ordinal. Filter entries through `valid_page_slots`. |
| `tokens`, `cache_salt` | Request tokens and cache-key isolation salt. |

Build transfers from this collection. A confirmed async load appears here even when it is absent
from `new_requests` and `cached_requests`, and even when the compute batch is empty. Those two
lists continue to describe computation and its token/block deltas. The reservation itself supplies
no permission to write destination memory.

| Event | Connector and runtime behavior |
|---|---|
| Candidate queried | Connector protects the promised source; no transmission starts. |
| Candidate rejected or offer shortened | Runtime releases the unused source interval. A later attempt gets a new reservation identity. |
| Accepted load dispatched | Connector starts only the confirmed interval; runtime retains its destination allocation. |
| Client cancels during transmission | Runtime keeps the allocation while the connector completes the load. |
| Every worker completes | Runtime releases the source reservation, resumes a live request, or finalizes a cancelled request and frees its allocation. |

Each worker reports completion after its destination writes and source reads finish. Reports are
sent to the leader without a collective. Once every worker has reported, an ordered control item
retires the load on all ranks before scheduling. This releases the source reservation and allows
an async request to rejoin the compute batch, or a cancelled request to release its allocation.
The runtime continues polling when no forward pass is scheduled. A transfer that never completes
retains its resources; elapsed time alone cannot make pages safe to reuse.

For a load admitted with computation, `wait_for_layer_load` establishes the dependency on that
worker's transfer stream. Inference does not wait for the retirement control item.

##### Legacy final-batch queries

On this path, the runtime calls `get_num_new_matched_tokens` at most once per KV allocation, after
batch selection. Its offer can reduce computation for that request, but does not free token budget
for another request in the same iteration. [Admission-time queries](#admission-time-queries) ask
while the scheduler admits the request, and can ask again for the same allocation. They free token
budget only for a chunk that the scheduler admits without a token charge (`max_uncharged_parks`).
With chunked prefill, allocation growth can limit the served prefix; `RequestData.computed_position`
reflects the load interval that the runtime honors.

Destroying an allocation clears its connector state, so replay queries again. Specify
`enable_block_reuse=True` alongside the connector; see
[Block reuse alongside the connector](#block-reuse-alongside-the-connector).
Restarting a request whose prefix load failed (`reports_failed_loads`) is available only on
this path.

**Deployment note.** Under a connector, a workload that was token-bound becomes KV-bound: the connector removes forward-pass tokens but its prefix still occupies GPU pages. Lowering `max_num_tokens` to hand memory back to the KV pool is usually the right adjustment, the opposite of the guidance for a connector-free deployment.

##### Admission-time queries

The KV cache manager V2 scheduler can ask a connector without source reservations while it admits
a first context chunk. On the [final-batch path](#legacy-final-batch-queries), the runtime asks
later, after the batch is final. Such a connector's scheduler declares
`supports_admission_query = True`, which promises:

- `get_num_new_matched_tokens` has no effect beyond its answer until `update_state_after_alloc`;
- asking again for the same allocation replaces the earlier answer;
- the runtime may call `request_reset` and then query again, with no `update_state_after_alloc` in
  between.

A connector that starts a transfer inside `get_num_new_matched_tokens` must not declare it. The
[`mooncake-store`](#asynchronous-loads) connector declares it.

After an admission-time query, the runtime can still drop the request before `prepare_resources`.
The causes are:

- the disaggregated benchmark gate;
- batch waiting for generation requests;
- the total-KV cap;
- the multimodal scheduler wrapper;
- a batch that the executor cannot queue.

After a drop, the scheduler asks again each time it admits the request. Batch waiting and the
total-KV cap can hold a first chunk for several iterations, with one query in each.

Enable it per server with `kv_connector_config.admission_query`:

```yaml
kv_connector_config:
  connector: <name>
  admission_query:
    max_uncharged_parks: 2     # default 0; needs a connector that loads asynchronously
disable_overlap_scheduler: true
enable_chunked_prefill: true
```

The scheduler asks about each scheduled first chunk after it sizes the chunk and allocates its
pages. `prepare_resources` then uses that answer and does not ask again. An offer that reaches past
the chunk moves the chunk window, so the scheduler immediately books the pages that the offer needs.
When the KV cache cannot cover them, the scheduler still admits the request in that iteration. If
`prepare_resources` cannot grow them either, it caps the offer to the whole blocks that the chunk's
pages hold. Booking serves the whole offer. Under `MAX_UTILIZATION`, a later chunk in the same
iteration can then find fewer pages and preempt a started request.

With `max_uncharged_parks > 0`, the scheduler admits up to that many first chunks per iteration
without a charge to `max_num_tokens`. Each such chunk has at least two blocks, and the connector
loads its prefix asynchronously. The executor parks these chunks before the forward pass. They still
take a batch slot and keep their pages. Batch waiting and the total-KV cap skip these parked chunks,
so a park never ends a batch-waiting hold or displaces a charged chunk. Because the scheduler does
not charge their tokens, `max_num_tokens` does not limit how many of them it admits. The scheduler
still sizes each chunk within the token budget that remains when it reaches the chunk, and admits
none once no budget remains. `max_uncharged_parks` limits the batch slots, KV pages and store reads
that they use in each iteration. It has an effect only with a connector that loads asynchronously,
for example `mooncake-store` with `async_load: true`. If the scheduler admits a request without a
charge and the request does not park, the executor stops with a connector failure. You must then
restart the process.

| Setting | Effect |
|---|---|
| unset | Final-batch queries only. |
| `admission_query: {}` | Admission-time queries and page booking. |
| `admission_query: {max_uncharged_parks: N}` | Also admits up to `N` parking chunks per iteration without a token charge. |

Comparing the first two measures admission-time queries with page booking, and the last two isolate
the token charge.

Admission-time queries require KV cache manager V2 and `disable_overlap_scheduler=True`, which the
server checks at startup. They also need context chunking: `enable_chunked_prefill: true`, or the
chunking that `kv_cache_config.block_reuse_config.enable_branch_snapshot` forces on a model with
SWA layers. Without chunking they have no effect. The executor ignores them and logs a warning in
these cases:

- under attention data parallelism;
- for a capacity-only connector role;
- for a connector that reserves its prefix during admission;
- for a connector scheduler that does not declare `supports_admission_query`.

Under `enable_swa_scratch_reuse`, or when a layer group has a sliding window, the scheduler does not
book the pages of a shifting offer at admission. `prepare_resources` grows them, as on the
final-batch path. The booked pages cover the offer as `prepare_resources` trims it (the reuse-match
backoff of a one-model draft, for example), not the raw answer.

Local in-progress prefix sharing has priority. The scheduler does not ask the connector about a
request that waits for another local request to compute a shared prefix (`PrefixWaitPlanner`). It
asks after the wait ends. The planner limits the wait.

##### Completion headroom on disaggregated servers

A disaggregated server with KV cache manager V2 can reserve logical GPU-page headroom for each
admitted request to finish; it does not allocate those pages early. The reservation is opt-in: a
server qualifies only when no tier sits below GPU and either its connector's worker declares
[`requires_completion_reservation`](#2-worker-interface-kvcacheconnectorworker) or its
`kv_cache_config.enable_disagg_completion_reservation` (prototype, `False` by default) is set. A
connector that transfers KV leaves no such tier, because the host tier is dropped automatically and
the others are refused at bring-up (see
[KV cache tiers](#kv-cache-tiers-are-gpu-only-under-a-connector)), so its declaration is enough. A
server with neither keeps its existing admission, `host_cache_size=0` included, whether it has no
connector, a capacity-only one, or one that does not declare it. The Mooncake store connector
declares it. The reservation covers
full-attention models only, without beam search or pipeline
parallelism. Recurrent layers and attention windows smaller than the maximum sequence
length, including mixed-precision tail windows, disable this policy.
Separate one-model V2 draft KV pools on GPU-only disaggregated generation workers reserve
per-layer-group draft completion headroom automatically for generation-init admissions
(including windowed and mixed draft layouts) so admitted requests can grow on decode.
Disaggregated V2 draft pools reject requests whose required mirror exceeds idle GPU draft capacity
(excluding the one-forward attention-DP padding dummy, and yielding pre-schedule attention-DP
padding on PP=1 while a draft completion waiter retries admission). On optional conditional-routing
setups that run local prefill on a disaggregated generation worker, context chunk growth on the
separate draft pool does not deduct pages reserved for concurrent generation-init requests.

A disaggregated generation server without a connector opts in through the configuration. Without a
connector the host tier is provisioned automatically, so set `host_cache_size: 0` and configure no
disk tier. Explicit host/disk tiers and an explicit V1 selection are rejected at configuration
validation. Model-dependent incompatibilities produce a warning identifying the failed condition.
Every admitted request on an eligible server is bounded, including local full requests routed
there by conditional disaggregation.

```yaml
kv_cache_config:
  host_cache_size: 0
  enable_disagg_completion_reservation: true
```

- **Decode.** Disaggregated generation admission reserves pages through each request's output
  limit, including speculative padding, and never less than its first decode step needs. The
  last sampled token is never written to the cache, so it is not charged, except where
  speculation under the overlap scheduler, or pipeline parallelism, can schedule a step past it. A
  beam-one request limited to one new token is the exception where the server closes it out on
  the transferred first token (a cache transceiver and no connector that moves KV): it reserves
  only its prompt and speculative padding. Incoming transfers may overlap decoding, but cannot
  consume the pages reserved for admitted requests to finish.
- **Context admission.** Context-only requests reserve their remaining prompt, plus one decode
  step when they allow more than one new token and the overlap scheduler or pipeline parallelism
  can schedule it before their KV is handed off; other requests also reserve decode growth, with
  or without a connector. Before allocating the first chunk,
  the scheduler reserves the request's completion headroom; chunk
  allocation stays incremental. A new request waits for headroom instead of preempting an
  admitted one, so other requests' small chunks cannot consume the pages needed to restore its
  matching prefix after the final-batch query.

A reservation is released when the request finishes or is cancelled, when an unconsumed first
chunk returns to the queue, when a generation-init admission is reverted before its transfer, and
on shutdown. The check counts free and evictable GPU pages, so droppable reusable pages do not
block admission. Conservative padding and copy-on-write bounds are capped at idle pool capacity
after subtracting live CUDA-graph padding allocations, including dummies created or resized
after warmup. Requests whose completion cannot fit that capacity fail admission individually
without consuming the executor error budget. A cancelled incoming transfer returns its unused
headroom at once; the pages it already holds stay reserved until the transfer is safely retired. Once a bounded
request waits for capacity, later newcomers wait behind it while admitted decoding and chunked
prefill continue. Cancellation releases this fairness gate.
This GPU admission budget is separate from any store capacity behind the connector.

#### 2. Worker Interface (`KvCacheConnectorWorker`)

These methods run on all workers (GPU processes) and interact with the actual GPU data.

* **`register_kv_caches(self, kv_cache_tensor: torch.Tensor)`**
  * **Description**: Called at initialization. Provides the worker with the GPU KV cache tensors.
  * **Arguments**: `kv_cache_tensor` is the underlying storage tensor for the KV cache, shaped `[num_blocks, num_layers, kv_factor, block_size]`. Row `block_id` is that block's KV for every layer. Dimension 1 is indexed by model layer in ascending order, so the `layer_idx` passed to `wait_for_layer_load` and `save_kv_layer` indexes it directly — no mapping is supplied, and none is needed.

* **`register_kv_cache_layout(self, layout: KvCacheLayout)`**
  * **Description**: Called at initialization *instead of* `register_kv_caches` when the cache describes itself as pools rather than one tensor. `KvCacheLayout` gives byte ranges per layer group: `layout.groups[g].regions[r]`, where the data for page slot `i` is at `region.base + region.stride * i` for `region.size` bytes, or `region.slot_tensor(i, dtype)`. Full attribute reference: [`KvCacheLayout` reference](#kvcachelayout-reference).
  * **Default**: reconstructs the single-pool tensor and forwards it to `register_kv_caches`, so a connector that does not override this needs no changes for any single-window model. It raises when the cache cannot be described as one tensor — several layer groups (VSWA), or several regions (block scales, layers of differing size).

* **`start_load_kv(self, stream: torch.cuda.Stream)`**
  * **Description**: Initiates the loading of KV blocks from the external source into the GPU memory.
  * **Arguments**: `stream` is the CUDA stream where the forward pass is executed in.

* **`wait_for_layer_load(self, layer_idx: int, stream: torch.cuda.Stream)`**
  * **Description**: A synchronization point. Ensures that the KV cache for a specific layer is fully loaded before the model attempts to perform the forward pass on that layer.

* **`save_kv_layer(self, layer_idx: int, stream: torch.cuda.Stream)`**
  * **Description**: Triggers the saving of a specific layer's KV cache.

* **`wait_for_save(self, stream: torch.cuda.Stream)`**
  * **Description**: A synchronization point to ensure all save operations are enqueued or completed.

* **`get_finished(self, finished_gen_req_ids, started_loading_req_ids) -> tuple[list[int], list[int]]`**
  * **Description**: Polled by the runtime to check the status of asynchronous operations.
  * **Returns**: Two lists of request IDs: those that have finished saving, and those that have finished loading.

* **`get_finished_prefix_loads(self) -> list[int]`**
  * **Description**: Reports locally completed reservation identities for loads dispatched through `SchedulerOutput.prefix_loads`, including synchronous loads. Completion means this worker has finished all reads and writes and established the required CUDA stream visibility. This method must not wait for other workers. The runtime collects reports asynchronously and distributes retirement decisions before scheduling; parked async requests resume and shared resources are released only after every worker has reported.
  * **Compatibility**: Legacy request-ID load and save completions continue through `get_finished`.

* **`reports_failed_loads: bool`** (class attribute)
  * **Description**: Optional, `False` by default. Declares a worker that reports prefix loads that come up short instead of raising. The runtime drops those requests' saves, frees their allocations and recomputes them; other requests continue. Requires the three methods below, `KVCacheManagerV2` and [legacy final-batch queries](#legacy-final-batch-queries). Single-rank and attention-DP only: a tensor-parallel worker must still raise. A restarted request has `py_connector_load_failed` set, and its later offers are ignored; a second failure fails it.

* **`take_failed_load_requests(self) -> set[int]`**
  * **Description**: Polled after every `start_load_kv`. Returns and forgets the IDs of context requests in that call whose load came up short.

* **`take_failed_async_load_requests(self) -> set[int]`**
  * **Description**: Polled after every `get_finished`. Returns and forgets the IDs of parked requests that this `get_finished` reported finished loading but whose load came up short. A later report is too late and fails the executor.
  * **Contract for both**: writes into a reported request's pages must be complete or abandoned, since the pages are freed at once. Any other ID fails the executor.

* **`drop_bound_saves(self, request_ids) -> None`**
  * **Description**: Removes these requests' saves from the current pass, so a restarted request does not publish pages it never computed. Called before `wait_for_save`; must be idempotent and accept IDs with nothing bound.

* **`shutdown(self)`**
  * **Description**: Optional, with a no-op default. Releases whatever the worker holds — store handles, registered buffers, background threads. Called once, after the executor's worker thread has joined, so no transfer can start afterwards; implementations must be idempotent. Without it a worker's resources live as long as the process, so engines built back to back in one session accumulate them.

* **`capacity_only(self) -> bool`** (property)
  * **Description**: Optional, `False` by default. Declares a worker that contributes resources to an external store but transfers no KV of its own — for example a rank that lends host memory to a shared pool other engines read and write. Must be the same on every rank. Such a worker is never asked for a lookup, a save, a prefix reservation, or a completion, and the runtime keeps its own connector bookkeeping — page-index gathers, scheduler output, the per-layer hooks — off the forward path entirely.

* **`supports_speculative_prefill: bool`** (class attribute)
  * **Description**: Optional, `False` by default. Declares a worker whose loads and saves cover the one-model draft layers. See [Speculative decoding on a disaggregated context server](#speculative-decoding-on-a-disaggregated-context-server).

* **`requires_block_aligned_reuse: bool`** (class attribute)
  * **Description**: Optional, `False` by default; may be set per instance. Declares a connector that serves whole blocks from the local prefix match. `KVCacheManagerV2` then aligns every local match down to a block boundary, which a draft's lookahead backoff or a sliding window can otherwise leave mid-block, and disables partial reuse.

* **`drops_reuse_match_backoff: bool`** (class attribute)
  * **Description**: Optional, `False` by default; only an explicit `True` counts. Declares a connector that prefers whole local matches to backed-off ones: the target `KVCacheManagerV2` drops the one-model draft's reuse backoff, so a local match of whole blocks is used whole and needs no alignment. The draft KV at the tail of a reused block may then belong to a different next token, which can lower draft acceptance. Strict acceptance preserves greedy output, but relaxed acceptance and seeded sampling can produce different text. A draft pool never drops its own backoff.

* **`requires_completion_reservation: bool`** (class attribute)
  * **Description**: Optional, `False` by default; only an explicit `True` counts. Turns on the completion reservation of a disaggregated server with no tier below GPU (see [Completion headroom on disaggregated servers](#completion-headroom-on-disaggregated-servers)): `KVCacheManagerV2` then admits a decode or a connector first chunk only while the pages every admitted request needs to finish still fit. Declare it when the connector restores a prefix only after the final batch is chosen, so other requests' chunks must not take the pages that restore needs. Read from the worker, which every rank holds, once when the cache manager is built after the connector, so a worker may set it per instance in `__init__`. Must be the same on every rank. A `capacity_only` worker's declaration is ignored.

* **`shares_prefixes_across_ranks(self) -> bool`** (property)
  * **Description**: Optional, `False` by default; only an explicit `True` counts. Declares that every attention-DP rank can load the prompts that this server computes. The worker saves them to storage that every rank shares, except for requests that it skips. It saves a prompt when the forward pass computes it, not when a cache tier below GPU drops it. Every rank loads prefixes from that storage, and a prefix stays there after one rank loads it. Routing by uncached prefill requires it (see [Attention data parallelism](#attention-data-parallelism)). That routing charges a request only its growth over an earlier request of the same conversation. It therefore undercharges the follow-ups of requests that the worker skips, and requests that the pool does not serve. Must be the same on every rank. The runtime ignores the declaration of a `capacity_only` worker.

* **`wants_private_loop_stream: bool`** (class attribute)
  * **Description**: Optional, `False` by default; may be set per instance in `__init__`. Asks the executor to run its loop on a private CUDA stream instead of the legacy default stream. Declare it when the connector's transfer engine host-waits on its own thread's per-thread default stream, which the legacy default stream would order behind every forward (the Mooncake store sets it under EGM). Must be the same on every rank.

Only an explicit `True` counts for these declarations, and a `capacity_only` worker's are ignored.
Under tensor parallelism, startup rejects ranks that disagree on `capacity_only`,
`requires_block_aligned_reuse`, `drops_reuse_match_backoff`, `requires_completion_reservation`,
`reports_failed_loads` or `wants_private_loop_stream`; attention-DP owners are not checked against
each other. If both reuse
declarations are true, `drops_reuse_match_backoff` takes precedence: whole local blocks need no
additional alignment. The block-aligned declaration still disables partial reuse.

## Attention data parallelism

Set `enable_attention_dp=True` and
`kv_cache_config.use_kv_cache_manager_v2=True` with a connector whose **scheduler and worker
classes both declare `supports_attention_dp = True`**. Existing connectors that
have not opted in are rejected before construction. No extra scheduler adapter
configuration is required: the executor creates a scheduler and worker on each
ADP rank, including rank 0.

Each adapter owns its request lookup, allocation feedback and worker metadata.
Connector callbacks and completion polling do not perform collectives between
ADP owners. The current ADP mapping has one attention worker per owner (model TP
ranks still cooperate for the non-attention computation). TP without ADP keeps
the rank-0 scheduler and waits for all attention shards to finish a transfer.

Adapters can use **one shared logical storage pool**. They must use distinct
worker endpoints and owner-scoped request/transfer IDs, while using common,
representation-compatible content keys for reusable KV. A local block ID is a
page slot scoped to the registered local layer group, not a global address.
Do not partition the content namespace by ADP rank: distinguish model revision,
KV layout/dtype, block size, complete preceding prefix and cache salt instead.
Pool capacity and placement remain the backend's responsibility; enabling ADP
does not turn unused peer HBM into directly usable local attention memory.

The capability flag commits an implementation to these requirements:

* Scheduler constructors and callbacks work on nonzero ranks and never require
  all ADP owners to issue the same requests or call sequence.
* Workers consume only local metadata. Dummy requests do not appear in storage
  lookup, allocation feedback, metadata or request-finished callbacks. Empty
  metadata is valid, including during a dummy-only forward.
* Recovery can bind metadata and call `start_load_kv` multiple times in one
  iteration. Each call starts only newly bound work; prior transfers keep their
  identity and must not be launched again.
* Completion polling (`get_finished` and `get_finished_prefix_loads`) must be
  cheap and nonblocking: every owner is polled in recovery, as often as every
  millisecond, including owners with a ready compute batch.
* `get_finished` reports only IDs previously provided to that worker and only
  after all transfers touching the corresponding local blocks have completed.
  Cancellation is deferred until those DMA users drain; the generic API does
  not provide a transport abort operation.
* Prefix reservations and their completion IDs are owner-local. The runtime
  applies `get_finished_prefix_loads` locally, without a rank-zero broadcast,
  and includes accepted loads in cancellation, deadline and idle accounting.
* Independently arriving writers/readers share content safely, with complete
  publication, compatible representations and backend pinning during reads.

Async loading may remove every real request from an owner's scheduled batch.
The executor attempts to add a compute dummy so other owners can advance while
the transfer proceeds. If the owner has no dummy capacity or sequence slot,
it polls local transfer completion until at least one request is ready, then
runs the already-prepared batch. Owners exchange readiness and failure status
at an executor gate during this fallback; their V2 allocations and connector
plans are preserved. Each outstanding asynchronous load or save has a persistent
deadline (`kv_connector_config.transfer_timeout_sec`, default 600 seconds),
checked during normal iterations as well as this recovery
loop. Dummy or unrelated compute does not reset that deadline. Shutdown or
cancellation shortens the remaining wait to at most
`kv_connector_config.control_grace_sec` (default 60 seconds), allowing a
healthy transfer to drain normally. These checks run at the next polling gate;
they cannot interrupt a running forward pass or blocking callback. Both settings
must be positive and finite, apply only to ADP, and can be increased for slower
backends. Control grace never extends an existing transfer deadline.

Shutdown continues polling outstanding saves after the last compute request
finishes. All ADP owners participate until transfers drain, then the executor
joins its worker and performs normal resource teardown. Cancellation likewise
waits for transfer completion before releasing a request's KV memory. If the
transfer exceeds the control grace, even a single canceled request can require
an executor restart; configure the grace for the backend's expected drain time.

Pending transfers keep fleet-wide polling active even after the last response,
without requiring new traffic or a shutdown request. When no owner has pending
work, the existing routing exchange avoids an additional transfer-status vote.

A timeout or polling exception fails all owners through a rank-synchronized
gate. Exceptions inside forward/layer hooks fail through the executor's crash
supervisor (`start_rank_crash_kill_watchdog` / `hard_kill_on_rank_crash`),
which propagates MPI abort or process kills to unblock peers in collectives. Ordinary error
cleanup cannot release a request with pending connector transfers. Pending
transfer memory has a process-wide strong owner, surviving worker shutdown and
garbage collection. Thread/listener cleanup still runs; unsafe device/resource
teardown is skipped. Restarting the process is required because the generic connector API cannot abort DMA safely. Request-only
recovery would retain an unbounded number of KV pages and sequence slots after
repeated stalls, and a backend error does not establish which transfers remain
reliable. The conservative policy therefore stops the fleet at a bounded
deadline instead of admitting further requests into a potentially damaged
worker. The larger defaults allow slow storage and cancellation drains; tune
them for the backend. Non-ADP behavior has no new transfer deadline. Workers
must keep asynchronous start/poll callbacks nonblocking; a callback that itself
hangs remains subject to the executor's hang detector.

A failed load reported through `reports_failed_loads` restarts only that request, on its owner;
other connector errors stay fail-stop. When peers skip an iteration, an owner waits for the loads
it started and keeps the allocations it already reported to the connector for the retry.

ADP requires `KVCacheManagerV2`; an explicit V1 selection is rejected before
connector construction. A feature such as `SleepConfig` that selects V1 is incompatible with ADP connectors.
PP=1, CP=1 and beam width 1 are required. V2 layer-group layout and callbacks
are used directly. A backend must implement both grouped callbacks for multiple
layer groups; the existing layout validation remains in place. Internal host
or disk tiers and Mamba/hybrid state remain unsupported. Speculative decoding
is supported only in the
[speculative-prefill-only mode](#speculative-decoding-on-a-disaggregated-context-server),
for which both classes declare `supports_speculative_prefill` as well.
The [`mooncake-store`](#mooncake-store) connector declares `supports_attention_dp` and
`supports_speculative_prefill`; see
[its notes on attention data parallelism and speculative prefill](#attention-data-parallelism-and-speculative-prefill).

Select a connector through `connector_module`, `connector_scheduler_class`,
and `connector_worker_class` as usual. Both classes must opt in; enabling ADP
does not make an existing third-party connector owner-local automatically.
`examples/llm-api/llm_kv_cache_connector_adp.py` provides an opted-in filesystem
example, with stable SHA-256 keys covering the complete prefix and cache salt,
and atomic publication of completed files. It inherits the existing example
without changing it. Point every owner at the same `CONNECTOR_CACHE_FOLDER`,
using a dedicated directory per model revision and KV representation.

```yaml
enable_attention_dp: true
kv_cache_config:
  use_kv_cache_manager_v2: true
  enable_block_reuse: true
kv_connector_config:
  connector_module: llm_kv_cache_connector_adp
  connector_scheduler_class: PersistentKvCacheConnectorLeader
  connector_worker_class: PersistentKvCacheConnectorWorker
```

Add `examples/llm-api` to `PYTHONPATH`. The example supports one full-attention
layer group and no chunked prefill; it demonstrates shared storage, not
production transfer performance.

**Routing by uncached prefill.** With a shared pool, a later request of a
conversation restores most of its prompt on any attention-DP rank. So its
prompt length says little about the prefill that it needs. Enable routing by
uncached prefill with:

```yaml
attention_dp_config:
  enable_work_aware_routing: true
```

This setting balances ranks by an estimate of each request's uncached prefill.
The estimate is the prompt length minus the longest of the conversation's last
8 prompt lengths that does not exceed it. A request with no such length, such
as a first turn, counts its whole prompt. The router keeps 8 lengths, so a
side request under the same conversation ID does not reset the estimate of the
main thread.

A request's `conversation_params.conversation_id` identifies its conversation.
When a `trtllm-serve` request has no `conversation_params`, a session header
such as `x-session-id` or `x-claude-code-session-id` sets the ID (see
[Request headers](subagent-routing.md#request-headers)). The disaggregated
orchestrator (`trtllm-serve disaggregated`) reads the same headers and forwards
the ID to its context servers. A request without a conversation ID counts its
whole prompt.

A rank's load counts each request still to prefill, including one that waits
for an asynchronous connector load. Once the connector answers for a request's
allocation, the request counts its remaining context. Before that, it counts
the smaller of its estimate and its remaining context. An n>1 request takes a
slot and adds its estimate for each sequence.

The connector must save the prompts that this server computes to a pool that
every attention-DP rank loads from
(`KvCacheConnectorWorker.shares_prefixes_across_ranks`). The attention-DP
filesystem example declares it. For `mooncake-store`, only role `both` without
`host_tier_chain` declares it. Aggregated attention DP rejects role `both`, so
in practice only a disaggregated context server can use this routing with
`mooncake-store`. Without such a connector, the server logs a warning and
routes by load.

The estimate assumes that the pool holds a conversation's earlier prompt when a
later request prefills. So the router undercharges a follow-up that arrives
before its predecessor finishes prefilling and saving. It also undercharges a
follow-up whose predecessor never prefilled, for example when the client
cancels it after routing. The router also undercharges requests that the pool
does not serve, and follow-ups of requests that it does not save. No connector
serves a prefix to a request that asks for prompt logprobs. `mooncake-store`
neither looks up nor saves LoRA requests or multimodal requests without hashes.
Under attention DP, it saves only context-only requests.

You cannot combine this setting with `enable_kv_cache_aware_routing`,
`kv_cache_routing_conversation_affinity` or `enable_kv_balanced_admission`.

## Example Implementation

The file `examples/llm-api/llm_kv_cache_connector.py` provides a reference implementation of a **Persistent KV Cache**.

### Overview

This example implements a file-system based KV cache.
1. **Save**: After prefill, complete computed KV blocks are saved to disk as immutable `.pt` files.
2. **Load**: When a new request arrives with the same prompt prefix, the connector identifies the cached files and loads them back into GPU memory, skipping re-computation.

### Implementation Details

* **Metadata**: `PersistentKvCacheConnectorMetadata` carries `(file_path, block_id)` load/save targets and accepted reservation identities. The worker returns those identities after the copies finish.

* **Source protection**: Saves publish complete files atomically and never overwrite an existing inode. `reserve_prefix` creates private hard links to these immutable files without reading KV data. Releasing a range removes only its reservation links, so another reservation keeps its source available. External cache management must preserve this immutability: remove or replace a path rather than writing into a published file.

* **Hashing Strategy**: `PersistentKvCacheConnectorLeader` hashes the entire token prefix through each block, together with `cache_salt`, using SHA-256. This distinguishes identical blocks reached through different preceding tokens and remains stable across Python processes. Use separate cache directories for different models and KV layouts.

* **Worker Logic**:
  * `start_load_kv`: Reads only accepted load targets, copies their `.pt` data to GPU with blocking copies, and records their reservation identities for `get_finished_prefix_loads`.
  * `wait_for_save`: Performs the reverse. It copies data from the GPU `block_id` to CPU and saves it to disk using `torch.save`.

### Limitations & Patterns

This example illustrates the API mechanics but has several limitations that make it unsuitable for high-performance production use without modification:

1. **Blocking I/O**: The example uses `torch.load` and `torch.save` synchronously. In a real implementation, these should be offloaded to a background thread or asynchronous I/O handler to avoid stalling the GPU.
2. **Simplified Block Matching**: The example matches and loads complete blocks, requires one layer group, and saves only the first context chunk. It does not demonstrate chunked-prefill persistence.
3. **FileSystem Latency**: Storing one file per block can create high filesystem overhead.

### Usage

To run the example:

```bash
python examples/llm-api/llm_kv_cache_connector.py <model_path>
```

The script demonstrates:

1. Generating text for a prompt (First run).
2. Destroying the LLM instance.
3. Creating a new LLM instance with the same connector config.
4. Generating text for the same prompt (Second run).
5. Asserting that the outputs match, proving the state was correctly restored from the disk cache.

## Mooncake store

`connector: mooncake-store` is a connector shipped with TensorRT-LLM. It backs the KV cache with a
[Mooncake](https://github.com/kvcache-ai/Mooncake) store: a pool of host memory, lent by the
participating ranks and addressed by content, that every server joining it can read and write. A
prefix computed by one engine is therefore replayable by another, which block reuse alone cannot do
because it never leaves the instance that computed it.

The Python bindings it needs come from `mooncake-transfer-engine-cuda13`, pinned in
`requirements.txt` and installed with TensorRT-LLM.

Stored keys carry a key format version (`/k2/` after the model key). Pages written by an older
version, which could publish uncomputed pages, keep the unversioned keys, so this version never
reads them: the pool starts cold after the upgrade and the old pages age out under eviction.

### Starting the pool

The pool's own settings — its master's address, the transport, the key namespace — are properties of
the pool rather than of any engine in it, so a master publishes them once as a manifest and each
server names that file:

```bash
# Once per deployment, before any server starts.
trtllm-serve mooncake_master --pool_file /shared/pool.json --run_dir /shared/run

# Afterwards, on any node: capacity the pool actually had, and where blocks landed.
trtllm-serve mooncake_pool_report --run_dir /shared/run
```

Each server then renders its own Mooncake client config from the manifest and exports
`MOONCAKE_CONFIG_PATH` for the ranks it spawns. A deployment that provisions the pool itself sets
that variable instead, and an inherited value wins over the `mooncake_store` block.

### Configuring a server

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  enable_block_reuse: true

kv_connector_config:
  connector: mooncake-store
  mooncake_store:
    pool: file:///shared/pool.json   # the manifest, or a master's host:port
    role: both
    segment_size: 32GiB              # host memory each rank lends
    model_key: qwen2-1.5b-instruct   # what the pool keys this checkpoint by
```

`examples/llm-api/configs/trtllm_mooncake_store_connector_extra.yaml` is this file ready to pass to
`trtllm-serve --extra_llm_api_options`. `KvCacheConnectorConfig.mooncake_store` documents every
field; two are worth calling out. `model_key` has no default, because two engines that disagree
about it read each other's pages as their own and a model path is a poor identity — `org-a/model`
and `org-b/model` share a directory name while meaning different weights. A one-model MTP or EAGLE3
server stores its draft layers' KV in the same pages, so its `model_key` must name the draft
weights too: keys separate speculative servers by lookahead only, and two draft heads under one
`model_key` read each other's draft KV. `segment_size` is per
rank against a per-node memory limit, so a node's demand is `ranks_on_node × segment_size` and is
checked against available memory at startup.

A server publishes a block only once the forward pass that computes its last token has been queued
for saving, so pages it allocates ahead of computation, such as those of a context chunk trimmed to
the token budget, never reach the pool.

### Roles

Capacity and traffic are separate: every role lends the memory its config asks for, and the role
says only what the engine then does with the pool.

| `role` | Reads the pool | Writes the pool | Typical use |
|---|---|---|---|
| `both` | yes | yes | An aggregated server, or a context server in a disaggregated deployment |
| `producer` | no | yes | A server that fills the pool for others |
| `consumer` | yes | no | A server that only replays what others stored |
| `capacity` | no | no | A generation server: it lends memory and needs no GPUDirect RDMA |

`capacity` is the right role for a disaggregated generation server. Generated tokens are rarely a
reused prefix, and prompt KV reaches decode over the cache transceiver rather than through the
pool, so decode-side traffic would cost bandwidth for no hits. Because such a rank registers no
page addresses with the pool, it is also exempt from everything that exists to protect them: it
keeps its own host and disk cache tiers, including the host tier
[`MAX_UTILIZATION` suspends pages into](#kv-cache-tiers-are-gpu-only-under-a-connector), and pays
no per-request or per-layer connector cost.

### Pool eviction

A full pool evicts on the master, and two settings shape what it evicts. Both apply only to a role
that writes the pool (`both` or `producer`), both need `mooncake-transfer-engine-cuda13` 0.3.13 or
newer, and both are off by default.

```yaml
kv_connector_config:
  connector: mooncake-store
  mooncake_store:
    pool: file:///shared/pool.json
    model_key: qwen2-1.5b-instruct
    soft_pin_ttl_ms: 86400000   # 24 h, the master's default ceiling
    group_blocks: true
```

* `soft_pin_ttl_ms` soft-pins every page the server writes for that many milliseconds. Mooncake
  0.3.13's first eviction pass makes up a shortfall from the shard-ordered rest of the pool when
  lookups re-lease part of its oldest frontier mid-eviction, which leaves holes in prefixes still in
  use: a prefix is replayed only up to its first missing block, so every stored block behind a hole
  is recomputed. Soft-pinned pages are evicted only by the second, age-ordered pass. The TTL must not
  exceed the master's `--max_kv_soft_pin_ttl` (24 h by default), or the master refuses every put,
  which the server logs once; and the master must allow evicting soft-pinned objects, which is
  Mooncake's default.
* `group_blocks` puts every page a hit on a block needs (all its layer groups and tensor-parallel
  shards) into one eviction group, `<namespace>/<model_key>/w<world>/<block hash>`, so the master
  evicts a block whole and never keeps a shard that holds space but can no longer hit. It matters
  most under tensor parallelism, where a block has one page per rank.

Both are per-server settings like `transfer_batch_size`, rendered into the client config and read
back from an inherited `MOONCAKE_CONFIG_PATH`. Servers sharing a pool should agree on
`soft_pin_ttl_ms`, since the master evicts unpinned pages first. With `group_blocks`, the
`host_tier_chain` puts keep the store's defaults, so neither `soft_pin_ttl_ms` nor the eviction
groups apply to them.

With `host_tier_chain`, `exclusive_pool: true` removes the pool copy of a block that a synchronous
load brought back into GPU pages, so each block lives in one tier. The removal starts
`exclusive_delete_delay_s` (default 12) seconds after the load. That delay must exceed the master's
`--default_kv_lease_ttl`, which is in milliseconds: the master refuses to remove a block whose read
lease is still running. An asynchronous load keeps its pool copies. A parked request commits its
pages only after its forward pass, so a request cancelled before then would lose the block. A request
that the chain cannot write back, such as one with multimodal inputs, also keeps its pool copies.
These settings are read from the `mooncake_store` block or from an inherited client config.

### Settings this connector overrides

For a role that transfers KV, the pool *is* the deployment's offload tier, so the server's own
tiers would claim a second share of the same node's DRAM and their page migrations would invalidate
the addresses registered with the pool. Two settings are therefore overridden, with a log line
naming each, rather than rejected:

| Setting | Effective value | Why |
|---|---|---|
| `kv_cache_config.host_cache_size`, `kv_cache_config.disk_cache_size` | `0` | Put the memory into `mooncake_store.segment_size`, where every server on the node can reuse what any of them stored. A role that saves with `host_tier_chain: true` keeps both as configured: its host tier then writes to the pool only what it drops, and the server refuses a nonzero `disk_cache_size`. |
| `kv_cache_config.enable_partial_reuse` | `False` | The connector addresses whole blocks, so a partial match leaves the matched length off a block boundary and the lookup is declined — trading part of one block for every stored block of the remaining prefix. |

Both are settled in the `LLM` constructor, before the ranks are spawned and before the usage report
reads the arguments, so `trtllm-serve`, `trtllm-bench` and a direct `LLM(...)` all see the same
settings. A `capacity` server keeps both as configured.

### Attention data parallelism and speculative prefill

Both classes declare `supports_attention_dp`, so `enable_attention_dp=True` runs a scheduler
adapter and a worker on every owner, each deciding and moving pages for its own requests only.

* A stored page is one attention shard's KV. Under tensor parallelism each rank keys its own shard
  and a prefix is a hit only once every shard of it is in the pool. Every attention-DP owner holds
  all heads, so all owners key their pages as shard 0 of 1 (`w1r0` in the key): a prefix one owner
  saved is a hit for every other owner, and for a single-rank server with the same `model_key`,
  `tokens_per_block`, page size, and resolved KV cache dtype and byte layout. Matching page sizes
  do not establish compatibility, since BF16 and FP16 pages are the same size, so deployments that
  differ in any of these must use distinct namespaces. Tensor-parallel keys are unchanged.
* Under attention DP a save in flight counts against `kv_connector_config.transfer_timeout_sec`
  (see [Attention data parallelism](#attention-data-parallelism)); size it for the save backlog a
  congested fabric can build up.
* A page that is gone between lookup and load restarts only the affected request, on its owner,
  as on a single-rank server; see [Restrictions](#restrictions).
* A `role: capacity` server may run with attention DP; it transfers nothing either way.

Both classes also declare `supports_speculative_prefill`, so a disaggregated context server can run
one-model MTP or EAGLE3 next to this connector in the
[speculative-prefill-only mode](#speculative-decoding-on-a-disaggregated-context-server), with or
without attention DP.

* A block's key also covers the prompt tokens the draft reads past the block: one for MTP-Eagle and
  EAGLE3, `max_draft_len` for vanilla MTP. Pages a speculative server writes are therefore never
  shared with a server without a draft or with a different lookahead, and the keys of a server
  without a draft are unchanged. Nothing in the key names the draft weights, so `model_key` must;
  see [Configuring a server](#configuring-a-server). A block whose lookahead runs past the prompt
  is neither offered nor saved.
* Only the blocks a pass has computed are saved, although one-model speculation allocates pages
  past every context chunk. A prefix matched in the local KV cache is never written back, whether
  or not the pool offered anything.
* Vanilla MTP gets no prompt lookahead at the end of a non-final context chunk, so the draft KV of
  that chunk's last `max_draft_len` positions follows a sampled token. The blocks holding them are
  never saved; the remaining eligible blocks are.
* A role that saves rejects a dynamic draft length (`draft_len_schedule` or `max_concurrency`) and
  the acceptance-rate speculation gate: a pass without a draft forward would publish blocks without
  their draft KV.
* Loads and saves move whole pages of every layer group, which includes the draft layers sharing
  the target KV cache. Any other drafter, and draft layers in a separate KV cache, are refused at
  startup, since their KV would be missing or stale after a restored prefix. A `role: capacity`
  server is exempt, since it addresses no page.
* A disaggregated generation server should run `role: capacity`, which may itself run one-model MTP
  or EAGLE3, with or without attention DP. A generation server whose role transfers KV refuses
  every generation-only request in this mode.

`mooncake_store.local_reuse_backoff` sets how a server that reads the pool (`role: both` or
`consumer`) treats its local prefix match under one-model speculative decoding. The draft backs
every local match off by its prompt lookahead, which leaves a match of whole blocks short of the
block boundary the pool serves from.

* `off`, the default, has the worker declare
  [`drops_reuse_match_backoff`](#2-worker-interface-kvcacheconnectorworker): local hits are used
  whole. The draft KV at the tail of a reused block may belong to a different next token, which can
  lower draft acceptance. Strict acceptance preserves greedy output, but relaxed acceptance and
  seeded sampling can produce different text.
* `align` keeps the backoff, and `KVCacheManagerV2` aligns the match down to a block instead
  (`requires_block_aligned_reuse`, which a role that reads the pool always declares). The pool then
  serves the trimmed block along with the rest of the prefix, at the cost of that block's transfer.

`off` is the default because it keeps the whole local hit without an extra transfer, and under
strict acceptance, the default, it can change only draft acceptance, never greedy output. Seeded
sampling can still produce different text, since a different acceptance pattern draws a different
random sequence. Choose `align` when a deployment uses relaxed acceptance or seeded sampling and
needs output that does not depend on which server's KV it reused.

It is an engine setting read from the `mooncake_store` block on every rank rather than part of the
rendered client config, so a deployment that inherits `MOONCAKE_CONFIG_PATH` without the block gets
`off`. A `producer` or `capacity` server keeps the cache manager's own reuse either way, and a
server without a one-model draft has no backoff for the setting to act on.

### Diagnostics

`mooncake_store.stats_interval: 60` has every rank of a server that reads the pool (`role: both` or
`consumer`) log two info-level lines at most once per 60 seconds, each covering the interval since
its last line and skipped when there is nothing to report:

* `mooncake-store prefix-hole stats` counts lookups (`lookups`, `lookup_blocks`, `hit_blocks`) and
  the holes they stopped at. A hole is a missing block followed by still-stored blocks of the same
  chain, which the pool evicted from the middle of a prefix it otherwise holds: `holes` counts the
  lookups that met one, `hole_blocks` the missing blocks inside them, and `holed_tokens` and
  `max_holed_tokens` the stored tokens behind a hole that are recomputed anyway. They come from the
  lookup's own existence probe, so they cost no extra store call. Only a rank that looks prefixes
  up reports them: rank 0 under tensor parallelism, every owner under attention DP. Frequent holes
  are what [`soft_pin_ttl_ms` and `group_blocks`](#pool-eviction) address. The counters count
  lookups, not requests. With [admission-time queries](#admission-time-queries), the scheduler can
  ask about a request more than once for one allocation, and each lookup counts. So `holed_tokens`
  can exceed the tokens that the server recomputes.
* `mooncake-store load stats` counts loads (`start_load_kv` passes that moved pages, or with
  [`async_load`](#asynchronous-loads) each parked request's load), their `pages`, store calls
  (`batches`), `loaded_gib` and `failed_pages`, the transfer time from the destinations being ready
  to the last page landing (`transfer_ms`), and each load's mean wall and CPU milliseconds for
  `fence`, `resolve`, `describe`, `get`, `unstage` and `sync`. With `async_load` it also reports
  the time a load waited for a load thread and the allocation fence (`wait_ms`), and, at the time
  of the line, the load threads (`workers`) and the loads waiting for one (`queue`) or running
  (`active`); a line is then logged while loads are waiting even if none finished.

Both are flushed at shutdown. Unset, the default, counts nothing and costs nothing. The lines are
logged at info level, so a log level above info hides them. Like the eviction settings, the
interval is rendered into the client config and read back from an inherited `MOONCAKE_CONFIG_PATH`.

### Compressed pages

When `kv_cache_compression_config` selects a method that encodes cold pages, such as
[`quantization_for_cold_page`](kv-cache-compression.md#cold-page-quantization), the pool holds pages
in that encoding, as the KV cache manager's own host and disk tiers would. A role that transfers KV
encodes each page with the manager's codec before writing it and decodes it after reading it back.
NVFP4 makes an FP8 page about 1.8x smaller and a BF16 page about 3.5x smaller, and TurboQuant about
1.9x and 3.9x at its default 4 bits (2.5x and 5x at 3 bits), so the same segment memory holds that
much more prefix.

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  enable_block_reuse: true
kv_cache_compression_config:
  algorithm: quantization_for_cold_page
  quant: nvfp4                       # nvfp4 (SM100-family GPUs) or turboquant (SM80+, SM89+ for FP8 KV)
kv_connector_config:
  connector: mooncake-store
  mooncake_store:
    pool: file:///shared/pool.json
    role: both
    segment_size: 32GiB
    model_key: qwen2-1.5b-instruct
```

- The codec is the manager's own instance, reached through `KvCacheLayout.page_codec`, so any
  compression method that gives the manager a cold-page codec with a named format
  (`cold_page_format_version` / `cold_page_encoding_fingerprint`) applies to the pool with no connector
  change; a codec whose format is unnamed falls back to storing raw pages with a warning.
- Pages pass through registered pinned staging: encoded on the GPU into it before a write, decoded
  from it after a read. The KV pools are not registered with Mooncake, so this needs no GPUDirect
  RDMA, and `stage_through_host` has no effect.
- Keys carry the codec's fingerprint (the method, its settings and what it loaded, such as
  calibration scales), the KV element type, the physical K/V row order (`HND` or `NHD`), and both
  page sizes, so servers whose encodings or layouts differ, or that store raw pages, share nothing
  rather than misread each other's pages.
- The staging takes `staging_buffer_bytes` (1 GiB by default) of pinned memory per direction per
  rank, the budget `stage_through_host`'s pools would take, raised to one encoded page per arena
  half when a page is larger. The node memory check counts it whenever
  `kv_cache_compression_config` may supply a cold-page codec (skipped for `triattention` and when
  NVFP4 cold-page quantization is configured on an active NVFP4 KV cache), and checks the arenas'
  real size again before pinning them.
- The [restart rules](#restrictions) for missing pages and expired read leases also apply to
  encoded pages. Other read failures stop the server. If a transfer might still write to the arena,
  the worker keeps the arena and the store through shutdown. The worker rejects `async_load`
  at startup because load threads move only raw pages.
- `mixed_precision_first_n` and `mixed_precision_last_n` stay rejected with any connector.

### Restrictions

Checked at startup, before any request is admitted, because each one's failure mode is KV replayed
without all of the state it was computed with — a wrong answer rather than a slow one.

Beyond beam search, Mamba/hybrid models and speculative decoding outside the
[speculative-prefill-only mode](#speculative-decoding-on-a-disaggregated-context-server), which are
rejected for [every connector](#a-page-slot-must-not-be-reassigned-underneath-the-connector),
this one also rejects KV cache manager V1, context parallelism, pipeline parallelism,
sliding-window attention, `sparse_attention_config` with an index-V cache unless
`sparse_disable_index_value=True`, and, in a role that transfers KV, any drafter other than
one-model MTP or EAGLE3 sharing the target KV cache; it bypasses individual requests that carry a
LoRA adapter or multimodal content without hashes, leaving the rest of the deployment served.

A page can disappear between lookup and load, or its read lease can expire.
On a single rank or an attention-DP owner, the worker reports these failures through
[`reports_failed_loads`](#2-worker-interface-kvcacheconnectorworker).
The executor restarts only the affected request without the offered prefix.
This applies to both synchronous and [asynchronous loads](#asynchronous-loads).

A restart is safe only when no transfer can still write the page.
Mooncake reports `OBJECT_NOT_FOUND` and `INVALID_REPLICA` before it submits a transfer.
It reports `LEASE_EXPIRED` before submission or after a transfer that outlasted the read lease
(`--default_kv_lease_ttl`). In the latter case, the transferred bytes may be stale.
Other read failures and incomplete responses stop the executor in every layout.
A transfer could still overwrite the recomputed page.

Under tensor parallelism, each rank holds a shard of the same page.
No rank can restart the request alone. A synchronous load failure stops only the rank that
detects it. Peers can wait in their next collective until the watchdog terminates the job.
For background failures, all ranks share their status at the completion poll and stop together.

If `store.close()` fails during shutdown, the executor keeps the worker and registered buffers
until process exit. Mooncake drops the native client even on failure, so the worker cannot retry
the close.

Aggregated serving under attention data parallelism rejects saving roles (`producer`, `both`)
at startup. When the attention-DP gate skips a forward pass after the batch was prepared, the
executor shrinks each generation request's KV capacity again, and a page the connector was already
told about can go to another request without the connector hearing of it; a later save could then
publish that request's bytes under this one's key. A disaggregated server is accepted, but under
attention DP it saves only context-only requests, which hand off their KV instead of decoding
there: conditional disaggregation can still send it a full request, which is not saved. A role
that saves nothing (`consumer`, `capacity`) is unaffected.

### GPUDirect RDMA

By default the connector registers the KV pools with Mooncake so the NIC reads and writes pages in
GPU memory directly. A KV cache manager V2 pool is many `cuMemCreate` allocations mapped back to back,
and no registration may cross two of them, so the connector registers one allocation at a time.
Which registration path Mooncake then takes is decided by `WITH_NVIDIA_PEERMEM`, and each path has
its own preconditions:

| `WITH_NVIDIA_PEERMEM` | Mooncake calls | Requires | Typical failure |
|---|---|---|---|
| unset or nonzero (default) | `ibv_reg_mr` | the `nvidia_peermem` kernel module, and KV pools allocated with `gpuDirectRDMACapable=1` | `EFAULT` ("Bad address") |
| `0` | `ibv_reg_dmabuf_mr` | dma-buf support in the driver and NIC stack | `EINVAL` |

Under `ibv_reg_mr`, a missing module and memory without `gpuDirectRDMACapable` both fail with the
same `EFAULT` as a range crossing two allocations, so the error code alone does not say which. The
cache manager asks for `gpuDirectRDMACapable` and logs a warning when the platform refuses it and it
falls back to memory without it; `nvidia_peermem` cannot register such memory, while dma-buf can.

Hosts with the open kernel modules and no `nvidia_peermem`, common on GB200 and GB300, need the
dma-buf path. When the protocol is `rdma`, `WITH_NVIDIA_PEERMEM` is unset, neither `nvidia_peermem`
nor the legacy `nv_peer_mem` module is loaded, and every visible device reports dma-buf support, the
connector sets `WITH_NVIDIA_PEERMEM=0` itself and logs a warning saying so. A value the deployment
sets is never overridden.

Mooncake reads `WITH_NVIDIA_PEERMEM` once per process, when the first Mooncake client starts, so the
connector only chooses for that first client. A later client that registers the KV pools over RDMA
fails at startup when the path Mooncake already read is not the one it needs, for example after a
TCP client started first on a host without `nvidia_peermem`. In a process that starts more than one
Mooncake client, export the variable before the first one.

A failed registration fails startup with a report of what the driver says about each range. At
debug log level (`TLLM_LOG_LEVEL=debug`) the same report is logged before registering.

The pools are registered once, at startup, and stay registered until shutdown. That is only valid
while the memory behind them stays mapped, which is why `enable_kv_pool_rebalance` is
[ignored under a connector](#kv-cache-tiers-are-gpu-only-under-a-connector): a rebalance remaps
pool memory, and every range would have to be unregistered before it is unmapped and registered
again afterwards.

### Without GPUDirect RDMA

A host without `nvidia_peermem` usually needs only `WITH_NVIDIA_PEERMEM=0`, which the connector
selects on its own where it can. When neither path is available, set `stage_through_host: true` to
copy pages through a pinned host buffer instead, at the cost of a copy each way. A `capacity` server
needs neither, since it registers no pages, and nor does a server whose pages go through a cold-page
codec (see [Compressed pages](#compressed-pages)).

Each direction a role drives (loads, saves) pins `staging_buffer_bytes` of host memory per rank,
1 GiB by default, given as a binary size (`512MiB`) or a byte count. It bounds how many pages one
store call stages, not how large a page may be: a budget below one page still pins one page, with
a warning. The startup node memory check counts it per rank and direction, next to
`segment_size`. A server whose pages go through a cold-page codec pins its encoded arenas from the
same budget instead (see [Compressed pages](#compressed-pages)).

### EGM over NVLink

On systems whose GPUs reach host memory over NVLink (EGM), the store can keep its segments in that
memory and move pages with NVLink copies instead of RDMA. Set `protocol: nvlink` in the Mooncake
config of every server that shares the pool, and in its `store_host_donor`. It needs:

- `store_host_donor` with `protocol: nvlink`, which provides every EGM segment, including this
  server's own `segment_size`. A connector with `segment_size: 0` needs no donor, but must use the
  donor's pool when one runs. A connector on another protocol next to such a donor is refused;
- a Mooncake wheel whose `setup` can allocate the EGM store pool, and whose
  `batch_get_into_multi_buffers` takes the argument that groups copies by segment;
- the same protocol on every rank: the ranks compare it at startup and refuse to start otherwise.

Under EGM the connector copies pages straight between the store and the KV pools, without
registering or staging the KV pools; a `host_tier_chain` ring is still registered. It overrides
`segment_size` (the donor provides the segment), `stage_through_host` and the RDMA devices. It refuses `tenant_id` and a cold-page codec. Saves keep the store's
placement. Loads group their copies by source segment, and asynchronous loads of 64 pages or more
are split over two copy streams. The executor runs its loop on a private CUDA stream, so a copy
does not wait for the forward pass in flight.

The standalone donor (`trtllm-serve mooncake_donor`) lends RDMA segments only, so it refuses a pool
whose manifest names `nvlink`. A donor in a server with `protocol: nvlink` refuses a pool whose
manifest or config file declares another protocol (for example, a master started without
`--protocol nvlink`). A bare `host:port` declares no protocol. The donor lends each share as one EGM
segment on its own Mooncake client, rounded down to whole GiB. It sets the
`MC_*` variables EGM needs for the whole process before its first client. A late share that does not
fit in one piece is lent as smaller segments, also on the node's other NUMA nodes that the rank can
bind to. A late setup that fails ends all EGM lending on that rank for the run: its shares stay short
and nothing is retried. The memory that the failed setup took, at most its size, stays charged to the
job and is not lent. Under `late_size_per_node: auto`, whose size comes from the cgroup, a segment the
job's memory cgroup does not account for also stops further lending on that rank. With a fixed late
size such a segment is only logged and lending goes on: the room checks read the NUMA node's free
memory, which does see it. A segment set up without a node reading, without a cgroup reading under
a cgroup memory limit, or while its binding cgroup appeared or changed, stops further lending on
that rank whatever the late size. The
server keeps the capacity it already lent. An uncharged segment that stops lending also stops the
server's other ranks on the node. The ranks share a stop found at startup after startup. For a
later stop, the ranks issue a permit file beside the node lock at startup, under a name they agree
on. An uncharged segment removes the permit. Each rank checks the permit under the node lock before
it lends an AUTO share or adopts the connector's segment. A rank stops lending when the permit is
missing, or when it cannot write or read the permit.

`store_host_donor.hbm_lend_size_per_gpu` also lends GPU memory to the pool. It needs a Mooncake
binding whose `mount_segment` takes a caller buffer (`buffer_ptr`), which the pinned
`mooncake-transfer-engine-cuda13` release does not have, or a native bridge that mounts the buffer
through the Mooncake client instead: build it once per runtime image with
`examples/disaggregated/mooncake_gpu_lend/build_bridge.sh`, check it with `check_bridge.py` next to
it, and point `store_host_donor.hbm_lend_bridge_path` at it. The bridge is bound to the exact
Mooncake store library it was built against: the lend refuses it unless the record its build wrote
next to it (`<path>.mooncake_store.sha256`) names the library the server loaded. Every rank loads
the bridge, so keep it and its record where only trusted accounts can write. Without a binding or a
bridge, startup refuses the setting. The lend works for RDMA and NVLink pools. The KV cache does not
plan for the lend: lower `kv_cache_config.free_gpu_memory_fraction` so that the lend and an 8 GiB
reserve stay free; the mount checks both.

```bash
# Once per runtime image. <store sha256> is the sha256 of the file that
# `check_bridge.py --store-path` prints; <mooncake commit> is the commit of that release's tag.
# The build needs a C++ compiler, git, curl and nm.
THIRD_PARTY_SOURCE_DIR=/third-party-source \
    examples/disaggregated/mooncake_gpu_lend/build_bridge.sh <mooncake commit> <store sha256> <out dir>
python3 examples/disaggregated/mooncake_gpu_lend/check_bridge.py <out dir>/mooncake_gpu_lend_bridge.so
```

`THIRD_PARTY_SOURCE_DIR` keeps an archive of every source the build downloads, as
`3rdparty/cpp-thirdparty.md` asks of an image build; `/third-party-source` is the directory the
image's other third-party sources use.

At shutdown the bridge retires the lent segment with a 10 s grace period. The master keeps the
segment readable for that time and then removes it. The client deregisters the memory once it sees
the segment removed, at least 20 s after the retirement. The server waits for that release and
then keeps the buffer, unused, until it exits. A peer read that started before the removal and
ends before the deregistration finishes first, and a lookup after the removal finds nothing and
recomputes. A read still running at the deregistration can fail, and so can a load whose lookup
found the page before the removal. Each lending rank's shutdown waits 20 to 60 s for the release.
If the release does not come within a minute, the server keeps the client too. Without the bridge, the
binding refuses a grace period for caller memory, so the segment goes at once. A peer read in
flight at that moment then fails, and the KV connector treats the failure as fatal. Use the
bridge when other servers keep reading the pool while a server that lends GPU memory restarts.

### Asynchronous loads

By default a prefix the pool serves is loaded inside the executor iteration that schedules the
request, before its forward pass. With `async_load: true`, a server that reads the pool
(`role: both` or `consumer`) parks such a request outside the batch instead, and
`async_load_workers` background threads per rank (default 1) load its pages while other requests
keep computing. The request rejoins the batch once every rank holds its pages. Every hit is
offered this way, including a one-block offer under `local_reuse_backoff: align`, and parking a
request costs it at least one iteration.

```yaml
kv_connector_config:
  connector: mooncake-store
  mooncake_store:
    pool: file:///shared/pool.json
    model_key: qwen2-1.5b-instruct
    async_load: true
    async_load_workers: 2
disable_overlap_scheduler: true
```

| Path | How a load thread fills the pages |
|---|---|
| Zero copy (default) | The NIC writes into the registered KV pools, from the load thread. |
| `stage_through_host` | Each load thread has its own CUDA stream and `staging_buffer_bytes / async_load_workers` of pinned slots, and scatters each batch on that stream. That share is a target: each thread pins at least one page, so with a share below one page the load threads together pin more than `staging_buffer_bytes`. No separate synchronous load buffer is pinned. |

A load thread waits for the KV cache manager's allocation fence without blocking the executor.
On a single rank or an attention-DP owner, a missing page or expired read lease restarts only
the affected request. Under tensor parallelism, either failure stops all ranks at the next
completion poll (see [Restrictions](#restrictions)).

Other read failures and load-thread exceptions stop the server.
Single ranks and attention-DP owners raise the error at the next batch start or completion poll.
Tensor-parallel ranks raise it together at the next completion poll.
Under attention DP a parked load
counts toward `kv_connector_config.transfer_timeout_sec` (see
[Attention data parallelism](#attention-data-parallelism)). Asynchronous loads are tested only
with `disable_overlap_scheduler: true`. Running them under the overlap scheduler, the default, is
untested, and the worker logs a warning at startup when it does.

The scheduler adapter declares [admission-time queries](#admission-time-queries). With chunked
prefill, `kv_connector_config.admission_query: {}` books the pages for a hit past the first chunk
during admission, with or without `async_load`. `max_uncharged_parks > 0` needs `async_load: true`
on a role that loads, because only an asynchronous offer parks the request:

```yaml
kv_connector_config:
  connector: mooncake-store
  mooncake_store:
    pool: file:///shared/pool.json
    model_key: qwen2-1.5b-instruct
    async_load: true          # needed for max_uncharged_parks > 0
  admission_query:
    max_uncharged_parks: 2
disable_overlap_scheduler: true
enable_chunked_prefill: true
```

Otherwise the server logs a warning at startup, and every chunk keeps its token charge.
