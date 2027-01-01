<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Query capture for KV cache compression

A KVCC policy can retain the main query after normalization and positional encoding, in its native dtype.
Set `self.query_capture` in the policy constructor. KVCC binds the buffers and subscribes to the attention layers.
Policies that omit capture need no query storage or callbacks.

```python
from tensorrt_llm._torch.kv_cache_compression.query_capture import QueryCapture
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager


class PromptPolicy(KVCacheCompressionManager):
    def __init__(self, config):
        super().__init__(config)
        self.query_capture = QueryCapture(layers=(14,), width=64)

    def on_context_step_end(self, requests):
        with self.query_capture.read(requests) as groups:
            if groups:
                self.score_batch(requests, groups)
```

## Model support

A **Yes** indicates a capture point on the listed path. With `modeling_v2="auto"`, the selected path can vary by deployment.

| Model | Modeling | Attention path | Prefill Q | Decode Q |
|---|---|---|---|---|
| All dense models on this path (e.g., Llama and Qwen3) | V1 | Shared `Attention` returns post-RoPE Q from `preprocess_qkv` | Yes | Yes |
| GLM-5.2, DeepSeek-V3/V3.2 | V1 | MLA with Q only at cache append | Yes | No |
| GLM-5.2 | V2 | MLA with Q only at cache append | Unverified | No |
| GLM-5.3 Flash | V1, V2 | NoPE paged sparse attention | Yes | Yes |
| Kimi K3 | V1, V2 | Identity RoPE or split MLA projections | Yes | Yes |
| Kimi K3.1 Pro | V2 | `K31MLA` with original Q available | Yes | Yes |
| DeepSeek-V4/V4.1 | V1 | Projections that expose fully rotated Q | Yes | Yes |
| DeepSeek-V4.1 Flash | V2 | CSA2 shared context | Yes | No |
| Any model | V1, V2 | MLA with original Q after external RoPE | Yes | Yes |
| Any model | V1, V2 | KDA or no materialized main Q | No | No |

**Prefill/decode (PD) disaggregation supports local Q capture only.** Each worker follows the column for its own phase.
The model and policy must support PD. KV transfer does not include Q.

## Select samples

| `phases` | Window | Read in |
|---|---|---|
| `QueryPhase.CONTEXT` (default) | Fixed prompt tail across chunks | `on_context_step_end` |
| `QueryPhase.CONTEXT_CHUNK` | Tail of each chunk | `on_context_chunk_end` |
| `QueryPhase.GENERATION` | Rolling decode samples | `on_generation_step_end` |
| `QueryPhase.BOTH` | Local prompt tail followed by decode samples | Either step-end hook |

On a combined worker, `BOTH` requires support for both prefill and decode.
Choose one prefill mode. Combine `CONTEXT_CHUNK | GENERATION` to roll forward from the last chunk.
By default every step is selected. For every eighth decode, use `phases=QueryPhase.GENERATION`
and `should_capture=lambda request, phase, step: step % 8 == 0`. For consecutive rows, apply the interval when scoring instead.

KVCC decides once per request at dispatch across all layers. A fixed prompt is selected on its first chunk.
Chunk and decode counts start at one, ignore retries without a forward and restart on recompute.
With width two, skipping B allows [A, C]. Missing a selected B leaves a gap until [C, D].

## Read queries

`self.query_capture.read(requests)` groups complete windows by native storage. Pass `layer=14` to borrow one layer independently.
An empty tuple means no complete window or no local source. A short prompt can provide fewer than `width` rows.

* `group.rows[14, "q"]` aliases storage shaped `[slot, ring_row, local_head, stored_element]`. Respect its strides.
* `group.indices` is a device int32 table shared by the fields. Each row gives the caller's request index, slot, start and length.
* Read row `t` at `(start + t) % rows.size(1)` for `0 <= t < length`. Use only indexed rows inside the context on the current stream.

The executor can release requests before `on_generation_step_end` receives the original batch.
`read` skips released requests and preserves the original indices of the remaining requests.
Read the final window in `on_request_finish` before KVCC releases the slot.

For a single request, `self.query_capture.read(request, layer=14)` returns Q rows in order or `None`.
Use `field="scale"` for scales. Only a wrapped window needs scratch space.
Single-request reads reject released requests. Release a field before borrowing it again.

## Prefix reuse and disaggregated serving

A cache hit restores only KV. By default, KVCC preserves reuse and skips incomplete windows.
For a required prompt, use the same settings in each rank's policy constructor, including pipeline stages without local queries.

```python
self.query_capture = QueryCapture(
    layers=(14,), width=64, end=lambda request: request.orig_prompt_len,
    recompute_on_reuse=True,
)
```

KVCM leaves the longer of the draft and KVCC suffixes local, including for connector offers.
With 321 tokens and 32-token blocks, it can reuse 256, compute 65 and retain 64 Q rows.
Only `CONTEXT` accepts a custom `end`, which must be stable before `on_request_init`.
`should_capture` runs after the claim and cannot recover that cost. Reuse still requires `supports_block_reuse()`.
KVCM and the policy determine whether pruned KV can be reused across turns.

Explicit worker roles restrict phases. Without a role hint, KVCC checks the request type.
For generation-only requests, replayed prompt rows count toward packed offsets only. Even with `BOTH`,
the first two local decode windows at width three are [q1] and [q1, q2]. A request ending before local execution has no Q.
Policies requiring remote prompt Q should leave `EvictionCapabilities.supports_disaggregated_serving` disabled.

## Model sources and execution

A model, Modeling V2 ModelCore or individual layer can implement `compression_query_sources(layers, fields)`.
Return `(layer, field)` keys mapped to `QuerySource` with local geometry, dtype, phases and `subscribe(stack, record)`.
Register cleanup on the stack. Call `record(tensor)` for packed Q or `record(None)` for unavailable Q.
For split tensors, pass `AttentionInputType.context_only` or `generation_only` as the second argument. Each starts at row zero.
A model declaration covers all requested layers. Otherwise KVCC asks each layer for its own index.
Return an empty mapping to decline capture. Only layers without a declaration use native adapters.
For a new shared attention implementation, add its read point in `query_capture/attention_sources.py`.
Use the original Q argument or output after RoPE. A fused path that keeps Q inside its kernel cannot supply it.

KVCC preserves fusion settings and excludes hidden, absorbed and indexer queries. For packed NVFP4, count stored bytes
and request `fields=("q", "scale")` for per-token scales. Static calibration stays with the model.

KVCC validates the declaration and deployment before KV pool allocation. A single worker resolves its sources then.
Distributed workers resolve only their own layers during collective binding, once KVCM supplies the actual layer IDs.
Call `super().bind_kv_cache_managers(target, draft)` if the policy overrides binding.
Declare policy buffers in [`self.kvcc_buffers`](kv-cache-compression-development.md#fixed-buffers) before calling `allocate()`.
Q, its indices and policy buffers share one device allocation until unbind. Each field retains its native dtype and row pitch.
KVCC uploads static CPU constants together. TriAttention separately uploads `segment_page_offsets` into the same allocation
using the bound page table's actual strides. Completing a request releases its slot for reuse.

KVCC reuses one row map per packed layout. Encoder replay offsets include historical rows.
Models with a [copy plan](device-copy-plan.md) upload the indices through `CopySite.KVCC_QUERY_INDICES`.
When a producer changes streams, the next copy waits for the previous reader of the shared index table.
A pre-replay hook updates only the active slot rows and clears stale rows when a batch shrinks.
A decode graph can also run the last prompt token. It still counts as a context sample.
When installed, the hook prevents multi-step replay and moves graph input copies outside the graph.
Context-only capture skips the hook when the cache cannot promote the final token or no source exposes decode Q.
Linear MTP, MTP-EAGLE, EAGLE3 and DraftTarget expose only accepted target rows at step end or finish.

## When Q is unavailable

| Condition | Behavior |
|---|---|
| Invalid layers, fields, window or phase combination | KVCC rejects the policy during initialization. |
| Unsupported deployment or no complete source for a layer | Skip capture for the affected scope. Required prompt recomputation fails before changing reuse. |
| Missing or unwritten Q, incompatible layout, incomplete window, or no local forward | Skip that window. A single-request read returns `None`. |
| Custom `end(request)` outside the prompt, stale slot owner or conflicting borrow | Raise at the first use of the invalid value or view. |

Context parallelism, prefill CUDA Graphs and Torch compilation disable capture.
Generation also requires beam width one and a supported linear verification path when speculative decoding is enabled.
These generation restrictions apply to `BOTH` on a worker running both phases. A prefill-only subscription is independent.
