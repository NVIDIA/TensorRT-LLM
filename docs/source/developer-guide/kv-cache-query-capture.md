<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Query windows for KV cache compression

A compression policy can subscribe to the last queries from selected decoder layers.
Capture uses the local Q that the model materializes after normalization and any positional encoding.
Policies that omit `query_window_spec` install no observers and allocate no query storage.

## Select the query phases

Declare a `QueryWindowSpec` on the compression manager before binding.
The manager owns the windows and releases them when it unbinds the caches.

```python
from tensorrt_llm._torch.kv_cache_compression.inputs import QueryPhase, QueryWindowSpec

query_window_spec = QueryWindowSpec(
    layers=(3, 7), width=256, include_phase=QueryPhase.BOTH
)
```

| `include_phase` | Queries retained | When to read |
|---|---|---|
| `QueryPhase.CONTEXT` (default) | Prefill tail, fixed during generation | `on_context_step_end` |
| `QueryPhase.CONTEXT_CHUNK` | Tail of each local prefill chunk, including the last chunk | `on_context_chunk_end` |
| `QueryPhase.GENERATION` | Generation queries only, starting with the first decode forward | `on_generation_step_end` |
| `QueryPhase.BOTH` | Recent queries across prefill and generation | Either step-end hook |

Use `CONTEXT` to assemble one prompt window across chunks.
Use `CONTEXT_CHUNK` to read the last `width` rows of each chunk.
A short chunk supplies only its own rows.
Select one of these two modes.
Use `QueryPhase.CONTEXT_CHUNK | QueryPhase.GENERATION` to start a rolling window with the last chunk.

A query belongs to the request's phase even when a decode graph runs its last prompt token.
A generated token has a query only after its own forward pass.
With overlap scheduling, step-end hooks read their own batch's queries.
The next forward can already have run.

For turn-end scoring, read the window in `on_request_finish` before the executor releases the slot.
For a completed request, the generation window ends at the forward that produced its final token.
An early stop can leave a later forward in flight. Its query is excluded.
The final output token itself has no query until the model processes it as input.
If the policy skips that final forward, the generation window returns `None`.

The default prefill endpoint is the current prompt length.
Only `CONTEXT` accepts a custom exclusive endpoint.
For example, stop at the original prompt during recompute.

```python
query_window_spec = QueryWindowSpec(
    layers=(14,), width=64, end=lambda request: request.orig_prompt_len
)
```

## Handle prefix reuse

A cache hit restores KV only. The default `QueryReusePolicy.SKIP_IF_INCOMPLETE` preserves the normal reuse limit.
If the window has missing rows, `query_window` yields `None`. Skip scoring for that window.
Use `RECOMPUTE_WINDOW` to reserve a suffix for local prefill.

```python
from tensorrt_llm._torch.kv_cache_compression.inputs import QueryReusePolicy

query_window_spec = QueryWindowSpec(
    layers=(14,), width=64, end=lambda request: request.orig_prompt_len,
    on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW,
)
```

KVCM caps the prefix before scheduling. It rounds down to a block boundary and honors stricter existing limits.
For 321 prompt tokens and 32-token blocks, the example allows reuse of at most 256 tokens.
The model then computes at least 65 rows. Capture retains the last 64.
KVCM can evaluate a custom endpoint several times before `on_request_init`.
Use request data that is already available and gives the same endpoint on each call.
The later `should_capture` decision cannot change the claim.

Declare the same window on all ranks that share the request, including pipeline stages without a local source.
Every stage uses the same cap. Only stages that own a requested layer store its local Q.
A required source must exist at binding. A runtime gap still yields `None`.
A chunk window covers only its own computed rows. The cap cannot enlarge a short chunk.
Generation-only capture does not need prompt recomputation.
This option preserves the compression method's own `supports_block_reuse()` requirement.

## Select requests and steps

By default, the manager captures every selected phase.
Implement `should_capture(request, phase, step)` on the policy to select a subset.
KVCC calls the method once per request and step before the forward.
All subscribed layers and fields share this decision.

```python
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager


class Probes(KVCacheCompressionManager):
    query_window_spec = QueryWindowSpec(
        layers=(3, 7), width=64,
        include_phase=QueryPhase.CONTEXT_CHUNK | QueryPhase.GENERATION,
    )

    def should_capture(self, request, phase, step):
        if phase == QueryPhase.CONTEXT_CHUNK:
            return True
        return step % 8 == 0
```

For each request, chunk and decode step numbers start at 1 and advance independently.
Recompute restarts both counts.
For `CONTEXT`, the policy decides once at the first chunk. The step number is one.
A policy can use its own session state to select every Nth user turn.
The executor does not infer turns from request IDs.

A skipped step writes no window rows. The read for that step returns `None`.
The generation window retains the last selected rows. A decode graph can still copy its batch snapshot.
The example reads each chunk's tail, then samples every eighth decode forward.
To score the last 256 consecutive queries every eight steps, capture every step.
Apply the interval in the scoring hook.

## Borrow queries

```python
if self.query_windows is not None:
    with self.query_windows.query_window(request, 3) as q:
        if q is not None:
            self.score(request, q)
```

The view has shape `[tokens, local_query_heads, stored_elements_per_head]` in chronological order.
Use it on the current stream. Release it before borrowing the same field of that layer again.
Never retain a view after the context exits.

A short request returns the queries available since the selected phase began.
A missing layer or a gap inside the requested window yields `None`.
For example, a four-row window cannot include two reused prompt rows that the model did not recompute.
After two fresh prompt rows and two decode rows, `BOTH` returns all four.
Recompute starts a new window. Access through a stale request raises an error.

## Select native fields

The default field is `"q"`. A policy that needs block scales can request both fields.
The model and policy agree on field names and their native layouts.

```python
query_window_spec = QueryWindowSpec(
    layers=(3,), width=16, include_phase=QueryPhase.GENERATION, fields=("q", "scale")
)
```

Borrow both views in the same step. Either view returns `None` if a field lacks matching rows.

```python
windows = self.query_windows
if windows is not None:
    with (
        windows.query_window(request, 3) as q,
        windows.query_window(request, 3, field="scale") as scales,
    ):
        if q is not None and scales is not None:
            self.score(request, q, scales)
```

Capture preserves each tensor's dtype and bits. For packed NVFP4, the stored width counts bytes.
The producer must expose the scales for each token in the same token order as the packed values.
The model owns static calibration constants. Declare any per-token scale as a field.
The checkpoint weight format alone does not determine the Q format.

## Producer support

Each rank observes only its local heads and layers.
Attention-DP workers count steps for their own requests. Policies own any cross-rank scoring or communication.
Disaggregated workers subscribe to their own phase. They do not exchange Q.
Only the context worker applies the reuse cap.
A `BOTH` subscription on separate workers starts a fresh generation window on the decode worker.

| Producer | Available phases |
|---|---|
| Shared `Attention.preprocess_qkv` with materialized post-RoPE Q | Context and generation |
| MLA context before absorption or after a rotary cache append | Context |
| NoPE paged sparse attention, CSA2 shared context, and supported Kimi and DeepSeek projections | Context |

Both prefill modes use the same context producer.
The model can implement `compression_query_sources(layers, fields)`.
It returns a mapping from `(layer, field)` to `QuerySource` at bind time.
This declaration takes precedence over module discovery.
A Modeling V2 ModelCore can bind the requested fields to its prefill and decode targets.
Each source declares its local geometry, dtype and supported phases.
Its `subscribe(stack, record)` callback connects the producer and registers cleanup on the supplied exit stack.
The active target calls `record(tensor)` when the data is ready, or `record(None)` for missing data.
All requested fields of a layer must cover the requested phases on that worker.

For ordinary Q, a layer can also implement `compression_query_source()` or use the native adapters above.
Capture never reconstructs a hidden query or substitutes sparse indexer scores.

## Capture speculative queries

Prefill capture observes the target model. It does not subscribe to the draft network.
Generation capture supports linear MTP, MTP-EAGLE, EAGLE3 and DraftTarget verification.
The compression method must also support the deployment. Tree verification has no generation window.

Each generation step counts one target verification, even when it accepts several tokens.
A selected step contributes the prefix of target input rows that produced the outputs the sampler appended.
For example, two accepted drafts and a bonus token normally contribute three Q rows.
An earlier stop can shorten that prefix. Rejected proposals and the next draft contribute no rows.
Read after the KVCC update or in the finish hook. Verification rows stay private until the sampler confirms them.

Capture excludes context parallelism, prefill CUDA Graphs, and Torch compilation.
Generation capture requires beam width one.
For each layer, storage scales with sequence slots, window width, local heads, and head dimension.
Ordinary generation overlap reserves one extra row per slot.
Speculative generation stages one verification per slot, or two with overlap.
Wrapped reads share a reorder buffer per layer and field.
Decode graphs signal when each subscribed generation field has a stable batch snapshot.
The replay hook routes packed rows on a side stream while later layers run.
The execution stream waits for these writes before it can reuse a snapshot.
When a replay hook is installed, the runner replays one step at a time.
This lets the hook consume each snapshot before the next replay.
