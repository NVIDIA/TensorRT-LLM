<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Query windows for KV cache compression

Declare `query_window_spec` on a compression manager before binding.
KVCC captures the local Q after normalization and positional encoding.
It allocates no query storage and installs no observers if you omit the spec.

```python
from tensorrt_llm._torch.kv_cache_compression.inputs import (
    QueryPhase, QueryReusePolicy, QueryWindowSpec,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheCompressionManager


class Probes(KVCacheCompressionManager):
    query_window_spec = QueryWindowSpec(
        layers=(3, 7), width=64,
        include_phase=QueryPhase.CONTEXT_CHUNK | QueryPhase.GENERATION,
    )

    def should_capture(self, request, phase, step):
        return phase == QueryPhase.CONTEXT_CHUNK or step % 8 == 0

    def on_context_chunk_end(self, requests):
        if self.query_windows is None:
            return
        for request in requests:
            with self.query_windows.query_window(request, 3) as q:
                if q is not None:
                    self.score(request, q)
```

## Select rows and read them

| `QueryPhase` | Retained rows | Read in |
|---|---|---|
| `CONTEXT` (default) | One fixed prompt tail across chunks | `on_context_step_end` |
| `CONTEXT_CHUNK` | Tail of each chunk, including a short final chunk | `on_context_chunk_end` |
| `GENERATION` | Rolling window from the first decode forward | `on_generation_step_end` |
| `BOTH` | Prompt tail followed by generation rows | Either step-end hook |

Choose one prefill mode. Combine `CONTEXT_CHUNK` with `GENERATION` to roll forward from the last chunk.
A decode graph can execute a prompt token. The request phase still determines its window.
With overlap, each callback sees its own batch even if the next forward has run.

Omit `should_capture` to select all steps. KVCC asks once per request and step for all layers and fields.
The fixed prompt decision occurs on the first chunk. Chunk and decode counts start at 1 and restart on recompute.
The example selects each chunk and every eighth decode forward. A skipped step yields `None` and preserves earlier samples.
For consecutive rows, capture every step and apply the interval when scoring. Track user turns in the policy.

Borrow `[tokens, local_heads, stored_elements_per_head]` in chronological order on the current stream.
Use each view only inside its context. Release it before borrowing the same layer and field again.
Short requests return available rows. A gap or missing field yields `None`. A stale request raises an error.

## Handle prefix reuse

A cache hit restores KV only. The default `SKIP_IF_INCOMPLETE` keeps reuse unchanged.
To recompute a required prompt tail, set the following spec on all ranks, including stages without local queries.

```python
query_window_spec = QueryWindowSpec(
    layers=(14,), width=64, end=lambda request: request.orig_prompt_len,
    on_reuse=QueryReusePolicy.RECOMPUTE_WINDOW,
)
```

KVCM caps reuse before scheduling and honors stricter limits, including draft requirements.
For a 321-token prompt and 32-token blocks, it can reuse 256 tokens and compute 65. KVCC keeps 64.
A custom `end` applies only to `CONTEXT`. It must return a stable endpoint even before `on_request_init`.
`should_capture` runs after the claim. The policy still needs `supports_block_reuse()` for reuse.
A missing required source fails binding. A runtime gap can still yield `None`.

## Provide native fields

A model or Modeling V2 ModelCore can implement `compression_query_sources(layers, fields)`.
Return a mapping from `(layer, field)` to `QuerySource` with local geometry, dtype, supported phases and `subscribe(stack, record)`.
Register cleanup on the supplied exit stack. Call `record(tensor)` or `record(None)` from the active target.
Model declarations take precedence. For ordinary Q, a layer can declare `compression_query_source()` or use a native adapter.

| Materialized source | Supported phases |
|---|---|
| Shared `Attention.preprocess_qkv` with post-RoPE Q | Prefill and generation |
| MLA before absorption or after rotary cache append | Prefill |
| NoPE paged sparse attention, CSA2 shared context, supported Kimi and DeepSeek projections | Prefill |

Capture preserves native bits. For packed NVFP4, count stored bytes and request `fields=("q", "scale")` for per-token scales.
Borrow scales with `field="scale"`. All fields need matching rows and phases. Static calibration stays with the model.
Weight precision alone does not determine Q precision. Capture cannot recover hidden Q or use sparse index scores.

## Execution limits

Each rank keeps local layers, heads and requests. The policy owns any communication.
Disaggregated workers exchange no Q. Only the context worker caps reuse. Generation starts a fresh window.
Capture excludes context parallelism, prefill CUDA Graphs and Torch compilation. Generation requires beam width one.

Linear MTP, MTP-EAGLE, EAGLE3 and DraftTarget count one step per target verification.
Only the prefix that produced appended outputs enters the window. Early stops can shorten it.
Read after the KVCC update or in the finish hook. Draft queries and rejected proposals stay out.
The compression policy must support the deployment. Tree verification has no generation window.

Storage scales with slots, width and local row size. Overlap adds one ordinary decode row per slot.
Verification stages one step per slot, or two with overlap. Wrapped reads share scratch space per layer and field.
Decode graphs can still snapshot a skipped step. A replay hook consumes each snapshot before reuse.
Generation copies can overlap later layers on a side stream. An installed hook requires single-step replay.
