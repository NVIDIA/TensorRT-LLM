<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# Multimodal Request Data

Multimodal preprocessing and execution share `MultimodalParams`, defined in
[inputs/multimodal.py](source:tensorrt_llm/inputs/multimodal.py).

| Type or member | Responsibility |
|---|---|
| `MultimodalParams.multimodal_data` | Processed model inputs, embeddings or shared-tensor handles, and model-specific auxiliary data. |
| `MultimodalParams.item_metadata` | Reads the single `MultimodalItemMetadata` record in `multimodal_data`. |
| `MultimodalItemMetadata` | Prompt-ordered item references, optional encoder costs and output row counts, and input partitions. |
| `MultimodalItemPartition` | Describes one field's item axis and optional packed lengths, inside `item_metadata.input_partitions`. |
| `MultimodalInput` | Hashes, prompt positions, and exact runs converted into existing C++ request fields. |
| `MultimodalRuntimeData` | Derived information for the current LLM forward or prefill chunk. |
| `MultimodalEncoderRequestState` | Request-owned readiness and cache references; reads lengths from the admitted item metadata. |

## Process Boundaries and Ownership

```text
Main / input processor
  -> prompt token IDs + MultimodalParams (processed data and item metadata)
Worker handoff
  -> restore tensors; convert MultimodalInput to C++ request fields
Executor / LlmRequest.py_multimodal_params
  -> admission creates encoder_state where item scheduling is supported
  -> encoder selection creates Params views with selected data and metadata
  -> LLM forward creates Params views with embeddings and chunk runtime
  -> executor cleanup releases request-owned cache references
```

Only the request Params own `encoder_state` cache references. Execution views
leave that state unset, and request Params leave `multimodal_runtime` unset.
The model owns the `TensorLRUCache`; the executor owns request cleanup.
Text-only requests do not need a Params aggregate. Live cache references and
CUDA events stay in the executor rather than the cross-process payload.

The worker clears the processor-side `multimodal_input` after converting it to
C++ fields. Persistent encoder caching lazily reconstructs one Python
`MultimodalInput` per request. Selected inputs copy this wrapper before slicing
its hashes, and prefill/termination cleanup clears it.

Inline encoding and prefetch write encoder outputs back to the request.
Item-scheduled LLM chunks keep their assembled embeddings local to the forward.
Execution paths retain their CUDA event synchronization responsibilities.

Side-stream prefetch stages a request's encoder inputs, MRoPE positions, and
embeddings on its own CUDA stream. Input preparation of the first chunk that
reads them, through its multimodal rows or its MRoPE positions or delta, waits
for the prefetch event and calls `record_stream` on every CUDA tensor in the
request's multimodal data. A chunk that reads none leaves the event on the
request.
Later chunks then read them without their own wait, and cleanup may drop them
while forward-stream reads are still queued.

With KV cache manager V2, a request's encoder-cache references are released
as each chunk completes. When KV reuse starts the prefill past items that were
already bound, context-chunk item selection releases them first; whole-request
selection keeps them until the request's next chunk completes.

## Item Metadata and Selection

`item_refs` identifies processed items by modality and modality-local index, in
prompt order. A processed item is not necessarily one original media object or
one tensor. Prompt token counts, physical encoder token costs, and output
embedding rows are distinct quantities.

Input preparation publishes the common record directly. The frontend's
`mm_item_order` is consumed during preprocessing; execution reads only
`item_metadata.item_refs`. Output row counts live in
`item_metadata.output_embedding_lengths`. Admission, full-request and selected-item
encoding, cache keys, and encoder output export all read the same record.
The encoder-result boundary exports lengths as lists.

Item refs, costs, and output rows are immutable tuples; the constructor also
accepts lists. Encoder state references this record without copying its lengths.
Producers fill input partitions before admission and validate contracts at
producer/admission boundaries, avoiding repeated validation per forward.

Partitions describe how to select processed fields: shared fields have no item
axis, batched fields have an item axis, and packed fields also provide host-side
per-item lengths. Contiguous tensor selections can share storage; reordered
selections may copy. Treat shared input storage as read-only. Model hooks and
`EncoderGroup` still own compatible batching, padding, masks, encoder arguments,
and output fusion.

## Processor Hooks

Generic preparation supplies the prompt order and output embedding lengths.
A processor can refine these facts with
`get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order=None)`.
Preparation rejects conflicts with the known prompt layout.

A processor for independently encodable items implements
`get_mm_input_partitions(processed)`. Its argument is the processed
`multimodal_data` dictionary. Return a mapping from each raw modality to a
`MultimodalItemPartition` for **every** field in that modality. The base
implementation returns `None` and keeps whole-request encoding. An override
can also return `None` for a request that requires inline encoding.

The default encoder cost is the packed length of each item, or one for a
batched layout. If packed fields use different lengths or the physical work
uses different units, supply `encoder_token_lengths` in the common item
metadata. Gemma4 charges padded patch slots for video frames, Pixtral charges
patches inside each image's true size, and DeepSeek-V4.1 charges the patches
in each item of its image list.

Custom processors must use this common hook and type. The former
`get_mm_encoder_item_metadata` hook, `MultimodalEncoderItemMetadata` tuple, and
Params order/length fallbacks have been removed.

A processor that accepts caller-attached embeddings (`multi_modal_embeddings`)
stores the same record in the `multimodal_data` that
`_attach_multimodal_embeddings_impl` returns, under
`MULTIMODAL_ENCODER_ITEM_METADATA_KEY`, with each item's attached rows as
`output_embedding_lengths`. The wrapper keys each item by the content of those
rows, by any metadata passed with them (such as Qwen-VL's `image_grid_thw`,
which sets the item's positions), and by its `multi_modal_uuids` entry when one
is given, so KV-cache reuse matches only identical embeddings. Attached
requests fail for a processor that returns no record. Llama 4 is an exception
for reuse: its forward does not drop the cached embedding rows, so a request
that reuses the blocks of an identical attached image fails in
`fuse_input_embeds` with a token-count mismatch.

## Onboarding a Model

Follow [Adding a New Model](../models/adding-new-model.md) for model definition,
weight loading, and registration. This section covers the additional multimodal
processor and execution contracts.

Start with full-request encoding and add item scheduling only when the model
can encode its items independently. Use these contracts rather than inventing
encoder costs or inferring item axes from matching tensor sizes.

| Capability | Required information |
|---|---|
| Common request metadata | `item_refs` in prompt order. Unknown encoder costs and output rows stay `None`. |
| Grouped output assembly | Exact `output_embedding_lengths`; `EncoderGroup` needs them to split and reorder rows. |
| Item scheduling | `get_mm_input_partitions` for every processed field, exact output embedding lengths, and `encoder_token_lengths` when the encoder's work is not the packed length or one per batched item. |
| Persistent item caching | Output embedding lengths and stable content/processor hashes. Partial hits select misses through the declared partitions; a request without them is encoded in full. |

Startup profiling calls `get_dummy_mm_data` directly, bypassing the normal
processor wrapper. For grouped encoders, its returned data must include the
common `MultimodalItemMetadata` record with item references and exact output
row counts.

For example, a processor for a full-request audio encoder can return:

```python
return MultimodalItemMetadata(
    item_refs=[("audio", 0)],
    encoder_token_lengths=None,
    output_embedding_lengths=[num_output_rows],
)
```

This supports output assembly without declaring schedulable encoder costs.
If output row counts are unknown too, the model must resolve them before using
grouped assembly or item caching. A model-specific full-request encoder can
compute those counts from its result. Metadata alone never enables scheduling.

For a `MultimodalModelMixin` model, implementing the partition hook on its
`BaseMultimodalInputProcessor` enables item scheduling. The engine uses the
atomic-item and output capacity hooks to size the encoder and its cache before
requests arrive. With pipeline parallelism or side-stream prefetch, `DEFAULT`
uses inline encoding and `EAGER` rejects the configuration. `DISABLED` selects
inline encoding directly. The inline encoder can still reuse cached items.

### Selecting Unusual Payloads

`get_mm_input_partitions` declares every field of each raw modality in the
request, and the wrapper rejects a field it does not declare. For example, an
audio-only processor whose features and masks are packed by clip can declare
two clips for the first item and one for the second. The normalization
coefficients are shared even if their first dimension happens to match the
number of items. A processor that also emits images or video returns an entry
for each of those modalities too.

```python
def get_mm_input_partitions(self, processed):  # audio-only processor
    audio = processed.get("audio")
    if audio is None:
        return None
    clips = MultimodalItemPartition(item_lengths=tuple(audio["audio_num_clips"].tolist()))
    return {"audio": {
        "input_audio_features": clips,
        "feature_attention_mask": clips,
        "audio_num_clips": MultimodalItemPartition(),
        "normalization": MultimodalItemPartition(item_axis=None),
    }}
```

The packed clip lengths make the default cost one per clip. If the encoder's
work grows with the number of frames, return those per-item frame counts as
`encoder_token_lengths` from `get_mm_item_metadata`.

If a payload has multiple item axes, nested variable-length structures, or
selection that must rebuild sibling fields, override
`build_multimodal_encoder_input(param, local_item_indices, modality)`. Return a
new execution `MultimodalParams` view and leave the request's payload and cache
references intact. The mixin then slices the common item metadata and hashes
using prompt-global indices. Payload indices and prompt indices can differ:
for `[('video', 0), ('image', 0)]`, the image has local index `0` and prompt
index `1`.

### Item Boundaries and Model Hooks

An item is the smallest independently encodable unit, not necessarily one
uploaded media object. Several crops, frames, or audio clips can belong to one
item. A common item reference names one modality. Keep coupled audio/video
data in one model-owned payload under that item's modality, or keep full-request
encoding if independent item execution is not possible. Separate audio and
video references imply that either may be selected independently.

Use `after_full_multimodal_embeddings` for request-level preparation after
cache lookup or encoding. Its tensors are not always full-request tensors: a
mixed batch containing item-scheduled chunk outputs already gathers active
rows. Use `after_active_multimodal_embeddings` for row-dependent transforms,
such as splitting Qwen3-VL deepstack features, immediately before fusion.

Model-specific auxiliary values belong in `multimodal_data`. Declare their
selection rules alongside the primary fields, or rebuild them in the custom
selection hook. Add a field to `MultimodalItemMetadata` only when shared
preprocessing/execution consumers need it, and update validation, `select()`,
producer merging, and process-handoff tests together. Keep lengths and
partitions as host metadata; CUDA-to-host copies can synchronize even when
written as `.cpu().tolist()`.

## Encoder/Prefill Handoff

For encoder/prefill disaggregation (E/P), model processor hooks return
`(prompt_token_ids, MultimodalParams)`. Use `MultimodalParams.from_embeddings`
to attach embeddings or shared-tensor handles. See
[inputs/registry.py](source:tensorrt_llm/inputs/registry.py) for the hook contract.

`DisaggregatedParams` remains the transport envelope used by external
orchestrators such as Dynamo. The prefill processor still rebuilds model-specific
prompt layout; its local Params result does not replace the wire protocol.
Custom E/P hooks must follow the tuple return contract. Review Python hook
compatibility separately from transport fields when changing this interface.

These contracts do not change the supported model/modality matrix or impose a
common batching policy on every model.
