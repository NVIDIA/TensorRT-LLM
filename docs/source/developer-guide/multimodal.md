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
| `MultimodalItemMetadata` | Prompt-ordered item references, optional encoder costs and output lengths, and input partitions. |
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

The worker converts the processor-side `multimodal_input` to C++ fields and
preserves it for resubmission and encoder responses. Persistent encoder
caching lazily reconstructs a Python `MultimodalInput` per request. Selected
inputs copy this wrapper before slicing its hashes. Prefill and termination
cleanup clear the executor-owned copy.

Inline encoding and prefetch write encoder outputs back to the request.
Item-scheduled LLM chunks keep their assembled embeddings local to the forward.
Execution paths retain their CUDA event synchronization responsibilities.

Side-stream prefetch stages a request's encoder inputs, MRoPE positions, and
embeddings on its own CUDA stream. Input preparation of the first chunk that
reads them, through its multimodal embeddings or its MRoPE positions or delta, waits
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
embedding lengths are distinct quantities.

Input preparation publishes the common record directly. The frontend's
`mm_item_order` is consumed during preprocessing; execution reads only
`item_metadata.item_refs`. Output lengths live in
`item_metadata.output_embedding_lengths`. Admission, full-request and selected-item
encoding, cache keys, and encoder output export all read the same record.
The encoder-result boundary exports lengths as lists.

Item refs, costs, and output lengths are immutable tuples. The constructor also
accepts lists. Encoder state references this record without copying its lengths.
Producers fill input partitions before admission and validate contracts at
producer/admission boundaries, avoiding repeated validation per forward.

Use `MultimodalItemPartition.batched(axis)` when each index selects one item.
Use `MultimodalItemPartition.packed(item_lengths, axis)` for concatenated items
with host-side lengths. Both default to axis zero. Use
`MultimodalItemPartition.shared()` for a value that passes through unsliced
and must match across payloads to batch. Contiguous tensor selections can
share storage. Reordered selections may copy. Treat shared input storage as
read-only.

The default `MultimodalModelMixin.encode_multimodal_inputs` runs the model's
`mm_encoder_groups`.
An `EncoderGroup` with `build_batched_input=None` passes the declared fields
to the tower as keyword arguments. Each call batches compatible items of one
modality across requests. It concatenates tensors along the declared item axis
on their existing device and passes a single tensor through directly. Different
non-item dimensions, dtypes, devices, or shared values require separate calls.
A tower that needs a different layout can keep its custom builder. The runtime
restores the embeddings to each request's prompt order.

With encoder data parallelism, each replica batches its assigned items across
requests. For item-scheduled encoding, the scheduler transfers the selected
inputs after placement. When attention-DP ranks share an encoder TP pass,
each owner transfers its inputs before sharing them. Both paths return the
embeddings in scheduler order to the request owner.

The item scheduler and grouped encoders use the token capacity of the startup
encoder batch and the configured encoder item limit. For example, if the
largest dummy image costs 12,100 patches and the budget is 16,384, only one
such image fits. Runtime batches then have a 12,100-patch limit. When startup
skips encoder profiling, the configured token budget applies. Grouped encoders
apply both limits between request payloads. Custom builders split oversized
multi-item requests at item boundaries when the model can select individual
items. An indivisible payload that exceeds a limit or has unknown encoder cost
runs alone.

## Processor Hooks

`BaseMultimodalInputProcessor.get_cache_fingerprint()` snapshots the checkpoint
configuration and fixed preprocessing settings on first use. The same files
give the same fingerprint at any path, except that a remote-code processor's
module name includes its checkpoint directory, so such checkpoints match only
under the same directory name. A processor with a fixed setting outside these
files that changes the encoder output or the item layout overrides it and adds
the setting to the digest, as Nemotron-H does for `video_pruning_rate`.

`get_mm_item_hash_inputs(modality, items, inputs)` returns one mapping per
image or video item with the request-decided values that change what the
encoder gets for the item and that the item, its format, the fingerprint and
the request kwargs do not determine, such as a scale chosen from the other
items of the request. The values are added to the item's hash. `inputs` is
the request as the hashing wrapper holds it before the processor call: the
prompt or prompt token IDs, `mm_processor_kwargs` and the decoded media. The
hook reads the request inputs only, not the processed output. It is not
called for audio. The audio loader keeps the file's sample rate and channels.
No request option changes them. When the processor identifies items, the
loader provides `raw_bytes_hash` for encoded audio. The processor receives
the samples and rate. When you submit an extracted audio track separately,
its hash uses the samples and sample rate. See [multimodal cache identification](../features/kvcache.md#multimodal-uuid-support-for-cache-identification).

The default hook adds nothing. Qwen-VL adds the resolved
`do_rescale` setting. The shared video code includes the sampling options
and source metadata for each clip. Cosmos3-Edge adds the resize bounds
that `per_image_kwargs` gives an image slot. Nemotron-H adds the size
that its token budget leaves a dynamic image.
A value without a canonical encoding keeps its item out of shared entries.
Device normalization is not part of the digest: the device applies the
processor's own normalization, so the encoder input is the same. Item digests
read processor settings only through these two hooks and
`mm_processor_kwargs`.

`decode_videos(inputs)` returns the request with its encoded videos decoded.
The hashing wrapper calls it before it computes the item digests, so every
digest is known before the processor runs. The default decodes video bytes
with the standard decoder. A processor with its own video decoder sets
`decodes_video_bytes` and overrides it, as Kimi K2.5 does. A decoder that
runs inside `__call__` no longer gets the encoded video: the standard decoder
has decoded it by then.

`get_mm_framing_token_ids()` returns the token ID sequences that open and that
close one item of each modality, as `{modality: (openings, closings)}`. The
item search reads it when the processor gave no run counts, also for a prompt
that holds no multimodal special token; the search for attached embeddings,
which covers embedding slots only, does not read it. An item of a declared
modality then runs
from one opening directly before its first embedding slot to one closing
directly after its last one, also where it touches another declared item. A
framing token outside the bounds, such as one that the caller typed into the
text, stays text and is not a part of the item. An empty sequence declares a
side that has no token: the item starts at its first embedding slot, or ends
at its last one. A declaration must meet four conditions, which the search
does not check. Every declared token is also in `get_mm_special_token_ids()`.
An empty sequence is the only sequence of its side. No item starts or
ends with a framed part that holds no embedding slot. The item order and the
lengths that the processor publishes describe the items in the order it
expanded them. An item is not placed when no declared opening stands directly
before its first slot or no declared closing directly after its last one, for
example after prompt truncation cut that token, or when declared sequences of
different lengths match on one side. An item whose bounds enclose a run of
framing tokens without an embedding slot is
still not placed. Nemotron-H declares `<img>` and `</img>` for images and
videos and `<so_start>` and `<so_end>` for audio; a video whose audio the
processor includes ends with `<so_end>`. With EVS a framed part of a video
(a frame, or a group of `video_temporal_patch_size` frames) can hold no
embedding slot: the submitted prompt keeps the slots of all its frames in the
first part until the encoder has pruned them. Nemotron-H then declares no
video bounds and gives the number of framed parts that it wrote for each
video as run counts, with the token count of each part; the sound of a video
counts in its last part. A framing token that stands apart
from those parts is then one run too many, and the request is not placed; one
typed directly after a video comes after the end of its last run and stays
text. Step3.7-VL declares `<patch_start>` and
`<im_start>` as the openings of an image, whose patch blocks are optional,
and `<im_end>` as its closing. The Hugging Face Mistral processor declares an
image without an opening that closes with `[IMG_END]`. MiniMax M3 VL declares
its vision start and end tokens for images and videos. Nemotron Shortcut
declares images and videos without an opening that close with the image end
token; with EVS a video holds embedding slots only and has no closing
either. The default declares none.

`BaseMultimodalInputProcessor.find_mm_item_positions` maps the media items to
their token runs in the expanded prompt. It returns `None` when the available
markers and output lengths cannot identify every item. An item can be placed
only when the search can tell its modality's token from the others, or when the
item metadata gives the prompt order and exact output embedding lengths, and
only when the prompt agrees with them. The search
reads a modality's token only from `config.<modality>_token_id` or
`config.<modality>_token_index`. Phi-4-MM has one token per modality that its
config does not name this way, so its processor declares the order and the
lengths of its items instead. Items that share one token
group are cut in item order by those lengths, or one token each when the group
holds exactly one token per item. One item owns every placeholder
of the prompt and needs no length; a length that the metadata gives must still
match. Run counts that the processor gives place its items by their runs;
without them, items with a framing declaration are bounded by it as described
above.
With item identity on, a request is rejected with a `ValueError`
that names the processor and the items when its items cannot be placed: several
items that share a token group without declared lengths, unless the group holds
exactly one token per item, mixed modalities that share a token group without
an item order, an order, lengths or run counts that disagree with the prompt, a
declared item without its bounds when the processor gave no run counts, or,
without a framing declaration, an item next to a framing token that stands
apart from its placeholders, such as one typed into the text. Item identity,
and with it this placement check, is off for a processor that does not derive from
`BaseMultimodalInputProcessor`, such as Whisper, for one whose first hashing
attempt failed, and for a request with a modality outside image, video and
audio. A `BaseMultimodalInputProcessor` that returns no multimodal data for the
image, video or audio items of a request is rejected with item identity on or
off. The item order comes from
the request's `mm_item_order` or from the `item_refs` of the item metadata.

Processors implement
`get_mm_item_metadata(prompt_token_ids, multimodal_data, mm_item_order=None)` and
return `MultimodalItemMetadata`. Generic preparation supplies prompt order and
known output lengths. Model processors can add encoder costs and input partitions.
Media that still need encoding must come from `LLM.preprocess()`.

You can submit each result once, directly or after serialization and
restoration while the producing process is alive, and build token-only
inputs by hand. A full-request encoder can determine output lengths during
forward. When a model declares `mm_encoder_groups`, admission requires exact
per-item output lengths for media that need encoding in those groups. Overrides
of `validate_multimodal_request_data` should call
`super().validate_multimodal_request_data(mm_data)` to keep this check. Models
that derive item views from native inputs can build their groups inside
`encode_multimodal_inputs`. The standalone encoder also requires exact output
lengths at admission to export per-item embeddings.

Unknown costs or output lengths remain `None`. Models can supply item order and
output lengths with `encoder_token_lengths=None` and keep full-request encoding.
Model capability and configuration decide whether items are scheduled separately.

Custom processors must use this common hook and type. The former
`get_mm_encoder_item_metadata` hook, `MultimodalEncoderItemMetadata` tuple, and
Params order/length fallbacks have been removed.

A processor that accepts caller-attached embeddings (`multi_modal_embeddings`)
stores the same record in the `multimodal_data` that
`_attach_multimodal_embeddings_impl` returns, under
`MULTIMODAL_ENCODER_ITEM_METADATA_KEY`, with the number of attached embeddings
per item in `output_embedding_lengths`. The wrapper keys each item by the content
of its embeddings, any accompanying metadata (such as Qwen-VL's `image_grid_thw`,
which sets the item's positions), its processing settings, and its `multi_modal_uuids` entry when one
is given, so KV-cache reuse matches only identical embeddings. Attached
requests fail for a processor that returns no record. Llama 4 is an exception
for reuse because its forward keeps cached embeddings. A request
that reuses the blocks of an identical attached image fails in
`fuse_input_embeds` with a token-count mismatch.

The processor accepts dense FP16, BF16 and FP32 embeddings whose logical size
in bytes fits in their backing storage. Calling `expand()` on a smaller tensor
can produce a view that exceeds this limit. Every value must be
finite and have an absolute value at most 1024. After
`_attach_multimodal_embeddings_impl`, each item's embedding must be 2-D with
its `output_embedding_lengths` entry as the first dimension, all items must
have one width, and the prompt must have one embedding slot per embedding
vector.
`trtllm-serve` also limits the serialized embeddings of one request to
`TRTLLM_MM_EMBEDS_MAX_BYTES` (256 MiB by default). Each archive counts as at least
64 KiB. The request byte limit also applies. The LLM API accepts larger in-process tensors.

## Media preparation limits

HTTP chat, Responses, the HTTP encoder, cache truncation and OpenEngine share these fixed request limits.

- Each request can load 64 raw images, videos and audio clips in total.
  Repeated items and earlier messages count.
- Each request can retain 4 GiB of decoded media. The peak allowance is 8 GiB,
  including temporary buffers. Count RGB pixels, decoded audio samples, and audio
  extracted from videos. An RGB image uses three bytes per pixel.

HTTP starts raw media loads concurrently. Each load reserves bytes before decode.
The thread count
(`--num_media_load_workers`) limits worker concurrency. HTTP has no limit on
decoded bytes across requests. Each concurrent request can use its full allowance.

Cache truncation renders the retained conversation first and the full conversation second.
Each render has its own limits. Only token IDs pass between renders.

OpenEngine allows eight concurrent loads per request. It downloads media before
waiting for a preparation slot. Workers unpack and decode inline media in the slot.
`TRTLLM_OPENENGINE_MEDIA_PREPARATION_LIMIT` allows four concurrent preparations
by default. Text requests bypass the queue. Cancellation during decoding
holds the slot until pending workers finish.

The limits exclude encoded requests and downloads, codec state, allocator
overhead, processor output and engine memory.

An excessive request returns HTTP 400 or gRPC `INVALID_ARGUMENT` before
submission. Reduce the number of items, image resolution or video frame count.
For example, 690 full HD RGB frames fit in 4 GiB without other media.
The `video.max_decoded_frame_bytes` value in `--media_io_kwargs` limits the
peak for each clip. An HTTP chat request can lower that limit with its own
`media_io_kwargs`. With separate OpenEngine prefill and decode servers, prefill
rejects per-request video options and decode ignores them. Set the same video
options on both servers. `mm_embedding_serve` has no `--media_io_kwargs` option.
The request peak still applies.

## Reuse tokenized media prompts

For processors that expand media placeholders before tokenization, use the
[prefix-tokenization cache](../features/prefix-tokenization-cache.md#media-requests)
to reuse unchanged segments.

1. Define a private `MediaTokenizer` subclass beside the input processor.
2. Set `_markers` to the segment delimiters and `_media_markers` to the media delimiters used for warnings.
3. Check the processor and tokenizer classes in `_supports`.
4. Implement `_try_encode` for the options that preserve the original token IDs, masks and return type.
5. Return `None` for other calls so the original tokenizer handles them.
6. Set the input processor's `media_tokenizer` class attribute to the adapter class.
7. Set `supports_tokenization_cache = True`.
8. Accept `enable_tokenization_cache` in the constructor.
9. When caching is enabled, call `_init_media_tokenization_cache(processor)` after the processor loads.

A subclass inherits the adapter. Set `media_tokenizer = None` if its processor
cannot use that adapter. Check that encoding each segment independently gives
the same IDs as encoding the full prompt, including adjacent added tokens.

## Video frame selection

One frame plan decides which source frames a video delivers. The loader runs
it before it decodes an encoded file, and `prepare_video_inputs` runs it on a
complete clip that arrives decoded, so a video URL and the same video decoded
in full give the same frames unless the media cap is lower. The HF processor
then gets the delivered frames with `do_sample_frames=False` and one source
record per clip: the source frame count, the source FPS and the source index of
each delivered frame. Timestamps, M-RoPE positions and cache keys come from
that record.

A model opts in with one declaration on its input processor:

```python
from tensorrt_llm.inputs.video import VideoFrameSampler


class MyInputProcessor(BaseMultimodalInputProcessor):
    video_frame_sampler = VideoFrameSampler()
```

`VideoFrameSampler()` runs the checkpoint's HF `sample_frames` on a copy of
the video processor. `VideoFrameSampler(default_enabled=False)` keeps the
frames of a decoded clip unless the request asks for sampling (Cosmos3). A
rule whose cost scales with the source frame count, which the container header
sets, needs a subclass that overrides `select` (GLM5-Next). Without a
declaration, the loader decodes uniform frames and the processor keeps them.

| Option | Meaning | Precedence |
|---|---|---|
| `media_io_kwargs.video.num_frames` | The most frames decoded from one video. Zero or less sets no cap. | The request, the server's `--media_io_kwargs`, the model's `get_preferred_media_io_kwargs()`, then 10 (8 in `default_multimodal_input_loader`). |
| `media_io_kwargs.video.fps` | The most frames decoded per source second. Zero or less sets no cap. | As above. The default is 30. |
| `mm_processor_kwargs` `num_frames` or `fps` | The target of the model's rule, in HF meanings. Set at most one. | The request's target replaces the checkpoint's. |
| `mm_processor_kwargs` `min_frames`, `max_frames` | The range of the rule's frame count. | The request, then the checkpoint. |
| `mm_processor_kwargs` `do_sample_frames` | Whether the model's rule runs. Null means false. | The request, then on when the request sets a target, then the model's declaration, then the checkpoint. |
| `mm_processor_kwargs` `video_metadata` | Source records of the request's videos, in order. NumPy scalars give the clip a private scope that prevents KV block and encoder output reuse, while Python numbers allow sharing. | A record with only `fps`, `duration`, `width` or `height`, or with a `total_num_frames` equal to the clip's source frame count, updates the decoder's record, and a clock it gives applies before the frames of a file are selected. One with another `total_num_frames` or with `frames_indices` replaces it. |

With a byte limit (`max_decoded_frame_bytes`), the loader rejects
selections above 32,768 frames. HTTP chat, Responses and OpenEngine always set a byte limit.

The media options are caps: the cap lowers the rule's own `num_frames` and
`max_frames`, so the rule still places the frames, and a cap never adds
frames. Some other serving engines treat fps as a target; here a target rate
goes in `mm_processor_kwargs.fps`. Each `mm_processor_kwargs` option above can
be given directly or in `videos_kwargs`, and both spellings give the same cache
key. As in HF, a `videos_kwargs` mapping keeps other direct options, such as
`do_resize`, from applying to videos, and the cache key keeps that difference.
A clip that arrives already sampled keeps its frames: the options apply
to encoded videos and to complete clips, which hold every source frame in
order or carry neither a source frame count nor source indices. A decoded clip
has no media cap.

A rate needs the source clock. A decoded clip whose record has neither FPS nor
duration keeps its frames under a rate target; the HF rule of the Qwen3-VL
family assumes 24 FPS instead. GLM5-Next samples by rate: a `num_frames` target
turns its rule on, and the checkpoint's rate still places the frames.

The generic `load_video()` helper decodes uniform frames. A caller with model
context, such as the Video-MME evaluator, passes
`select_video_frames=INPUT_PROCESSOR_REGISTRY.video_frame_selector(llm.input_processor, mm_processor_kwargs, clip)`,
where `clip` is the video's position among the request's videos.
trtllm-serve's chat route, `default_multimodal_input_loader(mm_processor_kwargs=...)`
and `async_build_multimodal_prompt(input_processor=...)` bind it themselves.

### Qwen3-VL video normalization and encoder scheduling

Use `vision_gpu_normalize=True` to transfer eligible RGB pixels as `uint8`.
The vision encoder rescales and normalizes these pixels on the GPU.
Qwen3-VL accepts RGB PIL frames and NumPy `uint8` frames in HWC order with a
compatible processor. It checks the original `mm_processor_kwargs` for
normalization eligibility before it sends pixels to the encoder.

When the executor uses strict protobuf IPC, the frontend normalizes pixels on
the CPU. The protocol cannot carry the data types in `VisionNormalization`.
This also applies to a standalone `MultimodalEncoder` with a strict IPC proxy.

Video sampling options preserve eligibility. Set `do_sample_frames`, `fps`,
`num_frames`, `min_frames`, `max_frames`, or `video_metadata` directly in
`mm_processor_kwargs` or in its `videos_kwargs` dictionary. Specify each key
only once. For example, `{"fps": 4.0, "videos_kwargs": {"max_frames": 32}}`
limits the sample to 32 frames. Other options, including pixel overrides such
as `do_rescale` or `image_mean`, select host processing.

This B300 example enables `EAGER` on one GPU. The scheduler advances
encoder work for active requests before it checks the language model's
token budget. Pass `**video_kwargs` to `LLM`.

```python
from tensorrt_llm.llmapi import MultimodalConfig

video_kwargs = {
    "multimodal_config": MultimodalConfig(
        vision_gpu_normalize=True,
        encoder_scheduling_policy="EAGER",
    ),
    "encoder_max_num_tokens": 98304,
}
```

This single-GPU B300 example budgets 98,304 vision tokens before spatial merging.
Tune `encoder_max_num_tokens` for your video sizes and available memory.
Set the language model's `max_num_tokens` separately.

The default encoder cache targets 128 MiB per rank. Requests that repeat
the same media can reuse cached vision embeddings. If each request uses a
different video, you can set `encoder_cache_max_bytes=0` in
`MultimodalConfig` to disable cross-request reuse.

## Onboarding a Model

Follow [Adding a New Model](../models/adding-new-model.md) for model definition,
weight loading, and registration. This section covers the additional multimodal
processor and execution contracts.

Start with full-request encoding and add item scheduling only when the model
can encode its items independently. Use these contracts rather than inventing
encoder costs or inferring item axes from matching tensor sizes.

| Capability | Required information |
|---|---|
| Common request metadata | `item_refs` in prompt order. Unknown encoder costs and output lengths stay `None`. |
| Grouped output assembly | Exact `output_embedding_lengths` to split and reorder embeddings. |
| Item scheduling | Exact positive `encoder_token_lengths`, output lengths, and an item-selection implementation. |
| Persistent item caching | Output lengths and stable content/processor hashes. Partial hits also require correct item selection. |

Setting `disable_mm_encoder: true` makes a worker reject raw image, video, and
audio input during prefill; only that request fails.
`TLLM_MULTIMODAL_DISAGGREGATED=1` sets the flag on every worker except the
dedicated encoder worker (`mm_encoder_only`). Text and position or grid metadata
pass this admission check, except that a Modeling V2 target rejects every media
entry. A model must declare `support_mm_disagg` to accept attached embeddings on
such a worker, as Llama 4 does. Encoder/prefill handoff also requires the
processor's prefill hook and the `support_multimodal_disaggregated` decorator.

The flag also turns off the encoder cache, item scheduling, and the default
encoder memory profile. Models that read it skip building their encoder. Some
implementations still load encoder weights, including Gemma 3 and 4,
MiniCPM-V 4.6, Phi-4-MM, Whisper, and MiniMax-M3 VL (including M3.1 DEP). VILA
builds its tower in the input processor. These workers still reject raw media.

Startup profiling calls `get_dummy_mm_data` directly, bypassing the normal
processor wrapper. For grouped encoders, its returned data must include the
common `MultimodalItemMetadata` record with item references and exact output
lengths.

For example, a processor for a full-request audio encoder can return:

```python
return MultimodalItemMetadata(
    item_refs=[("audio", 0)],
    encoder_token_lengths=None,
    output_embedding_lengths=[num_output_embeddings],
)
```

This supports output assembly without declaring schedulable encoder costs.
If output lengths are unknown too, the model must resolve them before using
grouped assembly or item caching. A model-specific full-request encoder can
compute those counts from its result. Metadata alone never enables scheduling.

To opt in, the model sets `supports_mm_encoder_item_scheduling = True`, supports
item selection, and either declares encoder groups or overrides
`encode_multimodal_inputs`. The engine also checks `disable_mm_encoder`, the
scheduling policy, and supported combinations in `mm_item_scheduling_enabled()` and
`validate_mm_encoder_scheduling_compatibility()`. Under item scheduling, missing
costs or output lengths fail admission; they do not silently switch one request to
full-request encoding. Keep the capability disabled until the model can supply
the complete scheduling contract.

### Selecting Unusual Payloads

Declare `input_partitions` for ordinary batched, packed, and shared fields.
For example, two audio items with two and one clips use:

```python
input_partitions = {
    "audio": {
        "input_audio_features": MultimodalItemPartition.packed((2, 1)),
        "feature_attention_mask": MultimodalItemPartition.packed((2, 1)),
        "audio_num_clips": MultimodalItemPartition.batched(),
    },
}
```

If a payload has multiple item axes, nested variable-length structures, or
selection that must rebuild sibling fields, override
`build_multimodal_encoder_input(param, local_item_indices, modality)`. Return a
new execution `MultimodalParams` view and leave the request's payload and cache
references intact. The mixin then slices the common item metadata and hashes
using prompt-global indices. Payload indices and prompt indices can differ:
for `[('video', 0), ('image', 0)]`, the image has local index `0` and prompt
index `1`.

Returning `None` from `get_multimodal_item_partitions` uses the existing
packed/stacked compatibility selector. New models should declare partitions or
override selection explicitly; the compatibility selector cannot describe an
arbitrary model layout. An empty partition dict means every field is shared,
so it is appropriate only when selecting an item requires no payload changes.

### Item Boundaries and Model Hooks

An item is the smallest independently encodable unit, not necessarily one
uploaded media object. Several crops, frames, or audio clips can belong to one
item. A common item reference names one modality. Keep coupled audio/video
data in one model-owned payload under that item's modality, or keep full-request
encoding if independent item execution is not possible. Separate audio and
video references imply that either may be selected independently.

Use `after_full_multimodal_embeddings` for request-level preparation after
cache lookup or encoding. A mixed batch containing item-scheduled chunk outputs
already gathers the active embeddings. Use `after_active_multimodal_embeddings`
for transforms that depend on the active embeddings,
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
If `LLM.preprocess` or `LLM.generate_async` raises during frontend setup before
executor submission, it releases the multimodal exports carried by
`disaggregated_params` (or `inputs.multimodal_params`); callers must not
resubmit or release them again.
Custom E/P hooks must follow the tuple return contract. Review Python hook
compatibility separately from transport fields when changing this interface.

These contracts do not change the supported model/modality matrix or impose a
common batching policy on every model.
