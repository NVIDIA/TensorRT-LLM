<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-->

# Multimodal Support in TensorRT LLM

TensorRT LLM supports a variety of multimodal models, enabling efficient inference with inputs beyond just text.

---

## Background

Multimodal LLMs typically handle non-text inputs by combining a multimodal encoder with an LLM decoder. The encoder first transforms non-text modality input into embeddings, which are then fused with text embeddings and fed into the LLM decoder for downstream inference. Compared to standard LLM inference, multimodal LLM inference involves three additional stages to support non-text modalities.

* **Multimodal Input Processor**: Preprocess raw multimodal input into a format suitable for the multimodal encoder, such as pixel values for vision models.
* **Multimodal Encoder**: Encodes the processed input into embeddings that are aligned with the LLM’s embedding space.
* **Integration with LLM Decoder**: Fuses multimodal embeddings with text embeddings as the input to the LLM decoder.

## Per-request processor options

On HTTP chat, send the processor options as an object in `mm_processor_kwargs`.
For aggregated OpenEngine requests, encode that object as a JSON string in
`extra["mm_processor_kwargs"]`.
For example, `{"images_kwargs": {"do_normalize": false}}` disables image
normalization if the model supports it. These options affect cache keys.
For models with a frame selector, the processor selects video frames within
the limits in `media_io_kwargs`. These limits do not bound processor memory use.
Limit or remove `mm_processor_kwargs` from untrusted requests before they reach the server.
See [OpenEngine media preparation](source:tensorrt_llm/grpc/openengine/README.md#media-preparation)
for an example and restrictions on separate prefill and decode workers.

## Mixing image and video representations

Images and videos in the same request can use different scales. For example,
you can pass a floating-point image with a video decoded as `uint8`.
For multiple images or multiple videos, mixing floating-point items with
PIL images or `uint8` items in the same modality raises `ValueError`
regardless of KV block reuse. For videos supplied as frame lists, the check
uses each video's first frame. Individual models still determine which
containers and channel layouts they accept.

Gemma 3 and Gemma 4 use the image processor's rescaling setting for PIL
and NumPy images. With the default setting, supply these images in the
0–255 range. Supply normalized floating-point tensors in the 0–1 range.

The Qwen-VL fast image processor chooses rescaling per image by default. Set
`mm_processor_kwargs={"images_kwargs": {"do_rescale": True}}` for a floating
NumPy image whose values fit in `[0, 1]` but represent byte-scale pixels. For
video, Qwen-VL can choose a single rescale setting for multiple clips. The
item digest includes the resolved setting, so a clip processed at a different
scale gets a different cache key.

Some processors infer channel order or input scale from the first image or
clip. For example, a 3 × 3 RGB video can be read as either channel-first or
channel-last. When containers or channel conventions differ within a modality,
the digest includes the first convention and the conventions present. In
these batches an item can receive a new key even when its pixels match its
standalone output.

Qwen3-VL and Cosmos3 select frames for each video independently.
The cache key includes the source timing and sampling options for each clip.
For clips that you already sampled, set
`mm_processor_kwargs={"do_sample_frames": False}`.

Kimi K2.5 matches the items of a request with a video to the markers in its
prompt. The prompt marks every image and video, or none of them; a request
with videos only may also mark just its first videos, and the others then
follow the last marker as in a prompt without markers. An image has
the framed marker that the chat template writes,
`<|media_begin|>image<|media_content|><|media_pad|><|media_end|>`, and a video
has the model's video placeholder. The shared marker
`<|media_begin|><|media_pad|><|media_end|>`, which `trtllm-serve` writes for
both, takes its modality from `mm_item_order`; without an item order it is an
image when the request has images and a video otherwise. The markers must
follow `mm_item_order` when the request gives one; otherwise the markers set
the order. A prompt without these markers is used as written: it must hold one
`<|media_pad|>` per image and per video chunk, and a request with both images
and videos must give `mm_item_order`. A request whose markers and items
disagree is rejected.

Nemotron-H dynamic tiling divides the available token budget among the
images. Adding an image can change another image's target size. The cache
key includes the chosen size.

The Python API decodes image file paths, HTTP(S) URLs, base64 data URLs and
base64 strings that name no file with the server image loader. For RGB output
it preserves the stored
orientation and composites RGBA transparency onto white. `load_image` and
`load_video` return editable media. A video from `load_video` carries
a digest of its source file in `raw_bytes_hash`, and its cache key uses
that digest and the sampling metadata instead of the frames. Set
`raw_bytes_hash` to `None` after editing the frames.

## Optimizations

TensorRT LLM incorporates some key optimizations to enhance the performance of multimodal inference:

* **In-Flight Batching**: Batches multimodal requests within the GPU executor to improve GPU utilization and throughput.
* **CPU/GPU Concurrency**: Asynchronously overlaps data preprocessing on the CPU with image encoding on the GPU.
* **Raw data hashing**: Leverages image hashes and token chunk information to improve KV cache reuse and minimize collisions.
* **Multimodal preprocessor cache** (off by default): Keeps the preprocessed pixels of an image in the frontend, so a session that sends its screenshots again does not resize and normalize them again. See [Multimodal preprocessor cache](#multimodal-preprocessor-cache).

Further optimizations are under development and will be updated as they become available.

## Multimodal preprocessor cache

Agent sessions send the same screenshots again in every turn. The multimodal preprocessor cache keeps the preprocessed form of each image and reuses it when a later request sends the same image. It is off by default. Set a capacity to turn it on, with `trtllm-serve --mm_preprocessor_cache_max_bytes <size>` or in the LLM API configuration (`0` is off):

```yaml
multimodal_config:
  preprocessor_cache_max_bytes: 4294967296  # 4 GiB
```

The flag and the LLM API arguments also accept size strings such as `4GiB` (binary units). The example gives bytes because the YAML schema of `--config` types the field as an integer, as it does for `encoder_cache_max_bytes`.

The cache covers images for Qwen3-VL, Qwen3-VL-MoE, Qwen3.5 and Qwen4-Exp (including Qwen3.8-Flash-Next). Only processors that override `split_mm_preprocessor_cache_items` support the cache. Other modalities and the standalone multimodal encoder bypass it.

With a nonzero capacity, each frontend logs an INFO message at startup when the cache is on. It logs a WARNING if the model's input processor does not support the cache. The LLM API displays each message only if the configured log level includes it. When metrics are enabled, check `trtllm_multimodal_preprocessor_cache_*` for cache activity.

- The request that reaches the model is the same with the cache on and off. Only the host preprocessing time changes.
- An image is reused when its item digest, the options of the image step and the `cache_salt` of the request are the same. The digest is the one that keys the KV cache and the encoder cache: it covers the encoded bytes, a UUID if the request gives one, the processor configuration of the checkpoint and the `mm_processor_kwargs` of the request.
- Requests without a `cache_salt` share one scope. Chat completions and OpenEngine `Generate` use the salt of the request, and a route that takes no salt, such as the Responses API, uses the scope without one. `LLM.preprocess()` takes `cache_salt` as `LLM.generate_async()` does: pass the same value to both.
- Only images that TensorRT LLM decodes are cached: URLs, base64 data, bytes and file paths. An image that the caller decodes (PIL image, array or tensor) is preprocessed as before.
- The capacity is per `LLM` instance, and each `trtllm-serve` frontend process is one, so `trtllm-serve --num_serve_frontends N` (8 by default) can hold up to N times the value. The caches are not shared between processes, so an image is preprocessed once in each frontend that receives it.
- Memory is taken only as images are stored. In a 16-bit model dtype a preprocessed 1080p image takes 23.9 MiB and a 448x448 image 2.3 MiB, so 4 GiB holds 171 images of 1080p. Size the cache as `sessions x images kept per session x entry size`.
- The capacity bounds what the cache keeps. A request in flight holds its own copy of its images, and memory that the allocator keeps after a copy is released is not counted, so the process can grow by more than the capacity.
- With the metrics options on, `/prometheus/metrics` exposes the hits, misses, evictions, bytes, items and capacity of the cache as `trtllm_multimodal_preprocessor_cache_*`; see [Input processing and encoder metrics](#input-processing-and-encoder-metrics). The time it saves shows in `trtllm_input_processing_seconds{stage="processor"}` on the routes that record that stage. With or without the metrics options, a frontend also logs its hit rate, items and bytes at INFO level, at most once every 30 seconds: a lookup writes the line, so a frontend without lookups logs no hit rate.

Measured on CPU with Qwen3-VL-8B-Instruct, 1080p screenshots and a capacity of 4 GiB (host preprocessing time; no GPU A/B of time to first token was run):

- One frontend, sessions that keep their last 3 screenshots: the median preprocessing time of a request was 0.758 / 0.688 / 0.776 of the time without the cache at 1 / 8 / 64 concurrent sessions, with a hit rate of about 0.72.
- Several frontends: a connection stays on one frontend, so the gain depends on whether a session keeps its connection. This case was replayed, not measured on a server: with the recorded sessions sent through eight independent 4 GiB caches and the last three screenshots kept, the hit rate was about 0.72 with each session on one frontend and about 0.19 with a uniformly random frontend per request. Sharing one cache between the frontends is a planned follow-up.
- A request whose images are all new pays one more copy per image: single-image requests took 1.06 to 1.08 of the preprocessing time without the cache (+0.7 ms per 1080p image at concurrency 1).

## Encoder attention backends

`multimodal_config.encoder_attention_backend` selects a TensorRT-LLM attention backend for each logical encoder. The public values are `VANILLA` (PyTorch scaled dot product attention), `TRTLLM`, and `FLASHINFER`; values are case-insensitive. Image and video inputs share the `vision` encoder.

```yaml
multimodal_config:
  encoder_attention_backend:
    vision: FLASHINFER
```

The same setting is available in the Python API:

```python
from tensorrt_llm import LLM

llm = LLM(
    model="Qwen/Qwen3-VL-8B-Instruct",
    multimodal_config={"encoder_attention_backend": {"vision": "VANILLA"}},
)
```

Omitted entries preserve the model's existing encoder defaults, including inheritance from `attn_backend` where applicable. An encoder override leaves the language model's backend unchanged. Backend availability and supported tensor shapes still depend on the installed kernels and hardware; floating-point differences between backends are expected. `VANILLA` does not support `multimodal_config.encoder_cuda_graph`, so selecting it for an encoder with CUDA graphs enabled fails during configuration.

The table covers every registered multimodal model implementation; model aliases share the same declaration. Image/video share `vision`, and `audio` names a separate encoder. "Not supported" means this option cannot change that encoder's attention backend; it does not mean the model or modality is unsupported. Gemma 4 Unified uses encoder-free projections, and Mllama's vision input is not implemented. The CPU registry test checks this table against each model's explicit `supported_encoder_attention_backends` declaration.

<!-- encoder-attention-backends:start -->
| Model | Logical encoder | Supported backends |
| --- | --- | --- |
| `Cosmos3EdgeModel` | `vision` | Not supported |
| `Cosmos3Model` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `DeepseekV41ForConditionalGeneration` | `vision` | Not supported |
| `Exaone4_5_ForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Gemma3VLM` | `vision` | Not supported |
| `Gemma4ForConditionalGeneration` | `audio` | Not supported |
| `Gemma4ForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Gemma4UnifiedForConditionalGeneration` | None (encoder-free) | Not supported |
| `Glm5NextVLM` | `vision` | `TRTLLM` |
| `HCXVisionForCausalLM` | `vision` | Not supported |
| `KimiK25ForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `KimiK3ForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Llama4ForConditionalGeneration` | `vision` | Not supported |
| `LlavaNextModel` | `vision` | Not supported |
| `MiniCPMV4_6Model` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `MiniMaxM3VLForConditionalGeneration` | `vision` | Not supported |
| `Mistral3VLM` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `MllamaForConditionalGeneration` | `vision` | Not supported |
| `MuseSparkForConditionalGeneration` | `audio` | Not supported |
| `MuseSparkForConditionalGeneration` | `vision` | Not supported |
| `NemotronHMultimodalModel` | `audio` | Not supported |
| `NemotronHMultimodalModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Phi4MMForCausalLM` | `audio` | Not supported |
| `Phi4MMForCausalLM` | `vision` | Not supported |
| `Qwen2VLModel` | `vision` | Not supported |
| `Qwen2_5_VLModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Qwen3MoeVLModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Qwen3VLModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Qwen3_5MoeVLModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Qwen3_5VLModel` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Qwen4ExpForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `Step3p7VLForConditionalGeneration` | `vision` | `VANILLA`, `TRTLLM`, `FLASHINFER` |
| `VilaModel` | `vision` | Not supported |
| `WhisperForConditionalGeneration` | `audio` | Not supported |
<!-- encoder-attention-backends:end -->

For MiniCPM-V 4.6, the selection applies to its TensorRT-LLM attention layers; its fixed window-merger attention is unchanged. The Nemotron-H RADIO vision encoder keeps its `FLASHINFER` default, and `VANILLA` and `TRTLLM` remain selectable.

Supported entries use TensorRT-LLM's `Attention` and apply encoder overrides explicitly. Other encoders keep their fixed implementation, including Hugging Face attention, direct SDPA, and custom attention paths. Overrides for entries marked "Not supported" fail during initialization, even if the requested value is `VANILLA`. Unknown encoder names and unsupported backends also fail during initialization; Hugging Face `attn_implementation` names are not accepted. With `disable_mm_encoder=True`, encoders that the model skips do not use the setting, so text-only runs can reuse a serving configuration.

## Model Support Matrix

Please refer to the latest multimodal [support matrix](../models/supported-models.md#multimodal-feature-support-matrix-pytorch-backend).

### Image and video inputs for Nemotron Shortcut

BF16, MXFP8 and NVFP4 multimodal checkpoints support image chat with the shipped template and raw image captioning. For a raw caption, place `A photo of` on the line immediately
after the `<nemo:img>` placeholder.
The processor uses [OpenCV](#optional-dependencies) to resize images and video frames,
so image requests for this model need that package too.

For video, checkpoints that set `video_temporal_patch_size` in `config.json` support the chat template with a video content item.
When this value `T` is greater than 1, the model packs `T` consecutive frames into one tubelet (repeating the last frame if the final tubelet is incomplete), and each tubelet uses one frame's visual tokens.
A checkpoint with `T > 1` must contain `model.video_patch_conv.weight` and must not set `separate_video_embedder` to `false`.
When decoding video files or paths without caller-supplied sampling overrides, TensorRT-LLM samples video frames uniformly (by default, 2 FPS and up to 64 frames).
The model adds timestamps from the source frame indices to the prompt. Set
`multimodal_config.video_pruning_rate` to `0.0` to keep all visual tokens or
`0.5` to prune half of them.

## Adding a Model

See the [multimodal onboarding guide](../developer-guide/multimodal.md#onboarding-a-model)
for processor metadata, payload selection, model hooks, and encoder/prefill handoff.

## Optional dependencies

Video input decoding uses OpenCV (`cv2`) and is not installed by default. Install it for models with video inputs or image processors that resize with OpenCV (including Nemotron Shortcut):

```bash
pip install opencv-python-headless
```

Text-only workflows (and image-only workflows for models that do not resize with OpenCV) do not require this package.

## Examples

The following examples demonstrate how to use TensorRT LLM's multimodal support in various scenarios, including quick run examples, serving endpoints, and performance benchmarking.

### Quick start

Quickly try out TensorRT LLM's multimodal support using our `LLM-API` and a ready-to-run [example](source:examples/llm-api/quickstart_multimodal.py). The script imports helpers from its sibling file [`quickstart_advanced.py`](source:examples/llm-api/quickstart_advanced.py), so run it from a checkout of the `examples/llm-api/` directory rather than as a single downloaded file:

```bash
# Get the examples directory first; quickstart_multimodal.py imports from
# quickstart_advanced.py next to it.
git clone --depth 1 https://github.com/NVIDIA/TensorRT-LLM.git
cd TensorRT-LLM/examples/llm-api
python3 quickstart_multimodal.py --model_dir Efficient-Large-Model/NVILA-8B --modality image --disable_kv_cache_reuse
```

### OpenAI-Compatible Server via [`trtllm-serve`](../../source/commands/trtllm-serve/trtllm-serve.rst)

Launch an OpenAI-compatible server with multimodal support using the `trtllm-serve` command, for example:

```bash
trtllm-serve Qwen/Qwen2-VL-7B-Instruct  --backend pytorch
```

You can then send OpenAI-compatible requests, such as via curl or API clients, to the server endpoint. See [curl chat client for multimodal script](source:examples/serve/curl_chat_client_for_multimodal.sh) as an example.

`trtllm-serve` renders the chat template itself and marks the resulting `TextPrompt` with `chat_template_applied`, as do the multimodal prompt builders in `tensorrt_llm.inputs.utils`. An input processor that would otherwise apply the chat template to a raw `prompt` should use such a prompt verbatim; see `TextPrompt` in `tensorrt_llm/inputs/data.py`.

### Precomputed embeddings

Qwen2.5-VL, Qwen3-VL and Qwen3.5 accept image and video encoder output computed ahead of time in place of the raw media: `multi_modal_embeddings` in the LLM API (see [Prompt Embeddings](prompt-embeds.md#precomputed-image-and-video-embeddings)) and `image_embeds` / `video_embeds` chat parts in [`trtllm-serve`](../../source/commands/trtllm-serve/trtllm-serve.rst).

### Input processing and encoder metrics

Enable the existing metrics options in the serving YAML:

```yaml
return_perf_metrics: true
enable_iter_perf_stats: true
```

`/prometheus/metrics` exposes these metrics, histograms unless a row says otherwise; `/metrics` serves iteration statistics as JSON.

| Metric | Measurement |
| --- | --- |
| `trtllm_input_processing_seconds{stage="total"}` | Wall time from entry into a chat, completion, encoder, Harmony or Responses handler through synchronous input preparation and request submission, before waiting for generation. Includes message parsing, rendering, media resolution, preprocessing and their waits. |
| `trtllm_input_processing_seconds{stage="media_load"}` | Time awaiting the common media resolver, including concurrent downloads, decodes and worker waits. |
| `trtllm_input_processing_seconds{stage="chat_template"}` | Time awaiting chat template rendering, when rendering is needed. |
| `trtllm_input_processing_seconds{stage="processor"}` | Input processor wall time inside its worker, including tokenization, model preprocessing and hashing. |
| `trtllm_input_processing_queue_seconds` | Wait for an input processor worker, separate from processor execution. |
| `trtllm_media_processing_seconds{stage="download", modality="image"}` | Per-item HTTP(S) download wall time, excluding shared HTTP session initialization. Also supports `audio` and `video`. Local and inline data inputs do not create download observations. |
| `trtllm_media_processing_seconds{stage="decode", modality="image"}` | Per-item decode execution in the common media worker, separate from queue time. Local file decoding includes file IO; inline decoding includes base64 conversion. |
| `trtllm_media_processing_seconds{stage="decode_queue", modality="image"}` | Per-item wait for a media decode worker. |
| `trtllm_media_processing_seconds{stage="decode", modality="other"}` | Per-item decode of a base64 tensor payload, such as an `image_embeds` part, in the common media worker. Its `decode_queue` wait has the same label, and the JSONL key is `media_decode_other`. |
| `trtllm_multimodal_preprocessor_cache_hits_total`, `trtllm_multimodal_preprocessor_cache_misses_total` | Counters: media items that a request looked up in the [multimodal preprocessor cache](#multimodal-preprocessor-cache) and found or did not find. An item that a request holds twice counts once. The hit rate is `rate(hits) / (rate(hits) + rate(misses))`. |
| `trtllm_multimodal_preprocessor_cache_evictions_total` | Counter: items evicted to stay within the capacity. |
| `trtllm_multimodal_preprocessor_cache_bytes`, `trtllm_multimodal_preprocessor_cache_items`, `trtllm_multimodal_preprocessor_cache_max_bytes` | Gauges: bytes and items that the cache holds, and its capacity, each summed over the live frontend processes. An attached `trtllm-serve` frontend that exits leaves these sums; its counters stay. |
| `trtllm_multimodal_encoder_gpu_time_seconds` | Rank-0 CUDA-event elapsed time per encoder call through `MultimodalModelMixin`, including item scheduling, inline encoding and side-stream prefetch. |
| `trtllm_multimodal_encoder_cache_hits_total` | Counter. Lookups of one media item in the multimodal encoder cache that found a stored encoder output. |
| `trtllm_multimodal_encoder_cache_misses_total` | Counter. Lookups of one media item that found no stored output. |
| `trtllm_multimodal_encoder_cache_evictions_total` | Counter. Stored outputs the cache removed, least recently used first, to make room. |
| `trtllm_multimodal_encoder_cache_bytes` | Gauge. Bytes of encoder outputs stored in the cache. |
| `trtllm_multimodal_encoder_cache_items` | Gauge. Entries in the cache, including outputs that are being encoded. |
| `trtllm_multimodal_encoder_cache_max_bytes` | Gauge. Cache capacity in bytes: `multimodal_config.encoder_cache_max_bytes`, or, with item scheduling, the output budget of one encoder iteration when that is larger. |

Input timings are captured in a request context independently of Prometheus. When a route emits a completed executor metrics record, it also carries them in `perf_metrics.input_processing_metrics` in the existing JSONL output (`perf_metrics_output_dir`). Values are seconds: request-level stages use keys such as `total`, `media_load`, `chat_template`, `processor` and `processor_queue`. Per-item times are summed by stage and modality within each request, for example `media_download_image` and `media_decode_image`; these sums can exceed elapsed request time when items overlap. Batched completion inputs share the HTTP request's frontend timings. Anthropic Message Batch items have separate request contexts and JSONL records.

The multimodal preprocessor cache series exist only when the cache does: with a capacity set, for a model whose images it covers. They are totals of the server: every lookup of a frontend counts, on any route, and the per-request records (JSONL, `Server-Timing` and the streaming event) carry no cache counts. A request that skips the cache before the lookup, such as one with images that the caller decoded, counts neither a hit nor a miss. An item that is looked up and then not kept, because it is larger than the capacity or its result cannot be split per item, counts as a miss each time. The time effect of the cache is in the `processor` stage, on the routes that record it (see below).

`/health_generate` probes do not contribute to the input-processing histograms; their request-local timings and existing executor metrics remain available. For Anthropic Messages, `total` starts in the delegated chat handler and excludes Anthropic request conversion and validation. Shared HTTP session initialization remains included in `media_load` and `total`.

Encoder-only servers expose the same Prometheus endpoint and completed-request input timings when metrics are enabled. Applications that configure a `ProcessPoolExecutor` for media loading retain the direct worker submission path; per-worker `decode` and `decode_queue` timings are available only for thread executors.

For selected requests, send `X-TRTLLM-return-metrics: 1` to receive the same values in `Server-Timing`, for example `server_input_total;dur=150.000000` (milliseconds). Streaming responses use the existing `trtllm.perf_metrics` SSE event. These fields survive context/generation worker handoff and remain separate from executor timing and batch-level encoder GPU measurements. Stage histograms include failed attempts; request JSONL records follow the existing completed-request reporting path.

Processor metrics cover the chat and text completion paths that offload preprocessing to the input processor pool. Encoder metrics exclude warmup, cache-only lookups and H2D transfers performed before the encoder call. Calls using precomputed embeddings or legacy paths outside `MultimodalModelMixin` do not produce encoder observations. The count is encoder calls, not requests or media items. The timings describe rank 0; they are not a sum or maximum across GPUs. Completed encoder observations may appear in a later iteration's JSON field, `multimodalEncoderStats.gpuTimesMS`, because collection does not wait for the GPU.

The `trtllm_multimodal_encoder_cache_*` metrics describe the [multimodal encoder cache](../models/supported-models.md#side-streams-and-embeddings-cache). They exist only while cross-request reuse is on. Reuse needs a model that supports the cache and `multimodal_config.encoder_cache_max_bytes` above `0` (the default is 128 MiB). A text-only model, a disabled cache or `disable_mm_encoder` exports none of them.

Hits and misses count lookups of one media item, not requests. `hits / (hits + misses)` is the fraction of counted lookups that found a stored output. It is a lookup ratio, not the share of encoder work saved. To measure what the cache saves, use the number of `trtllm_multimodal_encoder_gpu_time_seconds` observations and client TTFT.

An item that needs no lookup counts as neither a hit nor a miss. A request with precomputed embeddings needs none. With item scheduling, a lookup that finds an output another request is already encoding also counts as neither. So does a lookup that the cache refuses because it has no free room. An item also counts as neither when its prompt tokens are reused from the KV cache before the lookup. Inline encoding skips a request whose media tokens are all reused, but looks up every item of a partly reused request. Item scheduling with KV cache manager V2 skips each item that confirmed KV reuse covers. The `EAGER` scheduling policy can look an item up before reuse is known, and then the item counts. Side-stream prefetch looks items up before reuse is known, so reused items count. Item scheduling with KV cache manager V1 does the same.

An item can be counted more than once. With item scheduling, a request can wait for room in an encoder iteration or in the cache. A scheduling pass can then release items it looked up for that request, hits included. A later pass looks them up again. Under load, hits, misses or both can therefore grow with the number of passes a request waits. An item whose output was released under memory pressure is also looked up again. With item scheduling, an item of a request without content hashes never counts as a hit. It counts as a miss each time the cache reserves room for it. Inline encoding counts such an item as neither. After a side-stream prefetch fails, inline encoding can look its items up again. With inline encoding or side-stream prefetch, some models cannot encode only the missing items of a request. When only some items hit, such a model encodes all items again (Gemma 4 video).

Like the encoder timings, the numbers are rank 0's and not a sum across GPUs. Tensor-parallel ranks hold the same requests, so rank 0 sees every item. With attention data parallelism, each rank caches only the items of its own requests. The gauges hold the values of the latest measured rank-0 iteration. Every measured rank-0 iteration carries the same numbers in the JSON field `multimodalEncoderStats.cache`. Its keys are `hits`, `misses`, `evictions`, `currentBytes`, `itemCount` and `maxBytes`. The counts are cumulative since the cache was created, so the latest record that has the field is enough.

Media loading and chat rendering can overlap. Encoder work can overlap LLM execution. Do not add these histogram averages to reconstruct TTFT or divide a shared encoder call across requests. Use client TTFT and throughput alongside the stage distributions to identify bottlenecks.

[AIPerf server metrics](https://docs.nvidia.com/aiperf/server-metrics/server-metrics-collection) can scrape these metrics without a TRT-LLM-specific adapter. Add the explicit endpoint to your profile command:

```bash
aiperf profile --model MODEL --url http://localhost:8000 \
  --endpoint-type chat --endpoint /v1/chat/completions \
  --server-metrics http://localhost:8000/prometheus/metrics \
  --server-metrics-formats json csv jsonl
```

The histogram sum and count provide total measured time and mean; percentile values are bucket estimates. Grafana can query the same Prometheus series.

### Run with [`trtllm-bench`](../../source/commands/trtllm-bench.rst)

Evaluate offline inference performance with multimodal inputs using the `trtllm-bench` tool. For detailed instructions, see the [benchmarking guide](../developer-guide/perf-benchmarking.md).
