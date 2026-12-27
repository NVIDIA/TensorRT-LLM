# Copyright 2024-2026 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# This file is based on official VILA: https://github.com/NVlabs/VILA/
# and s2wrapper: https://github.com/bfshi/scaling_on_scales

import functools
import math
import os
from typing import (Any, Callable, Dict, List, NamedTuple, Optional, Tuple,
                    TypedDict, Union, cast)

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from einops import rearrange
from PIL import Image
from torchvision.transforms import Normalize, Resize, ToTensor
from transformers.image_processing_backends import TorchvisionBackend

from tensorrt_llm._torch.modules.embedding import Embedding
from tensorrt_llm.inputs.multimodal import (MultimodalParams,
                                            get_multimodal_item_metadata)
from tensorrt_llm.inputs.multimodal_data import MEDIA_MODALITIES
from tensorrt_llm.logger import logger


class VisionNormalization(NamedTuple):
    """Processor statistics shared with vision encoder input preparation."""

    rescale_factor: float | None
    image_mean: tuple[float, ...] | None
    image_std: tuple[float, ...] | None
    out_dtype: torch.dtype
    compute_dtype: torch.dtype | None = None


def vision_normalization_from_processor(
        frames: list[Any], processor: Any,
        out_dtype: torch.dtype) -> VisionNormalization | None:
    """Describe elementwise normalization for RGB PIL or uint8 HWC frames."""
    # Workers reconstruct the table, so the processor must use the shared backend.
    uses_shared_backend = all(
        getattr(getattr(processor, name, None), "__func__", None) is getattr(
            TorchvisionBackend, name)
        for name in ("rescale_and_normalize", "rescale", "normalize"))
    if not uses_shared_backend:
        return None
    if not (processor.do_rescale or processor.do_normalize):
        return None
    rgb_frames = frames and all(
        (isinstance(frame, Image.Image) and frame.mode == "RGB") or
        (isinstance(frame, np.ndarray) and frame.dtype == np.uint8
         and frame.ndim == 3 and frame.shape[-1] == 3) for frame in frames)
    if not rgb_frames:
        return None
    return VisionNormalization(
        rescale_factor=processor.rescale_factor
        if processor.do_rescale else None,
        image_mean=((processor.image_mean, ) * 3 if np.isscalar(
            processor.image_mean) else tuple(processor.image_mean))
        if processor.do_normalize else None,
        image_std=((processor.image_std, ) * 3 if np.isscalar(
            processor.image_std) else tuple(processor.image_std))
        if processor.do_normalize else None,
        out_dtype=out_dtype,
        compute_dtype=torch.get_default_dtype(),
    )


@functools.lru_cache(maxsize=32)
def _vision_pixel_lookup_table(
    normalization: VisionNormalization,
    device: torch.device,
    channels: int,
    default_dtype: torch.dtype,
) -> torch.Tensor:
    """Precompute processor outputs for every uint8 value of each channel."""
    values = torch.arange(256, dtype=default_dtype,
                          device="cpu").expand(channels, 1, -1)
    image_mean, image_std = normalization.image_mean, normalization.image_std
    if normalization.rescale_factor is not None and image_mean is not None:
        image_mean = torch.tensor(image_mean, dtype=default_dtype,
                                  device="cpu").unbind()
        image_std = torch.tensor(image_std, dtype=default_dtype,
                                 device="cpu").unbind()
    values = TorchvisionBackend().rescale_and_normalize(
        values,
        do_rescale=normalization.rescale_factor is not None,
        rescale_factor=normalization.rescale_factor,
        do_normalize=normalization.image_mean is not None,
        image_mean=image_mean,
        image_std=image_std,
    )
    return values.to(dtype=normalization.out_dtype,
                     device=device).reshape(channels, 256).contiguous()


@triton.jit(do_not_specialize=["count", "channel_stride", "channels"])
def _lookup_vision_pixels_kernel(source, table, target, count, channel_stride,
                                 channels, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pixels = tl.load(source + offsets, offsets < count, other=0).to(tl.int32)
    channel = (offsets // channel_stride) % channels
    values = tl.load(table + channel * 256 + pixels)
    tl.store(target + offsets, values, offsets < count)


def normalize_vision_pixels(
    pixel_values: torch.Tensor,
    normalization: VisionNormalization,
) -> torch.Tensor:
    """Apply processor normalization in the tensor's device.

    Models reshape uint8 pixels to [..., channels, values_per_channel]. The
    processor's shared elementwise step evaluates all 256 values on the CPU,
    then casts once to the vision dtype. Models restore any padding inserted
    after CPU normalization.
    """
    if pixel_values.dtype != torch.uint8:
        raise ValueError("Device normalization requires uint8 pixels")
    if pixel_values.ndim < 2:
        raise ValueError("Vision pixels must include channel and value axes")
    channels, channel_stride = pixel_values.shape[-2:]
    if not channels or not channel_stride:
        return pixel_values.to(normalization.out_dtype)
    # Match the producer's intermediate precision when rebuilding the table.
    table = _vision_pixel_lookup_table(
        normalization, pixel_values.device, channels,
        normalization.compute_dtype or torch.get_default_dtype())
    if not pixel_values.is_cuda:
        offsets = torch.arange(pixel_values.numel(), device=pixel_values.device)
        channel = (offsets // channel_stride) % channels
        return table[channel, pixel_values.reshape(-1).long()].reshape(
            pixel_values.shape)
    output = torch.empty_like(pixel_values,
                              dtype=normalization.out_dtype,
                              memory_format=torch.contiguous_format)
    if pixel_values.numel():
        grid = (triton.cdiv(pixel_values.numel(), 1024), )
        _lookup_vision_pixels_kernel[grid](
            pixel_values.contiguous(),
            table,
            output,
            pixel_values.numel(),
            channel_stride,
            channels,
            BLOCK=1024,
            num_warps=4,
        )
        # The LRU may evict a table created on another stream while this lookup is in flight.
        table.record_stream(torch.cuda.current_stream(pixel_values.device))
    return output


def _qwen_vision_batch(
    multimodal_params: List[MultimodalParams],
    prepare_pixels: Optional[Callable] = None,
) -> Dict[str, torch.Tensor]:
    pixels = []
    grids = []
    for modality, pixel_key in (("image", "pixel_values"),
                                ("video", "pixel_values_videos")):
        for param in multimodal_params:
            assert param.multimodal_data is not None
            bucket = param.multimodal_data.get(modality)
            if bucket is None:
                continue
            value = bucket[pixel_key]
            if prepare_pixels is not None:
                value = prepare_pixels(value, bucket)
            pixels.append(value)
            grids.append(bucket[f"{modality}_grid_thw"])
    return {
        "pixel_values": pixels[0] if len(pixels) == 1 else torch.cat(pixels),
        "grid_thw": grids[0] if len(grids) == 1 else torch.cat(grids),
    }


def _qwen3vl_prepare_pixels(value: torch.Tensor,
                            bucket: dict[str, Any]) -> torch.Tensor:
    if value.dtype == torch.uint8:
        shape = value.shape
        return normalize_vision_pixels(value.view(
            -1, 3, shape[-1] // 3), bucket["vision_normalization"]).view(shape)
    if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported pixel dtype: {value.dtype}")
    return value


def _qwen3vl_build_batched_input(
    multimodal_params: list[MultimodalParams], ) -> dict[str, Any]:
    """Pack image patches and grids first, followed by video."""
    return _qwen_vision_batch(multimodal_params, _qwen3vl_prepare_pixels)


_MULTIMODAL_ENV_NAME = "TLLM_MULTIMODAL_DISAGGREGATED"


# Make this a runtime lookup rather than a module-wide constant for easier unit testing.
# MM E/P split flag. Not generic disaggregated serving.
def _is_mm_disagg() -> bool:
    return os.getenv(_MULTIMODAL_ENV_NAME, "0") == "1"


# Encoder inputs in a modality's dict. A model's item record can declare others.
_RAW_MEDIA_INPUT_KEYS = ("pixel_values", "pixel_values_videos",
                         "patch_pixel_values", "audio_features",
                         "input_audio_features", "input_features",
                         "encoder_input_features", "waveforms")


def raw_media_modalities(multimodal_data: Optional[dict]) -> List[str]:
    """The modalities for which a request carries media for a local encoder.

    Metadata sent with attached embeddings, such as grids or EVS ids, is not media.
    """
    multimodal_data = multimodal_data or {}
    modalities = []
    for modality in MEDIA_MODALITIES:
        payload = multimodal_data.get(modality)
        if not isinstance(payload, dict):
            if payload is not None:
                modalities.append(modality)
            continue
        metadata = get_multimodal_item_metadata(multimodal_data)
        declared = metadata.input_partitions.get(modality,
                                                 {}) if metadata else {}
        if any(
                payload.get(key) is not None
                for key in (*_RAW_MEDIA_INPUT_KEYS, *declared)):
            modalities.append(modality)
    return modalities


def has_raw_multimodal_payload(param: MultimodalParams) -> bool:
    return bool(raw_media_modalities(param.multimodal_data))


# Processor *output* keys that transformers 5.x's
# ``ProcessorMixin._merge_kwargs`` strictly rejects when they leak into
# ``output_kwargs[<modality>]`` and reach ``validate_typed_dict``. They
# round-trip into call kwargs via saved tokenizer ``init_kwargs`` /
# ``model_input_names``, sub-processor metadata, or per-item processed
# fields, even when no caller passed them as inputs.
_PROCESSOR_OUTPUT_KEYS = frozenset({
    "image_grid_thw",
    "video_grid_thw",
    "pixel_values",
    "pixel_values_videos",
    "second_per_grid_ts",
    "mm_token_type_ids",
})


def _get_cached_merged_typed_dict(schema, cache):
    """Return a stable copy of ProcessorMixin's ephemeral merged TypedDict.

    `ProcessorMixin._merge_kwargs` creates a fresh
    `TypedDict("merged_typed_dict", ...)` for image/video kwargs on every
    processor call. `huggingface_hub` caches strict dataclass validators by
    schema-object identity, so a fresh type defeats that cache. Reuse an
    equivalent TypedDict class keyed by (totality, annotation items) so the
    upstream validator hits cache and skips the recursive type validation.
    """
    if getattr(schema, "__name__", None) != "merged_typed_dict":
        return schema
    try:
        cache_key = (getattr(schema, "__total__",
                             True), tuple(schema.__annotations__.items()))
        cached_schema = cache.get(cache_key)
    except TypeError:
        return schema
    if cached_schema is None:
        cached_schema = TypedDict(
            "merged_typed_dict",
            dict(schema.__annotations__),
            total=getattr(schema, "__total__", True),
        )
        cache[cache_key] = cached_schema
    return cached_schema


@functools.lru_cache(maxsize=None)
def _install_processor_output_validation_filter():
    """Install a process-wide filter over transformers' ``validate_typed_dict``.

    transformers 5.x added strict per-modality TypedDict validation in
    ``ProcessorMixin._merge_kwargs``. The keys in ``_PROCESSOR_OUTPUT_KEYS``
    are processor *outputs* that leak into ``output_kwargs[<modality>]`` via
    upstream bugs — e.g. ``Qwen2_5_VLProcessor._get_num_multimodal_tokens``
    mutates the class-level default dict instead of a copy, so once any
    caller passes ``video_grid_thw`` to ``get_num_multimodal_tokens`` it gets
    baked into the per-modality default and trips ``validate_typed_dict`` on
    every subsequent processor call. We filter those keys out before calling
    the genuine huggingface_hub implementation.

    Called from each Qwen VL input processor's ``__init__``. ``@lru_cache``
    guarantees the patch runs at most once per process: ``base_orig`` is
    captured exactly once from the genuine HF function, so concurrent
    ``trtllm-serve`` workers dispatched via ``asyncio.to_thread`` cannot
    observe a partially-patched state or chain filters recursively.

    Patches every transformers module that binds ``validate_typed_dict`` —
    each does its own ``from huggingface_hub.dataclasses import …``, so
    patching only one is insufficient. The set of binders differs across
    transformers versions (5.3.x rebinds it on ``image_processing_utils_fast``;
    5.5.x dropped that module and rebinds it on ``image_processing_utils``
    instead), so we discover binders by ``hasattr`` rather than hard-coding.
    """
    import transformers.processing_utils as _pu
    import transformers.video_processing_utils as _vpu

    _candidate_binders = [_pu, _vpu]
    for _name in ("transformers.image_processing_utils",
                  "transformers.image_processing_utils_fast"):
        try:
            _candidate_binders.append(__import__(_name, fromlist=[""]))
        except ImportError:
            pass
    binders = tuple(b for b in _candidate_binders
                    if hasattr(b, "validate_typed_dict"))
    if not binders:
        raise RuntimeError(
            "No transformers module exposes validate_typed_dict; "
            "cannot patch processor output validation.")
    base_orig = binders[0].validate_typed_dict
    merged_schema_cache: dict = {}

    def _filtered_validate(schema, data):
        if isinstance(data, dict):
            data = {
                k: v
                for k, v in data.items() if k not in _PROCESSOR_OUTPUT_KEYS
            }
        schema = _get_cached_merged_typed_dict(schema, merged_schema_cache)
        return base_orig(schema, data)

    for b in binders:
        b.validate_typed_dict = _filtered_validate


def _get_uncached_multimodal_params(
    multimodal_params: List[MultimodalParams], ) -> List[MultimodalParams]:
    """
    Get uncached multimodal params that need encoder processing for chunk prefill.
    """
    params_to_run = []

    for param in multimodal_params:
        # Skip if no multimodal content
        if not param.has_content():
            continue

        # Check if embeddings are already cached
        if (param.multimodal_data
                and "multimodal_embedding" in param.multimodal_data
                and param.multimodal_data["multimodal_embedding"] is not None):
            logger.debug(
                "Skipping encoder forward for param with cached multimodal_embedding"
            )
            continue

        # This param needs encoder processing
        params_to_run.append(param)

    return params_to_run


def needs_multimodal_encoder(
        multimodal_params: Optional[List[MultimodalParams]]) -> bool:
    """Return True if any param has multimodal content but no embedding."""
    return bool(_get_uncached_multimodal_params(multimodal_params or []))


def _store_chunked_prefill_embeddings(
    multimodal_params: List[MultimodalParams],
    embeddings: List[torch.Tensor],
) -> None:
    """
    Store computed multimodal embeddings back to multimodal_data to avoid recomputation.

    NOTE: this function only stores multimodal embeddings within the current request context,
    mostly for chunked prefill. It does not persist embeddings across different requests or sessions.
    """
    # TODO: support multiple multimodal modalities per request
    if len(embeddings) > 1:
        raise ValueError("Multiple modalities caching is not supported yet.")
    mm_embed = embeddings[0]

    # Collect embedding lengths for each parameter
    embed_lengths = []
    for param in multimodal_params:
        if param.multimodal_runtime is not None:
            embed_lengths.append(
                param.multimodal_runtime.total_embeds_in_request)

    # Validate total length matches
    total_expected = sum(embed_lengths)
    assert len(mm_embed) == total_expected, \
        f"Number of mm_embeds ({len(mm_embed)}) does not match expected total ({total_expected})"

    # Use torch.split for efficient tensor splitting
    split_embeddings = torch.split(mm_embed, embed_lengths, dim=0)
    valid_params = [
        p for p in multimodal_params if p.multimodal_runtime is not None
    ]

    # Cache split embeddings to each parameter
    logger.debug(
        f"Caching {len(split_embeddings)} multimodal embedding chunks in {len(multimodal_params)} params"
    )
    for param, embed_chunk in zip(valid_params, split_embeddings, strict=True):
        param.multimodal_data["multimodal_embedding"] = embed_chunk

    logger.debug(
        f"Cached {len(split_embeddings)} multimodal embedding chunks in this iteration"
    )


def _normalize_encoder_embeddings(
    encoder_embeddings: Union[torch.Tensor, List[torch.Tensor]],
) -> List[torch.Tensor]:
    if isinstance(encoder_embeddings, torch.Tensor):
        return [encoder_embeddings]

    if (not isinstance(encoder_embeddings, list) or not all(
            isinstance(embedding, torch.Tensor)
            for embedding in encoder_embeddings)):
        raise TypeError(
            "encoder_forward_fn must return a torch.Tensor or a list of torch.Tensor."
        )

    return encoder_embeddings


def _concat_embeddings(embeddings: List[torch.Tensor],
                       *,
                       start: int = 0,
                       end: Optional[int] = None) -> torch.Tensor:
    """Concatenate per-item/per-request embeddings along dim 0 without a needless copy.

    ``torch.cat`` always allocates, so calling it on a one-element list
    duplicates the whole embedding. That matters here because the same rows
    are concatenated several times on the way to the LLM input (per request, per
    batch, and again in ``fuse_input_embeds``), and each redundant copy is a
    full extra allocation live at the prefill peak. Multimodal embeddings are
    read-only downstream -- they are sliced and scattered into the input
    embedding buffer, never written in place -- so returning the sole tensor
    is equivalent to concatenating it. If a row range is given, slice each
    segment first so rows outside the current prefill chunk are never copied.
    """
    if start != 0 or end is not None:
        slices = []
        offset = 0
        for embedding in embeddings:
            segment_end = offset + embedding.shape[0]
            slice_end = segment_end if end is None else min(end, segment_end)
            if max(start, offset) < slice_end:
                slices.append(embedding[max(start - offset, 0):slice_end -
                                        offset])
            offset = segment_end
            if end is not None and offset >= end:
                break
        if not slices:
            return embeddings[0][:0]
        embeddings = slices

    return embeddings[0] if len(embeddings) == 1 else torch.cat(embeddings,
                                                                dim=0)


def get_multimodal_embeddings(
    encoder_forward_fn: Callable[
        ...,
        torch.Tensor | List[torch.Tensor],
    ],
    multimodal_params: List[MultimodalParams],
    encoder_kwargs: Optional[Dict[str, Any]] = None,
) -> List[torch.Tensor]:
    """
    High-level utility to get multimodal embeddings from encoder or cached embeddings.

    This function will:
    1. Identify which parameters need encoder processing
    2. Run encoder forward only on uncached parameters
    3. Cache newly computed embeddings (if enabled)
    4. Gather all embeddings for the batch

    Args:
        encoder_forward_fn: Callable that performs encoder forward pass.
                           Should accept List[MultimodalParams] and return either
                           a single torch.Tensor or List[torch.Tensor].
        multimodal_params: All multimodal parameters in the batch.
        encoder_kwargs: Optional kwargs to pass to encoder_forward_fn.
    Returns:
        List of multimodal embeddings for all multimodal params in the batch.
    """
    if not multimodal_params:
        return []

    # Wait before touching tensors produced on the MM side stream. Do not clear the event here;
    # repeated stream-side waits are cheap, and leaving the event field untouched avoids races if a
    # caller accidentally reuses it.
    # Register attached embeddings with the consumer stream as well: the request drops its Python
    # references after prefill, potentially before the asynchronous gather below has finished
    # reading them.
    for param in multimodal_params:
        if param.encoder_event is not None:
            consumer_stream = torch.cuda.current_stream()
            consumer_stream.wait_event(param.encoder_event)
            embeds = param.multimodal_data.get("multimodal_embedding")
            if isinstance(embeds, torch.Tensor):
                embeds = [embeds]
            if isinstance(embeds, list):
                for embed in embeds:
                    if isinstance(embed, torch.Tensor) and embed.is_cuda:
                        embed.record_stream(consumer_stream)

    # Step 1: Find uncached multimodal params that need encoder processing
    uncached_multimodal_params = _get_uncached_multimodal_params(
        multimodal_params)

    # Step 2: Run encoder forward only on uncached parameters
    if uncached_multimodal_params:
        kwargs = encoder_kwargs or {}
        encoder_embeddings = encoder_forward_fn(uncached_multimodal_params,
                                                **kwargs)
        encoder_embeddings = _normalize_encoder_embeddings(encoder_embeddings)

        # TODO: support multiple multimodal modalities per request
        if len(encoder_embeddings) > 1:
            logger.warning(
                f"Multiple modalities caching is not supported yet. "
                f"encoder returned {len(encoder_embeddings)} embeddings "
                f"(types: {[type(e).__name__ for e in encoder_embeddings]}, "
                f"shapes: {[e.shape if hasattr(e, 'shape') else 'N/A' for e in encoder_embeddings]}) "
                f"for {len(uncached_multimodal_params)} uncached params. "
                f"encoder_forward_fn={encoder_forward_fn}")
            return encoder_embeddings

        # Validate that multimodal_runtime has required attributes for caching
        if (not hasattr(uncached_multimodal_params[0], 'multimodal_runtime')
                or uncached_multimodal_params[0].multimodal_runtime is None
                or uncached_multimodal_params[0].multimodal_runtime.
                total_embeds_in_request is None):
            logger.warning(
                "Multimodal runtime data missing or incomplete, will not cache embeddings."
            )
            return encoder_embeddings

        # Step 3: Cache the computed embeddings to multimodal_data["multimodal_embedding"].
        # A TP-sharded encoder can return an NCCL window tensor whose lease ends
        # with the enclosing ModelCaller scope, while chunked prefill reads the
        # cached rows in later iterations, so cache an owned copy instead of
        # views of the encoder output.
        encoder_embeddings = [encoder_embeddings[0].clone()]
        _store_chunked_prefill_embeddings(uncached_multimodal_params,
                                          encoder_embeddings)

    # Step 4: Gather after the stream wait and any encoder/cache writes.
    return get_attached_multimodal_embeddings(multimodal_params)


def get_attached_multimodal_embeddings(
        multimodal_params: List[MultimodalParams]) -> List[torch.Tensor]:
    """Gather embeddings already stored on MultimodalParams.

    Use this on E/P prefill workers and cached-only paths. The encoder already ran somewhere else.
    Normally `find_input_mm_embeds` selects active rows afterwards. If item
    scheduling attached current-chunk embeddings, select the same chunk from
    any full-request embeddings before concatenating the batch. This keeps mixed
    batches in one row layout without copying unrelated future chunks.

    Side-stream-prefetched requests must use `get_multimodal_embeddings`, which waits on
    `encoder_event` and registers attached tensors with the consuming stream before gathering them.
    """
    current_chunk_only = any(
        param.multimodal_data.get("multimodal_embedding_is_chunk", False)
        for param in multimodal_params)
    attached_embeddings = []
    for param in multimodal_params:
        embeds = param.multimodal_data.get("multimodal_embedding")
        # No attached embedding for this request.
        if embeds is None:
            continue
        runtime = param.multimodal_runtime
        if (current_chunk_only and runtime is not None
                and not param.multimodal_data.get(
                    "multimodal_embedding_is_chunk", False)):
            # Keep the full attached payload intact for later chunks/cache
            # writes; only this forward's gathered tensor is chunk-local.
            start = runtime.num_cached_mm_tokens
            end = start + runtime.num_mm_tokens_in_chunk
            if isinstance(embeds, list):
                embeds = _concat_embeddings(embeds, start=start, end=end)
            else:
                embeds = embeds[start:end]
        elif isinstance(embeds, list):
            # A list holds full-request output pieces from legacy paths, or a
            # chunk-local attachment's per-item views, joined here on the device.
            embeds = _concat_embeddings(embeds)
            param.multimodal_data["multimodal_embedding"] = embeds
        if not isinstance(embeds, torch.Tensor):
            raise TypeError("multimodal_embedding must be a torch.Tensor")
        attached_embeddings.append(embeds)

    if not attached_embeddings:
        return []
    # Match get_multimodal_embeddings output: one concatenated tensor.
    return [_concat_embeddings(attached_embeddings)]


def find_input_mm_embeds(
        mm_embeds: List[torch.Tensor],
        multimodal_params: List[MultimodalParams]) -> List[torch.Tensor]:
    """
    Find the multimodal mm_embeds that need processing from multimodal_params for each batch.
    Supports both KV cache reuse and chunked prefill scenarios.

    Args:
        - mm_embeds: List[torch.Tensor] - Multimodal embeddings for each batch
        - multimodal_params: List[MultimodalParams] - Multimodal parameters with runtime data

    Returns:
        - List[torch.Tensor] - Sliced mm_embeds containing only tokens that need processing:
          - For KV cache reuse: tokens that are not cached
          - For chunked prefill: tokens that are in the current chunk
          - For mixed scenarios: both uncached and current chunk tokens
          - Empty list if all tokens are cached or beyond current chunk

    Note:
        - Supports both individual batching (len(mm_embeds) == len(multimodal_params))
          and pre-concatenated batching (len(mm_embeds) == 1)
        - Call get_attached_multimodal_embeddings before this helper when
          embeddings are already attached to multimodal_params.
        - Handles chunked prefill by considering chunk boundaries and current chunk tokens
        - Example: if a request has 8 MM embed rows, 2 cached rows, and 3 rows
          in the current chunk, this keeps rows [2:5].
        - This function reads only CPU-resident counts from
          ``MultimodalParams.multimodal_runtime`` and never touches GPU
          tensors, so it does not introduce host-device synchronization.
          The companion ``torch.where`` host sync sits in ``fuse_input_embeds``
          (via ``filter_mm_token_from_input_ids``) and is avoided by routing
          executor-precomputed ``mm_token_indices`` / ``text_token_indices``
          through to that call — see the contract there.
    """
    if not isinstance(mm_embeds, list):
        raise TypeError("mm_embeds must be a list")

    # Current support two batching modes:
    # 1. Pre-concatenated mm_embeds for each batch, i.e., len(mm_embeds) == 1
    # 2. Individual mm_embeds for each multimodal param, i.e., len(mm_embeds) == len(multimodal_params)
    if len(mm_embeds) > 1 and len(mm_embeds) != len(multimodal_params):
        raise ValueError(
            f"Number of mm_embeds ({len(mm_embeds)}) does not match number of multimodal params ({len(multimodal_params)})."
        )

    if not multimodal_params or multimodal_params[0].multimodal_runtime is None:
        # No slicing, return the full mm_embeds
        return mm_embeds

    total_mm_tokens = sum(param.multimodal_runtime.num_mm_tokens_in_chunk
                          for param in multimodal_params
                          if param.multimodal_runtime is not None)

    if total_mm_tokens == 0:
        logger.debug(
            "All multimodal tokens are cached or beyond current chunk, skipping vision encoder forward"
        )
        return []

    if not mm_embeds:
        raise ValueError(
            "No multimodal embeddings were provided or cached for active multimodal tokens."
        )

    if total_mm_tokens == sum(mm_embed.shape[0] for mm_embed in mm_embeds):
        # Item-scheduled batches were already sliced by the producer/gather
        # path. Do not apply the cached-prefix offset a second time.
        return mm_embeds

    current_pos = 0
    slices = []
    for param in multimodal_params:
        runtime = param.multimodal_runtime
        if runtime is None:
            continue
        local_start_pos = runtime.num_cached_mm_tokens
        local_end_pos = local_start_pos + runtime.num_mm_tokens_in_chunk
        slices.append(
            (current_pos + local_start_pos, current_pos + local_end_pos))
        if len(mm_embeds) == 1:  # pre-concatenated; advance global cursor
            current_pos += runtime.total_embeds_in_request

    if len(mm_embeds) == 1:
        sliced = [mm_embeds[0][start:end] for start, end in slices]
        return [_concat_embeddings(sliced)]
    return [mm_embeds[i][start:end] for i, (start, end) in enumerate(slices)]


def filter_mm_token_from_input_ids(
    input_ids: torch.IntTensor,
    vocab_size: int,
    mm_token_ids: Optional[torch.IntTensor] = None,
) -> Tuple[torch.IntTensor, torch.IntTensor]:
    """
    Filter multimodal tokens from input_ids.
    Args:
        input_ids: shape [text_total_length + mm_total_length].
        vocab_size: size of the model's vocabulary
        mm_token_ids: possible token ids for multimodal tokens, if known. If
            not known and set to None, it is assumed that the multimodal tokens
            are out-of-vocabulary tokens i.e. the ``input_ids`` contains tokens
            >= vocab_size that represent the multimodal tokens.
    Note:
        Example: input_ids=[1, 55, 2, 101], vocab_size=100, and
        mm_token_ids=[55] returns mm_token_indices=[1]; token 101 is text
        because explicit mm_token_ids overrides the OOV fallback.
        This function involves host-device synchronization due to torch.where() (= torch.nonzero) requiring
        host allocation. The output indices reside on the same device as input_ids.
    Returns:
        text_token_indices: indices of text tokens in the input_ids
        mm_token_indices: indices of multimodal tokens in the input_ids
    """
    if mm_token_ids is None:
        # If mm_token_ids is None, assume the multimodal tokens are out-of-vocab
        # (input_ids >= vocab_size). Avoids torch.isin() over a potentially
        # unbounded mm_token_ids set.
        mm_token_mask = input_ids >= vocab_size
    else:
        mm_token_ids = mm_token_ids.to(input_ids.device, dtype=input_ids.dtype)
        mm_token_mask = torch.isin(input_ids, mm_token_ids)
    # NOTE: torch.where() enforces a host sync
    text_token_indices = torch.where(~mm_token_mask)[0]
    mm_token_indices = torch.where(mm_token_mask)[0]
    return text_token_indices, mm_token_indices


def _as_copy_index(index: torch.Tensor,
                   destination: torch.Tensor) -> torch.Tensor:
    """Return ``index`` as the int64 index ``index_copy_`` needs on ``destination``.

    Explicit indices can come from callers with another dtype or device; for the
    executor's int64 device indices this is a no-op.
    """
    return index.to(device=destination.device,
                    dtype=torch.long,
                    non_blocking=True)


def apply_prompt_embeds_overlay(
    embedding_layer: Embedding,
    input_ids: torch.Tensor,
    inputs_embeds: Optional[torch.Tensor],
    prompt_embeds_overlay: Tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Write ``(dst_rows [K], src_rows [K, H])`` into ``inputs_embeds`` ([N, H], in place).

    ``inputs_embeds`` is None for a text-only pass; it is then looked up from ``input_ids``.
    """
    dst_rows, src_rows = prompt_embeds_overlay
    if inputs_embeds is None:
        inputs_embeds = embedding_layer(input_ids)
    inputs_embeds.index_copy_(0, dst_rows, src_rows.to(inputs_embeds.dtype))
    return inputs_embeds


def fuse_input_embeds(
    embedding_layer: Embedding,
    input_ids: torch.IntTensor,
    mm_embeds: List[torch.Tensor],
    mm_token_ids: Optional[torch.IntTensor] = None,
    text_token_indices: Optional[torch.IntTensor] = None,
    mm_token_indices: Optional[torch.IntTensor] = None,
    extra_embeds: Optional[List[torch.Tensor]] = None,
    **kwargs,
    # TODO: make unified return type for all models
) -> Union[Tuple[Optional[torch.IntTensor], Optional[torch.FloatTensor]],
           Tuple[Optional[torch.IntTensor], Optional[torch.FloatTensor],
                 Optional[List[torch.FloatTensor]]]]:
    """
    Fuse text and multimodal embeddings. input_ids is [text_total_length + mm_total_length] and mm_embed is [mm_total_length, hidden_dim]. We just need to fuse them into [text_total_length + mm_total_length, hidden_dim] by slice-and-assign to the corresponding entries.

    Args:
        embedding_layer: embedding layer of the model.
        input_ids: shape [text_total_length + mm_total_length], flattened from List[(text_length1 + mm_total_length1), ..., (text_lengthi + mm_total_lengthi)]. For LLM model, the requests are inflight batched together, but the input_ids are flattened with padding removed. By the slice condition < vocab_size, we can easily separate text / multimodal tokens and naturally batched the LLM embedding lookup
        mm_embeds: List[(mm_total_length1, hidden_dim), ..., (mm_total_lengthi, hidden_dim)].
        mm_token_ids: possible token ids for multimodal tokens, if known. If not known and set to None, it is assumed that the multimodal tokens are out-of-vocabulary tokens.
        extra_embeds: Optional list of extra embed tensors for models that support it (e.g., Qwen3-VL/Qwen3-MoE-VL).
    Returns:
        - If (1) JIT test run, (2) non-multimodal run, i.e. all text-only requests, either context or generation phase (3) multimodal run, all requests in generation phase --> there is no multimodal data, return only the input_ids
        - If (4) multimodal run, mixed batch of context and generation requests, each context request has a multimodal feature --> return only the fused input_embeds of shape [total length, hidden_dim]. For text tokens, LLM embedding layer has already run.
    Note:
        - Precedence: If kwargs provide indices (text_token_indices and mm_token_indices), those are used. If any one of them is not provided, fallback to filtering method. Sentinel-/OOV-based filtering (e.g., tokens >= vocab_size) is used only when neither index tensor and mm_token_ids is provided.
        - Example: len(torch.cat(mm_embeds)) must match len(mm_token_indices);
          for chunked prefill, pass only the current chunk's mm_embeds or
          explicit indices for the active MM token positions.
        - Sync-free contract: passing both ``text_token_indices`` and
          ``mm_token_indices`` skips the GPU ``torch.where`` host sync. The
          executor (``DecoderInputPreparer.prepare_inputs``) precomputes them on a CPU
          ``input_ids`` copy via ``runners.prepare_multimodal_indices`` (which uses
          ``filter_mm_token_from_input_ids`` against ``self.model.mm_token_ids``
          when present, else the OOV fallback ``>= vocab_size``) and ships
          them as pinned async H2D tensors in the inputs dict. VLM forwards
          are expected to forward these explicitly rather than relying on a
          ``**kwargs`` splat — if they don't, this function falls back to the
          host-syncing ``filter_mm_token_from_input_ids`` on GPU ``input_ids``.
        - In-vocab fast path: when ``mm_token_ids`` is provided, the caller is
          declaring that mm placeholder IDs are real vocabulary entries. In
          that case the text path skips its ``index_select`` + ``torch.empty``
          + text scatter and embeds the full ``input_ids`` once, overwriting
          mm rows afterwards. This is the path taken by every VLM currently
          in tree EXCEPT Hyperclovax, which keeps the legacy ``vocab_size + 1``
          OOV remap in its input processor and therefore passes
          ``mm_token_ids=None`` so the OOV branch is taken — embedding an OOV
          id would be out-of-bounds.
    """
    if len(mm_embeds) == 0:
        if extra_embeds is not None and len(extra_embeds) > 0:
            return input_ids, None, extra_embeds
        return input_ids, None

    mm_embed = _concat_embeddings(mm_embeds)

    # TODO: support the case where only one index tensor is provided, the other is derived as the complement (try to avoid implicit host-device synchronization)
    if text_token_indices is None or mm_token_indices is None:
        # NOTE: This function involves host-device synchronization due to torch.where() used in filter_mm_token_from_input_ids.
        text_token_indices, mm_token_indices = filter_mm_token_from_input_ids(
            input_ids,
            vocab_size=embedding_layer.num_embeddings,
            mm_token_ids=mm_token_ids)
    if mm_token_indices.shape[0] != mm_embed.shape[0]:
        raise ValueError(
            f"Multimodal token count mismatch: found {len(mm_token_indices)} image tokens in input_ids "
            f"but received {mm_embed.shape[0]} image embeddings.")

    if mm_token_ids is not None:
        # In-vocab fast path: caller declared mm tokens are real vocabulary
        # IDs, so a single full embedding lookup is safe. Saves the
        # ``index_select`` over text positions, the ``torch.empty`` alloc, and
        # the text scatter (~2 GPU kernels per VLM forward) at the cost of
        # ~mm-fraction extra embedding lookups whose result is overwritten.
        input_embeds = embedding_layer(input_ids)
    else:
        # OOV path: input_ids holds placeholder IDs >= num_embeddings at mm
        # positions (e.g. ``vocab_size + 1``), so embedding the full sequence
        # would be out-of-bounds. Gather only the in-vocab text positions and
        # scatter into a fresh buffer.
        text_embed = embedding_layer(input_ids[text_token_indices])
        input_embeds = torch.empty(input_ids.shape[0],
                                   mm_embed.shape[-1],
                                   device=text_embed.device,
                                   dtype=text_embed.dtype)
        input_embeds.index_copy_(
            0, _as_copy_index(text_token_indices, input_embeds), text_embed)
    if extra_embeds is not None and len(extra_embeds) > 0:
        # only support single modality for deepstack features for now
        for i, extra_feature in enumerate(extra_embeds):
            extra_embed = torch.zeros(
                input_ids.shape[0],
                mm_embed.shape[-1],
                device=extra_feature.device,
                dtype=extra_feature.dtype,
            )
            extra_embed.index_copy_(
                0, _as_copy_index(mm_token_indices, extra_embed), extra_feature)
            extra_embeds[i] = extra_embed

    input_embeds.index_copy_(
        0,
        _as_copy_index(mm_token_indices, input_embeds),
        mm_embed.to(dtype=input_embeds.dtype, device=input_embeds.device),
    )
    if extra_embeds is not None and len(extra_embeds) > 0:
        return None, cast(torch.FloatTensor, input_embeds), extra_embeds
    return None, cast(torch.FloatTensor, input_embeds)


#region VILA utils
#  ------------------------------------------------------------------------------------------
#  VILA image preprocessing utils
#  based on: https://github.com/NVlabs/VILA/llava/mm_utils.py
#  ------------------------------------------------------------------------------------------


def preprocess_dispatch(image,
                        image_processor,
                        device=None,
                        dtype=None,
                        use_fast: bool = True):

    if use_fast:
        image = ToTensor()(image) if isinstance(image, Image.Image) else image
        if device is not None or dtype is not None:
            image = image.to(device=device, dtype=dtype)
        if image.shape[1] != image_processor.size["height"] or image.shape[
                2] != image_processor.size["width"]:
            image = Resize((image_processor.size["height"],
                            image_processor.size["width"]))(image)
        image = Normalize(image_processor.image_mean,
                          image_processor.image_std,
                          inplace=True)(image)
    else:
        image = image_processor.preprocess(
            image, return_tensors="pt", device=device)["pixel_values"][0].to(
                device)  # resize and normalize the images
    return image


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height,
                              image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image,
                       image_processor,
                       min_num=1,
                       max_num=12,
                       image_size=384,
                       use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = {(i, j)
                     for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1)
                     for j in range(1, n + 1)
                     if i * j <= max_num and i * j >= min_num}
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios,
                                                    orig_width, orig_height,
                                                    image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    images = [
        image_processor.preprocess(image, return_tensors="pt",
                                   device="cuda")["pixel_values"][0].to("cuda")
        for image in processed_images
    ]  # Basically only normalize the images

    return torch.stack(images)


def dynamic_preprocess_torch(image,
                             image_processor,
                             min_num=1,
                             max_num=12,
                             image_size=384,
                             use_thumbnail=True,
                             interpolation_mode="bicubic",
                             device=None,
                             dtype=None):
    if device is not None or dtype is not None:
        image = image.to(device=device, dtype=dtype)

    if image.ndim == 3:
        image = image.unsqueeze(0)

    orig_height, orig_width = image.shape[-2:]
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = {(i, j)
                     for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1)
                     for j in range(1, n + 1)
                     if i * j <= max_num and i * j >= min_num}
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios,
                                                    orig_width, orig_height,
                                                    image_size)
    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    # resize the image
    resized_img = F.interpolate(image, (target_height, target_width),
                                mode=interpolation_mode)
    processed_images = []
    for i in range(blocks):
        # left, top, right, bottom
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = resized_img[:, :, box[1]:box[3], box[0]:box[2]]
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = F.interpolate(image, (image_size, image_size),
                                      mode=interpolation_mode)
        processed_images.append(thumbnail_img)

    images = torch.cat(processed_images, dim=0)
    images = Normalize(image_processor.image_mean,
                       image_processor.image_std,
                       inplace=True)(images)

    return images


def dynamic_preprocess_dispatch(image,
                                image_processor,
                                min_num=1,
                                max_num=12,
                                image_size=384,
                                use_thumbnail=True,
                                interpolation_mode="bicubic",
                                device=None,
                                dtype=None,
                                use_fast: bool = True):

    if use_fast:
        return dynamic_preprocess_torch(
            ToTensor()(image) if isinstance(image, Image.Image) else image,
            image_processor,
            min_num=min_num,
            max_num=max_num,
            image_size=image_size,
            use_thumbnail=use_thumbnail,
            interpolation_mode=interpolation_mode,
            device=device,
            dtype=dtype)
    else:
        return dynamic_preprocess(image,
                                  image_processor,
                                  min_num=min_num,
                                  max_num=max_num,
                                  image_size=image_size,
                                  use_thumbnail=use_thumbnail)


def dynamic_s2_preprocess(image,
                          image_processor,
                          s2_scales=[384, 768, 1152],
                          max_num=12,
                          image_size=384):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    min_num = (
        s2_scales[-1] //
        s2_scales[0])**2  # at least use number of tiles as the largest scale

    processed_images = []

    ##########################################################################################
    ############# Add tiles for all but the last scale using fixed square ratio ##############
    ##########################################################################################

    for scale in s2_scales[:-1]:
        target_width = image_size * (scale // s2_scales[0])
        target_height = image_size * (scale // s2_scales[0])
        blocks = (scale // s2_scales[0])**2

        # resize the image
        resized_img = image.resize((target_width, target_height))
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size,
            )
            # split the image
            split_img = resized_img.crop(box)
            processed_images.append(split_img)

    ##########################################################################################
    ################ Add tiles for the last scale using dynamic aspect ratio #################
    ##########################################################################################

    # calculate the existing image aspect ratio
    target_ratios = {(i, j)
                     for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1)
                     for j in range(1, n + 1)
                     if i * j <= max_num and i * j >= min_num}
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios,
                                                    orig_width, orig_height,
                                                    image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)

    images = [
        image_processor.preprocess(image, return_tensors="pt",
                                   device="cuda")["pixel_values"][0].to("cuda")
        for image in processed_images
    ]  # Basically only normalize the images

    return torch.stack(images), (target_aspect_ratio[1], target_aspect_ratio[0])


def dynamic_s2_preprocess_torch(image,
                                image_processor,
                                s2_scales=[384, 768, 1152],
                                max_num=12,
                                image_size=384,
                                interpolation_mode="bicubic",
                                device=None,
                                dtype=None):
    if device is not None or dtype is not None:
        image = image.to(device=device, dtype=dtype)

    if image.ndim == 3:
        image = image.unsqueeze(0)

    orig_height, orig_width = image.shape[-2:]
    aspect_ratio = orig_width / orig_height
    min_num = (
        s2_scales[-1] //
        s2_scales[0])**2  # at least use number of tiles as the largest scale
    processed_images = []
    ##########################################################################################
    ############# Add tiles for all but the last scale using fixed square ratio ##############
    ##########################################################################################
    for scale in s2_scales[:-1]:
        target_width = image_size * (scale // s2_scales[0])
        target_height = image_size * (scale // s2_scales[0])
        blocks = (scale // s2_scales[0])**2
        # resize the image
        resized_img = F.interpolate(image, (target_height, target_width),
                                    mode=interpolation_mode)
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size,
            )
            # split the image
            split_img = resized_img[:, :, box[1]:box[3], box[0]:box[2]]
            processed_images.append(split_img)
    ##########################################################################################
    ################ Add tiles for the last scale using dynamic aspect ratio #################
    ##########################################################################################
    # calculate the existing image aspect ratio
    target_ratios = {(i, j)
                     for n in range(min_num, max_num + 1)
                     for i in range(1, n + 1)
                     for j in range(1, n + 1)
                     if i * j <= max_num and i * j >= min_num}
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])
    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios,
                                                    orig_width, orig_height,
                                                    image_size)
    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    # resize the image
    resized_img = F.interpolate(image, (target_height, target_width),
                                mode=interpolation_mode)
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = resized_img[:, :, box[1]:box[3], box[0]:box[2]]
        processed_images.append(split_img)

    images = torch.cat(processed_images, dim=0)
    images = Normalize(image_processor.image_mean,
                       image_processor.image_std,
                       inplace=True)(images)

    return images, (target_aspect_ratio[1], target_aspect_ratio[0])


def dynamic_s2_preprocess_dispatch(image,
                                   image_processor,
                                   s2_scales=[384, 768, 1152],
                                   max_num=12,
                                   image_size=384,
                                   interpolation_mode="bicubic",
                                   device=None,
                                   dtype=None,
                                   use_fast: bool = True):

    if use_fast:
        return dynamic_s2_preprocess_torch(
            ToTensor()(image) if isinstance(image, Image.Image) else image,
            image_processor,
            s2_scales=s2_scales,
            max_num=max_num,
            image_size=image_size,
            interpolation_mode=interpolation_mode,
            device=device,
            dtype=dtype)
    else:
        return dynamic_s2_preprocess(image,
                                     image_processor,
                                     s2_scales=s2_scales,
                                     max_num=max_num,
                                     image_size=image_size)


#  ------------------------------------------------------------------------------------------
#  VILA ViT utils
#  Original code by Baifeng Shi, licensed under the MIT License:
#  https://github.com/bfshi/scaling_on_scales/blob/master/LICENSE.md
#  ------------------------------------------------------------------------------------------


def s2_split_chessboard(x, num_split):
    """
        x: b * c * h * w
        Deividing x into num_split**2 sub-squares, and concatenate all the sub-squares on the batch dimension
    """
    B, C, H, W = x.shape
    assert H % num_split == 0 and W % num_split == 0
    x_split = rearrange(x,
                        'b c (nh h) (nw w) -> (nh nw b) c h w',
                        nh=num_split,
                        nw=num_split)
    return x_split


def s2_merge_chessboard(x, num_split):
    """
        x: b * c * h * w
        Assuming x contains num_split**2 sub-squares concatenated along batch dimension, merge the sub-squares back to the original whole square.
        (inverse of split_chessboard)
    """
    B, C, H, W = x.shape
    assert B % (num_split**2) == 0
    x_merge = rearrange(x,
                        '(nh nw b) c h w -> b c (nh h) (nw w)',
                        nh=num_split,
                        nw=num_split)

    return x_merge


def s2_batched_forward(model, x, batch_size=-1):
    if batch_size == -1:
        return model(x)
    else:
        x_batched = x.split(batch_size)
        outs = [model(x) for x in x_batched]
        return torch.cat(outs, dim=0)


def multiscale_forward(model,
                       input,
                       scales=None,
                       img_sizes=None,
                       max_split_size=None,
                       resize_output_to_idx=0,
                       num_prefix_token=0,
                       output_shape='bnc',
                       split_forward=False):

    assert input.dim() == 4, "Input image must be in the shape of BxCxHxW."
    assert input.shape[2] == input.shape[
        3], "Currently only square images are supported."
    assert output_shape in [
        'bnc', 'bchw'
    ], "Output shape should be either BxNxC (e.g., ViT) or BxCxHxW (e.g., ConvNet)."
    assert output_shape == 'bnc' or num_prefix_token == 0, "For ConvNet there shouldn't be any prefix token."

    b, c, input_size, _ = input.shape

    # image size for each scale
    assert scales is not None or img_sizes is not None, "Please assign either scales or img_sizes."
    img_sizes = img_sizes or [int(input_size * scale) for scale in scales]

    # prepare multiscale inputs
    max_split_size = max_split_size or input_size  # The maximum size of each split of image. Set as the input size by default
    num_splits = [math.ceil(size / max_split_size)
                  for size in img_sizes]  # number of splits each scale
    input_multiscale = []
    for size, num_split in zip(img_sizes, num_splits, strict=True):
        x = F.interpolate(input.to(torch.float32), size=size,
                          mode='bicubic').to(input.dtype)
        x = s2_split_chessboard(x, num_split=num_split)
        input_multiscale.append(x)

    # run feedforward on each scale
    outs_multiscale = [
        s2_batched_forward(model, x, b) if split_forward else model(x)
        for x in input_multiscale
    ]
    outs_prefix_multiscale = []
    if num_prefix_token > 0:
        outs_prefix_multiscale = [
            out[:, :num_prefix_token] for out in outs_multiscale
        ]
        outs_multiscale = [out[:, num_prefix_token:] for out in outs_multiscale]
    if output_shape == 'bnc':
        outs_multiscale = [
            rearrange(out,
                      'b (h w) c -> b c h w',
                      h=int(out.shape[1]**0.5),
                      w=int(out.shape[1]**0.5)) for out in outs_multiscale
        ]

    # merge outputs of different splits for each scale separately
    outs_multiscale = [
        s2_merge_chessboard(out, num_split=num_split)
        for num_split, out in zip(num_splits, outs_multiscale, strict=True)
    ]

    # interpolate outputs from different scales and concat together
    output_size = outs_multiscale[resize_output_to_idx].shape[-2]
    out = torch.cat([
        F.interpolate(outs_multiscale[i].to(torch.float32),
                      size=output_size,
                      mode='area').to(outs_multiscale[i].dtype)
        for i in range(len(outs_multiscale))
    ],
                    dim=1)
    if output_shape == 'bnc':
        out = rearrange(out, 'b c h w -> b (h w) c')
    if num_prefix_token > 0:
        # take the mean of prefix tokens from different splits for each scale
        outs_prefix_multiscale = [
            torch.stack(out.split(b, dim=0), dim=0).mean(dim=0)
            for out in outs_prefix_multiscale
        ]
        out_prefix_multiscale = torch.cat(outs_prefix_multiscale, dim=-1)
        out = torch.cat([out_prefix_multiscale, out], dim=1)

    return out


#  ------------------------------------------------------------------------------------------
#  VILA ViT utils (continued)
#  ------------------------------------------------------------------------------------------


def merge_chessboard(x, num_split_h, num_split_w):
    """
    x: b * n * c or b * h * w * c
    out: b * c * h * w
    Assuming x contains num_split**2 sub-squares concatenated along batch dimension, merge the sub-squares back to the original whole square.
    """
    B = x.shape[0]
    if x.dim() == 3:
        N = x.shape[1]
        x = rearrange(x, "b (h w) c -> b c h w", h=int(N**0.5), w=int(N**0.5))

    assert B % (num_split_h * num_split_w) == 0
    b = B // (num_split_h * num_split_w)

    x_merge = torch.cat(
        [
            torch.cat([
                x[(i * num_split_w + j) * b:(i * num_split_w + j + 1) * b]
                for j in range(num_split_w)
            ],
                      dim=-1) for i in range(num_split_h)
        ],
        dim=-2,
    )

    return x_merge


def split_chessboard(x, num_split_h, num_split_w):
    """
    x: b * c * h * w
    out: b * c * h * w
    Deividing x into num_split**2 sub-squares, and concatenate all the sub-squares on the batch dimension
    """
    B, C, H, W = x.shape
    assert H % num_split_h == 0 and W % num_split_w == 0
    h, w = H // num_split_h, W // num_split_w
    x_split = torch.cat(
        [
            x[:, :, i * h:(i + 1) * h, j * w:(j + 1) * w]
            for i in range(num_split_h) for j in range(num_split_w)
        ],
        dim=0,
    )
    return x_split


def merge_features_for_dynamic_s2(vision_tower, image_features, block_sizes):
    scales = vision_tower.scales
    resize_output_to_scale_idx = vision_tower.resize_output_to_scale_idx

    image_features_each_image = []
    new_block_sizes = []
    block_cnt = 0
    for block_size_each_image in block_sizes:
        if block_size_each_image is None:
            cur_features = image_features[block_cnt:block_cnt + 1]
            cur_features = rearrange(cur_features,
                                     "1 (h w) c -> 1 c h w",
                                     h=int(cur_features.shape[1]**0.5))
            cur_features = cur_features.repeat(1, len(scales), 1, 1)
            image_features_each_image.append(cur_features)
            new_block_sizes.append((1, 1))
            block_cnt += 1
        else:
            cur_features_each_scale = []
            for scale in scales[:-1]:
                num_blocks_this_scale = (scale // scales[0])**2
                cur_features_each_scale.append(
                    merge_chessboard(
                        image_features[block_cnt:block_cnt +
                                       num_blocks_this_scale],
                        num_split_h=scale // scales[0],
                        num_split_w=scale // scales[0],
                    ))  # 1 * C * H * W
                block_cnt += num_blocks_this_scale
            num_blocks_last_scale = block_size_each_image[
                0] * block_size_each_image[1]
            cur_features_each_scale.append(
                merge_chessboard(
                    image_features[block_cnt:block_cnt + num_blocks_last_scale],
                    num_split_h=block_size_each_image[0],
                    num_split_w=block_size_each_image[1],
                ))  # 1 * C * H * W
            block_cnt += num_blocks_last_scale

            # resize and concat features from different scales
            output_size = cur_features_each_scale[
                resize_output_to_scale_idx].shape[-2:]
            cur_features = torch.cat(
                [
                    F.interpolate(cur_features_each_scale[i].to(torch.float32),
                                  size=output_size,
                                  mode="area").to(
                                      cur_features_each_scale[i].dtype)
                    for i in range(len(cur_features_each_scale))
                ],
                dim=1,
            )

            image_features_each_image.append(cur_features)

            if resize_output_to_scale_idx == len(
                    scales) - 1 or resize_output_to_scale_idx == -1:
                new_block_sizes.append(block_size_each_image)
            else:
                new_block_sizes.append((
                    scales[resize_output_to_scale_idx] // scales[0],
                    scales[resize_output_to_scale_idx] // scales[0],
                ))

    assert block_cnt == len(image_features)

    return image_features_each_image, new_block_sizes


#endregion
