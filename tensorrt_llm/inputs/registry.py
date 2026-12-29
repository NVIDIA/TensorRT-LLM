# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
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
"""Input processor registry and multimodal preprocessing helpers."""

import enum
import importlib
import threading
import traceback
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Dict, Iterator,
                    List, Mapping, Optional, Protocol, Tuple, Type, TypeVar,
                    Union, cast)

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from transformers import (AutoProcessor, PretrainedConfig,
                          PreTrainedTokenizerBase)

from tensorrt_llm.checkpoint_format import CheckpointFormat

from .._errors import ConfigInputError, UnsupportedError
from ..logger import logger
from ..sampling_params import SamplingParams
from . import multimodal
from .content_format import ContentFormat
from .data import TextPrompt
from .model_config import resolve_top_level_model_type
# yapf: disable
from .multimodal import (MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalInput,
                         MultimodalItemMetadata, _as_cpu_tensor,
                         _compute_mm_masks,
                         _find_mm_embedding_lengths_from_masks,
                         _find_mm_token_runs_from_mask,
                         _find_mm_token_start_pos_from_masks, apply_mm_hashes,
                         attached_embedding_hasher, default_hasher,
                         find_mm_token_lengths, get_multimodal_item_metadata,
                         hexdigest_to_int32, own_storage,
                         split_multimodal_embedding_items, validate_mm_inputs)
# yapf: enable
from .multimodal_data import (MEDIA_MODALITIES, _to_host,
                              _update_serialized_item, serialize_item)
from .prefix_token_cache import (OffsetTokenizer, PrefixTokenCache,
                                 create_prefix_token_cache)
from .tokenization import MediaTokenizer, tokenize_prompt
from .video import (VideoFrameSampler, VideoSamplingSpec, bind_video_frame_plan,
                    video_metadata_records, video_processor_options)

if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ..llmapi.llm_args import PromptTokenCacheConfig
    from .media_io import VideoFrameSelector

N = TypeVar("N", bound=Type[nn.Module])

ExtraProcessedInputs = Dict[str, Any]

# Serializes the first-time hashing probes, which run on preprocessing thread
# pools and share an input processor's multimodal_hashing_supported latch.
_HASHING_PROBE_LOCK = threading.Lock()

# Sampled Qwen2.5-VL and Qwen3-VL projector outputs, including deepstack,
# peaked at 38. This allows over 26x that value while leaving headroom for
# FP16 residual additions (max 65504) and FP32 RMSNorm squares.
_MAX_EMBEDDING_MAGNITUDE = 1024
# A processor may concatenate items before casting them to the model dtype,
# and float8 does not promote with other dtypes.
_ATTACHED_EMBEDDING_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_embedding_items(
    modality: str, items: object
) -> Union[torch.Tensor, List[Union[torch.Tensor, Dict[str, Any]]]]:
    """Validate each tensor while preserving metadata and packed inputs."""
    name = f"multi_modal_embeddings[{modality!r}]"
    # A string, such as an undecoded payload, would be split per character.
    is_text = isinstance(items, (str, bytes, bytearray))
    if is_text or not isinstance(items, Iterable):
        raise ValueError(
            f"{name} must be an embedding tensor or a sequence of items")
    tensors, metadata = split_multimodal_embedding_items(items, name=name)
    validated = []
    for index, (tensor, extra) in enumerate(zip(tensors, metadata)):
        item = f"{name} item {index}"
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"{item} must be a dense tensor, got {type(tensor).__name__}")
        if tensor.layout != torch.strided or tensor.is_nested:
            got = ("a nested tensor"
                   if tensor.is_nested else f"layout {tensor.layout}")
            raise ValueError(f"{item} must be a dense tensor, got {got}")
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError(
                f"{item} must be on cpu or cuda, got {tensor.device.type}")
        if tensor.dtype not in _ATTACHED_EMBEDDING_DTYPES:
            raise ValueError(f"{item} must have dtype float16, bfloat16 or "
                             f"float32, got {tensor.dtype}")
        # A model that concatenates items allocates the view's logical size,
        # which can exceed its backing storage after expand().
        if tensor.untyped_storage().nbytes() < tensor.nbytes:
            raise ValueError(f"{item} has a logical size larger than its "
                             "backing storage. Pass a contiguous copy.")
        tensor = tensor.detach()
        # A value within the bound stays within it when the model later
        # casts it to FP16, BF16 or FP32.
        if tensor.numel():
            minimum, maximum = torch.aminmax(tensor)
            if not ((minimum >= -_MAX_EMBEDDING_MAGNITUDE)
                    & (maximum <= _MAX_EMBEDDING_MAGNITUDE)):
                raise ValueError(
                    f"{item} values must be finite and have magnitude at most "
                    f"{_MAX_EMBEDDING_MAGNITUDE}, got minimum "
                    f"{minimum.item()} and maximum {maximum.item()}")
        # A request retaining a slice needs only the slice's storage.
        tensor = own_storage(tensor)
        validated.append({
            "mm_embeddings": tensor,
            **extra
        } if extra else tensor)
    return validated[0] if isinstance(items, torch.Tensor) else validated


def _hash_mm_processor_kwargs(mm_processor_kwargs: Mapping[str, Any],
                              hash_lib=default_hasher,
                              *,
                              video_options: bool = False) -> Optional[str]:
    hasher = hash_lib()
    try:
        if video_options:
            _update_serialized_item(lambda chunk: hasher.update(bytes(chunk)),
                                    mm_processor_kwargs,
                                    video_options=True)
        else:
            hasher.update(serialize_item(mm_processor_kwargs))
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return None
    return hasher.hexdigest()


def _merge_mm_item_metadata(
    prepared: MultimodalItemMetadata | None,
    metadata: MultimodalItemMetadata | None,
) -> MultimodalItemMetadata | None:
    """Combine prompt layout with model costs and partitions at input preparation."""
    if metadata is None:
        return prepared
    if prepared is None or prepared is metadata:
        return metadata
    if metadata.item_refs != prepared.item_refs:
        raise ValueError(
            "Multimodal item references do not match the prompt item order")
    known_rows = prepared.output_embedding_lengths
    if known_rows is not None:
        if metadata.output_embedding_lengths is None:
            return replace(metadata, output_embedding_lengths=known_rows)
        if metadata.output_embedding_lengths != known_rows:
            raise ValueError(
                "Computed item output lengths do not match the prompt embedding slots"
            )
    return metadata


class InputProcessor(Protocol):
    """
    Protocol for InputProcessor classes.
    InputProcessor's functions are more relevant to multimodal use cases:
        - Preprocess: extra steps to manipulate the prompts.
        - Forward: the main logic to process the inputs. In multimodal cases, this may run a multimodal encoder model.
        - Postprocess: extra steps to manipulate the outputs
    Model-specific implementation should:
        - Inherit this class and implement the forward() method.
        - Register the inherited class to the model class using @register_input_processor(...)
    """

    supports_token_ids_input: bool = True
    """Whether pre-tokenized prompts are accepted; encoder-driven processors may opt out."""

    @property
    def supported_modalities(self) -> frozenset[str]:
        """Media accepted by this processor instance; text-only by default."""
        return frozenset()

    model_path: any
    config: any
    tokenizer: any

    if TYPE_CHECKING:

        def __init__(self,
                     model_path: str,
                     config: PretrainedConfig,
                     tokenizer,
                     *,
                     trust_remote_code: bool = True,
                     **kwargs) -> None:
            ...

    def __call__(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        ...


class DefaultInputProcessor(InputProcessor):
    """Preprocess the inputs to the model."""

    def __init__(self,
                 model_path,
                 config,
                 tokenizer,
                 trust_remote_code: bool = True,
                 enable_tokenization_cache: bool = False) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.model_path = model_path
        self.multimodal_hashing_supported = None
        # None when disabled or the tokenizer cannot support the cache.
        self._prefix_token_cache = (create_prefix_token_cache(tokenizer)
                                    if enable_tokenization_cache else None)

    def get_prefix_token_cache(
            self) -> Optional[Tuple[PrefixTokenCache, OffsetTokenizer]]:
        """This processor's prefix-tokenization cache and the tokenizer it caches, if enabled."""
        if self._prefix_token_cache is None:
            return None
        return self._prefix_token_cache, self.tokenizer

    def __call__(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """The default input processor handles only tokenization."""
        token_ids = tokenize_prompt(
            self.tokenizer,
            inputs["prompt"],
            add_special_tokens=sampling_params.add_special_tokens,
            truncate_prompt_tokens=sampling_params.truncate_prompt_tokens,
            prefix_token_cache=self._prefix_token_cache)
        return token_ids, None


def prefix_token_cache_of(
    input_processor: object
) -> Optional[Tuple[PrefixTokenCache, OffsetTokenizer]]:
    """The prefix-tokenization cache of ``input_processor`` and its tokenizer.

    None when the processor has no cache: it is disabled, or the processor
    does not support one.
    """
    get_cache = getattr(input_processor, "get_prefix_token_cache", None)
    return None if get_cache is None else get_cache()


def enable_cache_split_encode(input_processor: object) -> bool:
    """Split-encode the texts the input processor's prefix token cache tokenizes.

    Returns False, with a warning, when the processor has no prefix token
    cache, or the cache's tokenizer cannot encode in pieces or be copied.
    """
    prefix_cache = prefix_token_cache_of(input_processor)
    if prefix_cache is None:
        logger.warning(
            "enable_tokenization_cache_split_encode is ignored: the input "
            "processor has no prefix token cache "
            "(enable_tokenization_cache)")
        return False
    cache, cache_tokenizer = prefix_cache
    return cache.enable_split_encode(cache_tokenizer)


class BaseMultimodalInputProcessor(ABC):
    """
    Base class for multimodal input processors with default implementations
    of get_num_tokens_per_image and get_num_tokens_per_video methods.

    This class provides default implementations that work with most AutoProcessor-based
    models. Specific processors can override these methods if they need custom logic.

    Optional tokenized+MM fast path: to support prompt_token_ids + multi_modal_data
    without detokenizing, set the `supports_token_id_mm_expansion` class flag to
    True and implement both get_text_with_mm_placeholders(mm_counts) and
    expand_prompt_token_ids_for_mm(prompt_token_ids, num_mm_tokens_per_placeholder, ...).
    If the flag is False, the pipeline detokenizes the text prompt first and then
    processes the multimodal inputs.
    """

    # The model's video frame rule. The loader runs it before decoding a file,
    # and prepare_video_inputs runs it on a complete decoded clip. None keeps
    # the loader's uniform schedule and the delivered frames.
    video_frame_sampler: ClassVar[Optional[VideoFrameSampler]] = None

    # None keeps the checkpoint tokenizer for requests with media.
    media_tokenizer: ClassVar[Optional[type[MediaTokenizer]]] = None

    @property
    def supported_modalities(self) -> frozenset[str]:
        """Registered modalities, narrowed by checkpoint-specific overrides."""
        config = getattr(self, "config", None)
        if config is None:
            return frozenset()
        return MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_modalities(
            resolve_top_level_model_type(config))

    # Whether multimodal soft-token runs need bidirectional attention spanning
    # the full block. When True, the chunked-prefill scheduler must keep each
    # MM block intact within a single iteration (snap-up or snap-down at chunk
    # boundaries) so the second half does not attend to a frozen first half.
    # Default False: most VLMs (Llava, Qwen-VL) use causal attention over MM
    # tokens and tolerate splitting. Gemma4 sets True.
    mm_bidirectional_blocks: ClassVar[bool] = False

    # Whether the subclass implements the tokenized+MM fast path — i.e. both
    # `get_text_with_mm_placeholders` and `expand_prompt_token_ids_for_mm`.
    # When True, `__call__` may route `prompt_token_ids + multi_modal_data`
    # inputs to `call_with_token_ids` instead of detokenizing upstream.
    supports_token_id_mm_expansion: ClassVar[bool] = False

    # Whether a model's native Python chat renderer emits single-token media pad
    # IDs directly and this processor expands them in token space. Kept distinct
    # from `supports_token_id_mm_expansion`, which also covers processors whose
    # native chat renderer emits string placeholders (e.g. Kimi-K3/K3.1).
    prefers_native_mm_token_ids: ClassVar[bool] = False

    # The subclass accepts `enable_tokenization_cache` for text, media or both.
    supports_tokenization_cache: ClassVar[bool] = False

    # Whether the subclass takes `prompt_token_cache_config` in `__init__`.
    supports_prompt_token_cache: ClassVar[bool] = False

    # Whether the subclass accepts `vision_gpu_normalize` when no registered
    # model class exists.
    supports_vision_gpu_normalize: ClassVar[bool] = False

    # Whether the processor never needs a GPU, so attached serving frontends
    # (num_serve_frontends > 1) start with no visible GPU.
    runs_without_gpu: ClassVar[bool] = False

    # Set by `_init_tokenization_cache`; None (no cache) for a processor that
    # never calls it.
    _prefix_token_cache: Optional[PrefixTokenCache] = None
    _prefix_token_cache_tokenizer: Optional[PreTrainedTokenizerBase] = None

    _decode_state_capture: ClassVar[ContextVar] = ContextVar(
        "multimodal_decode_state_capture", default=None)

    @contextmanager
    def capture_decode_state(self) -> Iterator[Dict[str, Any]]:
        """Collect portable decode metadata before tensor transport exports."""
        capture = {}
        token = self._decode_state_capture.set((self, capture))
        try:
            yield capture
        finally:
            self._decode_state_capture.reset(token)

    def export_decode_state(
            self, multimodal_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Return portable model metadata, or None when preparation cannot be reused."""
        return None

    def restore_decode_state(
            self,
            state: Dict[str, Any],
            prompt_length: int,
            max_length: Optional[int] = None) -> Dict[str, Any]:
        """Restore metadata and validate the prompt positions.

        max_length, if set, bounds the prompt length. Admission caps decoding
        at the end of the rotary table.
        """
        raise ValueError(
            "This processor does not support prepared decode inputs")

    def get_preferred_media_io_kwargs(self) -> dict[str, dict[str, Any]]:
        """Return sampling defaults, below server and per-request overrides."""
        return {}

    def get_disagg_prefill_inputs(
        self,
        prompt_token_ids: List[int],
        multimodal_params: multimodal.MultimodalParams,
    ) -> Optional[multimodal.MultimodalInputLayout]:
        """Export exact encoder-side prompt layout for models that preserve it.

        Returning None keeps the model's existing prefill reconstruction path.
        Models that return a layout accept it as ``encoder_inputs`` in their
        ``build_disagg_prefill_multimodal_inputs`` method.

        Args:
            prompt_token_ids: Fully expanded prompt produced by preprocessing.
            multimodal_params: Processed media and layout metadata for the prompt.

        Returns:
            Encoder layout to carry to prefill, or None to use reconstruction.
        """
        return None

    def get_mm_item_metadata(
        self,
        prompt_token_ids: List[int],
        multimodal_data: Dict[str, Any],
        mm_item_order: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[MultimodalItemMetadata]:
        """Read the processed item record, independently of scheduling support.

        The framework supplies prompt order and output rows during input
        preparation. Model processors add encoder costs and input partitions.
        """
        return get_multimodal_item_metadata(multimodal_data)

    def __init__(self,
                 model_path,
                 config,
                 tokenizer,
                 trust_remote_code: bool = True,
                 vision_gpu_normalize: bool = False,
                 mm_encoder_only: bool = False,
                 **kwargs) -> None:
        # The processor can use a different tokenizer from the text path.
        self._tokenization_cache_requested = kwargs.pop(
            "enable_tokenization_cache", False)
        super().__init__(**kwargs)
        self._config = config
        self._model_path = model_path
        self._tokenizer = tokenizer
        self._use_fast: bool = kwargs.get('use_fast', True)
        self._trust_remote_code = trust_remote_code
        self._vision_gpu_normalize = vision_gpu_normalize
        self._mm_encoder_only = mm_encoder_only
        self._multimodal_hashing_supported: Optional[bool] = None

    def _init_tokenization_cache(self, enable_tokenization_cache: bool,
                                 tokenizer: PreTrainedTokenizerBase) -> None:
        """Build the cache on `tokenizer` if `enable_tokenization_cache`.

        Enable it only if this processor's ids for a text-only prompt equal
        `tokenizer(prompt, add_special_tokens=False)`.
        """
        self._prefix_token_cache_tokenizer = tokenizer
        self._prefix_token_cache = (create_prefix_token_cache(tokenizer)
                                    if enable_tokenization_cache else None)

    def _init_media_tokenization_cache(self,
                                       processor: "ProcessorMixin") -> None:
        """Cache expanded media text with the processor's own tokenizer."""
        if (not self._tokenization_cache_requested
                or self.media_tokenizer is None):
            return
        reason = self.media_tokenizer.install(processor)
        if reason:
            logger.warning_once(
                f"Cannot cache media tokenization for {self._model_path}: {reason}.",
                key=("media_tokenization_cache", self._model_path))

    def get_prefix_token_cache(
            self) -> Optional[Tuple[PrefixTokenCache, OffsetTokenizer]]:
        """This processor's prefix-tokenization cache and the tokenizer it caches, if enabled."""
        if self._prefix_token_cache is None:
            return None
        return self._prefix_token_cache, self._prefix_token_cache_tokenizer

    def _encode_with_tokenization_cache(
        self,
        prompt: str,
        sampling_params: Optional[SamplingParams],
        adds_no_special_tokens: bool = False,
    ) -> Optional[List[int]]:
        """Cached ids of `prompt`, or None to tokenize it in full.

        `adds_no_special_tokens`: the caller verified that its tokenizer adds no
        special tokens, so `add_special_tokens=True` does not change the ids.
        """
        if (self._prefix_token_cache is None or sampling_params is None or
            (sampling_params.add_special_tokens and not adds_no_special_tokens)
                or sampling_params.truncate_prompt_tokens is not None):
            return None
        return self._prefix_token_cache.encode(
            self._prefix_token_cache_tokenizer, prompt)

    def attach_multimodal_embeddings(
        self,
        inputs: TextPrompt,
        multimodal_embedding: Dict[str, List[torch.Tensor]],
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Handle externally provided multimodal input embeddings.

        While inputs["multi_modal_data"] is handled by __call__, this method is
        intended to process inputs["multi_modal_embeddings"].

        Auto-detokenizes `prompt_token_ids` --> `prompt` for non-fast-path VLMs
        before delegating to `_attach_multimodal_embeddings_impl`. Subclasses
        override `_attach_multimodal_embeddings_impl` (not this wrapper).

        The returned `multimodal_input` keys each attached item by the content
        of its embedding rows and of any metadata passed with them, as
        `apply_mm_hashes` keys media items, so KV-cache reuse matches only
        identical embeddings.
        """
        if not isinstance(multimodal_embedding, dict):
            raise ValueError("multimodal_embedding must be a dictionary")
        multimodal_embedding = {
            modality: _validate_embedding_items(modality, items)
            for modality, items in multimodal_embedding.items()
        }
        if (inputs.get("prompt_token_ids") is not None
                and inputs.get("prompt") is None
                and not self.supports_token_id_mm_expansion):
            inputs = self._detokenize_to_text_prompt(inputs, sampling_params)
        prompt_token_ids, extra_processed_inputs = (
            self._attach_multimodal_embeddings_impl(inputs,
                                                    multimodal_embedding,
                                                    sampling_params))
        if extra_processed_inputs is not None:
            extra_processed_inputs["multimodal_input"] = (
                self._key_attached_embeddings(
                    prompt_token_ids,
                    extra_processed_inputs["multimodal_data"],
                    inputs.get("multi_modal_uuids"),
                    multimodal_embedding,
                ))
        return prompt_token_ids, extra_processed_inputs

    def _key_attached_embeddings(
        self,
        prompt_token_ids: list[int],
        multimodal_data: dict[str, Any],
        multimodal_uuids: dict[str, list[str | None]] | None,
        attached_items: dict[str, Any],
    ) -> MultimodalInput:
        """Hash each attached item and locate it in the prompt.

        The rows of each item fill that item's embedding slots in prompt order,
        so positions and runs come from the embedding mask that fusion uses.
        Attached items are keyed on their embedding slots only: unlike media
        items, `multimodal_lengths` holds each item's row count, and positions
        and runs leave out framing tokens such as Llama 4's tile separators.
        Metadata passed with an item, such as Qwen-VL's `image_grid_thw`, sets
        the item's positions, so it is hashed together with the rows.
        The mask's prefix sum is also cached in `multimodal_data`.

        Args:
            prompt_token_ids: Prompt token IDs with expanded placeholders.
            multimodal_data: Processed data holding the item metadata record and
                `multimodal_embedding`: one `[rows, hidden]` tensor per item, or
                all items concatenated along rows.
            multimodal_uuids: Optional user-provided UUIDs per modality.
            attached_items: The caller's items per modality, as passed to
                `attach_multimodal_embeddings`.

        Returns:
            Hashes, prompt positions, lengths and runs of the attached items.
        """
        item_metadata = get_multimodal_item_metadata(multimodal_data)
        if (item_metadata is None
                or item_metadata.output_embedding_lengths is None):
            raise ValueError(
                f"{type(self).__name__} must publish MultimodalItemMetadata "
                "with output_embedding_lengths for attached embeddings")
        item_refs = item_metadata.item_refs
        item_lengths = list(item_metadata.output_embedding_lengths)
        embeddings = multimodal_data["multimodal_embedding"]
        if isinstance(embeddings, torch.Tensor):
            # Copy packed rows to the host once rather than once per item.
            embeddings = torch.split(_to_host(embeddings), item_lengths)
        # Each model checks the input shapes it takes, such as LLaVA-NeXT's
        # frames; fusion needs each item as [length, width] at one width.
        widths = set()
        for (modality, index), embedding, length in zip(item_refs,
                                                        embeddings,
                                                        item_lengths,
                                                        strict=True):
            if embedding.dim() != 2 or embedding.shape[0] != length:
                raise ValueError(
                    f"multi_modal_embeddings[{modality!r}] item {index} must "
                    f"have shape [{length}, width], got "
                    f"{tuple(embedding.shape)}")
            widths.add(embedding.shape[1])
        if len(widths) > 1:
            raise ValueError("multi_modal_embeddings items must have one "
                             f"width, got {sorted(widths)}")

        _, embed_mask, _ = _compute_mm_masks(
            _as_cpu_tensor(prompt_token_ids),
            vocab_size=self.get_vocab_size(),
            mm_token_ids=self.get_mm_token_ids(),
            mm_special_token_ids=self.get_mm_special_token_ids(),
        )
        # Raise rather than assert, so that `python -O` keeps the check.
        num_slots = int(embed_mask.sum())
        if num_slots != sum(item_lengths):
            raise ValueError(f"Prompt has {num_slots} embedding slots, but "
                             f"multi_modal_embeddings items {item_refs} hold "
                             f"{item_lengths} embedding vectors")

        item_extras = {
            modality: split_multimodal_embedding_items(items)[1]
            for modality, items in attached_items.items()
        }
        # apply_mm_hashes takes each modality's items in modality-local order.
        items_by_modality: dict[str, list[Any]] = {}
        for (modality, index), rows in sorted(zip(item_refs,
                                                  embeddings,
                                                  strict=True),
                                              key=lambda item: item[0]):
            # A packed tensor holds several items and no metadata.
            extras = item_extras.get(modality, [])
            extra = extras[index] if index < len(extras) else {}
            item = (rows, extra) if extra else rows
            items_by_modality.setdefault(modality, []).append(item)
        mm_hashes = apply_mm_hashes(items_by_modality,
                                    multimodal_uuids,
                                    hash_lib=attached_embedding_hasher)
        hashes = [mm_hashes.hashes[m][i] for m, i in item_refs]
        uuids = (None if mm_hashes.uuids is None else
                 [mm_hashes.uuids[m][i] for m, i in item_refs])

        _cache_mm_embed_cumsum(multimodal_data, embed_mask)
        start_positions, _ = _find_mm_token_start_pos_from_masks(
            embed_mask, None, item_lengths)
        item_run_cu_offsets, run_positions, run_lengths = (
            _find_mm_token_runs_from_mask(embed_mask, item_lengths))
        validate_mm_inputs(prompt_token_ids, hashes, start_positions,
                           item_lengths)
        return MultimodalInput(
            multimodal_hashes=[hexdigest_to_int32(h) for h in hashes],
            multimodal_positions=start_positions,
            multimodal_lengths=item_lengths,
            multimodal_uuids=uuids,
            multimodal_item_run_cu_offsets=item_run_cu_offsets,
            multimodal_run_positions=run_positions,
            multimodal_run_lengths=run_lengths,
        )

    def _attach_multimodal_embeddings_impl(
        self,
        inputs: TextPrompt,
        multimodal_embedding: Dict[str, List[torch.Tensor]],
        sampling_params: SamplingParams,
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Subclass hook for `attach_multimodal_embeddings`.

        Subclasses that support `multi_modal_embeddings` override this method
        rather than the wrapper `attach_multimodal_embeddings` itself. The
        returned `multimodal_data` holds `multimodal_embedding` and a
        `MultimodalItemMetadata` record whose `output_embedding_lengths` give
        each item's embedding vectors in prompt order. The wrapper has already
        validated each modality's items. Each tensor is dense, on CPU or CUDA,
        and holds bounded finite FP16, BF16 or FP32 values. Its logical size
        in bytes fits in its backing storage. The tensor is detached and
        holds only its own storage. After this hook, the wrapper rejects the
        request unless each item's `multimodal_embedding` is 2-D with its
        output length as the first dimension, all items have one width, and
        the prompt has one embedding slot per embedding vector.
        Default raises NotImplementedError.
        """
        raise NotImplementedError(
            "Input processor does not support multimodal embedding input")

    def _detokenize_to_text_prompt(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
    ) -> TextPrompt:
        """Decode `prompt_token_ids` to text and rebuild `inputs` as a TextPrompt.

        Used by `__call__` and `attach_multimodal_embeddings` to normalize
        tokenized inputs for non-fast-path VLMs before delegating to the
        subclass-specific text-prompt path.

        Also flips `sampling_params.add_special_tokens` to False so the
        subclass's re-tokenization doesn't double-add BOS/EOS on top of the
        ones already encoded in `prompt_token_ids`.

        The rebuilt prompt keeps the multimodal data, UUIDs and processor
        kwargs of `inputs`.
        """
        prompt = self.tokenizer.decode(inputs["prompt_token_ids"])
        if sampling_params is not None and sampling_params.add_special_tokens:
            logger.debug(
                "Setting add_special_tokens to False because prompt_token_ids "
                "were provided to generate. VLMs will re-encode the prompt.")
            sampling_params.add_special_tokens = False
        text_prompt = TextPrompt(
            prompt=prompt,
            multi_modal_data=inputs.get("multi_modal_data"),
            mm_processor_kwargs=inputs.get("mm_processor_kwargs") or {},
        )
        if "multi_modal_uuids" in inputs:
            text_prompt["multi_modal_uuids"] = inputs["multi_modal_uuids"]
        return text_prompt

    @property
    @abstractmethod
    def processor(self) -> AutoProcessor:
        """The HF AutoProcessor for this model."""
        ...

    @property
    @abstractmethod
    def tokenizer(self) -> PreTrainedTokenizerBase:
        """The HF tokenizer for this model."""
        return self._tokenizer

    @property
    @abstractmethod
    def config(self) -> PretrainedConfig:
        """The HF pretrained config for this model."""
        return self._config

    @property
    @abstractmethod
    def dtype(self) -> torch.dtype:
        """The dtype for this model."""
        ...

    def __call__(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Dispatch between text-prompt and tokenized+MM fast paths.

        - Tokenized+MM fast path (`prompt_token_ids` set, `multi_modal_data` set,
          no `prompt`): if the subclass opts in via
          `supports_token_id_mm_expansion`, delegate to `call_with_token_ids`;
          otherwise detokenize first and fall through to `call_with_text_prompt`.
        - Else (text prompt with/without MM data, or tokenize-only requests):
          delegate to `call_with_text_prompt`.
        """
        if (inputs.get("prompt_token_ids") is not None
                and inputs.get("multi_modal_data") is not None
                and inputs.get("prompt") is None):
            if self.supports_token_id_mm_expansion:
                result = self.call_with_token_ids(inputs, sampling_params)
                return self._capture_prepared_decode(result)
            # Fast path not supported by this VLM — detokenize and fall through
            # to the text-prompt path.
            inputs = self._detokenize_to_text_prompt(inputs, sampling_params)
        return self._capture_prepared_decode(
            self.call_with_text_prompt(inputs, sampling_params))

    def _capture_prepared_decode(
        self, result: Tuple[List[int], Optional[ExtraProcessedInputs]]
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        capture = self._decode_state_capture.get()
        if capture is not None and capture[0] is self and result[1] is not None:
            state = self.export_decode_state(result[1].get(
                "multimodal_data", {}))
            if state is not None:
                capture[1].update(prompt_token_ids=list(result[0]), state=state)
        return result

    @abstractmethod
    def call_with_text_prompt(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Process `inputs` containing a text `prompt` (and optionally `multi_modal_data`).

        Subclasses implement this with the HF processor pipeline that turns
        `(text_prompt, mm_data)` into `(token_ids, extra_processed_inputs)`.
        """
        ...

    def call_with_token_ids(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """Fast path for `prompt_token_ids + multi_modal_data` without detokenizing.

        Builds dummy placeholder text, runs `call_with_text_prompt` on it to populate the
        multimodal payload, then expands the real token IDs via
        `expand_prompt_token_ids_for_mm`.

        Requires the subclass to opt in via the `supports_token_id_mm_expansion`
        class flag and implement both of the following hooks; otherwise raises
        `NotImplementedError`:

        - `get_text_with_mm_placeholders(mm_counts: Dict[str, int]) -> str`
            Build a minimal placeholder text for the given per-modality item
            counts. Used to drive the HF processor / vision encoder without the
            real prompt.
        - `expand_prompt_token_ids_for_mm(
              prompt_token_ids: List[int],
              num_mm_tokens_per_placeholder: List[int],
              *,
              hf_processor_mm_kwargs: Optional[Dict[str, Any]] = None,
              mm_data: Optional[Dict[str, Any]] = None,
          ) -> Tuple[List[int], Optional[Dict[str, Dict[str, Any]]]]`
            Replace each MM placeholder token in `prompt_token_ids` with the
            corresponding number of MM feature tokens. Returns the expanded
            token IDs and optional `mm_data_updates` — per-modality fields to
            merge into `extra_processed_inputs["multimodal_data"]` (e.g. video
            `evs_ids` for Nano OMNI V3 rebuilt from the real prompt instead
            of the dummy one).
        """
        if not self.supports_token_id_mm_expansion:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement the tokenized+MM "
                "fast path (supports_token_id_mm_expansion is False). "
                "Detokenize `prompt_token_ids` to a text prompt before calling."
            )

        prompt_token_ids = inputs["prompt_token_ids"]
        mm_data = inputs["multi_modal_data"]
        mm_counts = _mm_data_to_counts(mm_data)

        # Run the HF processor / vision encoder on a synthetic placeholder
        # prompt to populate `extra_processed_inputs["multimodal_data"]`. Some
        # auxiliary streams (e.g. video evs_ids) computed against this dummy
        # text are stale w.r.t. the real prompt and get overwritten below.
        processor = cast(_PlaceholderProcessor, self)
        extra_processed_inputs = _process_multimodal_with_dummy_placeholders(
            processor,
            mm_data,
            mm_counts,
            inputs.get("mm_processor_kwargs"),
            sampling_params,
        )

        num_mm_tokens = _get_single_mm_token_lengths(
            mm_data,
            self,
            multimodal_data=(extra_processed_inputs
                             or {}).get("multimodal_data"),
        )
        if num_mm_tokens is None:
            raise ValueError(
                "call_with_token_ids: find_mm_token_lengths returned no token "
                "lengths for the provided multi_modal_data.")

        expanded_ids, mm_data_updates = processor.expand_prompt_token_ids_for_mm(
            prompt_token_ids,
            num_mm_tokens,
            hf_processor_mm_kwargs=inputs.get("mm_processor_kwargs"),
            mm_data=mm_data,
        )

        # Merge any model-specific auxiliary streams (e.g. video evs_ids for
        # EVS-enabled runs) into extra_processed_inputs["multimodal_data"],
        # overwriting the stale values produced from the dummy prompt above so
        # downstream consumers (`merge_evs_mm_embeds` etc.) read the values
        # rebuilt from the real prompt token IDs.
        if mm_data_updates:
            mm_container = extra_processed_inputs.setdefault(
                "multimodal_data", {})
            for modality, field_updates in mm_data_updates.items():
                mm_container.setdefault(modality, {}).update(field_updates)

        return expanded_ids, extra_processed_inputs

    @property
    def use_fast(self) -> bool:
        """
        Whether to use fast tokenizer for AutoProcessor.
        Default is True for most multimodal models.
        """
        return self._use_fast

    @property
    def multimodal_hashing_supported(self) -> Optional[bool]:
        """
        Whether multimodal hashing is supported for this processor.

        Returns None if unknown (will be detected at runtime),
        True if supported, False if not supported.
        """
        return self._multimodal_hashing_supported

    @multimodal_hashing_supported.setter
    def multimodal_hashing_supported(self, value: Optional[bool]) -> None:
        """Set the multimodal hashing support status (used for runtime detection)."""
        self._multimodal_hashing_supported = value

    def get_vocab_size(self) -> Optional[int]:
        """Return the tokenizer/model vocabulary size if available; otherwise None.

        Resolution order:
        1) self.config.vocab_size
        2) self.tokenizer.vocab_size (guarded with try/except because some
           tokenizers in transformers 5.x raise ``NotImplementedError`` from
           this property)
        """
        # 1) Model config
        if hasattr(self.config, 'vocab_size'):
            return int(self.config.vocab_size)

        # 2) Direct tokenizer on self
        # Use try/except because transformers 5.x tokenizers may raise
        # NotImplementedError from the vocab_size property even though
        # hasattr sees the attribute on the class.
        try:
            vocab_size = self.tokenizer.vocab_size
            if vocab_size is not None:
                return int(vocab_size)
        except (NotImplementedError, AttributeError):
            pass

        # 3) Fallback: len(tokenizer)
        try:
            return len(self.tokenizer)
        except (TypeError, AttributeError, NotImplementedError):
            pass

        # 4) Fallback: inner tokenizer's vocab_size or get_vocab()
        inner_tok = getattr(self.tokenizer, 'tokenizer', None)
        if inner_tok is not None:
            try:
                vs = getattr(inner_tok, 'vocab_size', None)
                if vs is not None:
                    return int(vs)
            except (NotImplementedError, AttributeError):
                pass
            try:
                return len(inner_tok.get_vocab())
            except (AttributeError, NotImplementedError):
                pass

        logger.debug(
            f"Cannot determine vocab_size from {self.__class__.__name__}. "
            "Please override this method to provide the vocabulary size. ")
        return None

    def requires_input_placeholders(self, *, tokenized: bool = False) -> bool:
        """Whether the selected input path needs caller-supplied media markers."""
        if tokenized and self.supports_token_id_mm_expansion:
            return True
        model_type = getattr(type(self), "_registered_model_type", None)
        if model_type is None:
            model_type = resolve_top_level_model_type(self.config)
        return MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
            model_type) != ContentFormat.PASSTHROUGH

    def get_alternative_placeholder_token_ids(
            self, modality: str) -> Tuple[Tuple[int, ...], ...]:
        """Return additional valid placeholder token-ID sequences for tokenized prompts.

        Consulted by OpenEngine placeholder validation on tokenized requests.
        When one of the returned sequences is present in ``prompt_token_ids``,
        it takes precedence over the raw-text placeholder registered in
        ``MULTIMODAL_PLACEHOLDER_REGISTRY`` and must account for every item of
        that modality.
        """
        return ()

    def get_mm_token_ids(self) -> Optional[Tensor]:
        """Token IDs for a logical multimodal unit; include framing tokens for one contiguous span per unit.

        Framing tokens must also be in `get_mm_special_token_ids`. Example (Mistral):
        `[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]` → `{IMG, IMG_BREAK, IMG_END}`
        = 1 span; `{IMG}` alone fragments into 3.
        Return value is a 1-D tensor of token IDs; these are token values, not
        prompt positions or per-image counts.
        """
        if hasattr(self.processor, "mm_token_ids"):
            return self.processor.mm_token_ids

        logger.debug(
            f"Cannot find mm_token_ids in {self.__class__.__name__}.processor. "
            "If needed, please override this method to return multimodal token ids. "
        )
        return None

    def get_mm_special_token_ids(self) -> Optional[Tensor]:
        """IDs for in-prompt framing tokens inside a multimodal unit that carry no vision embedding.

        Found in e.g. Mistral3/LLaMA4 (`image_break`, `image_end`). Example: for
        `[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]` return `{IMG_BREAK, IMG_END}`
        — subtracted from the embed mask so embed-slot count stays accurate.
        Return value is a 1-D tensor of token IDs; these tokens are excluded
        from the embedding-row mask.
        """
        return getattr(self.processor, "mm_special_token_ids", None)

    @property
    def get_num_multimodal_tokens(self):
        """
        Get the Hugging Face processor's '_get_num_multimodal_tokens' method.
        """
        if hasattr(self.processor, '_get_num_multimodal_tokens'):
            return self.processor._get_num_multimodal_tokens
        else:
            raise NotImplementedError(
                f"get_num_multimodal_tokens not implemented for {self.__class__.__name__}. "
                "Please override this method or ensure the processor has _get_num_multimodal_tokens method."
            )

    def get_num_tokens_per_image(
        self,
        *,
        image: Union[Image.Image, torch.Tensor],
        **kwargs,
    ):
        """
        Calculate the number of tokens generated for an image.

        Delegates to the Hugging Face processor's ``_get_num_multimodal_tokens``.

        Accepts either a PIL Image or a CHW `torch.Tensor` — the hashing path
        in `find_mm_token_lengths` feeds tensors directly to avoid a costly
        ToPIL round-trip, while existing direct callers may still pass PIL.

        Returns the token count for the given image.
        Example: for Mistral, this count includes IMG placeholders plus row
        break/end framing tokens, matching the prompt-side logical MM unit.

        Subclasses can override this method to provide custom logic to calculate the number of tokens.
        """
        if isinstance(image, torch.Tensor):
            image_h, image_w = int(image.shape[-2]), int(image.shape[-1])
        elif isinstance(image, np.ndarray):
            # HWC uint8 from ImageMediaIO's "np" format.
            image_h, image_w = int(image.shape[0]), int(image.shape[1])
        else:
            image_h, image_w = image.height, image.width
        return self.get_num_multimodal_tokens([(image_h, image_w)],
                                              **kwargs)["num_image_tokens"][0]

    def get_num_tokens_per_video(
        self,
        *,
        video: List[Union[Image.Image, torch.Tensor]],
        video_metadata: Optional[dict] = None,
        video_audio: Optional[Any] = None,
        **kwargs,
    ):
        """
        Calculate the number of tokens generated for a video.

        Delegates to the Hugging Face processor's ``_get_num_multimodal_tokens``;
        a fallback treats the video as a stack of frames if the HF processor
        lacks a video-aware path.

        Accepts a list of PIL Images or CHW `torch.Tensor` frames.

        Returns the token count for the given video.
        Example: for a video item, return the prompt-side token count for that
        one video unit, not the number of video frames.

        `video_metadata` and `video_audio` are consumed here (not forwarded
        into `get_num_multimodal_tokens`) so subclasses that don't need them
        are unaffected.

        Subclasses can override this method to provide custom logic to calculate the number of tokens.
        """
        num_frames = len(video)
        first_frame = video[0]
        if isinstance(first_frame, torch.Tensor):
            frame_h = int(first_frame.shape[-2])
            frame_w = int(first_frame.shape[-1])
        elif isinstance(first_frame, np.ndarray):
            # HWC uint8 from VideoMediaIO's "np" format.
            frame_h = int(first_frame.shape[0])
            frame_w = int(first_frame.shape[1])
        else:
            frame_h, frame_w = first_frame.height, first_frame.width

        video_size = (num_frames, frame_h, frame_w)
        try:
            return self.get_num_multimodal_tokens(
                video_sizes=[video_size], **kwargs)["num_video_tokens"][0]
        except Exception:
            # Fallback: treat video as sequence of frames
            num_tokens_per_frame = self.get_num_tokens_per_image(image=video[0],
                                                                 **kwargs)
            temporal_patch_size = self.temporal_patch_size if hasattr(
                self, 'temporal_patch_size') else 1
            return num_tokens_per_frame * num_frames // temporal_patch_size


class BaseMultimodalDummyInputsBuilder(ABC):
    """Build deterministic multimodal data for KV-cache profiling.

    Concrete processors report per-modality item sizes through
    :meth:`get_mm_max_tokens_per_item` and directly implement
    :meth:`get_dummy_mm_data`. The profiler owns modality selection and passes
    the selected per-modality item counts to the processor.

    Token unit is **encoder attention** (pre-merger), matching
    ``encoder_max_num_tokens`` and ``AttentionMetadata.max_num_tokens``.

    Note: a concrete multimodal processor inherits both this builder and
    ``BaseMultimodalInputProcessor`` (the prompt-side token-counting path).
    """

    @property
    @abstractmethod
    def tokenizer(self) -> PreTrainedTokenizerBase:
        ...

    @property
    @abstractmethod
    def config(self) -> PretrainedConfig:
        ...

    @property
    @abstractmethod
    def model_path(self) -> str:
        ...

    def get_mm_max_tokens_per_item(
        self,
        max_num_encoder_tokens: Optional[int] = None,
    ) -> Dict[str, int]:
        """Return the largest legal item size for every encoder modality.

        ``max_num_encoder_tokens=None`` asks for bounded startup maxima used to
        resolve the largest atomic item. An integer asks for the largest legal
        item of each modality under that encoder-token budget; the profiler
        uses those values to select its workload.

        Default ``{}`` → no multimodal encoder profiling (text-only fallback);
        a processor opts in by overriding this method together with
        :meth:`get_dummy_mm_data`.
        """
        if max_num_encoder_tokens is not None:
            raise NotImplementedError
        return {}

    def get_max_mm_encoder_output_embeddings(
            self, max_num_encoder_tokens: int) -> Optional[int]:
        """Bound encoder-output embeddings produced in one encoder iteration.

        The result is the aggregate number of post-encoder embeddings across
        every item that can be scheduled together under
        ``max_num_encoder_tokens``. Models opting into MM encoder item
        scheduling must override this method using their encoder geometry.

        ``None`` keeps the contract unsupported for legacy processors.
        """
        return None

    def get_mm_encoder_attention_metadata_capacity(
            self, max_num_tokens: int) -> Optional[Dict[str, int]]:
        """Return a processor-geometry-aware encoder sequence capacity.

        The keys identify model-specific attention metadata objects (for
        example, Qwen2.5-VL has separate ``full_attention`` and
        ``window_attention`` entries). ``None`` keeps the encoder model's
        conservative fallback mapping. Concrete processors should return a
        positive upper bound derived from the startup token budget and the
        same geometry constraints used to normalize runtime media.

        The default intentionally ignores the input.
        """
        return None

    def get_preferred_media_io_kwargs(self) -> Dict[str, Dict[str, Any]]:
        """Return sampling defaults, below server and per-request overrides."""
        return {}

    def get_dummy_mm_data(
        self,
        *,
        max_num_encoder_tokens: int,
        mm_counts: Mapping[str, int],
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Build processed ``multimodal_data`` for MM encoder profiling.

        Args:
            max_num_encoder_tokens: Aggregate encoder-attention token budget.
            mm_counts: Number of items to materialize for each modality. The
                profiler computes these counts within the token and item-count
                limits before calling the model-specific builder.
            dtype: Data type for floating-point encoder inputs.

        Returns:
            The model-specific tensors consumed directly by the encoder.

        Concrete processors construct the processed tensors consumed directly
        by their encoder. The default keeps profiling unsupported.
        """
        raise NotImplementedError


class MultimodalPlaceholderPlacement(enum.Enum):
    """
    The placement of the multimodal placeholder in the prompt. Valid values are:
        - BEFORE_TEXT: the placeholders are placed before the text prompt.
        - AFTER_TEXT: the placeholders are placed after the text prompt.
    """
    INVALID = -1
    BEFORE_TEXT = 0
    AFTER_TEXT = 1


@dataclass(frozen=True)
class MultimodalPlaceholderMetadata:
    """
    Metadata for the multimodal placeholder. It has 6 components:
        - placeholder_map:
            A mapping from modality to placeholder string.
            Modality can be "image", "video", "audio", etc.
        - placeholder_placement:
            The placement of the placeholders, e.g. before or after the text prompt.
            Only used when interleave_placeholders is False (the default).
            Ignored when interleave_placeholders is True.
        - placeholders_separator:
            The separator between the placeholders, e.g. some models use "\n" to separate the placeholders.
        - content_format:
            Optional override for the content format expected by the chat template.
            ContentFormat.OPENAI means the template handles multimodal content dicts natively.
            ContentFormat.STRING means the template expects plain string content.
            ContentFormat.PASSTHROUGH skips chat template rendering entirely.
            None means auto-detect at runtime via Jinja AST analysis.
        - interleave_placeholders:
            When True and content_parts is available, placeholders are inserted
            at the exact media positions within the text (interleaved).
            In this mode, placeholder_placement is ignored - the position of
            each placeholder is determined by where the media appears in the
            user's message.
            When False (default), placeholders are bulk-prepended or appended
            according to placeholder_placement.
        - prompt_modality_order:
            Fixed modality-major order the chat template emits placeholders in
            when it regroups them (e.g. Nano's Jinja counts modalities and
            emits image → video → audio regardless of chat-part send order).
            When set, `MultimodalDataTracker.item_order()` returns items sorted
            by this priority so the framework's `mm_item_order == prompt order`
            invariant holds. `None` (default) keeps chat-part send order for
            templates that preserve it.
    """
    placeholder_map: Dict[str, str] = field(default_factory=dict)
    placeholder_placement: MultimodalPlaceholderPlacement = MultimodalPlaceholderPlacement.AFTER_TEXT
    placeholders_separator: str = "\n"
    content_format: Optional[ContentFormat] = None
    interleave_placeholders: bool = False
    prompt_modality_order: Optional[Tuple[str, ...]] = None


class MultimodalPlaceholderRegistry:
    """
    Registry for the multimodal models to keep track of the placeholder information.
    """

    def __init__(self) -> None:
        self._multimodal_placeholder_by_model_type: Dict[
            str, MultimodalPlaceholderMetadata] = {}

    def __str__(self) -> str:
        self._ensure_all_providers_imported()
        s = ""
        for model_type, placeholder_metadata in self._multimodal_placeholder_by_model_type.items(
        ):
            s += "-" * 100 + "\n"
            s += f"Model type: {model_type}\n"
            s += f"Placeholder map: {placeholder_metadata.placeholder_map}\n"
            s += f"Placeholder placement: {placeholder_metadata.placeholder_placement}\n"
            s += f"Placeholders separator: \"{placeholder_metadata.placeholders_separator}\"\n"
            s += "-" * 80 + "\n"
        return s

    def set_placeholder_metadata(
            self,
            model_type: str,
            placeholder_metadata: MultimodalPlaceholderMetadata,
            registrant_module: Optional[str] = None):
        """Register placeholder metadata for ``model_type``.

        ``registrant_module`` identifies the registering module. Built-in
        registrations (under the lazily imported model zoo) only fill empty
        slots: they may run *after* an external implementation claimed the
        model type and must not clobber it (same priority rule as the model
        class registry, via the shared ``is_builtin_zoo_module`` predicate).
        """
        # Function-local: modeling modules import this module, so a top-level
        # import of the zoo index would be circular.
        from tensorrt_llm._torch.models._arch_index import is_builtin_zoo_module
        if (model_type in self._multimodal_placeholder_by_model_type
                and registrant_module is not None
                and is_builtin_zoo_module(registrant_module)):
            logger.info(f"Keeping existing placeholder metadata for model "
                        f"type {model_type}.")
            return
        self._multimodal_placeholder_by_model_type[
            model_type] = placeholder_metadata

    def _ensure_provider_imported(self, model_type: str) -> None:
        """Import the modeling module that registers ``model_type``, if needed.

        Registration is an import side effect of the (lazily imported) model
        zoo, so point lookups resolve their provider on demand; model types
        registered dynamically (or already imported) are returned as-is.
        Imports are function-local: modeling modules import this module, so a
        top-level import of the zoo index would be circular.
        """
        if model_type in self._multimodal_placeholder_by_model_type:
            return
        from tensorrt_llm._torch.models._arch_index import \
            MULTIMODAL_MODEL_TYPE_TO_MODULE
        module_name = MULTIMODAL_MODEL_TYPE_TO_MODULE.get(model_type)
        if module_name is None:
            return
        full_name = f"tensorrt_llm._torch.models.{module_name}"
        try:
            importlib.import_module(full_name)
        except ModuleNotFoundError as e:
            # Only swallow "the providing module itself is missing" (stale
            # index entry); a missing dependency inside the module is a real
            # error and must not be masked as an unregistered model type.
            if e.name != full_name:
                raise
            logger.warning(f"Lazy import of {module_name} for model type "
                           f"{model_type} failed: {e!r}")

    def _ensure_all_providers_imported(self) -> None:
        """Import every indexed multimodal provider (for enumeration APIs).

        Listing registered model types is only meaningful once all providers
        have run their registration side effects; with the zoo lazy this
        imports just the multimodal modeling modules, on first enumeration.
        """
        from tensorrt_llm._torch.models._arch_index import \
            MULTIMODAL_MODEL_TYPE_TO_MODULE
        for model_type in MULTIMODAL_MODEL_TYPE_TO_MODULE:
            self._ensure_provider_imported(model_type)

    def remove_placeholder_metadata(self, model_type: str):
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            raise ValueError(f"Model type '{model_type}' is not registered")
        del self._multimodal_placeholder_by_model_type[model_type]

    def get_registered_modalities(self, model_type: str) -> frozenset[str]:
        """Return registered media types, or an empty set for an unknown model."""
        self._ensure_provider_imported(model_type)
        metadata = self._multimodal_placeholder_by_model_type.get(model_type)
        return frozenset(
            metadata.placeholder_map) if metadata is not None else frozenset()

    def is_valid(self, model_type: str, modality: str) -> bool:
        self._ensure_provider_imported(model_type)
        return model_type in self._multimodal_placeholder_by_model_type and \
            modality in self._multimodal_placeholder_by_model_type[model_type].placeholder_map

    def get_placeholder_metadata(
            self, model_type: str) -> MultimodalPlaceholderMetadata:
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            raise ValueError(
                f"Model type {model_type} is not registered in MultimodalPlaceholderRegistry"
            )
        return self._multimodal_placeholder_by_model_type[model_type]

    def get_placeholder(self, model_type: str, modality: str) -> str:
        if not self.is_valid(model_type, modality):
            raise ValueError(
                f"Model type '{model_type}' with modality '{modality}' is not registered."
            )
        return self._multimodal_placeholder_by_model_type[
            model_type].placeholder_map[modality]

    def get_placeholder_placement(
            self, model_type: str) -> MultimodalPlaceholderPlacement:
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            raise ValueError(f"Model type '{model_type}' is not registered")
        return self._multimodal_placeholder_by_model_type[
            model_type].placeholder_placement

    def get_placeholders_separator(self, model_type: str) -> str:
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            raise ValueError(f"Model type '{model_type}' is not registered")
        return self._multimodal_placeholder_by_model_type[
            model_type].placeholders_separator

    def get_interleave_placeholders(self, model_type: str) -> bool:
        """Return whether the model opts in to interleaved placeholder insertion."""
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            return False
        return self._multimodal_placeholder_by_model_type[
            model_type].interleave_placeholders

    def get_content_format(self, model_type: str) -> Optional[ContentFormat]:
        """Get the content format override for a model type, or None for auto-detect."""
        self._ensure_provider_imported(model_type)
        if model_type not in self._multimodal_placeholder_by_model_type:
            return None
        return self._multimodal_placeholder_by_model_type[
            model_type].content_format

    def get_prompt_modality_order(self,
                                  model_type: str) -> Optional[Tuple[str, ...]]:
        """Modality-major order the model's template emits placeholders in, or None to preserve send order."""
        if model_type not in self._multimodal_placeholder_by_model_type:
            return None
        return self._multimodal_placeholder_by_model_type[
            model_type].prompt_modality_order

    def get_registered_image_model_types(self) -> Tuple[str, ...]:
        self._ensure_all_providers_imported()
        return tuple(
            model_type
            for model_type in self._multimodal_placeholder_by_model_type
            if "image" in self.
            _multimodal_placeholder_by_model_type[model_type].placeholder_map)

    def get_registered_video_model_types(self) -> Tuple[str, ...]:
        self._ensure_all_providers_imported()
        return tuple(
            model_type
            for model_type in self._multimodal_placeholder_by_model_type
            if "video" in self.
            _multimodal_placeholder_by_model_type[model_type].placeholder_map)

    def get_registered_audio_model_types(self) -> Tuple[str, ...]:
        self._ensure_all_providers_imported()
        return tuple(
            model_type
            for model_type in self._multimodal_placeholder_by_model_type
            if "audio" in self.
            _multimodal_placeholder_by_model_type[model_type].placeholder_map)

    def get_registered_model_types(self) -> Tuple[str, ...]:
        self._ensure_all_providers_imported()
        return tuple(self._multimodal_placeholder_by_model_type.keys())


MULTIMODAL_PLACEHOLDER_REGISTRY = MultimodalPlaceholderRegistry()


class InputProcessorRegistry:

    def __init__(self) -> None:
        self._input_processors_cls_by_model_type: Dict[
            Type[nn.Module], Type[InputProcessor]] = {}

    @staticmethod
    def video_frame_selector(
        input_processor: object,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        clip: int = 0,
    ) -> Optional["VideoFrameSelector"]:
        """Bind the processor's frame plan to this checkpoint and request.

        ``clip`` is the video's position among the request's videos, which
        its ``video_metadata`` record follows. None keeps the loader's
        uniform schedule.
        """
        if not isinstance(input_processor, BaseMultimodalInputProcessor):
            return None
        sampler = type(input_processor).video_frame_sampler
        if sampler is None:
            return None
        component = getattr(input_processor.processor, "video_processor", None)
        return bind_video_frame_plan(
            component, sampler,
            VideoSamplingSpec.from_kwargs(mm_processor_kwargs), clip)

    def processor_classes(
        self,
        config: PretrainedConfig,
    ) -> tuple[Optional[type[nn.Module]], Optional[type[InputProcessor]]]:
        """Resolve the model and its registered input processor from the checkpoint."""
        from tensorrt_llm._torch.models import get_model_architecture

        try:
            model_cls, _ = get_model_architecture(config)
            return model_cls, self._input_processors_cls_by_model_type.get(
                model_cls)
        except (RuntimeError, ConfigInputError, UnsupportedError):
            # Modeling V2 can register a processor without a model zoo class.
            from tensorrt_llm._torch.modeling_v2._router_index import \
                modeling_v2_input_processor
            processor_cls = modeling_v2_input_processor(config)
            if processor_cls is None:
                logger.info("Unregistered model, using DefaultInputProcessor")
            return None, processor_cls


INPUT_PROCESSOR_REGISTRY = InputProcessorRegistry()


def support_multimodal_disaggregated(model_cls: Type[nn.Module]):
    """
    Model-class decorator to declare support for multimodal disaggregated inputs.

    Apply this to a model class AFTER its input processor has been registered via
    @register_input_processor. The decorator will locate the processor class,
    validate requirements, and set `support_mm_disagg = True` on both
    the processor class and the model class.

    The processor implements ``build_disagg_prefill_multimodal_inputs(inputs,
    mm_handles, *, mm_hashes=None)`` and returns ``(prompt_token_ids,
    MultimodalParams)``. The params hold prompt layout, item metadata, and
    embedding handles; the worker resolves the handles before model execution.
    """
    processor_cls = INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type.get(
        model_cls)
    if processor_cls is None:
        raise RuntimeError(
            f"No input processor registered for {model_cls.__name__}; ensure @register_input_processor is applied closer to the class than @supports_multimodal_disagg."
        )
    if not issubclass(processor_cls, BaseMultimodalInputProcessor):
        raise TypeError(
            f"{processor_cls.__name__} must inherit from BaseMultimodalInputProcessor to support multimodal disagg"
        )
    method = getattr(processor_cls, "build_disagg_prefill_multimodal_inputs",
                     None)
    if method is None or not callable(method):
        raise TypeError(
            f"{processor_cls.__name__} must implement a callable method `build_disagg_prefill_multimodal_inputs` to support multimodal disagg"
        )

    setattr(processor_cls, "support_mm_disagg", True)
    setattr(model_cls, "support_mm_disagg", True)
    return model_cls


def register_input_processor(
        processor_cls: Type[InputProcessor],
        model_type: str,
        placeholder_metadata: MultimodalPlaceholderMetadata = None):
    """
    Register an input processor to a model class.

    NOTE:
        1. Since this API is only used for multimodal models, we are checking
           the model type only for that.
        2. If this is used for other models in the future, this logic needs to be
           updated e.g. adding another version of this API without the model_type.
    """

    def wrapper(model_cls: N) -> N:
        INPUT_PROCESSOR_REGISTRY._input_processors_cls_by_model_type[
            model_cls] = processor_cls
        if placeholder_metadata is None:
            raise ValueError(
                f"A valid placeholder_metadata must be provided but got {placeholder_metadata}"
            )

        MULTIMODAL_PLACEHOLDER_REGISTRY.set_placeholder_metadata(
            model_type,
            placeholder_metadata,
            registrant_module=model_cls.__module__)

        # Expose the registered model_type on the processor class so callers
        # can look it up without re-deriving it from the HF config.
        processor_cls._registered_model_type = model_type

        return model_cls

    return wrapper


def _warn_prompt_token_cache_ignored(processor_name: str) -> None:
    logger.warning_once(
        f"prompt_token_cache_config is ignored: {processor_name} does not "
        "support the shared prompt token cache.",
        key="prompt_token_cache_unsupported_processor")


def create_input_processor(
    model_path_or_dir: str,
    tokenizer,
    checkpoint_format: CheckpointFormat | str | None = CheckpointFormat.HF,
    trust_remote_code: bool = True,
    enable_tokenization_cache: bool = False,
    prompt_token_cache_config: Optional["PromptTokenCacheConfig"] = None,
    **kwargs,
) -> Union[InputProcessor, BaseMultimodalInputProcessor]:
    """Create an input processor for a specific model.

    Args:
        model_path_or_dir: Path or repo id used to locate pretrained config/tokenizer.
        tokenizer: Tokenizer instance.
        checkpoint_format: Checkpoint format identifier. "HF" and "MX" use Hugging
            Face-style config loading, because MX loads Hugging Face-format
            checkpoints; "mistral" and "mistral_large_3" use the native Mistral
            config; any other value skips HF config loading. Default is "HF".
        trust_remote_code: Whether Hugging Face config/processor loading may run
            model-provided Python code.
        enable_tokenization_cache: Whether the ``DefaultInputProcessor`` caches
            the tokenization of recent prompts. Ignored for model-specific
            (multimodal) input processors unless they set
            ``supports_tokenization_cache``.
        prompt_token_cache_config: Node-shared prompt token cache, passed to
            input processors that set ``supports_prompt_token_cache``.
        **kwargs: Additional arguments passed to input processor constructors
            (e.g., video_pruning_rate for multimodal models).

    Returns:
        An InputProcessor implementation (model-specific if registered; otherwise DefaultInputProcessor).
    """
    from tensorrt_llm._torch.model_config import (ModelConfig,
                                                  hf_remote_code_lock)

    config = None

    if checkpoint_format in (CheckpointFormat.HF, CheckpointFormat.MX):
        try:
            model_config = ModelConfig.from_pretrained(
                model_path_or_dir, trust_remote_code=trust_remote_code)
            config = model_config.pretrained_config
        except (ValueError, EnvironmentError) as e:
            logger.debug(
                f"Unable to load HF config from {model_path_or_dir}: {e}. Falling back."
            )
    elif checkpoint_format in (CheckpointFormat.MISTRAL,
                               CheckpointFormat.MISTRAL_LARGE_3):
        logger.debug(f"Detected checkpoint_format={checkpoint_format}.")
        from tensorrt_llm._torch.models.checkpoints.mistral.config_loader import \
            MistralConfigLoader
        from tensorrt_llm._torch.models.modeling_mistral import \
            MistralNativeInputProcessor
        model_config = MistralConfigLoader().load(model_path_or_dir)
        config = model_config.pretrained_config
        if prompt_token_cache_config is not None:
            _warn_prompt_token_cache_ignored(
                MistralNativeInputProcessor.__name__)
        return MistralNativeInputProcessor(model_path_or_dir,
                                           config,
                                           tokenizer,
                                           trust_remote_code=trust_remote_code,
                                           **kwargs)
    else:
        logger.debug(
            f"checkpoint_format={checkpoint_format}; skipping HF config load.")

    if config is not None:
        model_cls, input_processor_cls = INPUT_PROCESSOR_REGISTRY.processor_classes(
            config)
        if input_processor_cls is not None:
            if "vision_gpu_normalize" in kwargs:
                supports_gpu_norm = getattr(
                    model_cls or input_processor_cls,
                    "supports_vision_gpu_normalize",
                    False,
                )
                kwargs["vision_gpu_normalize"] = (kwargs["vision_gpu_normalize"]
                                                  and supports_gpu_norm)
            if getattr(input_processor_cls, "supports_tokenization_cache",
                       False):
                kwargs["enable_tokenization_cache"] = enable_tokenization_cache
            elif enable_tokenization_cache:
                logger.warning_once(
                    f"enable_tokenization_cache is ignored: "
                    f"{input_processor_cls.__name__} does not support the "
                    "prefix tokenization cache.",
                    key="tokenization_cache_unsupported_processor")
            if (issubclass(input_processor_cls, BaseMultimodalInputProcessor)
                    and input_processor_cls.supports_prompt_token_cache):
                kwargs["prompt_token_cache_config"] = prompt_token_cache_config
                if (prompt_token_cache_config is not None
                        and kwargs.pop("enable_tokenization_cache", False)):
                    logger.warning(
                        "prompt_token_cache_config takes precedence over "
                        f"enable_tokenization_cache for {input_processor_cls.__name__}."
                    )
            elif prompt_token_cache_config is not None:
                _warn_prompt_token_cache_ignored(input_processor_cls.__name__)
            # Input processors build an AutoTokenizer/AutoProcessor with
            # trust_remote_code; doing so copies the checkpoint's .py files
            # into the shared HF module cache non-atomically, and a rank that
            # imports a file another rank is still writing fails with
            # "module ... has no attribute ...". The lock lets the first rank
            # fill the cache and the rest load concurrently once it is complete.
            with hf_remote_code_lock():
                return input_processor_cls(model_path_or_dir,
                                           config,
                                           tokenizer,
                                           trust_remote_code=trust_remote_code,
                                           **kwargs)

    if prompt_token_cache_config is not None:
        _warn_prompt_token_cache_ignored(DefaultInputProcessor.__name__)
    return DefaultInputProcessor(
        None,
        None,
        tokenizer,
        enable_tokenization_cache=enable_tokenization_cache)


def _mm_data_to_counts(mm_data: Dict[str, Any]) -> Dict[str, int]:
    """Normalize multimodal data to per-key counts (each value as list length)."""
    mm_items = {
        k: (v if isinstance(v, list) else [v])
        for k, v in mm_data.items()
    }
    return {k: len(v) for k, v in mm_items.items()}


def _process_multimodal_with_dummy_placeholders(
    input_processor: "_PlaceholderProcessor",
    mm_data: Dict[str, Any],
    mm_counts: Dict[str, int],
    mm_processor_kwargs: Optional[Dict[str, Any]],
    sampling_params: SamplingParams,
) -> ExtraProcessedInputs:
    """Run input_processor with dummy text placeholders for multi-modal slots; return extra processed inputs."""
    dummy_text = input_processor.get_text_with_mm_placeholders(mm_counts)
    dummy_inputs = TextPrompt(
        prompt=dummy_text,
        multi_modal_data=mm_data,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    # input_processor runs the HF processor / vision encoder on mm_data (e.g. images).
    # extra_processed_inputs contains the processed MM data keyed under "multimodal_data";
    # it is reused later with the real token IDs so we do not run the vision encoder again.
    _, extra_processed_inputs = input_processor(dummy_inputs, sampling_params)
    if extra_processed_inputs is None:
        return {}
    return extra_processed_inputs


def _get_single_mm_token_lengths(
    mm_data: Dict[str, Any],
    input_processor: BaseMultimodalInputProcessor,
    *,
    multimodal_data: Optional[Dict[str, Any]] = None,
) -> Optional[List[int]]:
    """Get the single set of MM token lengths (first value from find_mm_token_lengths). Returns None if empty."""
    # TODO: Just like in multimodal_hashing_process, here we assume there is only one modality for now
    num_mm_tokens_by_key = find_mm_token_lengths(
        mm_data, input_processor, multimodal_data=multimodal_data)
    if not num_mm_tokens_by_key:
        return None
    # find_mm_token_lengths returns Dict[modality, List[int]], e.g. {"image": [2928, 2928]}.
    # We need the list of per-item lengths (for _find_mm_token_start_pos_from_masks). We take
    # the first modality's list; multi-modality is not yet supported
    # (see TODO in multimodal_hashing_process).
    num_mm_tokens = next(iter(num_mm_tokens_by_key.values()))
    if len(num_mm_tokens) <= 0:
        return None
    return num_mm_tokens


def _cache_mm_embed_cumsum(multimodal_data: Dict[str, Any],
                           embed_mask: torch.Tensor) -> None:
    """Cache the int64 prefix sum of a flat CPU embedding mask without replacing existing data."""
    if "multimodal_embed_mask_cumsum" not in multimodal_data:
        multimodal_data["multimodal_embed_mask_cumsum"] = embed_mask.cumsum(
            0, dtype=torch.int64)


def maybe_compute_mm_embed_cumsum(
    prompt_token_ids: List[int],
    extra_processed_inputs: Optional[ExtraProcessedInputs],
    input_processor: BaseMultimodalInputProcessor,
) -> None:
    """Ensure `multimodal_embed_mask_cumsum` is present in `extra_processed_inputs`.

    Silently skipped if the processor provides neither `vocab_size` nor
    `mm_token_ids`.

    Idempotent: no-op when the cumsum is already populated. Otherwise
    classifies every prompt position via the processor's `mm_token_ids` /
    `vocab_size` predicate (with specials subtracted), takes the int64
    prefix sum, and stores the flat `int64[prompt_len]` tensor at
    `extra_processed_inputs["multimodal_data"]["multimodal_embed_mask_cumsum"]`.

    """
    if extra_processed_inputs is None:
        return
    mm_data = extra_processed_inputs.get("multimodal_data")
    if mm_data is None:
        return

    # The scheduler needs the bidirectional-block flag even when hashing has
    # already cached the cumsum. Propagate it before the idempotency check.
    mm_data.setdefault(
        "mm_bidirectional_blocks",
        bool(getattr(input_processor, "mm_bidirectional_blocks", False)),
    )

    if "multimodal_embed_mask_cumsum" in mm_data:
        return

    vocab_size = input_processor.get_vocab_size()
    mm_token_ids = input_processor.get_mm_token_ids()
    if vocab_size is None and mm_token_ids is None:
        logger.debug(
            "maybe_compute_mm_embed_cumsum: processor provides neither "
            "vocab_size nor mm_token_ids — skipping cumsum computation.")
        return

    input_ids = _as_cpu_tensor(prompt_token_ids)
    _, embed_mask, _ = _compute_mm_masks(
        input_ids,
        vocab_size=vocab_size,
        mm_token_ids=mm_token_ids,
        mm_special_token_ids=input_processor.get_mm_special_token_ids(),
    )
    # Cache the int64 cumsum; request-invariant, read once per chunk.
    _cache_mm_embed_cumsum(mm_data, embed_mask)


class _InputProcessorCallable(Protocol):

    def __call__(
        self, inputs: TextPrompt, sampling_params: SamplingParams
    ) -> tuple[list[int], ExtraProcessedInputs | None]:
        ...


class _PlaceholderProcessor(_InputProcessorCallable, Protocol):
    """Hooks for the generic token ID expansion path."""

    def get_text_with_mm_placeholders(self, mm_counts: dict[str, int]) -> str:
        ...

    def expand_prompt_token_ids_for_mm(
        self,
        prompt_token_ids: list[int],
        num_mm_tokens_per_placeholder: list[int],
        *,
        hf_processor_mm_kwargs: dict[str, Any] | None = None,
        mm_data: dict[str, Any] | None = None,
    ) -> tuple[list[int], dict[str, dict[str, Any]] | None]:
        ...


def _validate_media_representations(modality: str, items: list | tuple) -> None:
    from .multimodal_data import VideoData

    float_kind = None
    byte_kind = None
    for item in items:
        if modality == "video":
            if isinstance(item, VideoData):
                item = item.frames
            if isinstance(item, list) and item:
                item = item[0]
        if isinstance(item, Image.Image):
            byte_kind = "PIL image"
        elif isinstance(item, torch.Tensor):
            if item.is_floating_point():
                float_kind = "float tensor"
            elif item.dtype == torch.uint8:
                byte_kind = "uint8 tensor"
        elif isinstance(item, np.ndarray):
            if np.issubdtype(item.dtype, np.floating):
                float_kind = "float array"
            elif item.dtype == np.uint8:
                byte_kind = "uint8 array"
        if float_kind and byte_kind:
            raise ValueError(
                f"{modality} inputs in one request must use one representation; "
                f"got {float_kind} and {byte_kind}")


def _apply_video_processing_hashes(
        source_hashes: list[str], options: dict[str, Any],
        hash_lib: Callable[[], Any]) -> Optional[str]:
    """Fold shared options and each video's own clock override into its item hash.

    Sampling options key by name, wherever the request put them. Without
    options, the item hashes stay as they are.
    """
    try:
        spec = VideoSamplingSpec.from_kwargs(options)
    except ValueError:
        # A processor outside the shared video contract reads its own options.
        metadata = None
    else:
        metadata = spec.video_metadata
        options = {**video_processor_options(options), **spec.cache_key()}
        if not options and metadata is None:
            return _hash_mm_processor_kwargs(options, hash_lib)
    record_keys: list[str | None] = [""] * len(source_hashes)
    if metadata is not None:
        try:
            records = video_metadata_records(metadata, len(source_hashes))
            record_keys = [
                _hash_mm_processor_kwargs(record, hash_lib, video_options=True)
                for record in records
            ]
        except (TypeError, ValueError):
            # A processor can ignore metadata outside the shared video contract.
            record_keys = [None] * len(source_hashes)

    common_hash = _hash_mm_processor_kwargs(options,
                                            hash_lib,
                                            video_options=True)
    common_key = common_hash or uuid.uuid4().hex
    for i, (digest,
            key) in enumerate(zip(source_hashes, record_keys, strict=True)):
        hasher = hash_lib()
        if key is None:
            key = uuid.uuid4().hex
        hasher.update(serialize_item((digest, common_key, key)))
        source_hashes[i] = hasher.hexdigest()
    return common_hash if None not in record_keys else None


def create_input_processor_with_hash(
    input_processor: BaseMultimodalInputProcessor,
    hash_lib=default_hasher,
    *,
    encoder_cache_enabled: bool = False,
) -> _InputProcessorCallable:
    """Creates a modified processor that applies additional logic like (hashing, find mm chunk positions) to the input processor

    Args:
        original_processor: The original input processor to wrap.
        hash_lib: hasher to use (default: blake3)
        encoder_cache_enabled: Whether to generate processor-kwargs hashes for
            persistent multimodal encoder-cache keys.

    Returns:
        A wrapped processor that modifies prompts before processing.
    """
    if callable(getattr(input_processor, "get_mm_encoder_item_metadata", None)):
        raise TypeError(
            "get_mm_encoder_item_metadata() has been removed; implement "
            "get_mm_item_metadata() returning MultimodalItemMetadata instead.")

    def multimodal_hashing_process(
        inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        """
        Process multimodal hashing for media tokens if possible.

        Delegates the raw `(token_ids, extra_processed_inputs)` production to
        the input processor's `__call__` (which itself dispatches between the
        text-prompt and tokenized+MM fast paths), then computes hashes,
        positions, and masks on top.

        Supports optional user-provided UUIDs via 'multi_modal_uuids' in inputs.
        When a UUID is provided for a multimodal item, it contributes to the
        derived cache digest and is preserved as the external identity in KV
        cache events.
        """
        assert 'multi_modal_data' in inputs, "multi_modal_data must be provided for hashing support."
        mm_data = inputs['multi_modal_data']

        # Extract optional UUIDs (can be None, or dict with same structure as mm_data)
        mm_uuids = inputs.get('multi_modal_uuids', None)

        mm_hashes, mm_uuids_by_key = apply_mm_hashes(mm_data, mm_uuids,
                                                     hash_lib)

        prompt_token_ids, extra_processed_inputs = input_processor(
            inputs, sampling_params)
        if extra_processed_inputs is None:
            extra_processed_inputs = {}
        multimodal_data = extra_processed_inputs.setdefault(
            "multimodal_data", {})
        if not isinstance(multimodal_data, dict):
            raise TypeError(
                "extra_processed_inputs['multimodal_data'] must be a dict")
        options = inputs.get("mm_processor_kwargs") or {}
        video_hashes = mm_hashes.get("video")
        options_hash = None
        if video_hashes:
            options_hash = _apply_video_processing_hashes(
                video_hashes, options, hash_lib)
        elif encoder_cache_enabled:
            options_hash = _hash_mm_processor_kwargs(options, hash_lib)
        if encoder_cache_enabled:
            multimodal_data["mm_processor_kwargs_hash"] = options_hash

        num_mm_tokens_by_key = find_mm_token_lengths(
            mm_data,
            input_processor,
            multimodal_data=(extra_processed_inputs
                             or {}).get("multimodal_data"),
        )
        # Raise (rather than returning ([], None)) so process_prompt_maybe_hash
        # treats this as a failed hashing attempt: it falls back to the basic
        # input processor and caches multimodal_hashing_supported=False instead
        # of marking hashing as supported and forwarding an empty prompt
        # downstream.
        if not num_mm_tokens_by_key:
            raise ValueError(
                "multimodal hashing could not determine multimodal token "
                "lengths for the provided input.")
        # `mm_hashes_flat`, `start_positions`, and `num_mm_tokens` must all
        # index items at the same offsets — project into prompt order via the
        # manifest.
        mm_item_order = inputs.get("mm_item_order")
        metadata = get_multimodal_item_metadata(multimodal_data)
        if mm_item_order:
            item_refs = tuple(
                (entry["modality"], entry["index"]) for entry in mm_item_order)
        elif metadata is not None:
            item_refs = metadata.item_refs
        else:
            present = [
                m for m, lengths in num_mm_tokens_by_key.items() if lengths
            ]
            if len(present) != 1:
                get_item_metadata = getattr(input_processor,
                                            "get_mm_item_metadata", None)
                metadata = (get_item_metadata(prompt_token_ids, multimodal_data,
                                              None)
                            if get_item_metadata is not None else None)
                if metadata is None:
                    raise ValueError(
                        "Mixed multimodal inputs require prompt-ordered item metadata"
                    )
                item_refs = metadata.item_refs
            else:
                modality = present[0]
                item_refs = tuple(
                    (modality, i)
                    for i in range(len(num_mm_tokens_by_key[modality])))
        num_mm_tokens = [num_mm_tokens_by_key[m][i] for m, i in item_refs]
        if len(num_mm_tokens) <= 0:
            raise ValueError("multimodal hashing produced an empty multimodal "
                             "token-length list.")

        vocab_size = input_processor.get_vocab_size()
        mm_ids = input_processor.get_mm_token_ids()
        mm_special_token_ids = input_processor.get_mm_special_token_ids()
        if vocab_size is None and mm_ids is None:
            raise ValueError(
                "Cannot locate vocab_size or mm_token_ids for multimodal token preprocessing"
            )
        # Compute all three masks once here and reuse downstream. The embed
        # cumsum is stashed into extra_processed_inputs so the wrapper's
        # subsequent maybe_compute_mm_embed_cumsum call short-circuits via
        # its idempotency guard, avoiding a second full-sequence isin pass.
        input_ids_tensor = _as_cpu_tensor(prompt_token_ids)
        if input_ids_tensor.numel() == 0:
            start_positions, start_special_token_positions = [], []
            item_run_cu_offsets, run_positions, run_lengths = [0], [], []
            multimodal_embedding_lengths = []
        else:
            mm_mask, embed_mask, special_mask = _compute_mm_masks(
                input_ids_tensor,
                vocab_size=vocab_size,
                mm_token_ids=mm_ids,
                mm_special_token_ids=mm_special_token_ids,
            )
            _cache_mm_embed_cumsum(multimodal_data, embed_mask)
            start_positions, start_special_token_positions = (
                _find_mm_token_start_pos_from_masks(mm_mask, special_mask,
                                                    num_mm_tokens))
            item_run_cu_offsets, run_positions, run_lengths = (
                _find_mm_token_runs_from_mask(mm_mask, num_mm_tokens))
            multimodal_embedding_lengths = (
                _find_mm_embedding_lengths_from_masks(mm_mask, embed_mask,
                                                      num_mm_tokens))
        prepared_metadata = MultimodalItemMetadata(
            item_refs, output_embedding_lengths=multimodal_embedding_lengths)
        multimodal_data[
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = _merge_mm_item_metadata(
                prepared_metadata, metadata)
        # Store special token offsets if available
        if len(start_special_token_positions
               ) > 0 and mm_special_token_ids is not None:
            extra_processed_inputs["multimodal_data"][
                "special_token_offsets"] = start_special_token_positions
        # Hashes, UUIDs and token spans use the same prompt-ordered item refs.
        mm_hashes_flat = [mm_hashes[m][i] for m, i in item_refs]
        mm_uuid_list = (None if mm_uuids_by_key is None else
                        [mm_uuids_by_key[m][i] for m, i in item_refs])
        validate_mm_inputs(prompt_token_ids, mm_hashes_flat, start_positions,
                           num_mm_tokens)
        mm_hashes_int32 = [hexdigest_to_int32(h) for h in mm_hashes_flat
                           ]  # nested list w/ multiple int32 per hash

        extra_processed_inputs[
            "multimodal_input"] = MultimodalInput.from_components(
                mm_hashes_int32, start_positions, num_mm_tokens, mm_uuid_list,
                item_run_cu_offsets, run_positions, run_lengths)
        return prompt_token_ids, extra_processed_inputs

    def process_prompt_maybe_hash(
        inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        try_multimodal_hashing = False  # only used for first time
        use_multimodal_hashing = False  # used for subsequent calls
        mm_data = inputs.get("multi_modal_data", {})
        for modality in ("image", "video"):
            items = mm_data.get(modality)
            if isinstance(items, (list, tuple)) and len(items) > 1:
                _validate_media_representations(modality, items)
        # Any subset of the supported modalities is eligible for hashing.
        # ``None`` and empty-container payloads are skipped so an empty bucket
        # doesn't gate off hashing for the modalities that are actually present.
        modalities = [
            m for m, d in mm_data.items()
            if d is not None and not (isinstance(d, (list, tuple)) and not d)
        ]
        if modalities and all(m in MEDIA_MODALITIES for m in modalities):
            if input_processor.multimodal_hashing_supported is not None:
                use_multimodal_hashing = input_processor.multimodal_hashing_supported
            else:
                # First-time probe: attempt hashing and latch the result on
                # the input processor.
                try_multimodal_hashing = True

        if try_multimodal_hashing or use_multimodal_hashing:
            try:
                prompt_token_ids, extra_processed_inputs = multimodal_hashing_process(
                    inputs, sampling_params)
                if try_multimodal_hashing:
                    # if trying for first time, set the flag to True
                    with _HASHING_PROBE_LOCK:
                        input_processor.multimodal_hashing_supported = True
            except Exception as e:
                logger.warning(f"Multimodal hashing failed: {e}.")
                if try_multimodal_hashing:
                    # If trying for the first time, fall back to the basic
                    # input processor. Latch hashing off only when that
                    # succeeds: a request both reject says nothing about
                    # hashing support.
                    logger.warning("Falling back to basic input processor.")
                    try:
                        prompt_token_ids, extra_processed_inputs = input_processor(
                            inputs, sampling_params)
                    except Exception as e2:
                        logger.warning(f"Basic input processor failed: {e}.")
                        logger.debug(traceback.format_exc())
                        raise e2
                    # A concurrent probe that succeeded meanwhile showed
                    # hashing works; its True stands.
                    with _HASHING_PROBE_LOCK:
                        if input_processor.multimodal_hashing_supported is None:
                            input_processor.multimodal_hashing_supported = False
                else:
                    raise e
        else:
            try:
                prompt_token_ids, extra_processed_inputs = input_processor(
                    inputs, sampling_params)
            except Exception as e:
                logger.warning(f"Basic input processor failed: {e}.")
                logger.debug(traceback.format_exc())
                raise e

        return prompt_token_ids, extra_processed_inputs

    def input_processor_wrapper(
        inputs: TextPrompt, sampling_params: SamplingParams
    ) -> Tuple[List[int], Optional[ExtraProcessedInputs]]:
        # The input processor's __call__ dispatches between the text-prompt
        # and tokenized+MM fast paths internally; this wrapper only adds
        # hashing/masking/cumsum on top.
        prompt_token_ids, extra_processed_inputs = process_prompt_maybe_hash(
            inputs, sampling_params)

        maybe_compute_mm_embed_cumsum(prompt_token_ids, extra_processed_inputs,
                                      input_processor)
        if extra_processed_inputs is None:
            return prompt_token_ids, extra_processed_inputs

        multimodal_data = extra_processed_inputs.get("multimodal_data")
        if not isinstance(multimodal_data, dict):
            return prompt_token_ids, extra_processed_inputs

        prepared_metadata = get_multimodal_item_metadata(multimodal_data)
        get_item_metadata = getattr(input_processor, "get_mm_item_metadata",
                                    None)
        item_metadata = (get_item_metadata(prompt_token_ids, multimodal_data,
                                           inputs.get("mm_item_order")) if
                         get_item_metadata is not None else prepared_metadata)
        if item_metadata is not None and not isinstance(item_metadata,
                                                        MultimodalItemMetadata):
            raise TypeError(
                "get_mm_item_metadata() must return a MultimodalItemMetadata or None"
            )
        item_metadata = _merge_mm_item_metadata(prepared_metadata,
                                                item_metadata)
        if item_metadata is None:
            return prompt_token_ids, extra_processed_inputs
        mm_item_order = inputs.get("mm_item_order")
        if mm_item_order and item_metadata.item_refs != tuple(
            (entry["modality"], entry["index"]) for entry in mm_item_order):
            raise ValueError(
                "Multimodal item references do not match the prompt item order")
        item_metadata.validate()
        multimodal_data[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = item_metadata
        return prompt_token_ids, extra_processed_inputs

    return input_processor_wrapper
