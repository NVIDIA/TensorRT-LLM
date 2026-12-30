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

import copy
import enum
import importlib
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from itertools import accumulate
from operator import itemgetter
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Dict, Iterator,
                    List, Mapping, NamedTuple, Optional, Protocol, Sequence,
                    Tuple, Type, TypeVar, Union, cast)

import numpy as np
import torch
from blake3 import blake3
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
from .media_io import (MEDIA_IO_REGISTRY, VideoMediaIO, decode_base64_image,
                       hash_local_file, is_local_media_url, local_file_identity,
                       read_media_bytes)
from .mm_preprocessor_cache import MMPreprocessorCache, _canonical_encoding
from .model_config import resolve_top_level_model_type
# yapf: disable
from .multimodal import (MULTIMODAL_ENCODER_ITEM_METADATA_KEY, MultimodalInput,
                         MultimodalItemMetadata, _as_cpu_tensor,
                         _compute_mm_masks, get_multimodal_item_metadata,
                         own_storage, split_multimodal_embedding_items)
# yapf: enable
from .multimodal_data import (MEDIA_MODALITIES, AudioData, ContentHasher,
                              ImageData, MultimodalHasher, VideoData,
                              _media_format, _mm_data_to_counts)
from .prefix_token_cache import (OffsetTokenizer, PrefixTokenCache,
                                 create_prefix_token_cache)
from .tokenization import MediaTokenizer, tokenize_prompt
from .video import VideoFrameSampler, VideoSamplingSpec, bind_video_frame_plan

if TYPE_CHECKING:
    from transformers import ProcessorMixin

    from ..llmapi.llm_args import PromptTokenCacheConfig
    from .media_io import VideoFrameSelector

N = TypeVar("N", bound=Type[nn.Module])

ExtraProcessedInputs = Dict[str, Any]
_ProcessorResult = tuple[list[int], ExtraProcessedInputs | None]
_PromptMasks = tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                     torch.Tensor | None]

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


class MultimodalItemSpans(NamedTuple):
    """Prompt token runs of the media items, in prompt order.

    These are the MultimodalInputLayout fields without the prompt copy and
    the item types, which only the encoder handoff needs.
    """
    multimodal_lengths: list[int]
    multimodal_positions: list[int]
    multimodal_embedding_lengths: list[int]
    multimodal_item_run_cu_offsets: list[int]
    multimodal_run_positions: list[int]
    multimodal_run_lengths: list[int]
    special_token_offsets: list[int] | None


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
    Base class for multimodal input processors.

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

    # Whether `decode_videos` decodes encoded video bytes and local video
    # files with the processor's own decoder. The encoded size limit of the
    # standard decoder then does not apply to the caller's own bytes, files
    # and data URIs, and a local file reaches it as its resolved path.
    decodes_video_bytes: ClassVar[bool] = False

    # Set by `_init_tokenization_cache`; None (no cache) for a processor that
    # never calls it.
    _prefix_token_cache: Optional[PrefixTokenCache] = None
    _prefix_token_cache_tokenizer: Optional[PreTrainedTokenizerBase] = None
    _processor_fingerprint: bytes | None = None
    _use_fast: bool = True
    _multimodal_hashing_supported: Optional[bool] = None

    _decode_state_capture: ClassVar[ContextVar] = ContextVar(
        "multimodal_decode_state_capture", default=None)
    _mm_item_memos: ClassVar[ContextVar] = ContextVar("mm_item_memos",
                                                      default=None)

    def split_mm_preprocessor_cache_items(
        self,
        modality: str,
        fields: Mapping[str, torch.Tensor],
        num_items: int,
    ) -> Optional[Sequence[Mapping[str, torch.Tensor]]]:
        """A processor uses the multimodal preprocessor cache for this modality
        only if it overrides this hook.

        The default returns `None` and leaves caching off. With a nonzero
        capacity (`multimodal_config.preprocessor_cache_max_bytes`), the
        cache stores the per-item fields that the override returns.
        Later requests can reuse those fields for the same item.

        Override it only when preprocessing one item alone gives
        exactly that item's part of preprocessing the whole request. A
        processor whose result for an item depends on the other items of the
        request, or on the item's position in the call, as with an option
        that holds one entry per item, keeps the default: the step runs only
        on the items that are not cached. A subclass that changes the step
        of a caching processor restores the default.

        The step is the `preprocess` call of the checkpoint processor's
        `<modality>_processor`. Only image items are cached today.

        Args:
            modality: Modality of the step, "image".
            fields: The tensors that one call of the step returned for
                `num_items` items, in the order of the call.
            num_items: Number of items of that call.

        Returns:
            One mapping per item with that item's part of every field, so
            that concatenating the parts of a field along its first
            dimension gives the field of the items together. A part can be
            in the form that the processor ships, such as the model dtype.
            `split_batched_mm_fields` is the split for fields that hold one
            entry per item. None, the default, leaves the items of the
            modality uncached: an LLM with such a processor builds no cache,
            and the step runs as before.
        """
        return None

    def _with_mm_item_step(
        self,
        processor: AutoProcessor,
        modality: str = "image",
        item_options: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> AutoProcessor:
        """Return `processor` with its `modality` step run as the common item step.

        The common item step takes the items that the multimodal
        preprocessor cache holds from it, runs the step of `processor` once
        for the others that have equal options, splits that result with
        `split_mm_preprocessor_cache_items`, stores the parts and returns
        the fields of all items in the order of the request. `item_options[i]` are
        options of item `i` alone, for a step that takes one value per call:
        without the cache each such item runs in a call of its own.

        Without a cache for this request and without per-item options,
        `processor` is returned as it is.
        """
        memos = self._mm_item_memos.get()
        memo = None
        if memos is not None and memos[0] is self:
            memo = memos[1].get(modality)
        if memo is None and item_options is None:
            return processor
        attr = f"{modality}_processor"
        component = getattr(processor, attr)
        step = component.preprocess

        def run(items: Any, **options: Any) -> Mapping[str, torch.Tensor]:
            fields = None
            if memo is not None:
                fields = memo(step, items, options, item_options)
            if fields is not None:
                return fields
            if item_options is None:
                return step(items, **options)
            # Pack each item's own fields, so that every item matches
            # standalone processing.
            parts = [
                step(item, **{
                    **options,
                    **extra
                }) for item, extra in zip(items, item_options, strict=True)
            ]
            return {
                name: torch.cat([part[name] for part in parts])
                for name in parts[0]
            }

        local = copy.copy(processor)
        component = copy.copy(component)
        component.preprocess = run
        setattr(local, attr, component)
        return local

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

    def get_cache_fingerprint(self) -> bytes:
        """Identify this processor's checkpoint and fixed preprocessing settings.

        The default snapshots configuration files on first use so equivalent
        checkpoints mounted at different paths share a fingerprint. A
        remote-code processor's module name includes its checkpoint directory,
        so such checkpoints match only under the same directory name.
        A processor with a fixed setting outside these files that changes the
        encoder output or the item layout overrides this method and adds the
        setting to the digest.
        """
        if self._processor_fingerprint is not None:
            return self._processor_fingerprint
        config = getattr(self, "config", None)
        model_path = getattr(self, "_model_path", None) or getattr(
            config, "_name_or_path", None)
        hf_processor = getattr(self, "processor", None)
        settings = (
            self.get_preferred_media_io_kwargs(),
            type(self).__module__,
            type(self).__qualname__,
            type(hf_processor).__module__,
            type(hf_processor).__qualname__,
            self.use_fast,
        )
        digest = blake3(MultimodalHasher.serialize_item(settings))
        if model_path:
            directory = Path(model_path)
            for name in ("config.json", "processor_config.json",
                         "preprocessor_config.json",
                         "video_preprocessor_config.json",
                         "feature_extractor_config.json"):
                config_file = directory / name
                if config_file.is_file():
                    digest.update(
                        MultimodalHasher.serialize_item(
                            (name, config_file.read_bytes())))
        self._processor_fingerprint = digest.digest()
        return self._processor_fingerprint

    def get_mm_item_hash_inputs(
        self,
        modality: str,
        items: Sequence[Any],
        inputs: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        """Request-decided values that change what the encoder gets for an item.

        They are added to the item's hash. Read the request inputs only.

        A value belongs here when the item, its format, the fingerprint and
        the request kwargs do not determine it, such as a scale chosen from
        the other items of the request or a size that depends on the length
        of its text. The processed output is not available: an item's hash
        is known before the processor runs. The default adds nothing. The
        hook is called for image and video items, not for audio.

        Args:
            modality: Modality of the items, "image" or "video".
            items: Decoded media of this modality, in modality-local order.
            inputs: The request as the hashing wrapper holds it before the
                processor call: the prompt or prompt token IDs,
                `mm_processor_kwargs` and the decoded media.

        Returns:
            One mapping of serializable values per item.
        """
        return [{} for _ in items]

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

    def get_mm_framing_token_ids(
        self
    ) -> dict[str, tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]]:
        """Return the token IDs that open and close one item of each modality.

        The item search reads the declaration when the processor gave no run
        counts, also for a prompt that holds no multimodal special token; the
        search for attached embeddings, which covers embedding slots only,
        does not read it. An item of a declared modality then runs from one
        opening directly before its first embedding slot to one closing
        directly after its last one, also where it touches another declared
        item. A framing token outside the bounds, such as one typed into the
        text, stays text.

        An empty sequence declares a side that has no token: the item starts
        at its first embedding slot, or ends at its last one.

        A declaration must meet these conditions, which the search does not
        check:

        - Every declared token is also in ``get_mm_special_token_ids()``.
        - An empty sequence is the only sequence of its side.
        - No item starts or ends with a framed part that holds no embedding
          slot. Leave such a modality undeclared.
        - The item order and the lengths that the processor publishes describe
          the items in the order it expanded them.

        An item is not placed when no declared opening stands directly before
        its first slot or no declared closing directly after its last one, or
        when declared sequences of different lengths match on one side. An
        item whose bounds enclose a run of framing tokens without an
        embedding slot is still not placed. The default declares none.

        Returns:
            ``{modality: (openings, closings)}``, each a sequence of ID sequences.
        """
        return {}

    def find_mm_item_positions(
        self,
        prompt_token_ids: torch.Tensor | Sequence[int],
        item_refs: Sequence[tuple[str, int]],
        item_metadata: MultimodalItemMetadata | None,
        *,
        ordered: bool = True,
        embeddings_only: bool = False,
        item_run_cu_offsets: Sequence[int] | None = None,
        run_lengths: Sequence[int] | None = None,
        prompt_masks: _PromptMasks | None = None,
    ) -> tuple[tuple[tuple[str, int], ...], MultimodalItemSpans] | None:
        """Map every media slot to one item or return None for ambiguous ownership.

        Distinct modality markers determine the order across modalities. For
        shared markers the caller supplies that order. Output lengths constrain
        boundaries when one item spans multiple runs or two items are adjacent.

        Args:
            prompt_token_ids: Expanded token IDs, including media and framing tokens.
            item_refs: Modality and modality-local index of each item.
            item_metadata: Per-item embedding lengths, when available.
            ordered: Whether item_refs are already in prompt order.
            embeddings_only: Restrict runs to slots filled by embeddings.
            item_run_cu_offsets: Cumulative run counts from the processor, starting at zero.
            run_lengths: Token count of each of those runs, as the processor emitted it.
                A run starts where its multimodal tokens start and ends after that
                count. A framing token directly after it, such as one typed into
                the text, stays text.
            prompt_masks: CPU token IDs and masks already computed for this prompt.
        """
        if not item_refs or len(set(item_refs)) != len(item_refs):
            return None
        tokens = self.get_mm_token_ids()
        vocab_size = self.get_vocab_size()
        if tokens is None and vocab_size is None:
            return None
        if prompt_masks is None:
            ids = _as_cpu_tensor(prompt_token_ids)
            mm, embed, special = _compute_mm_masks(
                ids, vocab_size, tokens, self.get_mm_special_token_ids())
        else:
            ids, mm, embed, special = prompt_masks
        if embeddings_only:
            mm, special = embed, None
        # Scan NumPy views of the CPU tensors. Concurrent callers share the GIL,
        # and every small torch call releases and retakes it.
        try:
            values = ids.numpy()
        except TypeError:
            if not ids.is_floating_point():
                raise
            # NumPy lacks bfloat16 and float8, which cannot hold token IDs.
            raise TypeError(
                "prompt_token_ids must contain only integers") from None
        mm, embed = mm.numpy(), embed.numpy()
        special = special.numpy() if special is not None else None
        positions = np.flatnonzero(mm)
        if not positions.size:
            return None

        # Distinct tokens identify modalities even when the caller grouped the
        # media. Shared tokens need the producer's prompt order.
        modalities = {modality for modality, _ in item_refs}
        config = getattr(self, "config", None)
        token_groups = {
            modality:
            getattr(config, f"{modality}_token_id",
                    getattr(config, f"{modality}_token_index", None))
            for modality in modalities
        }
        # Configured markers may expand to different (out-of-vocab) IDs.
        declared = set(tokens.tolist()) if tokens is not None else set()
        distinguishable = all(token in declared
                              for token in token_groups.values())
        if distinguishable:
            owned_ids = np.asarray(list(token_groups.values()),
                                   dtype=values.dtype)
            if np.any(embed & ~np.isin(values, owned_ids)):
                return None
        declared_groups = token_groups.copy()
        # Framing tokens are the multimodal tokens outside the embedding slots.
        framed = special is not None and special.any()
        if not distinguishable or framed or item_run_cu_offsets is not None:
            if len(modalities) > 1 and not ordered:
                return None
            token_groups = dict.fromkeys(modalities)
        groups = {}
        for ref in item_refs:
            groups.setdefault(token_groups[ref[0]], []).append(ref)

        expected = {}
        if item_metadata is not None and item_metadata.output_embedding_lengths is not None:
            if set(item_metadata.item_refs) != set(item_refs):
                return None
            expected = dict(
                zip(item_metadata.item_refs,
                    item_metadata.output_embedding_lengths))

        # The producer's run counts already give each item its framing. Without
        # them the declaration also holds for a prompt without a framing token:
        # an item that lost its only one, as when truncation cut it, is not
        # placed.
        framing = (self.get_mm_framing_token_ids() if special is not None
                   and item_run_cu_offsets is None else {})
        items = []
        for token, refs in groups.items():
            if not ordered and len({ref[0] for ref in refs}) > 1:
                return None
            group_pos = positions if token is None else positions[
                values[positions] == token]
            if not group_pos.size:
                return None
            cuts = []
            if item_run_cu_offsets is not None:
                # A run containing only framing has no embedding slot to identify
                # its owner. The producer can state how many runs each item emitted.
                gaps = np.flatnonzero(np.diff(group_pos) != 1) + 1
                offsets = item_run_cu_offsets
                if (len(offsets) != len(refs) + 1 or offsets[0] != 0
                        or offsets[-1] != gaps.size + 1
                        or any(a >= b for a, b in zip(offsets, offsets[1:]))):
                    return None
                cuts = [int(gaps[n - 1]) for n in offsets[1:-1]]
                if run_lengths is not None:
                    # A run ends where its producer ended it. What follows
                    # directly is text and holds no embedding slot.
                    runs = np.split(group_pos, gaps)
                    if len(run_lengths) != len(runs) or any(
                            not 0 < size <= run.size or embed[run[size:]].any()
                            for size, run in zip(run_lengths, runs)):
                        return None
                    group_pos = np.concatenate(
                        [run[:size] for size, run in zip(run_lengths, runs)])
                    ends = list(accumulate(run_lengths))
                    cuts = [ends[n - 1] for n in offsets[1:-1]]
            elif len(refs) > 1:
                if expected:
                    counts = [expected[ref] for ref in refs]
                elif group_pos.size == len(refs):
                    counts = [1] * len(refs)
                else:
                    # An item may span several runs while its neighbor is adjacent.
                    # Separators alone cannot prove which item owns each token.
                    return None
                indices = np.flatnonzero(embed[group_pos])
                if sum(counts) != indices.size or min(counts) <= 0:
                    return None
                ends = list(accumulate(counts))
                for neighbor, count in enumerate(ends[:-1], 1):
                    left, right = int(indices[count - 1]), int(indices[count])
                    cut = right
                    # Two items with declared framing are bounded by it below.
                    if right > left + 1 and not (
                            framing and refs[neighbor - 1][0] in framing
                            and refs[neighbor][0] in framing):
                        # Framing tokens between embedding slots belong to the
                        # occurrences on either side of the intervening text.
                        gaps = np.flatnonzero(
                            np.diff(group_pos[left:right + 1]) != 1)
                        if gaps.size == 1:
                            cut = left + int(gaps[0]) + 1
                        elif not gaps.size and (len(modalities) == 1
                                                or distinguishable):
                            opening = values[group_pos[:indices[0]]]
                            closing = values[group_pos[indices[-1] + 1:]]
                            boundary = values[group_pos[left + 1:right]]
                            if np.isin(opening, closing).any():
                                return None
                            if not np.array_equal(
                                    boundary, np.concatenate(
                                        (closing, opening))):
                                # Items that open in more than one way need
                                # a framing declaration.
                                return None
                            cut = left + 1 + closing.size
                        else:
                            return None
                    cuts.append(cut)
            chunks = np.split(group_pos, cuts)
            for ref, chunk in zip(refs, chunks):
                slots = chunk[embed[chunk]]
                # Runs selected by their modality token hold only that token.
                if token is None and distinguishable and np.any(
                        values[slots] != declared_groups[ref[0]]):
                    return None
                embedding_length = slots.size
                if not embedding_length or expected.get(
                        ref, embedding_length) != embedding_length:
                    return None
                if ref[0] in framing:
                    # The item runs from one declared opening directly before
                    # its first embedding slot to one declared closing directly
                    # after its last one. A framing token outside these bounds,
                    # such as one typed into the text, is not a part of it. An
                    # empty declared sequence matches at the slot itself.
                    openings, closings = framing[ref[0]]
                    begin, end = int(slots[0]), int(slots[-1]) + 1
                    heads = {
                        len(ids)
                        for ids in openings
                        if values[begin - len(ids):begin].tolist() == list(ids)
                    }
                    tails = {
                        len(ids)
                        for ids in closings
                        if values[end:end + len(ids)].tolist() == list(ids)
                    }
                    if len(heads) != 1 or len(tails) != 1:
                        return None
                    begin, end = begin - heads.pop(), end + tails.pop()
                    lo, hi = np.searchsorted(group_pos, (begin, end))
                    chunk = group_pos[lo:hi]
                items.append((int(chunk[0]), ref, chunk, embedding_length))

        items.sort(key=itemgetter(0))
        refs = tuple(ref for _, ref, _, _ in items)
        if ordered and refs != tuple(item_refs):
            return None
        offsets = [0]
        starts = []
        lengths = []
        last = -1
        for start, _, chunk, _ in items:
            if start <= last:
                return None
            cuts = np.flatnonzero(np.diff(chunk) != 1) + 1
            if (item_run_cu_offsets is None and special is not None
                    and cuts.size):
                # A detached delimiter may be literal text. Only the producer
                # can assign a run containing no embedding slots to an item.
                if any(not embed[run].any() for run in np.split(chunk, cuts)):
                    return None
            bounds = [0, *cuts.tolist(), len(chunk)]
            starts.extend(chunk[bounds[:-1]].tolist())
            lengths.extend(end - begin
                           for begin, end in zip(bounds, bounds[1:]))
            offsets.append(len(starts))
            last = int(chunk[-1])
        # Check the token type once on the tensor instead of on each token.
        if ids.is_floating_point() or ids.is_complex():
            raise TypeError("prompt_token_ids must contain only integers")
        if sum(lengths) != positions.size and (framing
                                               or run_lengths is not None):
            # A framing token outside the bounds or after a reported run end
            # is in no item run, and the special offsets index the tokens of
            # the item runs.
            positions = np.concatenate([chunk for _, _, chunk, _ in items])
        return refs, MultimodalItemSpans(
            multimodal_positions=[starts[i] for i in offsets[:-1]],
            multimodal_lengths=[
                sum(lengths[a:b]) for a, b in zip(offsets, offsets[1:])
            ],
            multimodal_embedding_lengths=[count for _, _, _, count in items],
            multimodal_item_run_cu_offsets=offsets,
            multimodal_run_positions=starts,
            multimodal_run_lengths=lengths,
            special_token_offsets=(np.flatnonzero(special[positions]).tolist()
                                   if special is not None else None),
        )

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

        Each attached item's cache key covers its embedding tensor and metadata.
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
                    inputs.get("mm_processor_kwargs") or {},
                ))
        return prompt_token_ids, extra_processed_inputs

    def _key_attached_embeddings(
        self,
        prompt_token_ids: list[int],
        multimodal_data: dict[str, Any],
        multimodal_uuids: dict[str, list[str | None]] | None,
        attached_items: dict[str, Any],
        processor_kwargs: dict[str, Any],
    ) -> MultimodalInput:
        """Locate each attached embedding using the mask consumed by fusion.

        Prompt positions and lengths cover embedding slots, excluding framing
        tokens such as tile separators. Item metadata can affect these positions
        and participates in the embedding's cache key.
        """
        item_metadata = get_multimodal_item_metadata(multimodal_data)
        if (item_metadata is None
                or item_metadata.output_embedding_lengths is None):
            raise ValueError(
                f"{type(self).__name__} must publish MultimodalItemMetadata "
                "with output_embedding_lengths for attached embeddings")
        item_refs = item_metadata.item_refs
        if multimodal_uuids:
            MultimodalHasher.validate_mm_uuids(
                Counter(modality for modality, _ in item_refs),
                multimodal_uuids)
        masks = maybe_compute_mm_embed_cumsum(
            prompt_token_ids, {"multimodal_data": multimodal_data}, self)
        spans = self.find_mm_item_positions(prompt_token_ids,
                                            item_refs,
                                            item_metadata,
                                            embeddings_only=True,
                                            prompt_masks=masks)
        if spans is None:
            if masks is not None:
                num_slots = int(masks[2].sum())
                raise ValueError(
                    f"Prompt has {num_slots} embedding slots, but "
                    f"multi_modal_embeddings items {item_refs} hold "
                    f"{item_metadata.output_embedding_lengths} embedding vectors"
                )
            raise ValueError(
                "Attached embeddings do not match the expanded prompt")
        refs, layout = spans
        # Framing offsets from handle expansion do not index embedding-only runs.
        multimodal_data.pop("special_token_offsets", None)
        embeddings = multimodal_data["multimodal_embedding"]
        lengths = item_metadata.output_embedding_lengths
        if (isinstance(embeddings, torch.Tensor)
                and len(embeddings) != sum(lengths)
                or not isinstance(embeddings, torch.Tensor)
                and len(embeddings) != len(lengths)):
            raise ValueError(
                "Attached embeddings do not match the item metadata")
        if isinstance(embeddings, torch.Tensor):
            # Transfer the packed tensor to the host once for hashing.
            embeddings = torch.split(MultimodalHasher._to_host(embeddings),
                                     lengths)
        # Each model checks the input shapes it takes, such as LLaVA-NeXT's
        # frames; fusion needs each item as [length, width] at one width.
        widths = set()
        for (modality, index), embedding, length in zip(item_refs,
                                                        embeddings,
                                                        lengths,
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

        hashes, uuids = MultimodalHasher.hash_attached_embeddings(
            self, item_metadata, embeddings, attached_items, multimodal_uuids,
            processor_kwargs)
        digests = [
            MultimodalHasher.hexdigest_to_int32(hashes[m][i]) for m, i in refs
        ]
        return MultimodalInput.from_components(
            digests, layout.multimodal_positions, layout.multimodal_lengths,
            [uuids[m][i] for m, i in refs] if uuids is not None else None,
            layout.multimodal_item_run_cu_offsets,
            layout.multimodal_run_positions, layout.multimodal_run_lengths)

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
        if "mm_item_order" in inputs:
            text_prompt["mm_item_order"] = inputs["mm_item_order"]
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

    def decode_videos(self, inputs: TextPrompt) -> TextPrompt:
        """Return the request with its encoded videos decoded.

        The hashing wrapper calls it before it identifies the items, and
        `__call__` for a caller that passes encoded videos to the processor
        itself. The default decodes video bytes with the standard decoder. A
        processor that sets `decodes_video_bytes` overrides it.
        """
        media = inputs.get("multi_modal_data") or {}
        videos = media.get("video")
        video_items = videos if isinstance(videos, list) else [videos]
        if not any(isinstance(video, bytes) for video in video_items):
            return inputs
        preferences = self.get_preferred_media_io_kwargs()
        decoded = list(video_items)
        for clip, video in enumerate(video_items):
            if isinstance(video, bytes):
                selector = INPUT_PROCESSOR_REGISTRY.video_frame_selector(
                    self, inputs.get("mm_processor_kwargs"), clip)
                loader = VideoMediaIO.create(preferences.get("video"),
                                             {"select_video_frames": selector})
                decoded[clip] = loader.load_bytes(video)
        if len(decoded) > 1:
            # Decoded clips follow the rule the wrapper checks for supplied ones.
            _validate_media_representations("video", decoded)
        return {**inputs, "multi_modal_data": {**media, "video": decoded}}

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
        inputs = self.decode_videos(inputs)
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
        # Keep the original IDs for processors that budget media against the
        # caller's text length. The placeholder text has no chat template.
        get_text = getattr(self, "get_text_with_mm_placeholders")
        assert callable(get_text)
        dummy_ids, extra_processed_inputs = self.call_with_text_prompt(
            {
                **{
                    key: value
                    for key, value in inputs.items() if key != "chat_template_applied"
                }, "prompt": get_text(mm_counts)
            },
            sampling_params,
        )
        extra_processed_inputs = extra_processed_inputs or {}
        processed = extra_processed_inputs.get("multimodal_data", {})
        metadata = self.get_mm_item_metadata(dummy_ids, processed)
        refs = tuple(
            (m, i) for m, count in mm_counts.items() for i in range(count))
        spans = self.find_mm_item_positions(
            dummy_ids,
            refs,
            metadata,
            ordered=False,
            item_run_cu_offsets=extra_processed_inputs.get(
                "multimodal_item_run_cu_offsets"),
            run_lengths=extra_processed_inputs.get("multimodal_run_lengths"))
        if spans is None:
            raise ValueError(
                "Cannot locate every multimodal item in the expanded placeholder prompt"
            )
        num_mm_tokens = spans[1].multimodal_lengths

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
            When set, `MultimodalDataTracker.item_order()` returns the items
            of each chat message sorted by this priority so the framework's
            `mm_item_order == prompt order` invariant holds. `None` (default)
            keeps chat-part send order for templates that preserve it.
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
) -> _PromptMasks | None:
    """Ensure `multimodal_embed_mask_cumsum` is present in `extra_processed_inputs`.

    Silently skipped if the processor provides neither `vocab_size` nor
    `mm_token_ids`.

    Idempotent: no-op when the cumsum is already populated. Otherwise
    classifies every prompt position via the processor's `mm_token_ids` /
    `vocab_size` predicate (with specials subtracted), takes the int64
    prefix sum, and stores the flat `int64[prompt_len]` tensor at
    `extra_processed_inputs["multimodal_data"]["multimodal_embed_mask_cumsum"]`.
    Returns the CPU token IDs and masks when computed so item layout can reuse them.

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
    mm_mask, embed_mask, special_mask = _compute_mm_masks(
        input_ids,
        vocab_size=vocab_size,
        mm_token_ids=mm_token_ids,
        mm_special_token_ids=input_processor.get_mm_special_token_ids(),
    )
    # Cache the int64 cumsum; request-invariant, read once per chunk.
    _cache_mm_embed_cumsum(mm_data, embed_mask)
    return input_ids, mm_mask, embed_mask, special_mask


class _InputProcessorCallable(Protocol):

    def __call__(
        self,
        inputs: TextPrompt,
        sampling_params: SamplingParams,
        *,
        capture: list[_ProcessorResult | None] | None = None,
    ) -> _ProcessorResult:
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


# Array dimensions of one media item. An array with one more is a batch.
_MEDIA_ITEM_NDIM = {"image": 3, "video": 4, "audio": 1}


def _media_items(modality: str, payload: Any) -> Any:
    """Return a media payload as the items that its processor reads from it.

    An array with one more dimension than one item is a batch of items. For
    images, a list of such batches holds the images of all of them, as in
    `make_flat_list_of_images` of Hugging Face, and a single image is a list
    of one. In any other list each member stays one item: a nested list and
    a list that mixes images with batches reach the processor as given.
    """

    def is_batch(value: Any) -> bool:
        return (isinstance(value, (np.ndarray, torch.Tensor))
                and value.ndim == _MEDIA_ITEM_NDIM[modality] + 1)

    if is_batch(payload):
        return list(payload)
    if modality != "image":
        return payload
    if not isinstance(payload, (list, tuple)):
        return [payload]
    if payload and all(map(is_batch, payload)):
        return [image for batch in payload for image in batch]
    return payload if isinstance(payload, list) else list(payload)


def _identifies_media_items(processor: object | None) -> bool:
    """Keep digests for processors that identify items or are unknown."""
    return processor is None or (
        isinstance(processor, BaseMultimodalInputProcessor)
        and processor.multimodal_hashing_supported is not False)


def _unwrap_media(media: dict, decoded: dict) -> None:
    """Keep carriers in media for hashing. Put plain items in decoded."""
    for modality in ("image", "audio"):
        payload = decoded.get(modality, media.get(modality))
        if isinstance(payload, (ImageData, AudioData)):
            decoded[modality] = payload._processor_input()
        elif isinstance(payload, (list, tuple)):
            plain = None
            for i, item in enumerate(payload):
                if isinstance(item, (ImageData, AudioData)):
                    if plain is None:
                        plain = list(payload)
                        decoded[modality] = plain
                    plain[i] = item._processor_input()


@contextmanager
def _mm_item_memos(
    cache: Optional[MMPreprocessorCache],
    cache_salt: Optional[str],
    input_processor: BaseMultimodalInputProcessor,
    media: Dict[str, Any],
    digests: Optional[Dict[str, List[str]]],
    decoded: Dict[str, Any],
    settings: Any,
) -> Iterator[None]:
    """Give the common item step of the processor this request's cache scope.

    A modality gets one when the processor overrides
    `split_mm_preprocessor_cache_items`,
    the request's items have digests that a later request can have again,
    and TRT-LLM decoded every item of the modality from its encoded bytes
    into one format, as PIL images or arrays. Otherwise the processor runs
    its step as without the cache, and a processor that keeps the default
    hook is not touched.
    """
    if cache is None or (
            type(input_processor).split_mm_preprocessor_cache_items
            is BaseMultimodalInputProcessor.split_mm_preprocessor_cache_items):
        yield
        return
    # A hit is what the step gave an earlier request, so a request takes part
    # only when its step gives the same and its items can be found again.
    unkeyed = None
    if digests is None:
        unkeyed = "no item digest"
    elif _canonical_encoding(settings) is None:
        # The hasher gave the items a random scope: no later request has it.
        unkeyed = "request settings"
    elif (torch.get_default_dtype() != torch.float32
          or torch.is_autocast_enabled("cpu")):
        # Both change what the step computes, and no key holds them.
        unkeyed = "torch default dtype or autocast"
    memos = {}
    images = media.get("image")
    if images:
        if unkeyed:
            cache.count_uncached(unkeyed)
        elif not all(isinstance(item, ImageData) for item in images):
            cache.count_uncached("decoded by the caller")
        else:
            items = decoded["image"]
            if (not isinstance(items[0], (Image.Image, np.ndarray))
                    or len(set(map(_media_format, items))) != 1):
                cache.count_uncached("tensor or mixed formats")
            else:
                memos["image"] = _mm_item_memo(cache, cache_salt,
                                               input_processor, "image", items,
                                               digests["image"])
    token = BaseMultimodalInputProcessor._mm_item_memos.set(
        (input_processor, memos))
    try:
        yield
    finally:
        BaseMultimodalInputProcessor._mm_item_memos.reset(token)


def _mm_item_memo(cache: MMPreprocessorCache, cache_salt: Optional[str],
                  input_processor: BaseMultimodalInputProcessor, modality: str,
                  request_items: list,
                  digests: List[str]) -> Callable[..., Any]:
    """Return the memo of a request's items for the common item step.

    `memo(step, items, options, item_options)` returns the fields of all
    items, or None when the step has to run as without the cache.
    """
    fetch = cache.memo(cache_salt, modality, digests)

    def split(fields: Mapping[str, Any],
              count: int) -> Optional[Sequence[Mapping[str, torch.Tensor]]]:
        # The cache is host memory: a step that returns anything else, such
        # as tensors on another device, is not cached.
        if not all(
                isinstance(value, Tensor) and value.device.type == "cpu"
                for value in fields.values()):
            return None
        parts = input_processor.split_mm_preprocessor_cache_items(
            modality, fields, count)
        return parts if parts is not None and len(parts) == count else None

    def memo(
        step: Callable[..., Mapping[str, torch.Tensor]], items: Any,
        options: Dict[str, Any], item_options: Optional[Sequence[Mapping[str,
                                                                         Any]]]
    ) -> Optional[Mapping[str, torch.Tensor]]:
        # The digests are those of the request's items, in their order.
        if (not isinstance(items,
                           (list, tuple)) or len(items) != len(request_items)
                or any(item is not request_item
                       for item, request_item in zip(items, request_items))):
            cache.count_uncached("other items")
            return None
        resolved = [
            options if extra is None else {
                **options,
                **extra
            } for extra in item_options or [None] * len(items)
        ]
        return fetch(
            resolved, lambda indices: step([items[index] for index in indices],
                                           **resolved[indices[0]]), split)

    return memo


def create_input_processor_with_hash(
    input_processor: Union[BaseMultimodalInputProcessor, InputProcessor],
    hash_lib: Callable[[], ContentHasher] = blake3,
    *,
    mm_preprocessor_cache: Optional[MMPreprocessorCache] = None,
    cache_salt: Optional[str] = None,
) -> _InputProcessorCallable:
    """Wrap an input processor to identify media items and their prompt token runs.

    Args:
        input_processor: The input processor to wrap.
        hash_lib: hasher to use (default: blake3)
        mm_preprocessor_cache: Multimodal preprocessor cache, for processors
            that override `split_mm_preprocessor_cache_items`. None runs every
            step without caching.
        cache_salt: Salt of the request. Requests share cached items only
            with requests of the same salt.

    Returns:
        A wrapped processor that modifies prompts before processing.
    """
    if callable(getattr(input_processor, "get_mm_encoder_item_metadata", None)):
        raise TypeError(
            "get_mm_encoder_item_metadata() has been removed; implement "
            "get_mm_item_metadata() returning MultimodalItemMetadata instead.")

    def input_processor_wrapper(
        inputs: TextPrompt,
        sampling_params: SamplingParams,
        *,
        capture: list[_ProcessorResult | None] | None = None,
    ) -> _ProcessorResult:
        media = {
            m: items
            for m, items in (inputs.get("multi_modal_data") or {}).items()
            if m in MEDIA_MODALITIES and items is not None
        }
        decoded = {}
        if isinstance(input_processor, BaseMultimodalInputProcessor):
            for modality, payload in list(media.items()):
                items = _media_items(modality, payload)
                if items is not payload:
                    media[modality] = decoded[modality] = items
        # None marks a prepared input until the processor starts.
        if capture is not None:
            capture.append(None)
        item_counts = _mm_data_to_counts(media)
        if uuids := inputs.get("multi_modal_uuids"):
            MultimodalHasher.validate_mm_uuids(item_counts, uuids)
        if not isinstance(input_processor, BaseMultimodalInputProcessor):
            _unwrap_media(media, decoded)
            if decoded:
                data = {**inputs["multi_modal_data"], **decoded}
                inputs = {**inputs, "multi_modal_data": data}
            return input_processor(inputs, sampling_params)
        # Read once: a concurrent first request can change it meanwhile.
        hashing_supported = input_processor.multimodal_hashing_supported
        encoded_videos = {}
        for modality, payload in media.items():
            items = payload if isinstance(payload, list) else [payload]
            if not any(isinstance(item, (bytes, str, Path)) for item in items):
                continue
            loader = None
            if modality in ("image", "audio"):
                get_preferences = getattr(input_processor,
                                          "get_preferred_media_io_kwargs", None)
                preferences = get_preferences() if get_preferences else {}
                loader = MEDIA_IO_REGISTRY[modality].create(
                    preferences.get(modality), None)
                if hashing_supported is not False:
                    loader = loader.sourced()
            values = []
            for item in items:
                if (loader is None and input_processor.decodes_video_bytes and
                    (isinstance(item, Path)
                     or isinstance(item, str) and is_local_media_url(item))):
                    # The processor's decoder opens the file. Hash it in
                    # place, unless item hashing is off for the processor,
                    # and hand over its resolved path.
                    encoded_videos[len(values)] = hash_local_file(
                        item, hashing_supported is not False)
                    item = encoded_videos[len(values)][0]
                elif isinstance(item, (bytes, str, Path)):
                    # The standard video decoder rejects an item over the
                    # encoded size limit, so do not read one.
                    try:
                        item = read_media_bytes(
                            item,
                            limited=loader is None
                            and not input_processor.decodes_video_bytes)
                    except ValueError:
                        # HF image loaders also take a bare base64 string.
                        item = decode_base64_image(
                            item) if modality == "image" else None
                        if item is None:
                            raise
                    if loader:
                        item = loader.load_bytes(item)
                    else:
                        encoded_videos[len(values)] = item
                values.append(item)
            media[modality] = values
            decoded[modality] = values if isinstance(payload,
                                                     list) else values[0]
        _unwrap_media(media, decoded)
        # Check decoded images too; encoded videos are checked once decoded.
        for modality in ("image", "video"):
            items = decoded.get(modality, media.get(modality))
            if isinstance(items, (list, tuple)) and len(items) > 1:
                _validate_media_representations(modality, items)
        if decoded:
            inputs = {
                **inputs, "multi_modal_data": {
                    **inputs["multi_modal_data"],
                    **decoded
                }
            }
        refs = tuple(
            (m, i) for m, count in item_counts.items() for i in range(count))
        manifest = inputs.get("mm_item_order")
        if manifest:
            # Checked before the processor reads the order.
            ordered_refs = tuple(
                (entry["modality"], entry["index"]) for entry in manifest)
            if media and (len(ordered_refs) != len(refs)
                          or set(ordered_refs) != set(refs)):
                raise ValueError(
                    "Multimodal item references do not match the provided media"
                )
            refs = ordered_refs
        # Requests with other modalities skip item identity, unless their
        # payload is None or empty. A processor whose first hashing attempt
        # failed skips it for every later request.
        identify = bool(
            media and refs and hashing_supported is not False
            and all(m in MEDIA_MODALITIES
                    for m, items in inputs["multi_modal_data"].items()
                    if items is not None
                    and not (isinstance(items, (list, tuple)) and not items)))
        # Decode the clips that the processor decodes itself, so that every
        # item is identified from the request's inputs before the processor
        # runs.
        inputs = input_processor.decode_videos(inputs)
        digests = hashes = uuids = hashing_error = None
        if identify:
            videos = inputs["multi_modal_data"].get("video")
            keyed = dict(media)
            if encoded_videos:
                keyed["video"] = list(media["video"])
            for index, source in encoded_videos.items():
                video = videos[index] if isinstance(videos, list) else videos
                if isinstance(video, VideoData):
                    keyed["video"][index] = video
                if not isinstance(source, tuple):
                    continue
                # The digest of a file hashed in place must key the frames the
                # processor decoded, so the file must be unchanged and still
                # there. A racing writer is missed if it rewrites within a
                # timestamp tick or swaps a link back; a FIFO swapped in later
                # can block the decoder.
                path, _, identity = source
                if (not isinstance(video, VideoData)
                        or identity != local_file_identity(path, path)):
                    raise ValueError(
                        f"video file {path!r} changed during the request or "
                        f"was not decoded by {type(input_processor).__name__}")
            try:
                item_scopes = MultimodalHasher.item_scopes(
                    input_processor, inputs, refs)
                for index, source in encoded_videos.items():
                    video = keyed["video"][index]
                    if (isinstance(video, VideoData)
                            and video.raw_bytes_hash is None):
                        # The processor decoded the clip itself. The source and
                        # the sampling metadata identify its frames.
                        if not isinstance(source, tuple):
                            source = (None,
                                      MultimodalHasher.source_digest(source))
                        keyed["video"][index] = replace(
                            video, raw_bytes_hash=source[1].hex())
                hashes, uuids = MultimodalHasher.apply_mm_hashes(
                    keyed,
                    inputs.get("multi_modal_uuids"),
                    hash_lib,
                    settings_digest=item_scopes)
                digests = {
                    (m, i): MultimodalHasher.hexdigest_to_int32(digest)
                    for m, values in hashes.items()
                    for i, digest in enumerate(values)
                }
            except Exception as error:
                # Reported once the processor accepted the request and its
                # items were placed, so a rejected request leaves the latch.
                hashing_error = error
        # A processor failure leaves no result. A placement failure keeps it.
        if capture is not None:
            capture.clear()
        with _mm_item_memos(mm_preprocessor_cache, cache_salt, input_processor,
                            media, None if hashing_error else hashes,
                            decoded,
                            inputs.get("mm_processor_kwargs")):
            prompt_ids, extra = input_processor(inputs, sampling_params)
        if capture is not None:
            capture.append((prompt_ids, extra))
        # Read the processor's own output, before the wrapper adds to it.
        processed = extra.get("multimodal_data") if extra else None
        used = isinstance(processed, dict) and bool(processed)
        if any(item_counts.values()) and not used:
            raise ValueError(
                f"{type(input_processor).__name__} did not use the "
                f"{sorted(m for m, n in item_counts.items() if n)} input")
        masks = maybe_compute_mm_embed_cumsum(prompt_ids, extra,
                                              input_processor)
        if not isinstance(processed, dict):
            return prompt_ids, extra
        prepared = get_multimodal_item_metadata(processed)
        if prepared is None and refs and (manifest or len(media) == 1):
            prepared = MultimodalItemMetadata(refs)
            processed[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = prepared
        get_metadata = getattr(input_processor, "get_mm_item_metadata", None)
        metadata = get_metadata(prompt_ids, processed,
                                manifest) if get_metadata else prepared
        if metadata is not None and not isinstance(metadata,
                                                   MultimodalItemMetadata):
            raise TypeError(
                "get_mm_item_metadata() must return a MultimodalItemMetadata or None"
            )
        metadata = _merge_mm_item_metadata(prepared, metadata)
        if metadata is not None:
            if manifest and metadata.item_refs != refs:
                raise ValueError(
                    "Multimodal item references do not match the prompt item order"
                )
            metadata.validate()
            processed[MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = metadata
        item_run_cu_offsets = extra.pop("multimodal_item_run_cu_offsets", None)
        run_lengths = extra.pop("multimodal_run_lengths", None)
        if not identify:
            return prompt_ids, extra
        spans = None
        if metadata is None or set(metadata.item_refs) == set(refs):
            spans = input_processor.find_mm_item_positions(
                prompt_ids,
                metadata.item_refs if metadata else refs,
                metadata,
                ordered=bool(manifest or metadata),
                item_run_cu_offsets=item_run_cu_offsets,
                run_lengths=run_lengths,
                prompt_masks=masks)
        if spans is None:
            raise ValueError(
                f"{type(input_processor).__name__} cannot place the media "
                f"items {list(refs)} in the prompt")
        refs, layout = spans
        if hashing_error is not None:
            if hashing_supported:
                logger.warning(f"Multimodal hashing failed: {hashing_error}.")
                raise hashing_error
            # The first failure turns hashing off for this processor unless a
            # concurrent first request succeeded.
            logger.warning_once(
                "Multimodal hashing is off for "
                f"{type(input_processor).__name__}: {hashing_error}",
                key=f"mm_hashing_off_{type(input_processor).__qualname__}")
            with _HASHING_PROBE_LOCK:
                if input_processor.multimodal_hashing_supported is None:
                    input_processor.multimodal_hashing_supported = False
            return prompt_ids, extra
        if hashing_supported is None:
            with _HASHING_PROBE_LOCK:
                input_processor.multimodal_hashing_supported = True
        processed[
            MULTIMODAL_ENCODER_ITEM_METADATA_KEY] = _merge_mm_item_metadata(
                MultimodalItemMetadata(refs,
                                       output_embedding_lengths=layout.
                                       multimodal_embedding_lengths), metadata)
        if layout.special_token_offsets:
            processed["special_token_offsets"] = layout.special_token_offsets
        extra["multimodal_input"] = MultimodalInput.from_components(
            [digests[ref] for ref in refs], layout.multimodal_positions,
            layout.multimodal_lengths,
            [uuids[m][i] for m, i in refs] if uuids is not None else None,
            layout.multimodal_item_run_cu_offsets,
            layout.multimodal_run_positions, layout.multimodal_run_lengths)
        return prompt_ids, extra

    return input_processor_wrapper
