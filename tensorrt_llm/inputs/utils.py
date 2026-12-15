# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
from collections import defaultdict
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import (Any, Collection, Coroutine, Dict, Iterable, List,
                    NamedTuple, Optional, Tuple, TypedDict, Union)
from urllib.parse import urlparse

import numpy as np
import soundfile
import torch
from PIL import Image
from torchvision.transforms import ToTensor
from transformers import AutoProcessor, PreTrainedTokenizerBase, ProcessorMixin
from transformers.utils import logging

from tensorrt_llm.inputs.chat_template_guard import \
    validate_chat_template_kwargs
from tensorrt_llm.inputs.content_format import (ContentFormat,
                                                detect_content_format)
from tensorrt_llm.inputs.data import prompt_inputs
from tensorrt_llm.inputs.media_io import (MEDIA_IO_REGISTRY, VideoMediaIO,
                                          _decode_base64_with_limit,
                                          _load_and_convert_image,
                                          _normalize_file_uri,
                                          _safe_aiohttp_get, _safe_request_get)
from tensorrt_llm.inputs.media_io import \
    convert_image_mode as convert_image_mode
from tensorrt_llm.inputs.multimodal import MultimodalServerConfig
from tensorrt_llm.inputs.multimodal_data import \
    BaseModalityData as BaseModalityData
from tensorrt_llm.inputs.multimodal_data import VideoData as VideoData
from tensorrt_llm.inputs.qwen4_thinking import (
    is_qwen4_tokenizer, normalize_qwen4_chat_template_kwargs)
from tensorrt_llm.inputs.registry import (MULTIMODAL_PLACEHOLDER_REGISTRY,
                                          MultimodalPlaceholderPlacement)
from tensorrt_llm.inputs.tensor_payload import \
    async_load_base64_tensor as async_load_base64_tensor
from tensorrt_llm.inputs.tensor_payload import \
    load_base64_tensor as load_base64_tensor
from tensorrt_llm.inputs.tensor_payload import \
    load_base64_tensor_sized as load_base64_tensor_sized
from tensorrt_llm.llmapi.llm_utils import ModelLoader
from tensorrt_llm.metrics.perf_utils import _time_input_processing
from tensorrt_llm.tokenizer import TokenizerBase, TransformersTokenizer
from tensorrt_llm.tokenizer.deepseek_v4 import DeepseekV4Tokenizer
from tensorrt_llm.tokenizer.deepseek_v32 import DeepseekV32Tokenizer
from tensorrt_llm.tokenizer.deepseek_v41 import DeepseekV41Tokenizer

logger = logging.get_logger(__name__)


def load_base64_image(parsed_url: str) -> Image.Image:
    data_spec, data = parsed_url.path.split(",", 1)
    media_type, data_type = data_spec.split(";", 1)

    if data_type != "base64":
        msg = "Only base64 data URLs are supported for now."
        raise NotImplementedError(msg)

    content = base64.b64decode(data)
    image = _load_and_convert_image(BytesIO(content))
    return image


def load_image(image: Union[str, Image.Image],
               format: str = "pil",
               device: str = "cpu") -> Union[Image.Image, torch.Tensor]:
    assert format in ["pt", "pil"], "format must be either Pytorch or PIL"

    if isinstance(image, Image.Image):
        return image.convert('RGB')

    parsed_url = urlparse(image)

    if parsed_url.scheme in ["http", "https"]:
        resp = _safe_request_get(image, stream=True)
        image = _load_and_convert_image(resp.raw)
    elif parsed_url.scheme == "data":
        image = load_base64_image(parsed_url)
    elif parsed_url.scheme in ("", "file"):
        image = _load_and_convert_image(Path(_normalize_file_uri(image)))
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme!r}")

    if format == "pt":
        return ToTensor()(image).to(device=device)
    else:
        return image


async def async_load_image(
        image: Union[str, Image.Image],
        format: str = "pil",
        device: str = "cpu") -> Union[Image.Image, torch.Tensor]:
    assert format in ["pt", "pil"], "format must be either Pytorch or PIL"

    if isinstance(image, Image.Image):
        return image.convert('RGB')

    parsed_url = urlparse(image)

    if parsed_url.scheme in ["http", "https"]:
        content = await _safe_aiohttp_get(image)
        image = await asyncio.to_thread(_load_and_convert_image,
                                        BytesIO(content))
    elif parsed_url.scheme == "data":
        image = await asyncio.to_thread(load_base64_image, parsed_url)
    elif parsed_url.scheme in ("", "file"):
        image = await asyncio.to_thread(_load_and_convert_image,
                                        Path(_normalize_file_uri(image)))
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme!r}")

    if format == "pt":
        return await asyncio.to_thread(lambda: ToTensor()
                                       (image).to(device=device))
    else:
        return image


def load_base64_video(video: str) -> BytesIO:
    parsed_url = urlparse(video)
    data_spec, data = parsed_url.path.split(",", 1)
    media_type, data_type = data_spec.split(";", 1)

    if data_type != "base64":
        msg = "Only base64 data URLs are supported for now."
        raise NotImplementedError(msg)

    return _decode_base64_with_limit(data)


def load_video(video: str,
               num_frames: int = 10,
               fps: int = 30,
               format: str = "np",
               device: str = "cpu",
               extract_audio: bool = False) -> VideoData:
    """Load video frames with the shared source-byte cache identity.

    Encoded video inputs share the serving loader's size limit. Local files
    are read fully into memory during decoding. Local-file I/O failures raise
    ValueError, with the original OSError as their cause.
    """
    # Decode through `VideoMediaIO`, the loader `trtllm-serve` uses, so the
    # same video gets the same source-byte anchor (`raw_bytes_hash`) and
    # therefore the same multimodal hash offline and in serving.
    video_io = VideoMediaIO(num_frames=num_frames,
                            fps=fps,
                            format=format,
                            device=device,
                            extract_audio=extract_audio)
    parsed_url = urlparse(video)
    if parsed_url.scheme in ["http", "https"]:
        resp = _safe_request_get(video, stream=False)
        return video_io.load_bytes(resp.content)
    elif parsed_url.scheme in ("", "file"):
        try:
            return video_io.load_file(video)
        except OSError as error:
            raise ValueError(f"Video '{video}' could not be opened.") from error
    elif parsed_url.scheme == "data":
        return video_io.load_bytes(load_base64_video(video))
    else:
        raise ValueError(f"Unsupported video scheme: {parsed_url.scheme}")


async def async_load_video(video: str,
                           num_frames: int = 10,
                           fps: int = 30,
                           format: str = "np",
                           device: str = "cpu",
                           extract_audio: bool = False) -> VideoData:
    """Load video frames without blocking the event loop.

    Encoded video inputs share the serving loader's size limit. Local files
    are read fully into memory during decoding. Local-file I/O failures raise
    ValueError, with the original OSError as their cause.
    """
    assert format in ("pt", "np",
                      "pil"), "format must be one of 'pt', 'np', 'pil'"

    # See `load_video`: share the serving decode path so hashes agree.
    video_io = VideoMediaIO(num_frames=num_frames,
                            fps=fps,
                            format=format,
                            device=device,
                            extract_audio=extract_audio)
    parsed_url = urlparse(video)
    if parsed_url.scheme in ["http", "https"]:
        video_data = await _safe_aiohttp_get(video)
        return await asyncio.to_thread(video_io.load_bytes, video_data)
    elif parsed_url.scheme == "data":
        decoded_video = await asyncio.to_thread(load_base64_video, video)
        return await asyncio.to_thread(video_io.load_bytes, decoded_video)
    elif parsed_url.scheme in ("", "file"):
        try:
            return await asyncio.to_thread(video_io.load_file, video)
        except OSError as error:
            raise ValueError(f"Video '{video}' could not be opened.") from error
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme!r}")


def load_audio(
    audio: str,
    format: str = "pt",
    device: str = "cpu",
) -> Tuple[np.ndarray, int]:
    parsed_url = urlparse(audio)
    if parsed_url.scheme in ["http", "https"]:
        resp = _safe_request_get(audio, stream=False)
        audio = BytesIO(resp.content)
    elif parsed_url.scheme in ("", "file"):
        audio = _normalize_file_uri(
            audio) if parsed_url.scheme == "file" else audio
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme!r}")

    audio = soundfile.read(audio)
    return audio


async def async_load_audio(
    audio: str,
    format: str = "pt",
    device: str = "cpu",
    is_base64: bool = False,
) -> Tuple[np.ndarray, int]:
    if is_base64:
        raw_bytes = base64.b64decode(audio)
        return soundfile.read(BytesIO(raw_bytes))

    parsed_url = urlparse(audio)

    if parsed_url.scheme in ["http", "https"]:
        audio_data = await _safe_aiohttp_get(audio)
        audio = BytesIO(audio_data)
    elif parsed_url.scheme in ("", "file"):
        audio = _normalize_file_uri(
            audio) if parsed_url.scheme == "file" else audio
    else:
        raise ValueError(f"Unsupported URL scheme: {parsed_url.scheme!r}")

    return await asyncio.to_thread(soundfile.read, audio)


def encode_base64_content_from_url(content_url: str) -> str:
    """Encode a content retrieved from a remote url to base64 format."""

    resp = _safe_request_get(content_url, stream=False)
    result = base64.b64encode(resp.content).decode('utf-8')

    return result


def encode_base64_image(
    media: Image.Image,
    *,
    image_format: str = "JPEG",
) -> str:
    image = media

    with BytesIO() as buffer:
        image = convert_image_mode(image, "RGB")
        image.save(buffer, image_format)
        data = buffer.getvalue()

    return base64.b64encode(data).decode("utf-8")


# Helpers to always get the latest supported multimodal model types from the registry
def ALL_SUPPORTED_MULTIMODAL_MODELS():
    return MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_model_types()


def ALL_SUPPORTED_IMAGE_MODELS():
    return MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_image_model_types()


def ALL_SUPPORTED_VIDEO_MODELS():
    return MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_video_model_types()


def ALL_SUPPORTED_AUDIO_MODELS():
    return MULTIMODAL_PLACEHOLDER_REGISTRY.get_registered_audio_model_types()


def retrieve_multimodal_placeholder(model_type: str, modality: str,
                                    current_count: int) -> Optional[str]:
    """
        Get the appropriate placeholder for a given modality and model type.

        Args:
            model_type: The type of the multimodal model.
            modality: The modality of the data.
            current_count: The number of multimodal data already added.

    """
    if MULTIMODAL_PLACEHOLDER_REGISTRY.is_valid(model_type, modality):
        """
        The placeholder is a string with a single placeholder for the current count.
            - For example, if the placeholder is "<|image_{0}|>", and the current count is 1,
              the placeholder will be "<|image_1|>".
            - However, if the placeholder is "<|image|>", the current count would be ignored.
              In this case, the placeholder would be "<|image|>".
        """
        return MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder(
            model_type, modality).format(current_count)
    raise TypeError(f"Unknown modality: {modality}")


class MultimodalData(TypedDict):
    """Type definition for multimodal data structure."""
    modality: str
    data: Any
    is_embedding: bool


class ConversationMessage(TypedDict, total=False):
    """Type definition for conversation message structure.

    Attributes:
        role: The message role (e.g. "user", "assistant", "system").
        content: Flattened text content (all text parts joined by newlines).
        media: List of multimodal data items attached to this message.
        content_parts: Ordered list preserving the interleaved positions of text and media as the
            user originally sent them. Only present when the message contains media.

            Each element is either:
            - A `str` for a text segment, or
            - A `dict` of the form `{"type": "<modality>", "media_index": <int>}`
              marking where a media item (image/video/audio) appeared.
              `media_index` is a 0-based index into `media`.

            This is used by `interleave_mm_placeholders` to insert multimodal placeholders at the
            correct positions, and to reconstruct the OpenAI-style content list for templates that
            handle media natively.
        tools: Message-level (dynamic) tool declarations carried on system messages. Only
            populated for models whose python-renderer chat template consumes them (kimi_k3);
            absent for other models.
    """
    role: str
    content: str
    media: List[MultimodalData]
    content_parts: List[Union[str, dict]]
    tools: List[Dict[str, Any]]


async def gather_or_cancel(*aws: Any) -> List[Any]:
    """`asyncio.gather` that cancels the others when one fails, then raises."""
    tasks = [asyncio.ensure_future(aw) for aw in aws]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def close_pending_loads(items: Iterable[Any]) -> None:
    """Close the never-started load coroutines among `items`."""
    for item in items:
        if asyncio.iscoroutine(item):
            item.close()


class MultimodalDataTracker:
    """Tracks and manages multimodal data for both sync and async processing."""

    def __init__(
        self,
        model_type: str,
        multimodal_server_config: Optional[MultimodalServerConfig] = None,
        request_media_io_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        charge_embeddings: bool = True,
    ):
        self._model_type = model_type
        self._data = defaultdict[str, list](list)
        self._embeddings = defaultdict[str, list](list)
        self._placeholder_counts = defaultdict[str, int](int)
        self._placeholder_to_modality: dict[str, str] = {}
        # Prompt-order manifest of data-backed items. Each entry is
        # `{"modality": <str>, "index": <int>, "placeholder": <str>}`:
        # `modality` is the modality name, `index` is the item's position in
        # `multi_modal_data[modality]`, and `placeholder` is the exact string
        # the input processor splices this item's embedding into. Populated by
        # `add_data` (skipping `is_embedding=True` items — the interleave
        # manifest addresses raw payload only).
        self._item_order: list[dict[str, Union[str, int]]] = []
        # The same entries for every item, embeddings included, in send
        # order; `index` counts both kinds. Placeholder insertion follows it.
        self._placeholder_order: list[dict[str, Union[str, int]]] = []
        # Base64 characters charged for the request's embeddings parts so far.
        self._embedding_payload_chars = 0
        # Embeddings parts of this request that may decode at once, so one
        # request cannot queue thousands of jobs on the shared media pool.
        self.embedding_decode_slots = asyncio.Semaphore(8)
        # Off when the request's media is discarded, not decoded.
        self._charge_embeddings = charge_embeddings
        self._multimodal_server_config = multimodal_server_config if multimodal_server_config is not None else MultimodalServerConfig(
        )
        # Per-request override merged with the server default at media-load
        # time; see `BaseMediaIO.merge_kwargs` in `inputs/media_io.py`.
        self._request_media_io_kwargs = request_media_io_kwargs

    @property
    def request_media_io_kwargs(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Per-request `media_io_kwargs` override, or `None` if not set."""
        return self._request_media_io_kwargs

    async def retrieve_all_async(
        self
    ) -> tuple[Optional[Dict[str, List[Any]]], Optional[Dict[str, List[Any]]]]:
        """Retrieve all collected multimodal data and embeddings.

        All coroutines across all modalities (and across _data/_embeddings) are
        gathered concurrently, so e.g. image downloads and video downloads
        overlap instead of running sequentially. The first failure cancels the
        loads still running and is raised once they have stopped.
        """

        async def _retrieve(
                data: Optional[dict[str,
                                    list]]) -> Optional[Dict[str, List[Any]]]:
            if not data:
                return None
            pairs = [(modality, item) for modality, items in data.items()
                     if items for item in items]
            if not pairs:
                return None
            modality_keys, coroutines = zip(*pairs)
            results = await gather_or_cancel(*coroutines)
            out: dict[str, list] = defaultdict(list)
            for modality, result in zip(modality_keys, results):
                out[modality].append(result)
            return dict(out)

        if not self._data and not self._embeddings:
            return None, None
        # _data and _embeddings also gathered concurrently
        with _time_input_processing("media_load"):
            data_result, embed_result = await gather_or_cancel(
                _retrieve(self._data), _retrieve(self._embeddings))
        return data_result, embed_result

    async def discard_all_async(
        self
    ) -> tuple[Optional[Dict[str, List[Any]]], Optional[Dict[str, List[Any]]]]:
        """Return `(None, None)`, closing the pending loads instead of running them.

        Use instead of `retrieve_all_async` when the caller will not use the
        media: the per-item loads are coroutines `add_data` parked and never
        started, and closing them is what keeps Python from reporting them as
        never awaited. Exactly one of the two may be awaited per tracker.

        Placeholder counts and `item_order` are unaffected; `add_data` builds
        both synchronously.
        """
        self.close_pending()
        return None, None

    def close_pending(self) -> None:
        """Close the parked loads without running them; see `discard_all_async`."""
        for pending in (self._data, self._embeddings):
            for items in pending.values():
                close_pending_loads(items)
            pending.clear()

    def retrieve_all_sync(
        self
    ) -> tuple[Optional[Dict[str, List[Any]]], Optional[Dict[str, List[Any]]]]:
        """Retrieve all collected multimodal data and embeddings."""

        def _retrieve(
                data: Optional[dict[str,
                                    list]]) -> Optional[Dict[str, List[Any]]]:
            if not data:
                return None
            return {
                modality: items
                for modality, items in data.items() if items
            }

        return _retrieve(self._data), _retrieve(self._embeddings)

    def charge_embedding_payload(self,
                                 num_chars: int,
                                 max_bytes: int,
                                 *,
                                 setting: Optional[str] = None,
                                 min_part_bytes: int = 0) -> None:
        """Charge a base64 embeddings payload against the request's byte limit.

        Each payload counts as at least `min_part_bytes` decoded bytes, so the
        limit also bounds how many parts a request carries. Raises
        `ValueError` once the request's payloads together could decode to more
        than `max_bytes`, before any of them is decoded. `setting` names where
        the limit is configured, for the error message.
        """
        if not self._charge_embeddings:
            return
        self._embedding_payload_chars += max(num_chars, min_part_bytes * 4 // 3)
        max_chars = 4 * ((max_bytes + 2) // 3)
        if self._embedding_payload_chars > max_chars:
            source = f" set by {setting}" if setting else ""
            floor = (f"; each part counts as at least {min_part_bytes} bytes"
                     if min_part_bytes else "")
            raise ValueError(
                f"Embedding payloads in this request exceed the {max_bytes}-"
                f"byte limit{source}{floor}.")

    def add_data(self,
                 media_type: str,
                 data: Union[Coroutine, Any],
                 *,
                 is_embedding: bool = False) -> Optional[str]:
        current_count = len(self._data[media_type]) + len(
            self._embeddings[media_type]) + 1
        placeholder = retrieve_multimodal_placeholder(self._model_type,
                                                      media_type, current_count)
        if not is_embedding:
            self._item_order.append({
                "modality": media_type,
                "index": len(self._data[media_type]),
                "placeholder": placeholder,
            })
        self._placeholder_order.append({
            "modality": media_type,
            "index": current_count - 1,
            "placeholder": placeholder,
        })
        (self._embeddings
         if is_embedding else self._data)[media_type].append(data)
        if placeholder:
            self._placeholder_counts[placeholder] += 1
            self._placeholder_to_modality[placeholder] = media_type
        return placeholder

    def placeholder_counts(self) -> Dict[str, int]:
        """Get the count of multimodal placeholders."""
        return dict(self._placeholder_counts)

    def placeholder_modalities(self) -> Dict[str, str]:
        """Get the mapping from placeholder string to modality name."""
        return dict(self._placeholder_to_modality)

    def item_order(self) -> List[Dict[str, Union[str, int]]]:
        """Prompt-order manifest of data-backed items.

        Each entry is `{"modality": <str>, "index": <int>, "placeholder": <str>}`.
        `index` is the item's position in `multi_modal_data[modality]`;
        `placeholder` is the exact string the input processor will look
        for when splicing this item's encoder embedding.

        Items are recorded in chat-part send order. When the model's chat
        template regroups placeholders by modality (declared via
        `MultimodalPlaceholderMetadata.prompt_modality_order`), sort by
        that priority so the returned list matches what the template
        actually emits — preserving per-modality send order as the tie
        break.
        """
        return self._in_prompt_order(self._item_order)

    def placeholder_order(self,
                          start: int = 0) -> List[Dict[str, Union[str, int]]]:
        """`item_order`'s entries for every item, embeddings included.

        Here `index` counts the item's modality across raw media and
        embeddings alike. `start` drops the items added before it, so a
        message can order only its own items.
        """
        return self._in_prompt_order(self._placeholder_order[start:])

    def num_items(self) -> int:
        """Number of items added so far, embeddings included."""
        return len(self._placeholder_order)

    def _in_prompt_order(
        self, entries: List[Dict[str, Union[str, int]]]
    ) -> List[Dict[str, Union[str, int]]]:
        """Sort entries by the template's modality order, if it declares one."""
        prompt_order = MULTIMODAL_PLACEHOLDER_REGISTRY.get_prompt_modality_order(
            self._model_type)
        if not prompt_order:
            return list(entries)
        rank = {m: i for i, m in enumerate(prompt_order)}
        return sorted(
            entries,
            key=lambda e:
            (rank.get(e["modality"], len(prompt_order)), e["index"]),
        )


def add_multimodal_placeholders(
    model_type: str,
    text_prompt: str,
    mm_placeholder_counts: dict[str, int],
    item_order: Optional[List[Dict[str, Union[str, int]]]] = None,
) -> str:
    """Add multimodal placeholders to the text prompt.

    Placeholders already in the text are counted and subtracted to
    avoid double-insertion (e.g. when the client already embeds
    `<image>` in the prompt text). When `item_order` is supplied,
    placeholders are emitted in prompt-arrival order (needed for mixed
    modality); otherwise they follow `mm_placeholder_counts` iteration
    order.
    """
    if item_order:
        wanted = [e["placeholder"] for e in item_order]
    else:
        wanted = [
            ph for ph, n in mm_placeholder_counts.items() for _ in range(n)
        ]

    remaining = {ph: text_prompt.count(ph) for ph in set(wanted)}
    placeholders = []
    for ph in wanted:
        if remaining[ph] > 0:
            remaining[ph] -= 1
        else:
            placeholders.append(ph)

    if not placeholders:
        return text_prompt
    parts = []
    match MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholder_placement(model_type):
        case MultimodalPlaceholderPlacement.BEFORE_TEXT:
            parts.extend(placeholders)
            parts.append(text_prompt)
        case MultimodalPlaceholderPlacement.AFTER_TEXT:
            parts.append(text_prompt)
            parts.extend(placeholders)
    return MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholders_separator(
        model_type).join(parts)


def interleave_mm_placeholders(
    model_type: str,
    content_parts: list[Union[str, dict]],
    mm_placeholder_counts: dict[str, int],
    placeholder_modalities: Dict[str, str],
) -> str:
    """Build a prompt string with placeholders interleaved at media positions.

    When `content_parts` preserves the original ordering of text and media
    items from the user's request, this function inserts the correct
    placeholder at each media position instead of bulk-prepending/appending.

    Args:
        model_type: The model type string (used to look up placeholder info).
        content_parts: Ordered list of text strings and media position dicts.
        mm_placeholder_counts: Mapping of placeholder -> expected count.
        placeholder_modalities: Mapping of placeholder string to modality
            name (e.g. `{"<image>": "image"}`).

    Returns:
        A single string with placeholders inserted at the correct positions.
    """
    if not content_parts:
        return add_multimodal_placeholders(model_type, "",
                                           mm_placeholder_counts)

    # Build a per-modality queue of placeholder strings (expanded by count).
    # This handles both shared placeholders (e.g. "<image>" with count=3)
    # and unique per-item placeholders (e.g. "<|image_1|>", "<|image_2|>").
    modality_placeholders: dict[str, list[str]] = {}
    for placeholder, count in mm_placeholder_counts.items():
        if placeholder not in placeholder_modalities:
            raise KeyError(
                f"Placeholder '{placeholder}' not found in "
                f"placeholder_modalities mapping. Known placeholders: "
                f"{list(placeholder_modalities.keys())}")
        modality = placeholder_modalities[placeholder]
        modality_placeholders.setdefault(modality,
                                         []).extend([placeholder] * count)

    parts: list[str] = []
    separator = MULTIMODAL_PLACEHOLDER_REGISTRY.get_placeholders_separator(
        model_type)
    # Track how many placeholders have been consumed per modality
    modality_cursor: dict[str, int] = {}

    for part in content_parts:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            media_type = part.get("type", "image")
            queue = modality_placeholders.get(media_type)
            if not queue:
                continue
            cursor = modality_cursor.get(media_type, 0)
            if cursor < len(queue):
                parts.append(queue[cursor])
                modality_cursor[media_type] = cursor + 1

    return separator.join(parts)


def _has_python_chat_template(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Return whether a tokenizer overrides Hugging Face's Jinja renderer."""
    apply_chat_template_method = getattr(type(tokenizer), "apply_chat_template",
                                         None)
    return (apply_chat_template_method is not None
            and apply_chat_template_method
            is not PreTrainedTokenizerBase.apply_chat_template)


def uses_tokenizer_native_renderer(tokenizer: Union[TransformersTokenizer,
                                                    TokenizerBase],
                                   processor: ProcessorMixin,
                                   chat_template: Optional[str]) -> bool:
    """Whether `apply_chat_template` renders with the tokenizer's own renderer.

    It does when no Jinja template is declared anywhere (the call, the
    processor or the tokenizer) and the tokenizer overrides
    `apply_chat_template` in Python, as the kimi_k3 checkpoint tokenizer does.
    """
    if isinstance(tokenizer, TransformersTokenizer):
        tokenizer = tokenizer.tokenizer
    return (chat_template is None
            and getattr(processor, "chat_template", None) is None
            and getattr(tokenizer, "chat_template", None) is None
            and _has_python_chat_template(tokenizer))


def resolve_hf_chat_template(
    tokenizer: TokenizerBase,
    processor: ProcessorMixin,
    chat_template: Optional[str],
    tools: Optional[list[dict[str, Any]]],
) -> Optional[str]:
    """Resolve the appropriate chat template to use."""

    # 1. If chat_template is not None, return it
    if chat_template is not None:
        templates = getattr(tokenizer, "chat_template", None)
        if isinstance(templates, dict) and chat_template in templates:
            return templates[chat_template]
        return chat_template

    # 2. Without tools, prefer the processor's chat template when it has one.
    #    A processor without one (some keep the template on their tokenizer
    #    only) falls through to the tokenizer below.
    if not tools and processor:
        processor_template = getattr(processor, "chat_template", None)
        if processor_template is not None:
            return processor_template

    # 3. Use the tokenizer's chat template, which accounts for the tools
    try:
        return tokenizer.get_chat_template(chat_template, tools=tools)
    except Exception:
        logger.warning(
            "Failed to load AutoTokenizer chat template for %s",
            getattr(tokenizer, "name_or_path",
                    type(tokenizer).__name__))
    return None


# Model types whose chats mistral-common renders: the checkpoints the
# Mistral-native format (checkpoint_format "mistral" or "mistral_large_3")
# loads, and Mistral Large 4, whose config names its own model type. Their
# tokenizer is a MistralTokenizer, and the renderer returns token ids.
NATIVE_MISTRAL_MODEL_TYPES = frozenset(("mistral_common", "mistral_large_4"))


def renders_from_loaded_media(model_type: Optional[str]) -> bool:
    """Whether the chat renderer of `model_type` needs the media loaded first.

    Other renderers render the chat while the media loads. mistral-common
    derives each image's token count from the decoded image, so it is handed
    the loaded `mm_data`, and cannot take precomputed multimodal embeddings.
    """
    return model_type in NATIVE_MISTRAL_MODEL_TYPES


class ChatRejectedError(ValueError):
    """The model's own chat renderer rejected the chat as an invalid request.

    Raised for the chats mistral-common renders (Mistral-native checkpoints),
    for example with a reasoning effort the tokenizer file does not declare. A
    distinct type so that a caller that only needs the chat's length (the
    KV-cache-aware router) can leave the request to the server, without
    treating every ValueError raised during rendering the same way.
    """


class _RenderDispatch(NamedTuple):
    """The renderer `apply_chat_template` uses for a set of inputs.

    `kind` is `"mistral_native"` (mistral-common renders the chat),
    `"deepseek_v41"`, `"deepseek"` (the other DeepSeek
    tokenizers), `"passthrough"` (the model skips chat templates),
    `"native"` (a tokenizer-native python template) or `"jinja"`.
    `tokenizer` is the object that renderer is called on, and `template`
    is the resolved source for `"jinja"` (None when no template resolves).
    """
    kind: str
    tokenizer: Any
    template: Optional[str] = None


def _resolve_render_dispatch(
    *,
    model_type: Optional[str],
    tokenizer: Union[TransformersTokenizer, TokenizerBase],
    processor: ProcessorMixin,
    chat_template: Optional[str],
    tools: Optional[list[dict[str, Any]]],
) -> _RenderDispatch:
    """Pick the renderer, in the order `apply_chat_template` checks them."""
    if model_type in NATIVE_MISTRAL_MODEL_TYPES:
        return _RenderDispatch("mistral_native", tokenizer)
    if isinstance(tokenizer, DeepseekV41Tokenizer):
        return _RenderDispatch("deepseek_v41", tokenizer)
    if isinstance(tokenizer, (DeepseekV32Tokenizer, DeepseekV4Tokenizer)):
        return _RenderDispatch("deepseek", tokenizer)
    # Before the tokenizer, processor and template are needed: the registry
    # may already know this model skips chat templates entirely.
    if model_type and MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
            model_type) == ContentFormat.PASSTHROUGH:
        return _RenderDispatch("passthrough", tokenizer)
    if isinstance(tokenizer, TransformersTokenizer):
        # The TokenizerBase renders the template.
        tokenizer = tokenizer.tokenizer
    if uses_tokenizer_native_renderer(tokenizer, processor, chat_template):
        return _RenderDispatch("native", tokenizer)
    return _RenderDispatch(
        "jinja", tokenizer,
        resolve_hf_chat_template(tokenizer, processor, chat_template, tools))


def rendered_hf_chat_template_source(
    *,
    tokenizer: Union[TransformersTokenizer, TokenizerBase],
    processor: ProcessorMixin,
    chat_template: Optional[str] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    model_type: Optional[str] = None,
) -> Optional[str]:
    """The Jinja source `apply_chat_template` will render for these inputs.

    Returns `None` when `apply_chat_template` dispatches to a renderer
    with no Jinja source to analyze (mistral-common for Mistral-native checkpoints,
    the DeepSeek custom tokenizers, a model that skips chat templates, a
    tokenizer-native python template) or when no
    template resolves. Callers that construct chat_template_kwargs use this
    to run the same referenced-kwargs analysis the render-site guard applies,
    so they can avoid injecting a kwarg the active template never reads.
    """
    dispatch = _resolve_render_dispatch(model_type=model_type,
                                        tokenizer=tokenizer,
                                        processor=processor,
                                        chat_template=chat_template,
                                        tools=tools)
    if dispatch.kind != "jinja" or not isinstance(dispatch.template, str):
        return None
    return dispatch.template


def _resolve_content_format(model_type: str,
                            chat_template: Optional[str]) -> ContentFormat:
    """Determine the content format for the given model and template.

    Resolution order:
    1. Registry override (explicit per-model annotation).
    2. Jinja AST auto-detection (if a template string is available).
    3. Default to STRING.
    """
    # 1. Check registry for an explicit override
    registry_format = MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
        model_type)
    if registry_format is not None:
        return registry_format

    # 2. Auto-detect from template AST
    if chat_template is not None:
        return detect_content_format(chat_template)

    # 3. Default
    return ContentFormat.STRING


def _build_openai_content(
        conv: ConversationMessage,
        mm_placeholder_count: dict[str, int]) -> list[dict[str, Any]]:
    """Reconstruct OpenAI-style content list from a ConversationMessage.

    Uses `content_parts` (preserving media position) when available. Otherwise,
    splits any placeholders already present in `content` in place and appends
    remaining media items after the text.
    """
    content_list: list[dict[str, Any]] = []
    content_parts = conv.get("content_parts")

    if content_parts:
        for part in content_parts:
            if isinstance(part, str):
                content_list.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                media_type = part.get("type", "image")
                content_list.append({"type": media_type})
        return content_list

    def _modality(placeholder: str) -> str:
        lower = placeholder.lower()
        if "video" in lower:
            return "video"
        if "audio" in lower or "so_embedding" in lower:
            return "audio"
        return "image"

    text = conv.get("content", "")
    remaining = {
        ph: count
        for ph, count in mm_placeholder_count.items() if count > 0
    }
    placeholders = sorted(remaining, key=len, reverse=True)
    pos = 0
    while text and any(remaining.values()):
        best_idx = -1
        best_ph = None
        for ph in placeholders:
            if not remaining[ph]:
                continue
            idx = text.find(ph, pos)
            if idx != -1 and (best_idx == -1 or idx < best_idx):
                best_idx = idx
                best_ph = ph
        if best_ph is None:
            break
        if best_idx > pos:
            content_list.append({"type": "text", "text": text[pos:best_idx]})
        content_list.append({"type": _modality(best_ph)})
        remaining[best_ph] -= 1
        pos = best_idx + len(best_ph)
    if text[pos:]:
        content_list.append({"type": "text", "text": text[pos:]})
    for ph, count in remaining.items():
        modality = _modality(ph)
        for _ in range(count):
            content_list.append({"type": modality})

    return content_list


def _openai_chat_messages(
    conversation: list[ConversationMessage],
    mm_placeholder_counts: list[dict[str, int]],
) -> list[dict[str, Any]]:
    """The conversation as OpenAI messages, each media part in its place."""
    messages = []
    for conv, counts in zip(conversation, mm_placeholder_counts):
        message = {
            key: value
            for key, value in conv.items()
            if key not in ("media", "content_parts")
        }
        if counts or conv.get("content_parts"):
            message["content"] = _build_openai_content(conv, counts)
        messages.append(message)
    return messages


def _strip_internal_message_keys(
        conversation: list[ConversationMessage]) -> list[dict[str, Any]]:
    """Return message copies without internal media or content_parts keys.

    Native renderers may deep-copy messages, and pending media coroutines
    cannot be deep-copied; ``content`` already holds any inserted placeholders.
    """
    return [{
        key: value
        for key, value in message.items()
        if key not in ("media", "content_parts")
    } for message in conversation]


def apply_chat_template(
    *,
    model_type: str,
    tokenizer: Union[TransformersTokenizer, TokenizerBase],
    processor: ProcessorMixin,
    conversation: list[ConversationMessage],
    add_generation_prompt: bool,
    mm_placeholder_counts: list[dict[str, int]],
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    chat_template: Optional[str] = None,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
    enable_tokenize: bool = False,
    injected_chat_template_kwargs: Optional[Collection[str]] = None,
    mm_data: Optional[Dict[str, Any]] = None,
) -> (str | List[str] | List[int]):
    """Apply chat template to the conversation.

    `injected_chat_template_kwargs` names the keys of `chat_template_kwargs`
    the server derived from API-level fields rather than the caller; the
    unused-kwargs guard exempts them (see `validate_chat_template_kwargs`).

    Uses content-format-driven dispatch:
    - PASSTHROUGH: skip template rendering, just concatenate content strings
    - PYTHON: use a tokenizer-native renderer when no Jinja template is declared
    - OPENAI: reconstructs content as list of dicts for the template to handle
    - STRING: keeps flattened text with pre-inserted placeholders
    """

    dispatch = _resolve_render_dispatch(model_type=model_type,
                                        tokenizer=tokenizer,
                                        processor=processor,
                                        chat_template=chat_template,
                                        tools=tools)

    if dispatch.kind == "mistral_native":
        from mistral_common.exceptions import MistralCommonException

        from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import \
            MistralTokenizer
        if not isinstance(tokenizer, MistralTokenizer):
            raise ValueError("The Mistral-native format renders chats with "
                             "mistral-common's MistralTokenizer, not "
                             f"{type(tokenizer).__name__}")
        try:
            return tokenizer.render_chat(
                _openai_chat_messages(conversation, mm_placeholder_counts),
                mm_data,
                add_generation_prompt=add_generation_prompt,
                tools=tools,
                documents=documents,
                chat_template=chat_template,
                chat_template_kwargs=chat_template_kwargs)
        except MistralCommonException as error:
            raise ChatRejectedError(str(error)) from error

    if dispatch.kind == "deepseek_v41":
        messages = _strip_internal_message_keys(conversation)
        native_kwargs = dict(chat_template_kwargs or {})
        native_kwargs.update(tokenize=enable_tokenize,
                             add_generation_prompt=add_generation_prompt)
        return tokenizer.apply_chat_template(messages=messages,
                                             tools=tools,
                                             **native_kwargs)

    # Handle DeepSeek tokenizers with custom chat templates.
    if dispatch.kind == "deepseek":
        prompt = tokenizer.apply_chat_template(
            messages=conversation,
            tools=tools,
            **(chat_template_kwargs or {}),
        )
        if enable_tokenize:
            return tokenizer.encode(prompt)
        return prompt

    if dispatch.kind == "passthrough":
        return "".join([conv["content"] for conv in conversation])

    tokenizer = dispatch.tokenizer
    if dispatch.kind == "native":
        native_kwargs = dict(chat_template_kwargs or {})
        if is_qwen4_tokenizer(tokenizer):
            # Map API thinking controls onto the three kwargs Qwen4Tokenizer reads.
            native_kwargs = normalize_qwen4_chat_template_kwargs(native_kwargs)
        if documents is not None:
            native_kwargs["documents"] = documents
        if (is_qwen4_tokenizer(tokenizer) or _resolve_content_format(
                model_type, None) == ContentFormat.OPENAI):
            messages = _openai_chat_messages(conversation,
                                             mm_placeholder_counts)
        else:
            messages = _strip_internal_message_keys(conversation)
        return tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=enable_tokenize,
            add_generation_prompt=add_generation_prompt,
            **native_kwargs,
        )

    hf_chat_template = dispatch.template
    if hf_chat_template is None:
        raise ValueError(
            "No chat template found for the given tokenizer and tools.")

    validate_chat_template_kwargs(hf_chat_template,
                                  chat_template_kwargs,
                                  injected_keys=injected_chat_template_kwargs)

    # Determine content format and prepare conversation accordingly
    content_format = _resolve_content_format(model_type, hf_chat_template)

    render_conversation = conversation
    if content_format == ContentFormat.OPENAI:
        # Path OPENAI: reconstruct content on shallow copies so callers (such as
        # echo=True reading last_message_content) keep their string content.
        render_conversation = [{
            **conv,
            "content":
            _build_openai_content(conv, mm_placeholder_count),
        } if mm_placeholder_count else conv
                               for conv, mm_placeholder_count in zip(
                                   conversation, mm_placeholder_counts)]
    # STRING path: placeholders already inserted in content by caller

    template_renderer = tokenizer.apply_chat_template
    if (model_type in ("kimi_k3", "kimi_linear")
            and isinstance(tokenizer, PreTrainedTokenizerBase)
            and callable(getattr(tokenizer, "_encode_chat_segments", None))):
        # Kimi-K3's segment renderer (also used by its kimi_linear text model)
        # ignores Jinja templates. Other overrides, e.g. Kimi-K2.5's, delegate
        # to Jinja after preprocessing tools and must remain in the call path.
        template_renderer = partial(PreTrainedTokenizerBase.apply_chat_template,
                                    tokenizer)

    result = template_renderer(
        conversation=render_conversation,
        tokenize=enable_tokenize,
        return_dict=False,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        documents=documents,
        chat_template=hf_chat_template,
        **(chat_template_kwargs or {}),
    )

    return result


async def async_apply_chat_template(
    *,
    model_type: str,
    tokenizer: Union[TransformersTokenizer, TokenizerBase],
    processor: ProcessorMixin,
    conversation: list[ConversationMessage],
    add_generation_prompt: bool,
    mm_placeholder_counts: list[dict[str, int]],
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    chat_template: Optional[str] = None,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
    enable_tokenize: bool = False,
    injected_chat_template_kwargs: Optional[Collection[str]] = None,
    mm_data: Optional[Dict[str, Any]] = None,
) -> (str | List[str] | List[int]):
    """Apply chat template without blocking the event loop."""
    with _time_input_processing("chat_template"):
        return await asyncio.to_thread(
            apply_chat_template,
            model_type=model_type,
            tokenizer=tokenizer,
            processor=processor,
            conversation=conversation,
            add_generation_prompt=add_generation_prompt,
            mm_placeholder_counts=mm_placeholder_counts,
            tools=tools,
            documents=documents,
            chat_template=chat_template,
            chat_template_kwargs=chat_template_kwargs,
            enable_tokenize=enable_tokenize,
            injected_chat_template_kwargs=injected_chat_template_kwargs,
            mm_data=mm_data,
        )


async def async_apply_chat_template_with_mm(mm_coroutines, **kwargs):
    """Resolve native image geometry before encoding its chat token stream."""
    if renders_from_loaded_media(kwargs["model_type"]):
        mm_data, mm_embeddings = await mm_coroutines
        if mm_embeddings:
            raise ValueError(
                "Native Mistral chat requires images, not external embeddings")
        prompt = await async_apply_chat_template(**kwargs, mm_data=mm_data)
        return prompt, (mm_data, mm_embeddings)
    return await asyncio.gather(async_apply_chat_template(**kwargs),
                                mm_coroutines)


def apply_mm_placeholders(
    model_type: str,
    message: ConversationMessage,
    placeholder_counts: Dict[str, int],
    mm_data_tracker: "MultimodalDataTracker",
    *,
    placeholder_order_start: int = 0,
    content_format: Optional[ContentFormat] = None,
) -> None:
    """Insert this message's multimodal placeholders into its text, in place.

    Only `ContentFormat.STRING` templates need them. For `OPENAI`,
    `apply_chat_template` rebuilds `content` from `content_parts` via
    `_build_openai_content`, so pre-inserting here would render every media
    item twice: once as text and once as the template's own content part.

    When the model opts into interleaving and `content_parts` is available the
    placeholders keep their original positions; otherwise they are placed in
    bulk according to the registered placement.
    """
    if not placeholder_counts:
        return

    if content_format is None:
        registry_format = MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
            model_type)
        content_format = (registry_format if registry_format is not None else
                          ContentFormat.STRING)
    if content_format != ContentFormat.STRING:
        return

    content_parts = message.get("content_parts")
    interleave = MULTIMODAL_PLACEHOLDER_REGISTRY.get_interleave_placeholders(
        model_type)
    if content_parts and interleave:
        message["content"] = interleave_mm_placeholders(
            model_type, content_parts, placeholder_counts,
            mm_data_tracker.placeholder_modalities())
    else:
        message["content"] = add_multimodal_placeholders(
            model_type,
            message["content"],
            placeholder_counts,
            item_order=mm_data_tracker.placeholder_order(
                placeholder_order_start),
        )


async def async_build_multimodal_prompt(
    *,
    model_type: str,
    tokenizer: Union[TransformersTokenizer, TokenizerBase],
    processor: ProcessorMixin,
    prompt: str,
    media: List[str],
    modality: str = "image",
    add_generation_prompt: bool = True,
    chat_template: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    media_io_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Package one text prompt plus media URLs into engine inputs.

    For callers whose request format is a plain prompt and a list of media
    references rather than OpenAI chat messages -- the Triton `llmapi` backend,
    for example. Runs the same steps `trtllm-serve` runs for
    `v1/chat/completions`: resolve placeholders for the model's content format,
    render the chat template, and attach the fetched media.

    The media fetches and the template rendering are awaited together, so
    several items on one request are loaded concurrently.

    Args:
        model_type: Top-level HF `model_type`, the multimodal registry key.
        prompt: The user's text, without any placeholder tokens.
        media: URLs, `data:` URIs or local paths, one per item.
        modality: Registered media modality, e.g. `"image"`.

    Returns:
        A `TextPrompt` carrying `multi_modal_data`, ready for
        `LLM.generate_async`.
    """
    media_io_cls = MEDIA_IO_REGISTRY.get(modality)
    if media_io_cls is None:
        raise ValueError(f"Unsupported modality {modality!r}. "
                         f"Registered modalities: {list(MEDIA_IO_REGISTRY)}")
    media_io = media_io_cls.create((media_io_kwargs or {}).get(modality), None)

    mm_data_tracker = MultimodalDataTracker(model_type)
    content_parts: List[Union[str, Dict[str, Any]]] = []
    for index, item in enumerate(media):
        # `add_data` takes the un-awaited fetch; they run concurrently below.
        mm_data_tracker.add_data(modality, media_io.async_load(item))
        content_parts.append({"type": modality, "media_index": index})
    content_parts.append(prompt)

    message = ConversationMessage(role="user",
                                  content=prompt,
                                  media=[],
                                  content_parts=content_parts)
    placeholder_counts = mm_data_tracker.placeholder_counts()
    apply_mm_placeholders(model_type, message, placeholder_counts,
                          mm_data_tracker)

    rendered, (mm_data, _) = await async_apply_chat_template_with_mm(
        mm_data_tracker.retrieve_all_async(),
        model_type=model_type,
        tokenizer=tokenizer,
        processor=processor,
        conversation=[message],
        add_generation_prompt=add_generation_prompt,
        mm_placeholder_counts=[placeholder_counts],
        chat_template=chat_template,
        chat_template_kwargs=chat_template_kwargs,
    )

    inputs = prompt_inputs(rendered)
    if mm_data:
        inputs["multi_modal_data"] = mm_data
        inputs["chat_template_applied"] = True
        item_order = mm_data_tracker.item_order()
        if item_order:
            inputs["mm_item_order"] = item_order
    return inputs


def default_multimodal_input_loader(
    *,
    tokenizer: Optional[Union[TransformersTokenizer, TokenizerBase]],
    model_dir: str,
    model_type: str,
    modality: str,
    prompts: List[str],
    media: Optional[Union[List[str], List[List[str]]]] = None,
    image_data_format: Optional[str] = None,
    num_frames: int = 8,
    mm_embeddings: Optional[Union[List[torch.Tensor],
                                  List[List[torch.Tensor]]]] = None,
    device: str = "cpu",
    extract_audio: bool = False,
    trust_remote_code: bool = True,
) -> List[dict[str, Union[str, torch.Tensor]]]:

    format_kwargs = {
        "format": image_data_format
    } if image_data_format is not None else {}

    def convert_to_conversation_message(
        prompt: str,
        media: Union[Any, List[Any]],
        modality: str,
        is_embedding: bool = False,
    ) -> ConversationMessage:
        if isinstance(media, str):
            media = [media]
        if modality in ["image", "multiple_image"]:
            if is_embedding:
                _load = lambda mm: mm

                # each mm_embedding corresponds to each image placeholder
                if not isinstance(media, list):
                    media = [media]
            else:
                _load = lambda mm: load_image(
                    mm, device=device, **format_kwargs)

            mm_data = [
                MultimodalData(modality=modality,
                               data=_load(mm),
                               is_embedding=is_embedding) for mm in media
            ]
        elif modality == "video":
            if is_embedding:
                raise ValueError(
                    "External embedding is not supported for video modality yet."
                )
            mm_data = [
                MultimodalData(
                    modality=modality,
                    data=load_video(i,
                                    num_frames,
                                    device=device,
                                    extract_audio=extract_audio,
                                    **format_kwargs),
                    is_embedding=False,
                ) for i in media
            ]
        elif modality == "audio":
            if is_embedding:
                raise ValueError(
                    "External embedding is not supported for audio modality yet."
                )
            mm_data = [
                MultimodalData(
                    modality=modality,
                    data=load_audio(i, device=device),
                    is_embedding=False,
                ) for i in media
            ]
        elif modality == "image_audio":
            if is_embedding:
                raise ValueError(
                    "External embedding is not supported for image_audio modality yet."
                )
            # Use different load_xxx functions to match the modality.
            mm_data = []
            for m in media:
                data = None
                _modal = None
                if _modal is None:
                    try:
                        data = load_image(m, device=device, **format_kwargs)
                        _modal = "image"
                    except Exception:
                        pass
                if _modal is None:
                    try:
                        data = load_audio(m, device=device)
                        _modal = "audio"
                    except Exception:
                        pass
                if _modal is None:
                    raise ValueError(f"Unknown matching modality: {modality}")
                mm_data.append(
                    MultimodalData(modality=_modal,
                                   data=data,
                                   is_embedding=False))
        elif modality == "mixture_text_image":
            mm_data = []
            for m in media:
                if m:
                    mm_data.append(
                        MultimodalData(
                            modality="image",
                            data=load_image(m, device=device, **format_kwargs),
                            is_embedding=False,
                        ))
        else:
            raise ValueError(f"Unknown modality: {modality}")
        return ConversationMessage(role="user", content=prompt, media=mm_data)

    assert media is not None or mm_embeddings is not None, "Either media or mm_embeddings must be provided."
    assert media is None or mm_embeddings is None, "Either media or mm_embeddings must be provided, not both."
    media_or_embeddings = media if media is not None else mm_embeddings
    is_embedding = mm_embeddings is not None

    if len(media_or_embeddings) > len(prompts) and len(prompts) == 1:
        # 1 prompt + N media
        assert not isinstance(
            media_or_embeddings[0],
            list)  # media cannot be a list of lists in this case
        media_or_embeddings = [media_or_embeddings]
    assert len(media_or_embeddings) == len(prompts)

    is_passthrough = (MULTIMODAL_PLACEHOLDER_REGISTRY.get_content_format(
        model_type) == ContentFormat.PASSTHROUGH)

    if tokenizer is None and model_type in NATIVE_MISTRAL_MODEL_TYPES:
        from tensorrt_llm._torch.models.checkpoints.mistral.tokenizer import \
            MistralTokenizer
        tokenizer = MistralTokenizer.from_pretrained(model_dir)
    elif tokenizer is None and not is_passthrough:
        tokenizer = ModelLoader.load_hf_tokenizer(
            model_dir, trust_remote_code=trust_remote_code, use_fast=True)

    processor = None
    if not is_passthrough and model_type not in NATIVE_MISTRAL_MODEL_TYPES:
        processor = AutoProcessor.from_pretrained(
            model_dir, use_fast=True, trust_remote_code=trust_remote_code)

    inputs = []
    for prompt_idx, (prompt,
                     media) in enumerate(zip(prompts, media_or_embeddings)):
        conv = convert_to_conversation_message(prompt, media, modality,
                                               is_embedding)
        mm_data_tracker = MultimodalDataTracker(model_type)
        for mdata in conv["media"]:
            mdata_modality = mdata["modality"]
            if modality == "multiple_image":
                mdata_modality = "image"
            mm_data_tracker.add_data(mdata_modality,
                                     mdata["data"],
                                     is_embedding=is_embedding)
        mm_placeholder_counts = mm_data_tracker.placeholder_counts()
        prompt = conv["content"]
        if mm_placeholder_counts and model_type not in NATIVE_MISTRAL_MODEL_TYPES:
            # Resolve content format to decide whether to pre-insert
            # placeholders.  OPENAI templates handle media natively (e.g.
            # numbered <image N> tags), so we must NOT pre-insert or the
            # template's dedup guard will suppress its own output.
            hf_chat_template = resolve_hf_chat_template(tokenizer, processor,
                                                        None, None)
            content_format = _resolve_content_format(model_type,
                                                     hf_chat_template)
            if content_format != ContentFormat.OPENAI:
                conv["content"] = add_multimodal_placeholders(
                    model_type, conv["content"], mm_placeholder_counts)
        native_mm_data = None
        if renders_from_loaded_media(model_type):
            if is_embedding:
                raise ValueError(
                    "Native Mistral chat requires images, not external embeddings"
                )
            native_mm_data, _ = mm_data_tracker.retrieve_all_sync()
            # As the input processor does for a text prompt, the images go
            # where the prompt has their placeholders, one per image, or
            # after it when it has none.
            for placeholder, count in mm_placeholder_counts.items():
                if placeholder in conv["content"]:
                    parts = conv["content"].split(placeholder)
                    if len(parts) != count + 1:
                        raise ValueError(
                            f"The prompt has {len(parts) - 1} {placeholder} "
                            f"placeholders for {count} images.")
                    content_parts = []
                    for index, part in enumerate(parts):
                        if part:
                            content_parts.append(part)
                        if index < count:
                            content_parts.append({
                                "type": "image",
                                "media_index": index
                            })
                    conv["content"] = "".join(parts)
                    conv["content_parts"] = content_parts
        prompt = apply_chat_template(
            model_type=model_type,
            tokenizer=tokenizer,
            processor=processor,
            conversation=[conv],
            add_generation_prompt=True,
            mm_placeholder_counts=[mm_placeholder_counts],
            mm_data=native_mm_data)
        input = prompt_inputs(prompt)

        if mm_placeholder_counts:
            input["chat_template_applied"] = True
            if mm_embeddings is not None:
                _, input[
                    "multi_modal_embeddings"] = mm_data_tracker.retrieve_all_sync(
                    )
            else:
                if native_mm_data is not None:
                    input["multi_modal_data"] = native_mm_data
                else:
                    input[
                        "multi_modal_data"], _ = mm_data_tracker.retrieve_all_sync(
                        )
            item_order = mm_data_tracker.item_order()
            if item_order:
                input["mm_item_order"] = item_order
        inputs.append(input)

    return inputs
