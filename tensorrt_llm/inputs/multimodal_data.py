# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import os
import struct
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, get_args

import numpy as np
import torch
from blake3 import blake3
from PIL import Image

from tensorrt_llm._utils import prefer_pinned

if TYPE_CHECKING:
    from .multimodal import MultimodalItemMetadata
    from .registry import BaseMultimodalInputProcessor

# Canonical media names for input metadata and I/O validation.
MediaModality = Literal["image", "video", "audio"]
MEDIA_MODALITIES: tuple[MediaModality, ...] = get_args(MediaModality)


def has_multimodal_input(
    mm_data: dict | None,
    keys: tuple[str, ...] = (*MEDIA_MODALITIES, "multimodal_embedding"),
) -> bool:
    """Whether processed input carries raw media or precomputed embeddings."""
    return bool(mm_data) and any(mm_data.get(key) is not None for key in keys)


# Video metadata fields that participate in the cache-key hash. These describe
# how frames were sampled and therefore change the model-visible content.
_VIDEO_HASH_METADATA_FIELDS = (
    "frames_indices",
    "frame_indices",
    "fps",
    "duration",
    "total_num_frames",
)

# Attached embeddings are MiB-sized, so each one is hashed on its own pool of a
# few threads. A fixed thread count builds the pool per hasher; BLAKE3's AUTO
# mode would share one global pool, which hangs a child forked after it started.
# The digest does not depend on the thread count.
_ATTACHED_EMBEDDING_HASH_THREADS = 4
attached_embedding_hasher = partial(blake3, max_threads=_ATTACHED_EMBEDDING_HASH_THREADS)


def _mm_data_to_counts(mm_data: dict[str, Any]) -> dict[str, int]:
    """Return each modality's item count, treating a bare payload as one item."""
    return {m: len(items) if isinstance(items, list) else 1 for m, items in mm_data.items()}


class ContentHasher(Protocol):
    """Hash object that accepts bytes."""

    def update(self, data: bytes) -> None:
        """Update the hash with raw bytes."""


_Chunk = bytes | memoryview


class MMHashResult(NamedTuple):
    """Parallel per-modality dicts of content hashes and their UUIDs.

    Both dicts are indexed first by modality name (`"image"`, `"video"`,
    ...) then by within-modality item position, so `hashes[m][i]` and
    `uuids[m][i]` describe the same item.
    """

    hashes: dict[str, list[str]]
    """Modality -> list of BLAKE3 hex digests (64 chars each)."""

    uuids: dict[str, list[str | None]] | None
    """Modality -> list of original UUID strings. `None` entries mark
    items that fell back to content-only hashing. The whole dict is
    `None` when the caller supplied no UUIDs at all."""


@dataclass
class _ProcessorSettings:
    media: dict[str, Any]
    rescale: dict[str, bool | list[bool]] = field(default_factory=dict)


class MultimodalHasher:
    """Build content hashes for multimodal requests and attached embeddings."""

    _HASH_SCHEME_TAG = b"trtllm.mm.hash.v1"
    # Hashers known to accept any bytes-like buffer in `update`. Payload views are
    # passed to these without a copy; other hashers receive `bytes`.
    _BUFFER_HASHER_TYPES = (
        blake3,
        type(hashlib.sha256()),
        hashlib.blake2b,
        hashlib.blake2s,
    )

    @staticmethod
    def _pixel_mode(image: Image.Image) -> str:
        if image.mode in ("RGBA", "L", "LA", "1", "P", "PA") or (
            image.mode == "RGB" and "transparency" in image.info
        ):
            return "RGBA"
        return image.mode

    @classmethod
    def _hash_chunks(cls, chunks: Iterable[_Chunk | BaseModalityData], hash_lib=blake3) -> Any:
        hasher = hash_lib()
        cls._update_chunks(hasher, chunks)
        return hasher

    @classmethod
    def _update_chunks(
        cls, hasher: ContentHasher, chunks: Iterable[_Chunk | BaseModalityData]
    ) -> None:
        accepts_buffer = isinstance(hasher, cls._BUFFER_HASHER_TYPES)
        for chunk in chunks:
            if isinstance(chunk, BaseModalityData):
                chunk.update_hash(hasher)
            else:
                hasher.update(
                    chunk if accepts_buffer or type(chunk) is bytes else memoryview(chunk).tobytes()
                )

    @staticmethod
    def source_digest(source: bytes) -> bytes:
        """Return the BLAKE3 digest of the encoded source bytes sent to the decoder."""
        return blake3(source).digest()

    @classmethod
    def _settings_digest(
        cls,
        processor: BaseMultimodalInputProcessor,
        processor_kwargs: dict[str, Any],
        prefix: bytes = b"",
    ) -> bytes:
        try:
            chunks = list(cls._iter_serialized_item(processor_kwargs, settings=True))
        except (TypeError, ValueError):
            # Settings without a canonical encoding cannot key shared entries, as on main.
            # A random scope keeps these items out of shared KV blocks and encoder outputs.
            chunks = [b"<unserializable settings>", os.urandom(32)]
        return cls._hash_chunks(chain((prefix, processor.get_cache_fingerprint()), chunks)).digest()

    @classmethod
    def _audio_chunks(cls, audio: "AudioData") -> Iterator[_Chunk]:
        yield b"<audio>"
        yield from cls._iter_serialized_item((audio.samples, audio.sample_rate))

    @classmethod
    def _video_chunks(
        cls, video: "VideoData", source_hash: str | None
    ) -> Iterator[_Chunk | BaseModalityData]:
        yield b"<video>"
        yield from cls._iter_serialized_item(
            {
                k: video.metadata[k]
                for k in _VIDEO_HASH_METADATA_FIELDS
                if video.metadata.get(k) is not None
            }
        )
        # The source digest and the sampling metadata identify the decoded frames.
        source_hash = source_hash or video.raw_bytes_hash
        if source_hash is None:
            for frame in video.frames:
                yield b"<frame>"
                yield from cls._iter_serialized_item(frame)
        else:
            yield b"<raw_bytes>"
            yield source_hash.encode("utf-8")
            if video.decode_mode is not None:
                # A seek can return other pixels than the in-order decode of this source.
                yield b"<decode_mode>"
                yield from cls._iter_serialized_item(video.decode_mode)
        if video.audio is not None:
            yield from cls._modality_chunks(video.audio)

    @classmethod
    def _modality_chunks(
        cls, item: "BaseModalityData", video_source: str | None = None
    ) -> Iterator[_Chunk | BaseModalityData]:
        implementation = getattr(item.update_hash, "__func__", None)
        if isinstance(item, VideoData) and implementation is VideoData.update_hash:
            yield from cls._video_chunks(item, video_source)
        elif isinstance(item, AudioData) and implementation is AudioData.update_hash:
            yield from cls._audio_chunks(item)
        else:
            # Third-party payloads provide their own byte stream through update_hash.
            yield item

    @classmethod
    def _item_chunks(
        cls, item, modality: str, scope: bytes | None, uuid: str | None
    ) -> Iterator[_Chunk | BaseModalityData]:
        if scope is not None:
            yield b"<settings>"
            yield from cls._iter_serialized_item(scope)
            yield from cls._iter_serialized_item(modality)
        video_source = None
        if isinstance(item, _DecodedMedia):
            if isinstance(item.value, VideoData):
                video_source = item.source_digest.hex()
                item = item.value
            else:
                yield b"<decoder>"
                yield from cls._iter_serialized_item(item.decoder_settings)
                item = item.source_digest
        if uuid is not None:
            yield b"<uuid-v2>"
            yield from cls._iter_serialized_item(uuid)
        yield cls._HASH_SCHEME_TAG
        if isinstance(item, BaseModalityData):
            yield from cls._modality_chunks(item, video_source)
        else:
            yield from cls._iter_serialized_item(item)

    @staticmethod
    def _u8(value: int) -> bytes:
        """Encode an unsigned 8-bit integer."""
        return value.to_bytes(1, "big", signed=False)

    @staticmethod
    def _u32(value: int) -> bytes:
        """Encode an unsigned 32-bit big-endian integer."""
        return value.to_bytes(4, "big", signed=False)

    @staticmethod
    def _u64(value: int) -> bytes:
        """Encode an unsigned 64-bit big-endian integer."""
        return value.to_bytes(8, "big", signed=False)

    @classmethod
    def _len_prefixed(cls, payload: bytes) -> bytes:
        """Encode a byte payload prefixed with its u64 length."""
        return cls._u64(len(payload)) + payload

    @classmethod
    def serialize_item(cls, obj: object) -> bytes:
        """Serialize a supported multimodal hash leaf to bytes.

        The encoding is canonical and self-describing: every value is
        `[1-byte type tag][typed metadata][length-prefixed payload]` with all
        multi-byte integers big-endian. This prevents cache-key hash collisions
        between distinct values that happen to share a raw byte payload (for
        example transposed image dimensions or reshaped arrays).
        """
        return b"".join(cls._iter_serialized_item(obj))

    @staticmethod
    @lru_cache(maxsize=None)
    def _numpy_has_dtype(dtype: torch.dtype) -> bool:
        """Whether ``Tensor.numpy()`` supports ``dtype`` (bfloat16 and float8 do not)."""
        try:
            torch.empty(0, dtype=dtype, device="cpu").numpy()
        except TypeError:
            return False
        return True

    @staticmethod
    def _to_host(tensor: torch.Tensor) -> torch.Tensor:
        """Return a contiguous host copy of ``tensor`` for hashing.

        A CUDA tensor goes through pinned memory: a pageable destination of 32 MiB
        or more is freshly mapped on every copy, so the copy page-faults.
        """
        tensor = tensor.detach()
        if not tensor.is_cuda:
            return tensor.contiguous()
        host = torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=prefer_pinned()
        )
        host.copy_(tensor)
        return host

    @classmethod
    def _array_header(cls, tag: bytes, dtype: str, shape: tuple[int, ...], nbytes: int) -> bytes:
        return (
            tag
            + cls._len_prefixed(dtype.encode())
            + struct.pack(f">B{len(shape) + 1}Q", len(shape), *shape, nbytes)
        )

    @staticmethod
    def _array_payload(array: np.ndarray) -> _Chunk:
        """Return the raw bytes of a C-contiguous array, as ``array.tobytes()``.

        The flat ``uint8`` view also handles zero-size and datetime arrays, which
        a direct ``memoryview(array).cast("B")`` rejects.
        """
        return memoryview(array.reshape(-1).view(np.uint8))

    @classmethod
    def _iter_serialized_item(cls, obj: object, *, settings: bool = False) -> Iterator[_Chunk]:
        """Yield a typed, length-delimited encoding with views of contiguous payloads."""
        if obj is None:
            yield cls._u8(0x00)
            return

        if settings and isinstance(obj, (torch.device, torch.dtype)):
            obj = str(obj)
        if isinstance(obj, str):
            payload = obj.encode("utf-8")
            yield b"\x01" + cls._u64(len(payload))
            yield payload
            return

        if isinstance(obj, bytes):
            yield b"\x02" + cls._u64(len(obj))
            yield obj
            return

        # bool must be checked before int: bool is a subclass of int.
        if isinstance(obj, bool):
            yield cls._u8(0x05)
            yield cls._u8(1 if obj else 0)
            return

        if isinstance(obj, int):
            nbytes = (obj.bit_length() + 8) // 8  # +1 sign bit, then ceil-divide.
            yield cls._u8(0x03)
            yield cls._u8(nbytes)
            yield obj.to_bytes(nbytes, "big", signed=True)
            return

        if isinstance(obj, float):
            yield cls._u8(0x04)
            yield struct.pack(">d", obj)
            return

        if isinstance(obj, Image.Image):
            width, height = obj.size
            # RGBA preserves display colors for palette images. Other color spaces
            # and high-precision images can lose information in that conversion.
            mode = cls._pixel_mode(obj)
            pixels = np.ascontiguousarray(
                np.asarray(obj.convert(mode) if mode != obj.mode else obj)
            )
            yield cls._u8(0x10 if mode == "RGBA" else 0x13)
            yield cls._len_prefixed(obj.mode.encode("utf-8"))
            yield cls._u32(width)
            yield cls._u32(height)
            yield cls._u64(pixels.nbytes)
            yield cls._array_payload(pixels)
            return

        if isinstance(obj, torch.Tensor) and not cls._numpy_has_dtype(obj.dtype):
            # NumPy has no such dtype (bfloat16, float8): key the torch dtype name,
            # the shape and the raw bytes instead.
            tensor = cls._to_host(obj) if obj.is_cuda or obj.requires_grad else obj.contiguous()
            raw = tensor.reshape(-1).view(torch.uint8).numpy()
            yield cls._array_header(b"\x12", str(tensor.dtype), tensor.shape, raw.nbytes)
            yield memoryview(raw)
            return

        if isinstance(obj, (torch.Tensor, np.ndarray)):
            # The container (torch.Tensor vs np.ndarray) is not part of the content
            # identity -- only dtype, shape, and raw bytes are. Normalize both to a
            # contiguous NumPy array so identical content hashes identically.
            if isinstance(obj, torch.Tensor):
                obj = cls._to_host(obj).numpy()
            array = np.asarray(obj, order="C")
            yield cls._array_header(b"\x11", array.dtype.str, array.shape, array.nbytes)
            if array.dtype.hasobject:
                # The raw bytes of an object array are addresses; key its elements in C order.
                for item in array.flat:
                    yield from cls._iter_serialized_item(item, settings=settings)
                return
            yield cls._array_payload(array)
            return

        if isinstance(obj, (tuple, list)):
            # Ordered sequence; the container (tuple vs list) is not part of the
            # content identity.
            yield cls._u8(0x20)
            yield cls._u64(len(obj))
            for item in obj:
                yield from cls._iter_serialized_item(item, settings=settings)
            return

        if isinstance(obj, Mapping if settings else dict):
            yield cls._u8(0x22)
            yield cls._u64(len(obj))
            for key in sorted(obj):
                yield from cls._iter_serialized_item(key)
                yield from cls._iter_serialized_item(obj[key], settings=settings)
            return

        if isinstance(obj, np.generic):
            # numpy scalar (e.g. np.int64 / np.float32 / np.bool_): normalize to the
            # equivalent Python scalar and recurse, so numpy-typed values hash
            # identically to their Python counterparts. In numpy 2.x these are not
            # subclasses of Python int/float/bool, so they bypass the checks above.
            yield from cls._iter_serialized_item(obj.item())
            return

        raise ValueError(f"Unsupported object type: {type(obj)}")

    _settings: ContextVar[_ProcessorSettings | None] = ContextVar(
        "mm_processor_settings", default=None
    )

    @classmethod
    @contextmanager
    def capture_settings(cls, media: dict[str, Any]) -> Iterator[_ProcessorSettings]:
        """Capture the decoded media and data-dependent settings used for this request."""
        settings = _ProcessorSettings(media)
        token = cls._settings.set(settings)
        try:
            yield settings
        finally:
            cls._settings.reset(token)

    @classmethod
    def record_decoded_media(cls, media: dict[str, Any]) -> bool:
        """Return whether decoding replaced the video inputs seen by the wrapper."""
        settings = cls._settings.get()
        if settings is None or settings.media.get("video") is media.get("video"):
            return False
        settings.media = media
        return True

    @classmethod
    def record_rescale(cls, modality: str, do_rescale: bool | list[bool]) -> None:
        if (settings := cls._settings.get()) is not None:
            settings.rescale[modality] = do_rescale

    @classmethod
    def item_scopes(
        cls,
        input_processor: BaseMultimodalInputProcessor,
        inputs: dict[str, Any],
        processed: dict[str, Any],
        refs: Sequence[tuple[str, int]],
        settings: _ProcessorSettings | None = None,
    ) -> dict[tuple[str, int], bytes]:
        """Return the processing-settings digest for each (modality, index) in refs.

        input_processor and inputs supply processor configuration and request kwargs.
        processed holds output geometry. settings records decoder results and rescaling
        choices made during this call.
        """
        kwargs = inputs.get("mm_processor_kwargs") or {}
        settings_digest = cls._settings_digest(input_processor, kwargs)
        item_scopes = dict.fromkeys(refs, settings_digest)
        media = settings.media if settings is not None else inputs["multi_modal_data"]
        for modality in ("image", "video"):
            items = media.get(modality)
            if items is None:
                continue
            items = items if isinstance(items, list) else [items]
            data = processed.get(modality)
            data = data if isinstance(data, dict) else {}
            # Geometry belongs to the processed item: a dynamic tiler can
            # choose a different target size for the same source image.
            geometry = {}
            for name in input_processor.get_cache_geometry_keys(modality):
                sizes = data.get(name)
                if sizes is not None and len(sizes) == len(items):
                    geometry[name] = sizes
            scope = settings_digest
            records = None
            if modality == "video" and kwargs:
                from .video import (
                    VideoSamplingSpec,
                    video_metadata_records,
                    video_processor_options,
                )

                try:
                    spec = VideoSamplingSpec.from_kwargs(kwargs)
                except ValueError:
                    # Processors outside the shared video contract read their own options.
                    pass
                else:
                    common = {**video_processor_options(kwargs), **spec.cache_key()}
                    scope = cls._settings_digest(input_processor, common)
                    if spec.video_metadata is not None:
                        try:
                            records = video_metadata_records(spec.video_metadata, len(items))
                        except (TypeError, ValueError):
                            # A processor can ignore metadata that has no record for each clip.
                            records = [None] * len(items)
            conventions = {}
            for i, item in enumerate(items):
                if isinstance(item, VideoData):
                    item = item.frames
                frames = item if modality == "video" and isinstance(item, (list, tuple)) else [item]
                formats = [_DecodedMedia.format(frame) for frame in frames]
                if len(items) > 1:
                    for frame, fmt in zip(frames, formats):
                        # HF infers channels first when the leading image dimension is 1 or 3.
                        if isinstance(frame, Image.Image):
                            leading_dim = frame.height
                        elif isinstance(frame, (np.ndarray, torch.Tensor)) and frame.ndim >= 3:
                            leading_dim = frame.shape[-3]
                        else:
                            leading_dim = None
                        conventions[fmt[0], leading_dim in (1, 3)] = None
                options = [
                    formats[0] if len(set(formats)) == 1 else formats,
                    data.get("vision_normalization") is not None,
                    {k: sizes[i] for k, sizes in geometry.items()},
                ]
                if settings is not None and modality in settings.rescale:
                    scale = settings.rescale[modality]
                    options.append({"do_rescale": scale[i] if isinstance(scale, list) else scale})
                if modality == "video" and getattr(input_processor, "video_pruning_rate", 0):
                    options.append(input_processor.video_pruning_rate)
                if records is not None:
                    record = records[i]
                    # Each clip has its own source clock. NumPy scalars can change its precision.
                    if record is None or any(isinstance(v, np.generic) for v in record.values()):
                        options.append(object())
                    else:
                        options.append(dict(record))
                try:
                    serialized = cls.serialize_item(options)
                except (TypeError, ValueError, OverflowError, RuntimeError):
                    # As for request settings: a value without a canonical
                    # encoding cannot key a shared entry.
                    serialized = b"<unserializable settings>" + os.urandom(32)
                item_scopes[modality, i] = cls._hash_chunks((scope, serialized)).digest()
            if len(conventions) > 1:
                # Processors can select the channel axis from the first frame and
                # convert float tensors differently in a mixed-container batch.
                context = cls.serialize_item((next(iter(conventions)), sorted(conventions)))
                for i in range(len(items)):
                    ref = (modality, i)
                    item_scopes[ref] = cls._hash_chunks((item_scopes[ref], context)).digest()
        return item_scopes

    @classmethod
    def hash_attached_embeddings(
        cls,
        processor: BaseMultimodalInputProcessor,
        item_metadata: MultimodalItemMetadata,
        embeddings: torch.Tensor | Sequence[torch.Tensor],
        attached_items: dict[str, Any],
        multimodal_uuids: dict[str, list[str | None]] | None,
        processor_kwargs: dict[str, Any],
    ) -> MMHashResult:
        """Key attached embeddings by their values, metadata and processing settings.

        item_metadata maps embeddings in prompt order to modality-local entries in
        attached_items and multimodal_uuids. processor and processor_kwargs identify
        the processing configuration.
        """
        from .multimodal import split_multimodal_embedding_items

        if isinstance(embeddings, torch.Tensor):
            embeddings = torch.split(
                cls._to_host(embeddings), item_metadata.output_embedding_lengths
            )
        item_extras = {
            modality: split_multimodal_embedding_items(items)[1]
            for modality, items in attached_items.items()
        }
        items_by_modality: dict[str, list[Any]] = {}
        for (modality, index), embedding in sorted(
            zip(item_metadata.item_refs, embeddings, strict=True), key=lambda item: item[0]
        ):
            extras = item_extras.get(modality, [])
            extra = extras[index] if index < len(extras) else {}
            items_by_modality.setdefault(modality, []).append(
                (embedding, extra) if extra else embedding
            )
        scope = cls._settings_digest(processor, processor_kwargs, b"<attached embeddings>")
        return cls.apply_mm_hashes(
            items_by_modality,
            multimodal_uuids,
            hash_lib=attached_embedding_hasher,
            settings_digest=scope,
        )

    @staticmethod
    def validate_mm_uuids(item_counts: dict[str, int], mm_uuids: dict) -> None:
        """Check caller-supplied UUID counts before attempting cache identity."""
        for modality, uuids in mm_uuids.items():
            if modality not in item_counts:
                continue
            count = item_counts[modality]
            supplied = len(uuids) if isinstance(uuids, list) else 1
            if supplied != count:
                raise ValueError(
                    f"UUID list length ({supplied}) doesn't match "
                    f"data items length ({count}) for modality '{modality}'"
                )

    @classmethod
    def apply_mm_hashes(
        cls,
        mm_data: dict[str, Any],
        mm_uuids: dict[str, list[str | None]] | None = None,
        hash_lib=blake3,
        *,
        settings_digest: bytes | dict[tuple[str, int], bytes] | None = None,
    ) -> MMHashResult:
        """Hash each item in its processing context and retain original event UUIDs.

        Each digest includes the encoded source or typed content and any caller
        UUID. Strings are literal text. A processing scope may be common to all
        items or indexed by (modality, local index) for item-specific processor
        settings.
        """
        mm_hashes: dict[str, list[str]] = {}
        mm_uuids_by_key: dict[str, list[str | None]] = {}
        if mm_uuids:
            cls.validate_mm_uuids(_mm_data_to_counts(mm_data), mm_uuids)

        for modality, items in mm_data.items():
            items = items if isinstance(items, list) else [items]
            modality_uuids = None
            if mm_uuids is not None and modality in mm_uuids:
                modality_uuids = mm_uuids[modality]
                if not isinstance(modality_uuids, list):
                    modality_uuids = [modality_uuids]
            hashes: list[str] = []
            uuids: list[str | None] = []
            for i, item in enumerate(items):
                uuid = modality_uuids[i] if modality_uuids else None
                scope = (
                    settings_digest[modality, i]
                    if isinstance(settings_digest, dict)
                    else settings_digest
                )
                chunks = cls._item_chunks(item, modality, scope, uuid)
                hashes.append(cls._hash_chunks(chunks, hash_lib).hexdigest())
                uuids.append(uuid)  # `None` when the caller didn't supply one

            mm_hashes[modality] = hashes
            mm_uuids_by_key[modality] = uuids

        return MMHashResult(
            hashes=mm_hashes,
            uuids=mm_uuids_by_key if mm_uuids is not None else None,
        )

    @staticmethod
    def hexdigest_to_int32(hex_digest: str) -> list[int]:
        """Convert a 256-bit hexadecimal digest to eight signed big-endian words."""
        if len(hex_digest) != 64:
            raise ValueError(f"Expected 64 character hexadecimal string, got {len(hex_digest)}")
        values = [int(hex_digest[i : i + 8], 16) for i in range(0, 64, 8)]
        return [word - (1 << 32) if word > 0x7FFFFFFF else word for word in values]


serialize_item = MultimodalHasher.serialize_item


@dataclass(frozen=True)
class _DecodedMedia:
    """Private loader result consumed before model preprocessing."""

    value: Any
    source_digest: bytes
    decoder_settings: tuple[str, ...]

    @staticmethod
    def format(value: Any) -> tuple[str, ...]:
        if isinstance(value, Image.Image):
            return ("pil", value.mode, "base" if type(value) is Image.Image else "plugin")
        if isinstance(value, torch.Tensor):
            return ("pt", str(value.dtype), value.device.type)
        if isinstance(value, np.ndarray):
            return ("np", value.dtype.str)
        if isinstance(value, bytes):
            return ("bytes",)
        return ("audio",)

    @classmethod
    def from_bytes(cls, value: Any, source: bytes) -> "_DecodedMedia":
        digest = MultimodalHasher.source_digest(source)
        if isinstance(value, VideoData):
            value.raw_bytes_hash = digest.hex()
            return cls(value, digest, ())
        return cls(value, digest, cls.format(value))


class BaseModalityData:
    """Base class for modality-specific data."""

    def update_hash(self, hasher: ContentHasher) -> None:
        """Update a content hash with this modality payload."""
        raise NotImplementedError(f"{type(self).__name__} must implement update_hash()")


@dataclass
class AudioData(BaseModalityData):
    """Structured audio payload."""

    samples: np.ndarray | torch.Tensor
    sample_rate: int

    def __post_init__(self) -> None:
        if not isinstance(self.samples, (np.ndarray, torch.Tensor)):
            raise TypeError("samples must be a NumPy array or PyTorch tensor")
        if not isinstance(self.sample_rate, int):
            self.sample_rate = int(self.sample_rate)

    def update_hash(self, hasher: ContentHasher) -> None:
        MultimodalHasher._update_chunks(hasher, MultimodalHasher._audio_chunks(self))


@dataclass
class VideoData(BaseModalityData):
    """Data class for video loading results.

    Attributes:
        frames: Video frames as a list of PIL Images, a list of PyTorch
            tensors, or a single 4D numpy array of shape (N, H, W, 3).
        metadata: Dictionary containing video metadata including:
            - total_num_frames: Total number of frames in the video
            - fps: Original frames per second of the video
            - duration: Duration of the video in seconds
            - frames_indices: Source indices of the frames actually delivered
            - video_backend: Decoder used to read the file
        audio: Structured audio payload from the video, when extracted.
        raw_bytes_hash: BLAKE3 hex digest of the source video bytes when
            available. Populated by media loaders that hold the source
            (e.g. `VideoMediaIO`); `None` when the `VideoData` is
            constructed from a frame list directly. When set, it acts as
            the source anchor in `update_hash` — combined with the
            sampling metadata, it uniquely identifies the decoded frame
            content without walking pixels.
        decode_mode: Set by the media loader when the frames did not come
            from an in-order decode (`"fast_seek"`). Such a decode can return
            other pixels for the same source bytes, so `update_hash` adds it
            to the source anchor.
    """

    frames: list[Image.Image] | list[torch.Tensor] | np.ndarray
    metadata: dict[str, Any]
    audio: AudioData | None = None
    raw_bytes_hash: str | None = None
    decode_mode: str | None = None

    def __post_init__(self) -> None:
        if len(self.frames) == 0:
            raise ValueError("frames cannot be empty")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")

    def update_hash(self, hasher: ContentHasher) -> None:
        MultimodalHasher._update_chunks(hasher, MultimodalHasher._video_chunks(self, None))
