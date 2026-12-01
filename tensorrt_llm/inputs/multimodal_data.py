# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple, Protocol, get_args

import numpy as np
import torch
import transformers
from blake3 import blake3
from PIL import Image

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.version import __version__

# Canonical media names for input metadata and I/O validation.
MediaModality = Literal["image", "video", "audio"]
MEDIA_MODALITIES: tuple[MediaModality, ...] = get_args(MediaModality)

# Video metadata fields that participate in the cache-key hash. These describe
# how frames were sampled and therefore change the model-visible content.
_VIDEO_HASH_METADATA_FIELDS = (
    "frames_indices",
    "frame_indices",
    "fps",
    "duration",
    "total_num_frames",
)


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


class MultimodalHasher:
    """Build content hashes for multimodal requests and attached embeddings."""

    _HASH_SCHEME_TAG = b"trtllm.mm.hash.v1"
    _PARALLEL_HASH_BYTES = 16 * 1024 * 1024
    # Hashers known to accept any bytes-like buffer in `update`. Payload views are
    # passed to these without a copy; other hashers receive `bytes`.
    _BUFFER_HASHER_TYPES = (
        blake3,
        type(hashlib.sha256()),
        hashlib.blake2b,
        hashlib.blake2s,
    )

    @classmethod
    def _hash_chunks(cls, chunks: Iterable[_Chunk | BaseModalityData], hash_lib=blake3):
        """Choose a per-item pool using the total serialized size, including streamed frames."""
        if hash_lib is not blake3:
            hasher = hash_lib()
            cls._update_chunks(hasher, chunks)
            return hasher

        prefix: list[_Chunk | bytearray] = []
        size = 0
        hasher = None

        def start(threads):
            # A private pool avoids inheriting BLAKE3's global AUTO pool across fork.
            digest = blake3(max_threads=threads)
            for part in prefix:
                digest.update(part)
            prefix.clear()
            return digest

        def update(chunk, *, borrowed=False):
            nonlocal size, hasher
            if hasher is None:
                nbytes = memoryview(chunk).nbytes if borrowed else len(chunk)
                size += nbytes
                if size < cls._PARALLEL_HASH_BYTES:
                    # Pack runs of small scalar and framing chunks into one allocation.
                    # Keep larger payload views, except when an extension may reuse its buffer.
                    if nbytes <= 64:
                        tail = prefix[-1] if prefix else None
                        if not isinstance(tail, bytearray):
                            tail = bytearray()
                            prefix.append(tail)
                        tail.extend(chunk)
                    elif borrowed and type(chunk) is not bytes:
                        prefix.append(memoryview(chunk).tobytes())
                    else:
                        prefix.append(chunk)
                    return
                hasher = start(4)
            hasher.update(chunk)

        extension_sink = SimpleNamespace(update=lambda part: update(part, borrowed=True))
        cls._update_chunks(extension_sink, chunks, update=update)
        return hasher if hasher is not None else start(1)

    @classmethod
    def _update_chunks(
        cls,
        hasher: ContentHasher,
        chunks: Iterable[_Chunk | BaseModalityData],
        *,
        update: Callable[[_Chunk], None] | None = None,
    ) -> None:
        if update is None:
            if isinstance(hasher, cls._BUFFER_HASHER_TYPES):
                update = hasher.update
            else:

                def update(chunk):
                    hasher.update(chunk if type(chunk) is bytes else memoryview(chunk).tobytes())

        for chunk in chunks:
            if isinstance(chunk, BaseModalityData):
                chunk.update_hash(hasher)
            else:
                update(chunk)

    @classmethod
    def source_digest(cls, source: bytes) -> bytes:
        return cls._hash_chunks((source,)).digest()

    @classmethod
    def _settings_digest(cls, processor, processor_kwargs, prefix: bytes = b"") -> bytes:
        return cls._hash_chunks(
            (prefix, cls.processor_fingerprint(processor), cls.serialize_item(processor_kwargs))
        ).digest()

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
            {k: video.metadata[k] for k in _VIDEO_HASH_METADATA_FIELDS if k in video.metadata}
        )
        if source_hash is None:
            for frame in video.frames:
                yield b"<frame>"
                yield from cls._iter_serialized_item(frame)
        else:
            yield b"<raw_bytes>"
            yield source_hash.encode("utf-8")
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
            if isinstance(item, (str, Path)):
                from .multimodal import _encoded_media_bytes

                item = _encoded_media_bytes(item, modality)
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

    @staticmethod
    def _array_payload(array: np.ndarray) -> _Chunk:
        """Return the raw bytes of a C-contiguous array, as ``array.tobytes()``.

        The flat ``uint8`` view also handles zero-size and datetime arrays, which
        a direct ``memoryview(array).cast("B")`` rejects.
        """
        if array.dtype.hasobject:
            return array.tobytes()
        return memoryview(array.reshape(-1).view(np.uint8))

    @classmethod
    def _iter_serialized_item(cls, obj: object) -> Iterator[_Chunk]:
        """Yield a typed, length-delimited encoding with views of contiguous payloads."""
        if obj is None:
            yield cls._u8(0x00)
            return

        if isinstance(obj, str):
            payload = obj.encode("utf-8")
            yield cls._u8(0x01)
            yield cls._u64(len(payload))
            yield payload
            return

        if isinstance(obj, bytes):
            yield cls._u8(0x02)
            yield cls._u64(len(obj))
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
            rgba = obj.mode in ("RGBA", "L", "LA", "1", "P", "PA") or (
                obj.mode == "RGB" and "transparency" in obj.info
            )
            pixels = np.ascontiguousarray(np.asarray(obj.convert("RGBA") if rgba else obj))
            yield cls._u8(0x10 if rgba else 0x13)
            yield cls._len_prefixed(obj.mode.encode("utf-8"))
            yield cls._u32(width)
            yield cls._u32(height)
            yield cls._u64(pixels.nbytes)
            yield cls._array_payload(pixels)
            return

        if isinstance(obj, torch.Tensor) and not cls._numpy_has_dtype(obj.dtype):
            # NumPy has no such dtype (bfloat16, float8): key the torch dtype name,
            # the shape and the raw bytes instead.
            tensor = cls._to_host(obj)
            raw = tensor.reshape(-1).view(torch.uint8).numpy()
            yield cls._u8(0x12)
            yield cls._len_prefixed(str(tensor.dtype).encode("utf-8"))
            yield cls._u8(tensor.dim())
            for dim in tensor.shape:
                yield cls._u64(dim)
            yield cls._u64(raw.nbytes)
            yield cls._array_payload(raw)
            return

        if isinstance(obj, (torch.Tensor, np.ndarray)):
            # The container (torch.Tensor vs np.ndarray) is not part of the content
            # identity -- only dtype, shape, and raw bytes are. Normalize both to a
            # contiguous NumPy array so identical content hashes identically.
            if isinstance(obj, torch.Tensor):
                obj = cls._to_host(obj).numpy()
            array = np.asarray(obj, order="C")
            yield cls._u8(0x11)
            yield cls._len_prefixed(array.dtype.str.encode("utf-8"))
            yield cls._u8(array.ndim)
            for dim in array.shape:
                yield cls._u64(dim)
            yield cls._u64(array.nbytes)
            yield cls._array_payload(array)
            return

        if isinstance(obj, (tuple, list)):
            # Ordered sequence; the container (tuple vs list) is not part of the
            # content identity.
            yield cls._u8(0x20)
            yield cls._u64(len(obj))
            for item in obj:
                yield from cls._iter_serialized_item(item)
            return

        if isinstance(obj, dict):
            yield cls._u8(0x22)
            yield cls._u64(len(obj))
            for key in sorted(obj):
                yield from cls._iter_serialized_item(key)
                yield from cls._iter_serialized_item(obj[key])
            return

        if isinstance(obj, np.generic):
            # numpy scalar (e.g. np.int64 / np.float32 / np.bool_): normalize to the
            # equivalent Python scalar and recurse, so numpy-typed values hash
            # identically to their Python counterparts. In numpy 2.x these are not
            # subclasses of Python int/float/bool, so they bypass the checks above.
            yield from cls._iter_serialized_item(obj.item())
            return

        raise ValueError(f"Unsupported object type: {type(obj)}")

    @classmethod
    def processor_fingerprint(cls, processor) -> bytes:
        """Identify the checkpoint, processor configuration and processing implementation."""
        cached = getattr(processor, "_processor_fingerprint", None)
        if isinstance(cached, bytes):
            return cached
        config = getattr(processor, "config", None)
        model_path = (
            getattr(processor, "_model_path", None) or getattr(config, "_name_or_path", "") or ""
        )
        hf_processor = getattr(processor, "processor", None)
        media_preferences = getattr(processor, "get_preferred_media_io_kwargs", None)
        settings = (
            media_preferences() if media_preferences else {},
            str(model_path),
            getattr(config, "_commit_hash", None) or "",
            type(processor).__module__,
            type(processor).__qualname__,
            type(hf_processor).__module__,
            type(hf_processor).__qualname__,
            transformers.__version__,
            __version__,
            bool(getattr(processor, "_use_fast", True)),
            bool(getattr(processor, "_vision_gpu_normalize", False)),
        )
        parts = [cls.serialize_item(settings)]
        if model_path:
            directory = Path(model_path)
            for name in (
                "config.json",
                "processor_config.json",
                "preprocessor_config.json",
                "video_preprocessor_config.json",
                "feature_extractor_config.json",
            ):
                config_file = directory / name
                if config_file.is_file():
                    parts.extend(cls._iter_serialized_item((name, config_file.read_bytes())))
        digest = cls._hash_chunks(parts).digest()
        processor._processor_fingerprint = digest
        return digest

    @staticmethod
    def _first_format(formats):
        first = formats[0][0] if formats else "raw"
        # Some vision processors infer request-wide rescaling from the input representation.
        return first if first in ("pt", "bytes") else "raw"

    @classmethod
    def item_scopes(cls, input_processor, inputs, processed, refs, *, independent_images=False):
        settings_digest = cls._settings_digest(
            input_processor, inputs.get("mm_processor_kwargs") or {}
        )
        # Vision processors can infer rescaling for the whole call from
        # the first image or video frame. Keep those input-format facts
        # separate from the source content, including for caller UUIDs.
        formats = {}
        first_formats = []
        for modality in ("image", "video"):
            items = inputs["multi_modal_data"].get(modality)
            if items is None:
                items = []
            items = items if isinstance(items, list) else [items]
            item_formats = []
            for item in items:
                if isinstance(item, VideoData):
                    item = item.frames
                frames = item if modality == "video" and isinstance(item, (list, tuple)) else [item]
                item_formats.append([_DecodedMedia.format(frame) for frame in frames])
            formats[modality] = item_formats
            first_formats.append(cls._first_format(item_formats[0] if item_formats else ()))
        item_scopes = dict.fromkeys(refs, settings_digest)
        for modality, item_formats in formats.items():
            data = processed.get(modality)
            data = data if isinstance(data, dict) else {}
            # Geometry belongs to the processed item: a dynamic tiler can
            # choose a different target size for the same source image.
            geometry = {}
            for name in ("image_sizes", f"{modality}_grid_thw", "video_size"):
                sizes = data.get(name)
                if sizes is not None and len(sizes) == len(item_formats):
                    geometry[name] = sizes
            # Processors can select a different conversion path when a
            # batch contains several supported input formats.
            distinct_formats = sorted({f for frames in item_formats for f in frames})
            independent = modality == "image" and independent_images
            for i, frames in enumerate(item_formats):
                item_format = frames[0] if len(set(frames)) == 1 else frames
                options = [
                    item_format,
                    [cls._first_format(frames), first_formats[1]] if independent else first_formats,
                    data.get("vision_normalization") is not None,
                    {k: sizes[i] for k, sizes in geometry.items()},
                ]
                if not independent and len(distinct_formats) > 1:
                    options.append(distinct_formats)
                if modality == "video" and getattr(input_processor, "video_pruning_rate", 0):
                    options.append(input_processor.video_pruning_rate)
                item_scopes[modality, i] = cls._hash_chunks(
                    (settings_digest, cls.serialize_item(options))
                ).digest()
        return item_scopes

    @classmethod
    def hash_attached_embeddings(
        cls,
        processor,
        item_metadata,
        embeddings,
        attached_items,
        multimodal_uuids,
        processor_kwargs,
    ):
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
        return cls.apply_mm_hashes(items_by_modality, multimodal_uuids, settings_digest=scope)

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
        UUID. A processing scope may be common to all items or indexed by
        (modality, local index) for item-specific processor settings.
        """
        mm_hashes: dict[str, list[str]] = {}
        mm_uuids_by_key: dict[str, list[str | None]] = {}

        for modality, items in mm_data.items():
            items = items if isinstance(items, list) else [items]
            modality_uuids = None
            if mm_uuids is not None and modality in mm_uuids:
                modality_uuids = mm_uuids[modality]
                if not isinstance(modality_uuids, list):
                    modality_uuids = [modality_uuids]
                if len(modality_uuids) != len(items):
                    raise ValueError(
                        f"UUID list length ({len(modality_uuids)}) doesn't match "
                        f"data items length ({len(items)}) for modality '{modality}'"
                    )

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
        return cls(value, MultimodalHasher.source_digest(source), cls.format(value))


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
            - frames_indices: List of indices of the sampled frames
        audio: Structured audio payload from the video, when extracted.
        raw_bytes_hash: BLAKE3 hex digest of the source video bytes when
            available. Populated by media loaders that hold the source
            (e.g. `VideoMediaIO`); `None` when the `VideoData` is
            constructed from a frame list directly. Request preprocessing uses
            this digest only for private loader results. For videos supplied
            by the caller, it hashes the current frames.
    """

    frames: list[Image.Image] | list[torch.Tensor] | np.ndarray
    metadata: dict[str, Any]
    audio: AudioData | None = None
    raw_bytes_hash: str | None = None

    def __post_init__(self) -> None:
        if len(self.frames) == 0:
            raise ValueError("frames cannot be empty")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a dictionary")

    def update_hash(self, hasher: ContentHasher) -> None:
        MultimodalHasher._update_chunks(hasher, MultimodalHasher._video_chunks(self, None))
