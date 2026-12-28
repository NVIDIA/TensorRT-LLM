# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Literal, Protocol, get_args

import numpy as np
import torch
from blake3 import blake3
from PIL import Image

from tensorrt_llm._utils import prefer_pinned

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
    "fps",
    "duration",
    "total_num_frames",
)


class ContentHasher(Protocol):
    """Hash object that accepts bytes."""

    def update(self, data: bytes) -> None:
        """Update the hash with raw bytes."""


# Hashers known to accept any bytes-like buffer in `update`. Payload views are
# passed to these without a copy; other hashers receive `bytes`.
_BUFFER_HASHER_TYPES = (
    blake3,
    type(hashlib.sha256()),
    hashlib.blake2b,
    hashlib.blake2s,
)

_Chunk = bytes | memoryview


def _u8(value: int) -> bytes:
    """Encode an unsigned 8-bit integer."""
    return value.to_bytes(1, "big", signed=False)


def _u32(value: int) -> bytes:
    """Encode an unsigned 32-bit big-endian integer."""
    return value.to_bytes(4, "big", signed=False)


def _u64(value: int) -> bytes:
    """Encode an unsigned 64-bit big-endian integer."""
    return value.to_bytes(8, "big", signed=False)


def _len_prefixed(payload: bytes) -> bytes:
    """Encode a byte payload prefixed with its u64 length."""
    return _u64(len(payload)) + payload


def serialize_item(obj: object) -> bytes:
    """Serialize a supported multimodal hash leaf to bytes.

    The encoding is canonical and self-describing: every value is
    `[1-byte type tag][typed metadata][length-prefixed payload]` with all
    multi-byte integers big-endian. This prevents cache-key hash collisions
    between distinct values that happen to share a raw byte payload (for
    example transposed image dimensions or reshaped arrays).
    """
    parts: list[_Chunk] = []
    _update_serialized_item(parts.append, obj)
    return b"".join(parts)


@lru_cache(maxsize=None)
def _numpy_has_dtype(dtype: torch.dtype) -> bool:
    """Whether ``Tensor.numpy()`` supports ``dtype`` (bfloat16 and float8 do not)."""
    try:
        torch.empty(0, dtype=dtype, device="cpu").numpy()
    except TypeError:
        return False
    return True


def _to_host(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous host copy of ``tensor`` for hashing.

    A CUDA tensor goes through pinned memory: a pageable destination of 32 MiB
    or more is freshly mapped on every copy, so the copy page-faults.
    """
    tensor = tensor.detach()
    if not tensor.is_cuda:
        return tensor.contiguous()
    host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=prefer_pinned())
    host.copy_(tensor)
    return host


def _array_payload(array: np.ndarray) -> _Chunk:
    """Return the raw bytes of a C-contiguous array, as ``array.tobytes()``.

    The flat ``uint8`` view also handles zero-size and datetime arrays, which
    a direct ``memoryview(array).cast("B")`` rejects.
    """
    if array.dtype.hasobject:
        return array.tobytes()
    return memoryview(array.reshape(-1).view(np.uint8))


def _update_serialized_item(
    update: Callable[[_Chunk], None], obj: object, *, video_options: bool = False
) -> None:
    """Stream the bytes of ``serialize_item(obj)`` into ``update`` in order.

    Image and array payloads are passed as buffer views instead of copies.
    The concatenated chunks are identical to :func:`serialize_item`, so this
    changes only hashing cost and temporary memory, not cache identity.
    """
    if video_options and obj is None:
        update(_u8(0x00))
        return

    if video_options and isinstance(obj, torch.device):
        update(_u8(0x06))
        _update_serialized_item(update, str(obj))
        return

    if isinstance(obj, str):
        payload = obj.encode("utf-8")
        update(_u8(0x01))
        update(_u64(len(payload)))
        update(payload)
        return

    if isinstance(obj, bytes):
        update(_u8(0x02))
        update(_u64(len(obj)))
        update(obj)
        return

    # bool must be checked before int: bool is a subclass of int.
    if isinstance(obj, bool):
        update(_u8(0x05))
        update(_u8(1 if obj else 0))
        return

    if isinstance(obj, int):
        nbytes = (obj.bit_length() + 8) // 8  # +1 sign bit, then ceil-divide.
        update(_u8(0x03))
        update(_u8(nbytes))
        update(obj.to_bytes(nbytes, "big", signed=True))
        return

    if isinstance(obj, float):
        update(_u8(0x04))
        update(struct.pack(">d", obj))
        return

    if isinstance(obj, Image.Image):
        width, height = obj.size
        rgba = np.ascontiguousarray(np.asarray(obj.convert("RGBA")))
        update(_u8(0x10))
        update(_len_prefixed(obj.mode.encode("utf-8")))
        update(_u32(width))
        update(_u32(height))
        update(_u64(rgba.nbytes))
        update(_array_payload(rgba))
        return

    if isinstance(obj, torch.Tensor) and not _numpy_has_dtype(obj.dtype):
        # NumPy has no such dtype (bfloat16, float8): key the torch dtype name,
        # the shape and the raw bytes instead.
        tensor = _to_host(obj)
        raw = tensor.reshape(-1).view(torch.uint8).numpy()
        update(_u8(0x12))
        update(_len_prefixed(str(tensor.dtype).encode("utf-8")))
        update(_u8(tensor.dim()))
        for dim in tensor.shape:
            update(_u64(dim))
        update(_u64(raw.nbytes))
        update(_array_payload(raw))
        return

    if isinstance(obj, (torch.Tensor, np.ndarray)):
        # The container (torch.Tensor vs np.ndarray) is not part of the content
        # identity -- only dtype, shape, and raw bytes are. Normalize both to a
        # contiguous NumPy array so identical content hashes identically.
        if isinstance(obj, torch.Tensor):
            obj = _to_host(obj).numpy()
        array = np.ascontiguousarray(obj)
        update(_u8(0x11))
        update(_len_prefixed(array.dtype.str.encode("utf-8")))
        update(_u8(array.ndim))
        for dim in array.shape:
            update(_u64(dim))
        update(_u64(array.nbytes))
        update(_array_payload(array))
        return

    if isinstance(obj, (tuple, list)):
        # Ordered sequence; the container (tuple vs list) is not part of the
        # content identity.
        update(_u8(0x20))
        update(_u64(len(obj)))
        for item in obj:
            _update_serialized_item(update, item, video_options=video_options)
        return

    if isinstance(obj, Mapping if video_options else dict):
        update(_u8(0x22))
        update(_u64(len(obj)))
        for key in sorted(obj):
            _update_serialized_item(update, key, video_options=video_options)
            _update_serialized_item(update, obj[key], video_options=video_options)
        return

    if isinstance(obj, np.generic):
        # numpy scalar (e.g. np.int64 / np.float32 / np.bool_): normalize to the
        # equivalent Python scalar and recurse, so numpy-typed values hash
        # identically to their Python counterparts. In numpy 2.x these are not
        # subclasses of Python int/float/bool, so they bypass the checks above.
        _update_serialized_item(update, obj.item(), video_options=video_options)
        return

    raise ValueError(f"Unsupported object type: {type(obj)}")


def _hash_serialized_item(hasher: ContentHasher, obj: object) -> None:
    """Hash ``serialize_item(obj)`` into ``hasher`` without building it.

    Hashers known to accept buffers get payload views directly. Any other
    hasher gets ``bytes``, as the ``ContentHasher`` protocol promises.
    """
    if isinstance(hasher, _BUFFER_HASHER_TYPES):
        update = hasher.update
    else:

        def update(chunk: _Chunk) -> None:
            hasher.update(chunk if type(chunk) is bytes else memoryview(chunk).tobytes())

    _update_serialized_item(update, obj)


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
        hasher.update(b"<audio>")
        _hash_serialized_item(hasher, (self.samples, self.sample_rate))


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
        hasher.update(b"<video>")
        # Use the indices actually delivered and the source clock. A missing
        # or null field uses the same fallback in the processor.
        meta = {
            k: self.metadata[k]
            for k in _VIDEO_HASH_METADATA_FIELDS
            if self.metadata.get(k) is not None
        }
        _hash_serialized_item(hasher, meta)
        if self.raw_bytes_hash is not None:
            # Source anchor: metadata + source digest is equivalent to
            # hashing decoded frames, since cv2 decoding is deterministic
            # given source bytes and sampling is captured in `meta`.
            hasher.update(b"<raw_bytes>")
            hasher.update(self.raw_bytes_hash.encode("utf-8"))
            if self.decode_mode is not None:
                # A seek can return other pixels than the in-order decode of this source.
                hasher.update(b"<decode_mode>")
                _hash_serialized_item(hasher, self.decode_mode)
        else:
            # No source anchor available (frame list constructed directly).
            for frame in self.frames:
                hasher.update(b"<frame>")
                _hash_serialized_item(hasher, frame)
        if self.audio is not None:
            self.audio.update_hash(hasher)
