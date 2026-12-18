# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import binascii
# The decoder walks pickle opcodes; nothing is unpickled.
import pickletools  # nosec B403
import struct
import sys
import threading
import weakref
import zipfile
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import (Any, Callable, Collection, Coroutine, Dict, Iterable, List,
                    NamedTuple, NoReturn, Optional, Tuple, TypedDict, Union)
from urllib.parse import urlparse

import numpy as np
import soundfile
import torch
from jinja2.exceptions import TemplateError
from PIL import Image
from torchvision.transforms import ToTensor
from transformers import AutoProcessor, PreTrainedTokenizerBase, ProcessorMixin
from transformers.utils import logging
from transformers.utils.chat_template_utils import render_jinja_template

from tensorrt_llm.inputs.chat_template_guard import \
    validate_chat_template_kwargs
from tensorrt_llm.inputs.content_format import (ContentFormat,
                                                detect_content_format)
from tensorrt_llm.inputs.data import prompt_inputs
from tensorrt_llm.inputs.media_io import (MEDIA_IO_REGISTRY, BaseMediaIO,
                                          VideoFrameSelector, VideoMediaIO,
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
from tensorrt_llm.inputs.registry import (INPUT_PROCESSOR_REGISTRY,
                                          MULTIMODAL_PLACEHOLDER_REGISTRY,
                                          BaseMultimodalInputProcessor,
                                          MultimodalPlaceholderPlacement)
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


# A ``torch.save`` pickle of one tensor is a single call
# ``_rebuild_tensor_v2(storage, offset, size, stride, requires_grad,
# OrderedDict())`` whose storage is a persistent id. Client payloads are never
# unpickled or passed to ``torch.load``: the pickle's stack is replayed
# symbolically, only that shape is accepted, and the tensor is built from the
# replayed fields over the storage record that ``zipfile`` read.
_TENSOR_REBUILD = "torch._utils _rebuild_tensor_v2"
_TENSOR_HOOKS = "collections OrderedDict"
_TENSOR_STORAGE_DTYPES = {
    "torch FloatStorage": torch.float32,
    "torch BFloat16Storage": torch.bfloat16,
    "torch HalfStorage": torch.float16,
}
_TENSOR_PICKLE_OPS = frozenset({
    "PROTO", "FRAME", "GLOBAL", "STACK_GLOBAL", "BINPUT", "LONG_BINPUT",
    "MEMOIZE", "MARK", "BINUNICODE", "SHORT_BINUNICODE", "BININT", "BININT1",
    "BININT2", "LONG1", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE",
    "NEWFALSE", "NEWTRUE", "BINPERSID", "REDUCE", "STOP"
})
# A single tensor's pickle, the largest metadata record, is about 160 bytes.
_TENSOR_METADATA_RECORD_MAX_BYTES = 4096
# torch.save writes seven records for one tensor, about 600 bytes of central
# directory; zipfile parses all of it up front.
_TENSOR_ARCHIVE_MAX_DIRECTORY_BYTES = 4096
_ZIP_EOCD = struct.Struct("<4s4x2H2IH")
_ZIP64_EOCD = struct.Struct("<4s36xQQ")
_ZIP64_LOCATOR = struct.Struct("<4s4xQ4x")
_BASE64_WHITESPACE = str.maketrans("", "", " \t\r\n")
# Base64 is decoded in slices of this many characters (a multiple of 4): each
# call holds the GIL, so slices bound the event-loop stall of a worker thread.
_BASE64_SLICE_CHARS = 1 << 18
_TENSOR_ARCHIVE_RECORDS = frozenset({
    "data.pkl", "byteorder", "version", ".format_version", ".storage_alignment",
    ".data/version", ".data/serialization_id"
})


# Dataclasses, unlike named tuples, never compare equal to a tuple the
# pickle builds itself.
@dataclass(frozen=True)
class _PickleGlobal:
    name: str


@dataclass(frozen=True)
class _PickleCall:
    func: object
    args: tuple


@dataclass(frozen=True)
class _PicklePersistentId:
    pid: object


class _TensorSpec(NamedTuple):
    """The ``_rebuild_tensor_v2`` fields of a checked tensor pickle."""
    key: str
    dtype: torch.dtype
    storage_numel: int
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


_PICKLE_MARK = object()


def _replay_tensor_pickle(pickled: bytes) -> object:
    """Replay the pickle's stack without calling anything; return its result."""
    try:
        ops = list(pickletools.genops(pickled))
    except ValueError as e:
        raise ValueError(f"Tensor payload pickle is malformed: {e}") from e
    # genops stops at STOP, which must end the record.
    if (not ops or ops[0][0].name != "PROTO" or ops[-1][2] + 1 != len(pickled)):
        raise ValueError("Tensor payload pickle is malformed.")
    stack: list[object] = []
    frame_end = 0
    # Each opcode, arguments included, ends where the next one starts.
    ends = [pos for _, _, pos in ops[1:]] + [ops[-1][2] + 1]
    try:
        for (opcode, arg, pos), end in zip(ops, ends):
            name = opcode.name
            if name not in _TENSOR_PICKLE_OPS:
                raise ValueError(
                    f"Tensor payload uses unsupported pickle opcode {name}; "
                    "torch.save one tensor on its own, not in a dict, list "
                    "or other object.")
            if name == "STOP":
                break
            # torch.save starts the pickle with one PROTO of 2 to 5.
            if name == "PROTO" and (pos or not 2 <= arg <= 5):
                raise ValueError("Tensor payload pickle is malformed.")
            # No opcode crosses a frame's end.
            if pos < frame_end < end:
                raise ValueError("Tensor payload pickle is malformed.")
            if name == "FRAME":
                # A frame starts after the previous one and ends within the
                # pickle; a FRAME opcode is 9 bytes.
                if pos < frame_end or pos + 9 + arg > len(pickled):
                    raise ValueError("Tensor payload pickle is malformed.")
                frame_end = pos + 9 + arg
            if name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
                # The unpickler memoizes the value on top, above any mark.
                if not stack or stack[-1] is _PICKLE_MARK:
                    raise ValueError("Tensor payload pickle is malformed.")
                continue
            if name in ("PROTO", "FRAME"):
                continue
            if name == "MARK":
                stack.append(_PICKLE_MARK)
            elif name in ("GLOBAL", "STACK_GLOBAL"):
                if name == "STACK_GLOBAL":
                    qualname, module = stack.pop(), stack.pop()
                    if not (isinstance(module, str)
                            and isinstance(qualname, str)):
                        raise ValueError("Tensor payload pickle is malformed.")
                    arg = f"{module} {qualname}"
                # genops decodes backslash escapes that the unpickler keeps.
                elif pickled[pos + 1:end] != (arg.replace(" ", "\n", 1) +
                                              "\n").encode():
                    raise ValueError("Tensor payload pickle is malformed.")
                if (arg not in (_TENSOR_REBUILD, _TENSOR_HOOKS)
                        and arg not in _TENSOR_STORAGE_DTYPES):
                    raise ValueError(
                        f"Tensor payload references {arg!r}; only one "
                        "float16, bfloat16 or float32 tensor is accepted "
                        "(unsupported dtype or type).")
                stack.append(_PickleGlobal(arg))
            elif name == "NEWFALSE" or name == "NEWTRUE":
                stack.append(name == "NEWTRUE")
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3", "TUPLE"):
                start = (len(stack) -
                         int(name[-1]) if name != "TUPLE" else len(stack) -
                         stack[::-1].index(_PICKLE_MARK))
                items = tuple(stack[start:])
                if start < 0 or _PICKLE_MARK in items:
                    raise ValueError("Tensor payload pickle is malformed.")
                del stack[start - (name == "TUPLE"):]
                stack.append(items)
            elif name == "BINPERSID":
                stack.append(_PicklePersistentId(stack.pop()))
            elif name == "REDUCE":
                args = stack.pop()
                if not isinstance(args, tuple):
                    raise ValueError("Tensor payload pickle is malformed.")
                stack.append(_PickleCall(stack.pop(), args))
            elif arg is not None:
                stack.append(arg)
    except (IndexError, ValueError) as e:
        if isinstance(e, ValueError) and str(e).startswith("Tensor payload"):
            raise
        raise ValueError("Tensor payload pickle is malformed.") from e
    if len(stack) != 1:
        raise ValueError(
            "Tensor payload pickle must rebuild exactly one tensor.")
    return stack[0]


def _is_int_tuple(value: object) -> bool:
    return isinstance(value, tuple) and all(
        type(v) is int and v >= 0 for v in value)


def _check_tensor_pickle(pickled: bytes, max_bytes: int) -> _TensorSpec:
    """Check that a pickle rebuilds one bounded tensor and return its fields."""
    if len(pickled) > _TENSOR_METADATA_RECORD_MAX_BYTES:
        raise ValueError(
            f"Tensor payload pickle is {len(pickled)} bytes; one tensor needs "
            f"far less than {_TENSOR_METADATA_RECORD_MAX_BYTES}.")
    root = _replay_tensor_pickle(pickled)
    malformed = ValueError(
        "Tensor payload pickle must rebuild exactly one tensor.")
    if not (isinstance(root, _PickleCall) and root.func
            == _PickleGlobal(_TENSOR_REBUILD) and len(root.args) == 6):
        raise malformed
    storage, offset, size, stride, requires_grad, hooks = root.args
    if hooks != _PickleCall(_PickleGlobal(_TENSOR_HOOKS), ()):
        raise malformed
    pid = storage.pid if isinstance(storage, _PicklePersistentId) else None
    if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"
            and isinstance(pid[1], _PickleGlobal) and isinstance(pid[2], str)
            and isinstance(pid[3], str) and type(pid[4]) is int):
        raise malformed
    dtype = _TENSOR_STORAGE_DTYPES.get(pid[1].name)
    if dtype is None:
        raise malformed
    element_size = dtype.itemsize
    if not (type(offset) is int and offset >= 0 and _is_int_tuple(size)
            and _is_int_tuple(stride) and len(size) == len(stride)
            and isinstance(requires_grad, bool) and pid[4] >= 0):
        raise malformed
    # A zero-sized dim or a size-1 dim leaves other values out of the extent
    # check below; bound them so as_strided never sees an overflowing value.
    if max((offset, *size, *stride)) > max_bytes:
        raise ValueError(
            f"Tensor payload size, stride or offset exceeds {max_bytes}.")
    storage_bytes = pid[4] * element_size
    logical_bytes = element_size
    nonzero_size_product = 1
    for dim in size:
        logical_bytes *= dim
        nonzero_size_product *= max(dim, 1)
    if max(logical_bytes, storage_bytes) > max_bytes:
        raise ValueError(
            f"Tensor payload describes {max(logical_bytes, storage_bytes)} "
            f"bytes, over the {max_bytes}-byte limit.")
    # torch multiplies the sizes in order, so a zero-sized dim does not stop
    # the others' product from overflowing.
    if nonzero_size_product > max_bytes:
        raise ValueError(f"Tensor payload nonzero sizes multiply to "
                         f"{nonzero_size_product}, over {max_bytes}.")
    # A view repeating its storage (expand, overlapping strides) would let a
    # small archive decode to a large tensor.
    if logical_bytes > storage_bytes:
        raise ValueError("Tensor payload view repeats storage elements; save a "
                         "contiguous tensor.")
    if logical_bytes and offset + sum(
        (d - 1) * s for d, s in zip(size, stride)) >= pid[4]:
        raise ValueError("Tensor payload view reaches past its storage.")
    if logical_bytes:
        # Sorted by stride, each dim must step past every element the smaller
        # strides reach, so no two indices share a storage element. This also
        # refuses rare as_strided layouts that interleave without repeating.
        reach = 0
        for step, dim in sorted((s, d) for d, s in zip(size, stride) if d > 1):
            if step <= reach:
                raise ValueError("Tensor payload view interleaves or repeats "
                                 "storage elements; save a contiguous tensor.")
            reach += (dim - 1) * step
    return _TensorSpec(pid[2], dtype, pid[4], offset, size, stride)


def _check_central_directory_size(content: bytes) -> None:
    """Bound the central directory zipfile will parse, as torch.save writes it.

    torch.save ends the archive with a comment-free end-of-central-directory
    record, preceded by a zip64 one. Like zipfile, the directory size is taken
    from the zip64 record when its locator is present (large archives store a
    placeholder in the plain record).
    """
    tail = content[-_ZIP_EOCD.size:]
    if len(tail) < _ZIP_EOCD.size:
        raise ValueError("Tensor payload must be a torch.save zip archive.")
    signature, _, _, size, _, comment = _ZIP_EOCD.unpack(tail)
    if signature != b"PK\x05\x06" or comment:
        raise ValueError("Tensor payload must end with a torch.save zip "
                         "directory record and no comment.")
    locator = len(content) - _ZIP_EOCD.size - _ZIP64_LOCATOR.size
    if locator >= 0 and content[locator:locator + 4] == b"PK\x06\x07":
        # zipfile reads the zip64 record where the locator points (newer
        # versions) or right before the locator (older ones); torch.save
        # writes it right before, so require both to be the same record.
        if (_ZIP64_LOCATOR.unpack_from(content, locator)[1]
                != locator - _ZIP64_EOCD.size):
            raise ValueError("Tensor payload zip64 directory record must "
                             "directly precede its locator.")
        signature, size, _ = _ZIP64_EOCD.unpack_from(content,
                                                     locator - _ZIP64_EOCD.size)
        if signature != b"PK\x06\x06":
            raise ValueError("Tensor payload zip64 directory record is "
                             "malformed.")
    if size > _TENSOR_ARCHIVE_MAX_DIRECTORY_BYTES:
        raise ValueError(f"Tensor payload archive's central directory is over "
                         f"{_TENSOR_ARCHIVE_MAX_DIRECTORY_BYTES} bytes.")


def _read_tensor_archive(content: bytes,
                         max_bytes: int) -> tuple[_TensorSpec, torch.Tensor]:
    """Check a ``torch.save`` archive of one tensor and read its storage.

    Only the zip format with the records ``torch.save`` writes for one tensor,
    all uncompressed and little-endian, is accepted, and the pickle may only
    rebuild one float16, bfloat16 or float32 tensor.

    Returns:
        The tensor's fields and its storage record's bytes as a uint8 tensor.
    """
    _check_central_directory_size(content)
    members: list[zipfile.ZipInfo] = []
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            members = archive.infolist()
            # zipfile renames a member by a Unicode path field or at a NUL;
            # torch.load uses the stored name.
            if any(m.filename != m.orig_filename for m in members):
                raise ValueError(
                    "Tensor payload record names must be stored as is.")
            names = [m.filename for m in members]
            prefix = names[0].split("/", 1)[0] + "/" if names else ""
            records = [n[len(prefix):] for n in names if n.startswith(prefix)]
            data = [r for r in records if r.startswith("data/")]
            if (len(records) != len(names) or len(set(names)) != len(names)
                    or "data.pkl" not in records or len(data) > 1
                    or any(r not in _TENSOR_ARCHIVE_RECORDS
                           for r in records if not r.startswith("data/"))):
                raise ValueError(
                    "Tensor payload archive must hold only the records "
                    "torch.save writes for one tensor.")
            total = 0
            for member in members:
                # zipfile reads compress_size bytes even for a stored member,
                # so the two sizes must agree for file_size to bound reads.
                if (member.compress_type != zipfile.ZIP_STORED
                        or member.compress_size != member.file_size
                        or member.flag_bits & 0x1):
                    raise ValueError("Tensor payload members must be stored "
                                     "uncompressed and unencrypted.")
                # A zip64 offset past the archive would overflow the seek.
                if not 0 <= member.header_offset <= len(content) - 30:
                    raise ValueError(
                        "Tensor payload record lies outside the archive.")
                total += member.file_size
            if total > max_bytes:
                raise ValueError(
                    f"Tensor payload expands to {total} bytes, over the "
                    f"{max_bytes}-byte limit.")
            # Metadata records are sized before they are read, and all are
            # read so that zipfile checks their CRCs.
            sized = [(m.filename[len(prefix):], m) for m in members
                     if not m.filename[len(prefix):].startswith("data/")]
            for record, member in sized:
                if record == "byteorder" and member.file_size != len(b"little"):
                    raise ValueError("Tensor payload must be little-endian.")
                if member.file_size > _TENSOR_METADATA_RECORD_MAX_BYTES:
                    raise ValueError(
                        f"Tensor payload record {record} is {member.file_size} "
                        f"bytes; one tensor needs far less than "
                        f"{_TENSOR_METADATA_RECORD_MAX_BYTES}.")
            metadata = {r: archive.read(m) for r, m in sized}
            if metadata.get("byteorder", b"little") != b"little":
                raise ValueError("Tensor payload must be little-endian.")
            spec = _check_tensor_pickle(metadata["data.pkl"], max_bytes)
            storage_bytes = spec.storage_numel * spec.dtype.itemsize
            # The archive must hold the storage bytes before they are
            # allocated; the declared sizes alone are the client's to choose.
            if (data != [f"data/{spec.key}"] or
                    archive.getinfo(prefix + data[0]).file_size != storage_bytes
                    or storage_bytes > len(content)):
                raise ValueError(
                    "Tensor payload storage record does not match its tensor.")
            # Copy in chunks into the tensor's buffer, so no second full copy
            # exists; zipfile checks the record's CRC once all of it is read.
            # The buffer is not zero-filled, since every byte is overwritten.
            storage = torch.empty(storage_bytes,
                                  dtype=torch.uint8,
                                  device="cpu")
            view, filled = memoryview(storage.numpy()), 0
            with archive.open(prefix + data[0]) as record:
                while chunk := record.read(1 << 20):
                    view[filled:filled + len(chunk)] = chunk
                    filled += len(chunk)
            if filled != storage_bytes:
                raise ValueError("Tensor payload storage record is truncated.")
    except (zipfile.BadZipFile, zipfile.LargeZipFile, EOFError, OSError,
            NotImplementedError, KeyError, struct.error) as e:
        # zipfile raises these on malformed archives.
        if (str(e).startswith("Bad CRC-32")
                and all(m.CRC == 0 for m in members)):
            raise ValueError(
                "Tensor payload records carry no CRC-32; save with "
                "torch.serialization.set_crc32_options(True).") from e
        raise ValueError(
            f"Tensor payload must be a torch.save zip archive: {e}") from e
    return spec, storage


def _b64decode_strict(text: str, strip_whitespace: bool = False) -> bytes:
    """Decode standard base64, rejecting characters outside its alphabet.

    The text is decoded a slice at a time, carrying incomplete quartets over,
    so no call holds the GIL for the whole payload. Padding may only end it.
    """
    if sys.version_info >= (3, 11):
        # Unlike base64.b64decode, this does not first copy the text to bytes.
        def decode(piece: str) -> bytes:
            return binascii.a2b_base64(piece, strict_mode=True)
    else:

        def decode(piece: str) -> bytes:
            # Before 3.11, b64decode ignores characters after the padding.
            if len(piece) % 4:
                raise binascii.Error("Incorrect padding")
            return base64.b64decode(piece, validate=True)

    parts, carry, padded = [], "", False
    for start in range(0, len(text), _BASE64_SLICE_CHARS):
        piece = text[start:start + _BASE64_SLICE_CHARS]
        if strip_whitespace:
            piece = piece.translate(_BASE64_WHITESPACE)
        if padded:
            # Only stripped whitespace may follow the padding.
            if piece:
                raise ValueError("data after padding")
            continue
        piece = carry + piece
        if start + _BASE64_SLICE_CHARS < len(text):
            cut = len(piece) - len(piece) % 4
            piece, carry = piece[:cut], piece[cut:]
            if "=" in piece:
                if carry:
                    raise ValueError("data after padding")
                padded = True
        else:
            carry = ""
        parts.append(decode(piece))
    return b"".join(parts)


def _check_values(tensor: torch.Tensor, max_abs: float) -> None:
    """Reject NaN, Inf and values outside ``[-max_abs, max_abs]``."""
    if tensor.numel():
        # amin/amax propagate NaN and read a strided view in place; Python
        # floats avoid rounding the bound to the tensor's dtype.
        dims = tuple(range(tensor.dim()))
        low = float(torch.amin(tensor, dim=dims))
        high = float(torch.amax(tensor, dim=dims))
        if not (-max_abs <= low and high <= max_abs):
            raise ValueError(f"Tensor payload holds NaN, Inf or values "
                             f"outside +-{max_abs}.")


def base64_encoded_len(num_bytes: int) -> int:
    """Return the length of the padded base64 encoding of ``num_bytes`` bytes."""
    return 4 * ((num_bytes + 2) // 3)


def max_base64_line_breaks(num_chars: int) -> int:
    """Return the most line-break characters MIME-wrapped base64 text of ``num_chars`` holds.

    Line wrapping adds up to two characters per 76.
    """
    return num_chars // 38 + 2


def base64_char_limit(max_bytes: int, num_payloads: int = 1) -> int:
    """Return the most base64 characters payloads may hold under ``max_bytes``.

    The limit allows for the padding and MIME line breaks of each of the
    ``num_payloads`` payloads.
    """
    if num_payloads <= 0:
        return 0
    extra = 2 * (num_payloads - 1)
    encoded_limit = base64_encoded_len(max_bytes + extra)
    return encoded_limit + max_base64_line_breaks(encoded_limit) + extra


def load_base64_tensor(data: str,
                       *,
                       max_bytes: int,
                       max_abs: Optional[float] = None) -> torch.Tensor:
    """Decode one tensor from base64-encoded ``torch.save`` bytes.

    See :func:`load_base64_tensor_sized`, which also returns the decoded size.
    """
    return load_base64_tensor_sized(data, max_bytes=max_bytes,
                                    max_abs=max_abs)[0]


def load_base64_tensor_sized(
        data: str,
        *,
        max_bytes: int,
        max_abs: Optional[float] = None) -> tuple[torch.Tensor, int]:
    """Decode one tensor from base64-encoded ``torch.save`` bytes.

    The payload is never unpickled: its archive and pickle are checked and the
    tensor is built from the checked fields, as the saved (possibly
    non-contiguous) view over the saved storage. Ordered by stride, each of
    the view's dims must step past the elements the smaller strides reach, as
    in slices, transposes and permutes, so no element repeats. ``requires_grad`` is not restored. Peak allocation here is about
    twice the decoded payload (the payload plus the tensor's storage). Only
    little-endian float16, bfloat16 and float32 tensors load, without
    conjugate or negative bits (save ``tensor.resolve_conj().resolve_neg()``),
    from files saved with CRC-32s (the default). Callers check shape.

    Args:
        data: Standard base64 text of a ``torch.save`` file. Spaces, tabs and
            line breaks are ignored, up to two characters per 76 (MIME line
            wrapping).
        max_bytes: Upper bound on the decoded ``torch.save`` file, which
            holds about 1.5 KB of records besides the tensor's storage; a
            positive int of at most ``sys.maxsize``.
        max_abs: If set, NaN, Inf and values whose magnitude exceeds it are
            refused.

    Returns:
        The decoded tensor on CPU, and the size of the decoded ``torch.save``
        file in bytes.

    Raises:
        TypeError: ``data`` is not a string.
        ValueError: ``max_bytes`` is invalid, or the payload is refused.
    """
    if type(max_bytes) is not int or not 0 < max_bytes <= sys.maxsize:
        raise ValueError(f"max_bytes must be a positive int of at most "
                         f"{sys.maxsize}, got {max_bytes!r}.")
    if not isinstance(data, str):
        raise TypeError(f"Tensor payload must be a base64 string, got "
                        f"{type(data).__name__}.")
    encoded_limit = base64_encoded_len(max_bytes)
    if len(data) > base64_char_limit(max_bytes):
        raise ValueError(
            f"Tensor payload is {len(data)} base64 characters, over the "
            f"{max_bytes}-byte limit.")
    # The line-wrapping allowance is for whitespace only, so the decoded
    # slices never exceed the limit by more than base64's padding. It is
    # counted a slice at a time, like the decoding, to bound GIL holds.
    if len(data) > encoded_limit:
        whitespace = 0
        for start in range(0, len(data), _BASE64_SLICE_CHARS):
            piece = data[start:start + _BASE64_SLICE_CHARS]
            whitespace += sum(piece.count(c) for c in " \t\r\n")
        if len(data) - whitespace > encoded_limit:
            raise ValueError(
                f"Tensor payload's base64 data is over the {max_bytes}-byte "
                f"limit.")
    # Base64 is ASCII; checked first because translate() is slow on other text.
    if not data.isascii():
        raise ValueError("Tensor payload is not valid base64: non-ASCII text.")
    # Line-wrapped base64 is accepted. Text ending in whitespace is decoded
    # with it stripped; other text is stripped only if the strict pass fails.
    strip_first = data[-1:] in (" ", "\t", "\r", "\n")
    content, error = None, ""
    try:
        content = _b64decode_strict(data, strip_whitespace=strip_first)
    except ValueError as e:
        error = str(e)
    if content is None and not strip_first:
        # This runs outside the handler, whose traceback would keep the
        # failed attempt's decoded slices alive.
        try:
            content = _b64decode_strict(data, strip_whitespace=True)
        except ValueError as e:
            error = str(e)
    if content is None:
        raise ValueError(f"Tensor payload is not valid base64: {error}")
    if len(content) > max_bytes:
        raise ValueError(f"Tensor payload is {len(content)} bytes, over the "
                         f"{max_bytes}-byte limit.")
    spec, storage = _read_tensor_archive(content, max_bytes)
    tensor = storage.view(spec.dtype).as_strided(spec.size, spec.stride,
                                                 spec.offset)
    if max_abs is not None:
        _check_values(tensor, max_abs)
    return tensor, len(content)


async def async_load_base64_tensor(
        data: str,
        *,
        max_bytes: int,
        max_abs: Optional[float] = None) -> torch.Tensor:
    """Run :func:`load_base64_tensor` off the event loop.

    It runs on the media decode executor ``BaseMediaIO`` publishes, else on
    the loop's default executor.
    """
    kwargs = {} if max_abs is None else {"max_abs": max_abs}
    return await BaseMediaIO._run_in_executor(load_base64_tensor,
                                              data,
                                              max_bytes=max_bytes,
                                              **kwargs)


async def async_load_base64_tensor_sized(
        data: str,
        *,
        max_bytes: int,
        max_abs: Optional[float] = None) -> tuple[torch.Tensor, int]:
    """Run :func:`load_base64_tensor_sized` off the event loop, as :func:`async_load_base64_tensor` does."""
    kwargs = {} if max_abs is None else {"max_abs": max_abs}
    return await BaseMediaIO._run_in_executor(load_base64_tensor_sized,
                                              data,
                                              max_bytes=max_bytes,
                                              **kwargs)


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


def load_video(
        video: str,
        num_frames: int = 10,
        fps: int = 30,
        format: str = "np",
        device: str = "cpu",
        extract_audio: bool = False,
        select_video_frames: Optional[VideoFrameSelector] = None) -> VideoData:
    """Load video frames with the shared source-byte cache identity.

    The default selection is uniform and model-independent. A model-aware
    caller can supply its registered selector to choose source indices within
    the same frame count and rate limits.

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
                            extract_audio=extract_audio,
                            select_video_frames=select_video_frames)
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


async def async_load_video(
        video: str,
        num_frames: int = 10,
        fps: int = 30,
        format: str = "np",
        device: str = "cpu",
        extract_audio: bool = False,
        select_video_frames: Optional[VideoFrameSelector] = None) -> VideoData:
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
                            extract_audio=extract_audio,
                            select_video_frames=select_video_frames)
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


def _raise_embedding_limit(max_bytes: int, setting: Optional[str],
                           min_part_bytes: int) -> NoReturn:
    """Refuse a request whose embeddings parts exceed ``max_bytes``."""
    source = f" set by {setting}" if setting else ""
    floor = (f"; each part counts as at least {min_part_bytes} bytes"
             if min_part_bytes else "")
    raise ValueError(f"Embedding payloads in this request exceed the "
                     f"{max_bytes}-byte limit{source}{floor}.")


class MultimodalDataTracker:
    """Tracks and manages multimodal data for both sync and async processing."""

    def __init__(
        self,
        model_type: str,
        multimodal_server_config: Optional[MultimodalServerConfig] = None,
        request_media_io_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        charge_embeddings: bool = True,
        processor: Any = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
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
        # Decoded bytes of the request's embeddings parts so far.
        self._embedding_decoded_bytes = 0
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
        self._processor = processor
        self._mm_processor_kwargs = mm_processor_kwargs
        self._num_videos = 0

    def video_media_io_kwargs(self) -> Optional[Dict[str, Dict[str, Any]]]:
        """Resolve sampling options for the request's next video."""
        selector = INPUT_PROCESSOR_REGISTRY.video_frame_selector(
            self._processor, self._mm_processor_kwargs, self._num_videos)
        self._num_videos += 1
        if selector is None:
            return self._request_media_io_kwargs
        request = dict(self._request_media_io_kwargs or {})
        request["video"] = {
            **request.get("video", {}), "select_video_frames": selector
        }
        return request

    @property
    def multimodal_server_config(self) -> MultimodalServerConfig:
        """The server's multimodal config: decode options and embeddings limit."""
        return self._multimodal_server_config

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

        This is a preliminary estimate before decoding; `charge_decoded_embedding`
        then charges each decoded archive. Each payload counts as at
        least `min_part_bytes` decoded bytes, so the limit also bounds how many
        parts a request carries. Raises `ValueError` once the request's
        payloads together, less the most line breaks they could hold, exceed
        `max_bytes` in base64. `setting` names where the limit is configured,
        for the error message.
        """
        if not self._charge_embeddings:
            return
        # A part's line breaks are not charged, but it never counts below
        # the minimum.
        self._embedding_payload_chars += max(
            num_chars - max_base64_line_breaks(num_chars),
            min_part_bytes * 4 // 3)
        if self._embedding_payload_chars > base64_encoded_len(max_bytes):
            _raise_embedding_limit(max_bytes, setting, min_part_bytes)

    def charge_decoded_embedding(self,
                                 num_bytes: int,
                                 max_bytes: int,
                                 *,
                                 setting: Optional[str] = None,
                                 min_part_bytes: int = 0) -> None:
        """Charge a decoded embeddings archive against the request's byte limit.

        The archive counts as at least `min_part_bytes`. Raises `ValueError`
        once the request's decoded embeddings together exceed `max_bytes`.
        """
        if not self._charge_embeddings:
            return
        self._embedding_decoded_bytes += max(num_bytes, min_part_bytes)
        if self._embedding_decoded_bytes > max_bytes:
            _raise_embedding_limit(max_bytes, setting, min_part_bytes)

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


def _infer_mm_modality(placeholder: str) -> str:
    """Infer OpenAI content modality from a multimodal placeholder string."""
    lower = placeholder.lower()
    if "video" in lower:
        return "video"
    if "audio" in lower or "so_embedding" in lower:
        return "audio"
    return "image"


def _split_text_and_mm_placeholders(
    text: str,
    mm_placeholder_count: dict[str, int],
) -> list[tuple[str, str]]:
    """Split inline placeholders out of ``text`` and append remaining media modalities."""
    segments: list[tuple[str, str]] = []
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
            segments.append(("text", text[pos:best_idx]))
        segments.append(("media", _infer_mm_modality(best_ph)))
        remaining[best_ph] -= 1
        pos = best_idx + len(best_ph)
    if text[pos:]:
        segments.append(("text", text[pos:]))
    for ph, count in remaining.items():
        modality = _infer_mm_modality(ph)
        for _ in range(count):
            segments.append(("media", modality))
    return segments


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

    text = conv.get("content", "")
    for kind, value in _split_text_and_mm_placeholders(text,
                                                       mm_placeholder_count):
        if kind == "text":
            content_list.append({"type": "text", "text": value})
        else:
            content_list.append({"type": value})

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


_ROLE_PROBE = "trtllm-chat-template-role-probe"
_SECOND_ROLE_PROBE = "trtllm-chat-template-second-role-probe"
# What a renderer may raise for a conversation it does not accept. One written
# in Python may also assert, or leave a role unimplemented.
_RENDER_ERRORS = (TemplateError, TypeError, KeyError, IndexError, ValueError,
                  AttributeError, AssertionError, NotImplementedError)


class _DeveloperRolePolicy(NamedTuple):
    drops_developer: bool
    accepts_multiple_system: bool
    drops_nonleading_developer: bool = False
    drops_late_developer: bool = False


_CACHE_MISS = object()
_UNHASHABLE = object()
_JINJA_CACHE_MAXSIZE = 256
_NATIVE_PER_TOKENIZER_CACHE_MAXSIZE = 128

_JINJA_ROLE_BLOCKS_CACHE: "OrderedDict[tuple[Any, ...], bool]" = OrderedDict()
_JINJA_DEVELOPER_POLICY_CACHE: "OrderedDict[tuple[Any, ...], _DeveloperRolePolicy]" = (
    OrderedDict())
_JINJA_LATE_SYSTEM_CACHE: "OrderedDict[tuple[Any, ...], bool]" = OrderedDict()
_JINJA_CACHE_LOCK = threading.Lock()

# Per tokenizer that renders in Python: developer-role and late-system policy.
_NATIVE_ROLE_BLOCKS_CACHE: "weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], bool]]" = (
    weakref.WeakKeyDictionary())
_NATIVE_DEVELOPER_POLICY: "weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], _DeveloperRolePolicy]]" = (
    weakref.WeakKeyDictionary())
_NATIVE_ACCEPTS_LATE_SYSTEM: "weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], bool]]" = (
    weakref.WeakKeyDictionary())
_NATIVE_RENDERER_DROPS_DEVELOPER_LOCK = threading.Lock()


def _freeze_probe_option(value: Any) -> Any:
    """Convert nested JSON/Python rendering options into a hashable cache key."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return (type(value), value)
    if isinstance(value, dict):
        items = []
        for k, v in value.items():
            fk = _freeze_probe_option(k)
            fv = _freeze_probe_option(v)
            if fk is _UNHASHABLE or fv is _UNHASHABLE:
                return _UNHASHABLE
            items.append((fk, fv))
        return ("dict", tuple(items))
    if isinstance(value, (list, tuple)):
        frozen = []
        for v in value:
            fv = _freeze_probe_option(v)
            if fv is _UNHASHABLE:
                return _UNHASHABLE
            frozen.append(fv)
        return (type(value).__name__, tuple(frozen))
    if isinstance(value, (set, frozenset)):
        frozen = []
        for v in value:
            fv = _freeze_probe_option(v)
            if fv is _UNHASHABLE:
                return _UNHASHABLE
            frozen.append(fv)
        return (type(value).__name__, frozenset(frozen))
    return _UNHASHABLE


def _contains_substring(value: Any, needle: str) -> bool:
    if isinstance(value, str):
        return needle in value
    if isinstance(value, dict):
        return any(
            _contains_substring(k, needle) or _contains_substring(v, needle)
            for k, v in value.items())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_substring(item, needle) for item in value)
    return False


_PROBE_BASE = "trtllm-chat-template-"


def _pick_probe_prefix(*option_values: Any) -> str:
    """Return a probe prefix that cannot collide with real render options."""
    if not any(_contains_substring(v, _PROBE_BASE) for v in option_values):
        return _ROLE_PROBE
    counter = 1
    while True:
        candidate = f"{_PROBE_BASE}c{counter}-"
        if not any(_contains_substring(v, candidate) for v in option_values):
            return candidate
        counter += 1


def _probe_marker(prefix: str, index: int) -> str:
    """Return a prefix-free, collision-free probe marker for ``index``."""
    if prefix == _ROLE_PROBE:
        if index == 0:
            return _ROLE_PROBE
        if index == 1:
            return _SECOND_ROLE_PROBE
        return f"{_PROBE_BASE}role-m{index + 1}-probe"
    return f"{prefix}m{index + 1}-probe"


def _probe_options_cache_key(
    tools: Optional[list[dict[str, Any]]],
    documents: Optional[list[dict[str, str]]],
    add_generation_prompt: bool,
    chat_template_kwargs: Optional[dict[str, Any]],
) -> Any:
    frozen = _freeze_probe_option(
        (tools, documents, add_generation_prompt, chat_template_kwargs or None))
    return None if frozen is _UNHASHABLE else frozen


def _lru_get(cache: "OrderedDict[Any, Any]", key: Any) -> Any:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return _CACHE_MISS


def _lru_put(cache: "OrderedDict[Any, Any]", key: Any, value: Any,
             maxsize: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


def _jinja_cached_probe(
    cache: "OrderedDict[Any, Any]",
    key: Any,
    compute: Callable[[], Any],
) -> Any:
    if key is None:
        return compute()
    with _JINJA_CACHE_LOCK:
        cached = _lru_get(cache, key)
        if cached is not _CACHE_MISS:
            return cached
    value = compute()
    with _JINJA_CACHE_LOCK:
        _lru_put(cache, key, value, _JINJA_CACHE_MAXSIZE)
    return value


def _native_cached_probe(
    store: "weakref.WeakKeyDictionary[Any, OrderedDict[Any, Any]]",
    tokenizer: Any,
    key: Any,
    compute: Callable[[], Any],
) -> Any:
    if key is None:
        return compute()
    with _NATIVE_RENDERER_DROPS_DEVELOPER_LOCK:
        try:
            cache = store.get(tokenizer)
        except TypeError:
            cacheable = False
        else:
            cacheable = True
            if cache is not None:
                cached = _lru_get(cache, key)
                if cached is not _CACHE_MISS:
                    return cached
    value = compute()
    if not cacheable:
        return value
    with _NATIVE_RENDERER_DROPS_DEVELOPER_LOCK:
        try:
            cache = store.get(tokenizer)
            if cache is None:
                cache = OrderedDict()
                store[tokenizer] = cache
            _lru_put(cache, key, value, _NATIVE_PER_TOKENIZER_CACHE_MAXSIZE)
        except TypeError:
            pass
    return value


def _probe_msg(role: str,
               text: str,
               *,
               as_blocks: bool = False) -> dict[str, Any]:
    if as_blocks:
        return {"role": role, "content": [{"type": "text", "text": text}]}
    return {"role": role, "content": text}


def _renders_conversation(render: Callable[[list[dict[str, Any]]], Any],
                          conversation: list[dict[str, Any]],
                          expected_tokens: tuple[str, ...], label: str) -> bool:
    try:
        rendered = render(conversation)
    except _RENDER_ERRORS as error:
        logger.debug("A chat renderer rejects %s: %r", label, error)
        return False
    return isinstance(rendered, str) and all(token in rendered
                                             for token in expected_tokens)


def _renders_role(
    render: Callable[[list[dict[str, Any]]], Any],
    role: str,
    *,
    role_as_blocks: Optional[Callable[[str], bool]] = None,
    probe_prefix: str = _ROLE_PROBE,
) -> bool:
    """Whether ``render`` shows the content of a ``role`` message.

    Decided by rendering one such message, followed by a user message, rather
    than by reading the template or the renderer's code: a template may name a
    role only to reject it. A renderer that raises shows nothing.
    """
    is_blocks = role_as_blocks or (lambda _role: False)
    marker = _probe_marker(probe_prefix, 0)
    return _renders_conversation(
        render,
        [
            _probe_msg(role, marker, as_blocks=is_blocks(role)),
            _probe_msg("user", "hi", as_blocks=is_blocks("user")),
        ],
        (marker, ),
        f"a {role} message",
    )


def _probe_developer_policy(
    render: Callable[[list[dict[str, Any]]], Any],
    renderer: str,
    *,
    role_as_blocks: Optional[Callable[[str], bool]] = None,
    probe_prefix: str = _ROLE_PROBE,
) -> _DeveloperRolePolicy:
    """Probe whether ``render`` drops developer messages and accepts >1 system message.

    When developer messages are dropped, probes two leading system messages
    first so renderers that accept multiple system messages pay only two probes
    total. Strict templates that reject or drop a second system message fall
    back to a single-system probe and record ``accepts_multiple_system=False``
    so rewritten developer messages are merged into a single leading system
    message instead of triggering template errors.
    """
    is_blocks = role_as_blocks or (lambda _role: False)
    m0 = _probe_marker(probe_prefix, 0)
    m1 = _probe_marker(probe_prefix, 1)
    if _renders_role(render,
                     "developer",
                     role_as_blocks=is_blocks,
                     probe_prefix=probe_prefix):
        nonleading_ok = _renders_conversation(
            render,
            [
                _probe_msg("system", m0, as_blocks=is_blocks("system")),
                _probe_msg("developer", m1, as_blocks=is_blocks("developer")),
                _probe_msg("user", "hi", as_blocks=is_blocks("user")),
            ],
            (m0, m1),
            "a non-leading developer message",
        )
        late_ok = nonleading_ok and _renders_conversation(
            render,
            [
                _probe_msg("user", "hi", as_blocks=is_blocks("user")),
                _probe_msg("assistant", "ok", as_blocks=is_blocks("assistant")),
                _probe_msg("developer", m0, as_blocks=is_blocks("developer")),
                _probe_msg("user", "next", as_blocks=is_blocks("user")),
            ],
            (m0, ),
            "a late developer message",
        )
        if nonleading_ok and late_ok:
            return _DeveloperRolePolicy(drops_developer=False,
                                        accepts_multiple_system=True,
                                        drops_nonleading_developer=False,
                                        drops_late_developer=False)
        accepts_multi_sys = _renders_conversation(
            render,
            [
                _probe_msg("system", m0, as_blocks=is_blocks("system")),
                _probe_msg("system", m1, as_blocks=is_blocks("system")),
                _probe_msg("user", "hi", as_blocks=is_blocks("user")),
            ],
            (m0, m1),
            "multiple system messages",
        )
        can_use_sys = accepts_multi_sys or _renders_role(
            render,
            "system",
            role_as_blocks=is_blocks,
            probe_prefix=probe_prefix)
        return _DeveloperRolePolicy(
            drops_developer=False,
            accepts_multiple_system=accepts_multi_sys,
            drops_nonleading_developer=(not nonleading_ok) and can_use_sys,
            drops_late_developer=(not late_ok) and can_use_sys,
        )
    if _renders_conversation(
            render,
        [
            _probe_msg("system", m0, as_blocks=is_blocks("system")),
            _probe_msg("system", m1, as_blocks=is_blocks("system")),
            _probe_msg("user", "hi", as_blocks=is_blocks("user")),
        ],
        (m0, m1),
            "multiple system messages",
    ):
        return _DeveloperRolePolicy(drops_developer=True,
                                    accepts_multiple_system=True)
    if _renders_role(render,
                     "system",
                     role_as_blocks=is_blocks,
                     probe_prefix=probe_prefix):
        return _DeveloperRolePolicy(drops_developer=True,
                                    accepts_multiple_system=False)
    logger.warning(
        "Cannot tell whether %s renders developer messages: it rendered "
        "neither a developer nor a system message. Developer messages are "
        "passed to it unchanged.", renderer)
    return _DeveloperRolePolicy(drops_developer=False,
                                accepts_multiple_system=True)


_SystemLayoutEntry = tuple[str, tuple[str, ...], Optional[int]]


def _system_role_layout(
    conversation: list[ConversationMessage],
) -> tuple[_SystemLayoutEntry, ...]:
    """Extract role sequence, per-call tool argument shapes, and tool-call link indices."""
    call_id_to_index: dict[str, int] = {}
    pre_call_index = 0
    for message in conversation:
        if str(message.get("role") or "user") == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, (list, tuple)) and tool_calls:
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict):
                        raw_id = tool_call.get("id")
                        if isinstance(raw_id, str) and raw_id:
                            call_id_to_index[raw_id] = pre_call_index
                    pre_call_index += 1
    used_call_indices: set[int] = {
        call_id_to_index[raw_tc_id]
        for message in conversation
        if str(message.get("role") or "user") == "tool" and isinstance((
            raw_tc_id := message.get("tool_call_id")), str)
        and raw_tc_id in call_id_to_index
    }
    call_id_to_index.clear()
    next_call_index = 0
    next_unmatched_tool = 0
    layout: list[_SystemLayoutEntry] = []
    for message in conversation:
        role = str(message.get("role") or "user")
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            styles: list[str] = []
            if isinstance(tool_calls, (list, tuple)) and tool_calls:
                for tool_call in tool_calls:
                    style = "dict"
                    tc_id: Optional[str] = None
                    if isinstance(tool_call, dict):
                        raw_id = tool_call.get("id")
                        if isinstance(raw_id, str) and raw_id:
                            tc_id = raw_id
                        fn = tool_call.get("function")
                        if isinstance(fn, dict) and "arguments" in fn:
                            style = ("dict" if isinstance(
                                fn["arguments"], dict) else "str")
                    if tc_id is not None:
                        call_id_to_index[tc_id] = next_call_index
                    next_call_index += 1
                    styles.append(style)
            layout.append((role, tuple(styles), None))
        elif role == "tool":
            raw_tc_id = message.get("tool_call_id")
            if isinstance(raw_tc_id, str) and raw_tc_id in call_id_to_index:
                matched_idx = call_id_to_index[raw_tc_id]
            else:
                while (next_unmatched_tool in used_call_indices
                       and next_unmatched_tool < next_call_index):
                    next_unmatched_tool += 1
                matched_idx = (next_unmatched_tool
                               if next_unmatched_tool < next_call_index else 0)
                if next_unmatched_tool < next_call_index:
                    next_unmatched_tool += 1
            used_call_indices.add(matched_idx)
            layout.append((role, (), matched_idx))
        else:
            layout.append((role, (), None))
    return tuple(layout)


def _probe_accepts_system_layout(
    render: Callable[[list[dict[str, Any]]], Any],
    role_layout: tuple[_SystemLayoutEntry, ...],
    *,
    role_as_blocks: Optional[Callable[[str], bool]] = None,
    probe_prefix: str = _ROLE_PROBE,
) -> bool:
    """Whether ``render`` accepts and emits every system/developer message in ``role_layout``."""
    is_blocks = role_as_blocks or (lambda _role: False)
    conversation: list[dict[str, Any]] = []
    expected: list[str] = []
    marker_idx = 0
    call_idx = 0
    for role, tool_arg_styles, tool_ref_idx in role_layout:
        if role in ("system", "developer"):
            marker = _probe_marker(probe_prefix, marker_idx)
            marker_idx += 1
            expected.append(marker)
            conversation.append(
                _probe_msg(role, marker, as_blocks=is_blocks(role)))
        elif role == "assistant":
            msg = _probe_msg(
                "assistant",
                "" if tool_arg_styles else "ok",
                as_blocks=is_blocks("assistant"),
            )
            if tool_arg_styles:
                probe_calls = []
                for style in tool_arg_styles:
                    probe_calls.append({
                        "id": f"call_{call_idx}",
                        "type": "function",
                        "function": {
                            "name": "probe",
                            "arguments": {} if style == "dict" else "{}",
                        },
                    })
                    call_idx += 1
                msg["tool_calls"] = probe_calls
            conversation.append(msg)
        elif role == "tool":
            msg = _probe_msg("tool", "ok", as_blocks=is_blocks("tool"))
            msg["tool_call_id"] = f"call_{tool_ref_idx or 0}"
            msg["name"] = "probe"
            conversation.append(msg)
        else:
            conversation.append(
                _probe_msg(role, "hi", as_blocks=is_blocks(role)))
    return _renders_conversation(render, conversation, tuple(expected),
                                 "system message layout")


def _render_jinja_for_probe(
    template: str,
    conversation: list[dict[str, Any]],
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    add_generation_prompt: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> str:
    rendered, _ = render_jinja_template(
        conversations=[conversation],
        chat_template=template,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        documents=documents,
        **(chat_template_kwargs or {}),
    )
    return rendered[0]


def _template_role_needs_blocks(
    template: str,
    role: str,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    add_generation_prompt: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether ``role`` in ``template`` renders block-list content but not plain strings."""
    opt_key = _probe_options_cache_key(tools, documents, add_generation_prompt,
                                       chat_template_kwargs)
    cache_key = None if opt_key is None else (template, role, opt_key)

    def _compute() -> bool:
        probe_prefix = _pick_probe_prefix(tools, documents,
                                          chat_template_kwargs)
        marker = _probe_marker(probe_prefix, 0)
        render = lambda conversation: _render_jinja_for_probe(  # noqa: E731
            template,
            conversation,
            tools=tools,
            documents=documents,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )
        if role == "user":
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg("user", marker, as_blocks=as_blocks)
            ]
        elif role == "assistant":
            user_blocks = _template_role_needs_blocks(
                template,
                "user",
                tools=tools,
                documents=documents,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
            )
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg("user", "hi", as_blocks=user_blocks),
                _probe_msg("assistant", marker, as_blocks=as_blocks),
                _probe_msg("user", "next", as_blocks=user_blocks),
            ]
        else:
            user_blocks = _template_role_needs_blocks(
                template,
                "user",
                tools=tools,
                documents=documents,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
            )
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg(role, marker, as_blocks=as_blocks),
                _probe_msg("user", "hi", as_blocks=user_blocks),
            ]
        string_ok = _renders_conversation(render, make(False), (marker, ),
                                          f"string {role}")
        if string_ok:
            return False
        return _renders_conversation(render, make(True), (marker, ),
                                     f"block {role}")

    return _jinja_cached_probe(_JINJA_ROLE_BLOCKS_CACHE, cache_key, _compute)


def _template_developer_policy(
    template: str,
    per_role_blocks: bool = False,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    add_generation_prompt: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> _DeveloperRolePolicy:
    """`_probe_developer_policy` for a Jinja chat template, once per template context."""
    opt_key = _probe_options_cache_key(tools, documents, add_generation_prompt,
                                       chat_template_kwargs)
    cache_key = None if opt_key is None else (template, per_role_blocks,
                                              opt_key)

    def _compute() -> _DeveloperRolePolicy:
        probe_prefix = _pick_probe_prefix(tools, documents,
                                          chat_template_kwargs)
        role_blocks = ((lambda role: _template_role_needs_blocks(
            template,
            role,
            tools=tools,
            documents=documents,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )) if per_role_blocks else None)
        return _probe_developer_policy(
            lambda conversation: _render_jinja_for_probe(
                template,
                conversation,
                tools=tools,
                documents=documents,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
            ),
            "the chat template",
            role_as_blocks=role_blocks,
            probe_prefix=probe_prefix,
        )

    return _jinja_cached_probe(_JINJA_DEVELOPER_POLICY_CACHE, cache_key,
                               _compute)


def _template_accepts_late_system(
    template: str,
    role_layout: tuple[_SystemLayoutEntry, ...],
    per_role_blocks: bool = False,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    documents: Optional[list[dict[str, str]]] = None,
    add_generation_prompt: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> bool:
    """`_probe_accepts_system_layout` for a Jinja chat template, once per template context."""
    layout = tuple(role_layout)
    opt_key = _probe_options_cache_key(tools, documents, add_generation_prompt,
                                       chat_template_kwargs)
    cache_key = None if opt_key is None else (template, layout, per_role_blocks,
                                              opt_key)

    def _compute() -> bool:
        probe_prefix = _pick_probe_prefix(tools, documents,
                                          chat_template_kwargs)
        role_blocks = ((lambda role: _template_role_needs_blocks(
            template,
            role,
            tools=tools,
            documents=documents,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )) if per_role_blocks else None)
        return _probe_accepts_system_layout(
            lambda conversation: _render_jinja_for_probe(
                template,
                conversation,
                tools=tools,
                documents=documents,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
            ),
            layout,
            role_as_blocks=role_blocks,
            probe_prefix=probe_prefix,
        )

    return _jinja_cached_probe(_JINJA_LATE_SYSTEM_CACHE, cache_key, _compute)


def _native_role_needs_blocks(
    tokenizer: Any,
    role: str,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
    native_kwargs: Optional[dict[str, Any]] = None,
) -> bool:
    """Whether a native renderer requires list-of-blocks content for ``role``."""
    kwargs = native_kwargs or {}
    opt_key = _probe_options_cache_key(tools, None, add_generation_prompt,
                                       kwargs)
    cache_key = None if opt_key is None else (role, opt_key)

    def _compute() -> bool:
        probe_prefix = _pick_probe_prefix(tools, kwargs)
        marker = _probe_marker(probe_prefix, 0)
        render = lambda conversation: tokenizer.apply_chat_template(  # noqa: E731
            conversation,
            tools=tools,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )
        if role == "user":
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg("user", marker, as_blocks=as_blocks)
            ]
        elif role == "assistant":
            user_blocks = _native_role_needs_blocks(
                tokenizer,
                "user",
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=kwargs,
            )
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg("user", "hi", as_blocks=user_blocks),
                _probe_msg("assistant", marker, as_blocks=as_blocks),
                _probe_msg("user", "next", as_blocks=user_blocks),
            ]
        elif role == "tool":
            user_blocks = _native_role_needs_blocks(
                tokenizer,
                "user",
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=kwargs,
            )
            assistant_blocks = _native_role_needs_blocks(
                tokenizer,
                "assistant",
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=kwargs,
            )

            def _make_tool(as_blocks: bool) -> list[dict[str, Any]]:
                assistant_msg = _probe_msg("assistant",
                                           "",
                                           as_blocks=assistant_blocks)
                assistant_msg["tool_calls"] = [{
                    "id": "probe_call_0",
                    "type": "function",
                    "function": {
                        "name": "probe_fn",
                        "arguments": {},
                    },
                }]
                tool_msg = _probe_msg("tool", marker, as_blocks=as_blocks)
                tool_msg["tool_call_id"] = "probe_call_0"
                return [
                    _probe_msg("user", "hi", as_blocks=user_blocks),
                    assistant_msg,
                    tool_msg,
                    _probe_msg("user", "next", as_blocks=user_blocks),
                ]

            make = _make_tool
        else:
            user_blocks = _native_role_needs_blocks(
                tokenizer,
                "user",
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=kwargs,
            )
            make = lambda as_blocks: [  # noqa: E731
                _probe_msg(role, marker, as_blocks=as_blocks),
                _probe_msg("user", "hi", as_blocks=user_blocks),
            ]
        string_ok = _renders_conversation(render, make(False), (marker, ),
                                          f"string {role}")
        if string_ok:
            return False
        return _renders_conversation(render, make(True), (marker, ),
                                     f"block {role}")

    return _native_cached_probe(_NATIVE_ROLE_BLOCKS_CACHE, tokenizer, cache_key,
                                _compute)


def _native_developer_policy(
    tokenizer: Any,
    per_role_blocks: bool = False,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
    native_kwargs: Optional[dict[str, Any]] = None,
) -> _DeveloperRolePolicy:
    """`_probe_developer_policy` for a tokenizer's own renderer, per tokenizer context."""
    kwargs = native_kwargs or {}
    opt_key = _probe_options_cache_key(tools, None, add_generation_prompt,
                                       kwargs)
    cache_key = None if opt_key is None else (per_role_blocks, opt_key)

    def _compute() -> _DeveloperRolePolicy:
        probe_prefix = _pick_probe_prefix(tools, kwargs)
        role_blocks = ((lambda role: _native_role_needs_blocks(
            tokenizer,
            role,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            native_kwargs=kwargs,
        )) if per_role_blocks else None)
        return _probe_developer_policy(
            lambda conversation: tokenizer.apply_chat_template(
                conversation,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            ),
            f"the chat renderer of {type(tokenizer).__name__}",
            role_as_blocks=role_blocks,
            probe_prefix=probe_prefix,
        )

    return _native_cached_probe(_NATIVE_DEVELOPER_POLICY, tokenizer, cache_key,
                                _compute)


def _native_accepts_late_system(
    tokenizer: Any,
    role_layout: tuple[_SystemLayoutEntry, ...],
    per_role_blocks: bool = False,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    add_generation_prompt: bool = True,
    native_kwargs: Optional[dict[str, Any]] = None,
) -> bool:
    """`_probe_accepts_system_layout` for a tokenizer's own renderer, per tokenizer context."""
    layout = tuple(role_layout)
    kwargs = native_kwargs or {}
    opt_key = _probe_options_cache_key(tools, None, add_generation_prompt,
                                       kwargs)
    cache_key = None if opt_key is None else (layout, per_role_blocks, opt_key)

    def _compute() -> bool:
        probe_prefix = _pick_probe_prefix(tools, kwargs)
        role_blocks = ((lambda role: _native_role_needs_blocks(
            tokenizer,
            role,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            native_kwargs=kwargs,
        )) if per_role_blocks else None)
        return _probe_accepts_system_layout(
            lambda conversation: tokenizer.apply_chat_template(
                conversation,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                **kwargs,
            ),
            layout,
            role_as_blocks=role_blocks,
            probe_prefix=probe_prefix,
        )

    return _native_cached_probe(_NATIVE_ACCEPTS_LATE_SYSTEM, tokenizer,
                                cache_key, _compute)


def _message_to_content_parts(
    message: ConversationMessage,
    counts: Optional[dict[str, int]],
) -> list[Union[str, dict[str, Any]]]:
    """Normalize a message to ordered content_parts matching `_build_openai_content`."""
    existing = message.get("content_parts")
    if existing:
        return [
            dict(part) if isinstance(part, dict) else part for part in existing
        ]
    parts: list[Union[str, dict[str, Any]]] = []
    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    if item.get("text"):
                        parts.append(item["text"])
                elif item.get("type"):
                    parts.append({"type": item["type"]})
        return parts
    text = content if isinstance(content, str) else ""
    media_idx = 0
    num_media = len(message.get("media") or [])
    for kind, value in _split_text_and_mm_placeholders(text, counts or {}):
        if kind == "text":
            parts.append(value)
        else:
            part: dict[str, Any] = {"type": value}
            if media_idx < num_media:
                part["media_index"] = media_idx
                media_idx += 1
            parts.append(part)
    return parts


def _merge_messages(
    target: ConversationMessage,
    target_counts: Optional[dict[str, int]],
    source: ConversationMessage,
    source_counts: Optional[dict[str, int]],
    *,
    role: str = "system",
) -> tuple[ConversationMessage, Optional[dict[str, int]]]:
    """Merge ``source`` into ``target`` under ``role`` preserving order and media alignment."""
    merged: dict[str, Any] = dict(target)
    merged["role"] = role

    t_content = target.get("content")
    s_content = source.get("content")
    if isinstance(t_content, str) and isinstance(s_content, str):
        if t_content and s_content:
            merged["content"] = f"{t_content}\n\n{s_content}"
        else:
            merged["content"] = t_content or s_content
    elif isinstance(t_content, list) or isinstance(s_content, list):
        t_list = list(t_content) if isinstance(t_content,
                                               list) else ([{
                                                   "type": "text",
                                                   "text": t_content
                                               }] if t_content else [])
        s_list = list(s_content) if isinstance(s_content,
                                               list) else ([{
                                                   "type": "text",
                                                   "text": s_content
                                               }] if s_content else [])
        merged["content"] = t_list + s_list
    elif s_content is not None:
        merged["content"] = t_content if t_content is not None else s_content

    t_tools = target.get("tools")
    s_tools = source.get("tools")
    if t_tools is not None and s_tools is not None:
        if isinstance(t_tools, list) and isinstance(s_tools, list):
            combined_tools = list(t_tools)
            for tool in s_tools:
                if tool not in combined_tools:
                    combined_tools.append(tool)
            merged["tools"] = combined_tools
        else:
            merged["tools"] = t_tools
    elif s_tools is not None:
        merged["tools"] = list(s_tools) if isinstance(s_tools,
                                                      list) else s_tools
    elif t_tools is not None:
        merged["tools"] = list(t_tools) if isinstance(t_tools,
                                                      list) else t_tools

    t_media = list(target.get("media") or [])
    s_media = list(source.get("media") or [])
    media_offset = len(t_media)
    if t_media or s_media:
        merged["media"] = t_media + s_media

    if "content_parts" in target or "content_parts" in source:
        t_parts = _message_to_content_parts(target, target_counts)
        raw_s_parts = _message_to_content_parts(source, source_counts)
        s_parts = []
        for part in raw_s_parts:
            if isinstance(part, dict) and isinstance(part.get("media_index"),
                                                     int):
                s_parts.append({
                    **part,
                    "media_index":
                    part["media_index"] + media_offset,
                })
            else:
                s_parts.append(part)
        merged["content_parts"] = ([*t_parts, "\n\n", *s_parts] if t_parts
                                   and s_parts else t_parts + s_parts)

    merged_counts: Optional[dict[str, int]] = None
    if target_counts is not None or source_counts is not None:
        merged_counts = dict(target_counts or {})
        for modality, count in (source_counts or {}).items():
            merged_counts[modality] = merged_counts.get(modality, 0) + count

    return merged, merged_counts


def _message_has_media(message: ConversationMessage,
                       counts: Optional[dict[str, int]]) -> bool:
    return bool(message.get("media")) or any((counts or {}).values())


def _merge_developers_into_leading_system(
    conversation: list[ConversationMessage],
    mm_placeholder_counts: Optional[list[dict[str, int]]],
    *,
    rewrite_indices: Optional[Collection[int]] = None,
) -> tuple[list[ConversationMessage], Optional[list[dict[str, int]]]]:
    """Collapse system and selected developer messages into a single leading system message.

    If a late developer/system message carries media after an earlier non-system
    message already carried media, moving it ahead would invert the prompt's
    placeholder order relative to ``multi_modal_data`` / ``mm_item_order``. Such
    a message stays in place with ``role="user"`` so neither strict templates
    nor multimodal binding break.
    """
    has_counts = mm_placeholder_counts is not None
    counts_seq: list[Optional[dict[str, int]]] = (list(mm_placeholder_counts)
                                                  if has_counts else [None] *
                                                  len(conversation))

    leading_system: Optional[ConversationMessage] = None
    leading_counts: Optional[dict[str, int]] = None
    rest: list[ConversationMessage] = []
    rest_counts: list[Optional[dict[str, int]]] = []
    pending_user: Optional[ConversationMessage] = None
    pending_user_counts: Optional[dict[str, int]] = None
    absorbed_into_last_user = False
    seen_rest_media = False

    for idx, (message, counts) in enumerate(zip(conversation, counts_seq)):
        role = message.get("role")
        msg_has_media = _message_has_media(message, counts)
        absorb = role == "system" or (role == "developer" and
                                      (rewrite_indices is None
                                       or idx in rewrite_indices))
        if absorb:
            if seen_rest_media and msg_has_media:
                as_user: ConversationMessage = {**message, "role": "user"}
                if pending_user is not None:
                    pending_user, pending_user_counts = _merge_messages(
                        pending_user,
                        pending_user_counts,
                        as_user,
                        counts,
                        role="user",
                    )
                elif rest and rest[-1].get("role") == "user":
                    rest[-1], rest_counts[-1] = _merge_messages(
                        rest[-1],
                        rest_counts[-1],
                        as_user,
                        counts,
                        role="user",
                    )
                    absorbed_into_last_user = True
                else:
                    pending_user = as_user
                    pending_user_counts = (dict(counts)
                                           if counts is not None else None)
                continue
            rewritten: ConversationMessage = {**message, "role": "system"}
            if leading_system is None:
                leading_system = rewritten
                leading_counts = dict(counts) if counts is not None else None
            else:
                leading_system, leading_counts = _merge_messages(
                    leading_system,
                    leading_counts,
                    rewritten,
                    counts,
                    role="system",
                )
            if rest and rest[-1].get("role") == "user":
                absorbed_into_last_user = True
        else:
            if msg_has_media:
                seen_rest_media = True
            if absorbed_into_last_user and role == "user" and rest and rest[
                    -1].get("role") == "user":
                rest[-1], rest_counts[-1] = _merge_messages(
                    rest[-1],
                    rest_counts[-1],
                    message,
                    counts,
                    role="user",
                )
                absorbed_into_last_user = False
                continue
            absorbed_into_last_user = False
            if pending_user is not None:
                if role == "user":
                    merged_u, merged_uc = _merge_messages(
                        pending_user,
                        pending_user_counts,
                        message,
                        counts,
                        role="user",
                    )
                    rest.append(merged_u)
                    rest_counts.append(merged_uc)
                    pending_user = None
                    pending_user_counts = None
                    continue
                rest.append(pending_user)
                rest_counts.append(pending_user_counts)
                pending_user = None
                pending_user_counts = None
            rest.append(message)
            rest_counts.append(counts)

    if pending_user is not None:
        rest.append(pending_user)
        rest_counts.append(pending_user_counts)

    if leading_system is None:
        return rest, ([c or {} for c in rest_counts] if has_counts else None)

    merged_conv = [leading_system, *rest]
    if not has_counts:
        return merged_conv, None
    return merged_conv, [leading_counts or {}, *[c or {} for c in rest_counts]]


def _developer_as_system(
    conversation: list[ConversationMessage],
    get_policy: Callable[[Any], _DeveloperRolePolicy],
    accepts_late_system: Callable[[Any, tuple[_SystemLayoutEntry, ...]], bool],
    renderer: Any,
    mm_placeholder_counts: Optional[list[dict[str, int]]] = None,
) -> tuple[list[ConversationMessage], Optional[list[dict[str, int]]]]:
    """``conversation`` with developer messages rewritten to system, if needed.

    When ``get_policy(renderer)`` indicates that one or more developer messages
    will be dropped, only those developer messages are renamed to ``system`` in
    place if the renderer accepts the resulting system-message positions. On
    strict templates that reject multiple or late system messages, the
    rewritten developer messages are merged into a single leading system
    message at index 0 so the prompt preserves every instruction without
    raising a template error.
    """
    if not any(message.get("role") == "developer" for message in conversation):
        return conversation, mm_placeholder_counts
    policy = get_policy(renderer)
    rewrite_indices: set[int] = set()
    seen_turn = False
    for i, message in enumerate(conversation):
        role = message.get("role")
        if role == "developer":
            if (policy.drops_developer
                    or (policy.drops_nonleading_developer and i > 0)
                    or (policy.drops_late_developer and seen_turn)):
                rewrite_indices.add(i)
        elif role != "system":
            seen_turn = True
    if not rewrite_indices:
        return conversation, mm_placeholder_counts

    renamed = [{
        **message, "role": "system"
    } if i in rewrite_indices else message
               for i, message in enumerate(conversation)]

    total_system_count = 0
    seen_non_system = False
    has_nonleading_system = False
    for message in renamed:
        role = message.get("role")
        if role == "system":
            total_system_count += 1
            if seen_non_system:
                has_nonleading_system = True
        else:
            seen_non_system = True

    must_merge = False
    if has_nonleading_system or total_system_count > 2:
        if not accepts_late_system(renderer, _system_role_layout(renamed)):
            must_merge = True
    elif total_system_count == 2 and not policy.accepts_multiple_system:
        must_merge = True

    if must_merge:
        merge_indices: Optional[set[int]] = rewrite_indices
        if policy.drops_nonleading_developer:
            # Placing a leading system at index 0 shifts any kept index-0 developer
            # to a non-leading position where the renderer would drop it.
            merge_indices = None
        return _merge_developers_into_leading_system(
            conversation, mm_placeholder_counts, rewrite_indices=merge_indices)
    return renamed, mm_placeholder_counts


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
    allow_i32_array: bool = False,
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

    A Jinja template or tokenizer-native renderer that drops developer messages
    gets them as system messages (see `_developer_as_system`).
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
        native_has_developer = any(
            m.get("role") == "developer" for m in conversation)
        native_content_format = _resolve_content_format(model_type, None)
        native_per_role_blocks = (
            is_qwen4_tokenizer(tokenizer)
            or native_content_format == ContentFormat.OPENAI
            or any(isinstance(m.get("content"), list) for m in conversation))
        native_conversation, native_mm_placeholder_counts = _developer_as_system(
            conversation,
            lambda tok: _native_developer_policy(
                tok,
                per_role_blocks=native_per_role_blocks,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=native_kwargs,
            ),
            lambda tok, layout: _native_accepts_late_system(
                tok,
                layout,
                per_role_blocks=native_per_role_blocks,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                native_kwargs=native_kwargs,
            ),
            tokenizer,
            mm_placeholder_counts=mm_placeholder_counts,
        )
        if (is_qwen4_tokenizer(tokenizer)
                or native_content_format == ContentFormat.OPENAI):
            messages = _openai_chat_messages(native_conversation,
                                             native_mm_placeholder_counts)
            if native_has_developer:
                wrapped_messages: list[dict[str, Any]] = []
                for msg in messages:
                    role = msg.get("role")
                    content = msg.get("content")
                    if (isinstance(content, str) and isinstance(role, str)
                            and _native_role_needs_blocks(
                                tokenizer,
                                role,
                                tools=tools,
                                add_generation_prompt=add_generation_prompt,
                                native_kwargs=native_kwargs,
                            )):
                        msg = {
                            **msg,
                            "content": ([{
                                "type": "text",
                                "text": content
                            }] if content else []),
                        }
                    wrapped_messages.append(msg)
                messages = wrapped_messages
        else:
            messages = _strip_internal_message_keys(native_conversation)
        if allow_i32_array and enable_tokenize:
            i32_renderer = getattr(tokenizer, "_apply_chat_template_i32", None)
            if callable(i32_renderer):
                arr = i32_renderer(
                    messages,
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=add_generation_prompt,
                    **native_kwargs,
                )
                if arr is not None:
                    return arr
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
    has_developer = any(
        message.get("role") == "developer" for message in conversation)
    # Determine content format before probing so OpenAI-format block templates
    # receive list-of-blocks content during the role probe.
    content_format = _resolve_content_format(model_type, hf_chat_template)
    per_role_blocks = (content_format == ContentFormat.OPENAI or any(
        isinstance(m.get("content"), list) for m in conversation))
    conversation, mm_placeholder_counts = _developer_as_system(
        conversation,
        lambda tmpl: _template_developer_policy(
            tmpl,
            per_role_blocks=per_role_blocks,
            tools=tools,
            documents=documents,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        ),
        lambda tmpl, layout: _template_accepts_late_system(
            tmpl,
            layout,
            per_role_blocks=per_role_blocks,
            tools=tools,
            documents=documents,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        ),
        hf_chat_template,
        mm_placeholder_counts=mm_placeholder_counts,
    )

    render_conversation = conversation
    if content_format == ContentFormat.OPENAI:
        # Path OPENAI: reconstruct content on shallow copies so callers (such as
        # echo=True reading last_message_content) keep their string content.
        # On the developer-role compatibility path, roles that only iterate over
        # block dicts (no string-content branch) also need plain-text messages
        # wrapped on a per-role basis, without mutating the caller's dicts.
        converted: list[ConversationMessage] = []
        for conv, mm_placeholder_count in zip(conversation,
                                              mm_placeholder_counts):
            role = conv.get("role")
            needs_wrap = bool(mm_placeholder_count) or (
                has_developer and isinstance(conv.get("content"), str)
                and isinstance(role, str) and _template_role_needs_blocks(
                    hf_chat_template,
                    role,
                    tools=tools,
                    documents=documents,
                    add_generation_prompt=add_generation_prompt,
                    chat_template_kwargs=chat_template_kwargs,
                ))
            if needs_wrap:
                converted.append({
                    **conv,
                    "content":
                    _build_openai_content(conv, mm_placeholder_count),
                })
            else:
                converted.append(conv)
        render_conversation = converted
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
    allow_i32_array: bool = False,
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
            allow_i32_array=allow_i32_array,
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
    mm_processor_kwargs: Optional[Dict[str, Any]] = None,
    input_processor: Optional[BaseMultimodalInputProcessor] = None,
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
        input_processor: The LLM's registered input processor. Pass this for
            video to apply its frame selection rule before decoding.

    Returns:
        A `TextPrompt` carrying `multi_modal_data`, ready for
        `LLM.generate_async`.
    """
    media_io_cls = MEDIA_IO_REGISTRY.get(modality)
    if media_io_cls is None:
        raise ValueError(f"Unsupported modality {modality!r}. "
                         f"Registered modalities: {list(MEDIA_IO_REGISTRY)}")
    mm_data_tracker = MultimodalDataTracker(
        model_type,
        request_media_io_kwargs=media_io_kwargs,
        processor=input_processor,
        mm_processor_kwargs=mm_processor_kwargs)
    media_io = media_io_cls.create((media_io_kwargs or {}).get(modality), None)

    content_parts: List[Union[str, Dict[str, Any]]] = []
    for index, item in enumerate(media):
        if modality == "video":
            # Each video gets the frame plan for its position in the request.
            video_kwargs = mm_data_tracker.video_media_io_kwargs() or {}
            media_io = media_io_cls.create(video_kwargs.get(modality), None)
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
    if mm_processor_kwargs:
        inputs["mm_processor_kwargs"] = mm_processor_kwargs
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
    mm_processor_kwargs: Optional[Dict[str, Any]] = None,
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
                                    select_video_frames=video_selector
                                    and video_selector(clip),
                                    **format_kwargs),
                    is_embedding=False,
                ) for clip, i in enumerate(media)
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
    video_selector = None
    if not is_passthrough and model_type not in NATIVE_MISTRAL_MODEL_TYPES:
        if modality == "video":
            from tensorrt_llm._torch.model_config import hf_remote_code_lock
            from tensorrt_llm._torch.pyexecutor.config_utils import \
                load_pretrained_config

            config = load_pretrained_config(model_dir,
                                            trust_remote_code=trust_remote_code)
            _, processor_cls = INPUT_PROCESSOR_REGISTRY.processor_classes(
                config)
            if (processor_cls is not None
                    and issubclass(processor_cls, BaseMultimodalInputProcessor)
                    and processor_cls.video_frame_sampler is not None):
                with hf_remote_code_lock():
                    input_processor = processor_cls(
                        model_dir,
                        config,
                        tokenizer,
                        trust_remote_code=trust_remote_code)
                processor = input_processor.processor
                video_selector = partial(
                    INPUT_PROCESSOR_REGISTRY.video_frame_selector,
                    input_processor, mm_processor_kwargs)
        if processor is None:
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
        if mm_processor_kwargs:
            input["mm_processor_kwargs"] = mm_processor_kwargs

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
