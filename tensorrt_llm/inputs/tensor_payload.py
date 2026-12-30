# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded decoding of one tensor from base64-encoded ``torch.save`` bytes."""

import base64
import binascii

# The decoder walks pickle opcodes; nothing is unpickled.
import pickletools  # nosec B403
import struct
import sys
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import NamedTuple, Optional

import torch

from tensorrt_llm.inputs.media_io import BaseMediaIO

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
_TENSOR_PICKLE_OPS = frozenset(
    {
        "PROTO",
        "FRAME",
        "GLOBAL",
        "STACK_GLOBAL",
        "BINPUT",
        "LONG_BINPUT",
        "MEMOIZE",
        "MARK",
        "BINUNICODE",
        "SHORT_BINUNICODE",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG1",
        "TUPLE",
        "TUPLE1",
        "TUPLE2",
        "TUPLE3",
        "EMPTY_TUPLE",
        "NEWFALSE",
        "NEWTRUE",
        "BINPERSID",
        "REDUCE",
        "STOP",
    }
)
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
_TENSOR_ARCHIVE_RECORDS = frozenset(
    {
        "data.pkl",
        "byteorder",
        "version",
        ".format_version",
        ".storage_alignment",
        ".data/version",
        ".data/serialization_id",
    }
)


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
    if not ops or ops[0][0].name != "PROTO" or ops[-1][2] + 1 != len(pickled):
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
                    "or other object."
                )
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
                    if not (isinstance(module, str) and isinstance(qualname, str)):
                        raise ValueError("Tensor payload pickle is malformed.")
                    arg = f"{module} {qualname}"
                # genops decodes backslash escapes that the unpickler keeps.
                elif pickled[pos + 1 : end] != (arg.replace(" ", "\n", 1) + "\n").encode():
                    raise ValueError("Tensor payload pickle is malformed.")
                if (
                    arg not in (_TENSOR_REBUILD, _TENSOR_HOOKS)
                    and arg not in _TENSOR_STORAGE_DTYPES
                ):
                    raise ValueError(
                        f"Tensor payload references {arg!r}; only one "
                        "float16, bfloat16 or float32 tensor is accepted "
                        "(unsupported dtype or type)."
                    )
                stack.append(_PickleGlobal(arg))
            elif name == "NEWFALSE" or name == "NEWTRUE":
                stack.append(name == "NEWTRUE")
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3", "TUPLE"):
                start = (
                    len(stack) - int(name[-1])
                    if name != "TUPLE"
                    else len(stack) - stack[::-1].index(_PICKLE_MARK)
                )
                items = tuple(stack[start:])
                if start < 0 or _PICKLE_MARK in items:
                    raise ValueError("Tensor payload pickle is malformed.")
                del stack[start - (name == "TUPLE") :]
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
        raise ValueError("Tensor payload pickle must rebuild exactly one tensor.")
    return stack[0]


def _is_int_tuple(value: object) -> bool:
    return isinstance(value, tuple) and all(type(v) is int and v >= 0 for v in value)


def _check_tensor_pickle(pickled: bytes, max_bytes: int) -> _TensorSpec:
    """Check that a pickle rebuilds one bounded tensor and return its fields."""
    if len(pickled) > _TENSOR_METADATA_RECORD_MAX_BYTES:
        raise ValueError(
            f"Tensor payload pickle is {len(pickled)} bytes; one tensor needs "
            f"far less than {_TENSOR_METADATA_RECORD_MAX_BYTES}."
        )
    root = _replay_tensor_pickle(pickled)
    malformed = ValueError("Tensor payload pickle must rebuild exactly one tensor.")
    if not (
        isinstance(root, _PickleCall)
        and root.func == _PickleGlobal(_TENSOR_REBUILD)
        and len(root.args) == 6
    ):
        raise malformed
    storage, offset, size, stride, requires_grad, hooks = root.args
    if hooks != _PickleCall(_PickleGlobal(_TENSOR_HOOKS), ()):
        raise malformed
    pid = storage.pid if isinstance(storage, _PicklePersistentId) else None
    if not (
        isinstance(pid, tuple)
        and len(pid) == 5
        and pid[0] == "storage"
        and isinstance(pid[1], _PickleGlobal)
        and isinstance(pid[2], str)
        and isinstance(pid[3], str)
        and type(pid[4]) is int
    ):
        raise malformed
    dtype = _TENSOR_STORAGE_DTYPES.get(pid[1].name)
    if dtype is None:
        raise malformed
    element_size = dtype.itemsize
    if not (
        type(offset) is int
        and offset >= 0
        and _is_int_tuple(size)
        and _is_int_tuple(stride)
        and len(size) == len(stride)
        and isinstance(requires_grad, bool)
        and pid[4] >= 0
    ):
        raise malformed
    # A zero-sized dim or a size-1 dim leaves other values out of the extent
    # check below; bound them so as_strided never sees an overflowing value.
    if max((offset, *size, *stride)) > max_bytes:
        raise ValueError(f"Tensor payload size, stride or offset exceeds {max_bytes}.")
    storage_bytes = pid[4] * element_size
    logical_bytes = element_size
    nonzero_size_product = 1
    for dim in size:
        logical_bytes *= dim
        nonzero_size_product *= max(dim, 1)
    if max(logical_bytes, storage_bytes) > max_bytes:
        raise ValueError(
            f"Tensor payload describes {max(logical_bytes, storage_bytes)} "
            f"bytes, over the {max_bytes}-byte limit."
        )
    # torch multiplies the sizes in order, so a zero-sized dim does not stop
    # the others' product from overflowing.
    if nonzero_size_product > max_bytes:
        raise ValueError(
            f"Tensor payload nonzero sizes multiply to {nonzero_size_product}, over {max_bytes}."
        )
    # A view repeating its storage (expand, overlapping strides) would let a
    # small archive decode to a large tensor.
    if logical_bytes > storage_bytes:
        raise ValueError("Tensor payload view repeats storage elements; save a contiguous tensor.")
    if logical_bytes and offset + sum((d - 1) * s for d, s in zip(size, stride)) >= pid[4]:
        raise ValueError("Tensor payload view reaches past its storage.")
    if logical_bytes:
        # Sorted by stride, each dim must step past every element the smaller
        # strides reach, so no two indices share a storage element. This also
        # refuses rare as_strided layouts that interleave without repeating.
        reach = 0
        for step, dim in sorted((s, d) for d, s in zip(size, stride) if d > 1):
            if step <= reach:
                raise ValueError(
                    "Tensor payload view interleaves or repeats "
                    "storage elements; save a contiguous tensor."
                )
            reach += (dim - 1) * step
    return _TensorSpec(pid[2], dtype, pid[4], offset, size, stride)


def _check_central_directory_size(content: bytes) -> None:
    """Bound the central directory zipfile will parse, as torch.save writes it.

    torch.save ends the archive with a comment-free end-of-central-directory
    record, preceded by a zip64 one. Like zipfile, the directory size is taken
    from the zip64 record when its locator is present (large archives store a
    placeholder in the plain record).
    """
    tail = content[-_ZIP_EOCD.size :]
    if len(tail) < _ZIP_EOCD.size:
        raise ValueError("Tensor payload must be a torch.save zip archive.")
    signature, _, _, size, _, comment = _ZIP_EOCD.unpack(tail)
    if signature != b"PK\x05\x06" or comment:
        raise ValueError(
            "Tensor payload must end with a torch.save zip directory record and no comment."
        )
    locator = len(content) - _ZIP_EOCD.size - _ZIP64_LOCATOR.size
    if locator >= 0 and content[locator : locator + 4] == b"PK\x06\x07":
        # zipfile reads the zip64 record where the locator points (newer
        # versions) or right before the locator (older ones); torch.save
        # writes it right before, so require both to be the same record.
        if _ZIP64_LOCATOR.unpack_from(content, locator)[1] != locator - _ZIP64_EOCD.size:
            raise ValueError(
                "Tensor payload zip64 directory record must directly precede its locator."
            )
        signature, size, _ = _ZIP64_EOCD.unpack_from(content, locator - _ZIP64_EOCD.size)
        if signature != b"PK\x06\x06":
            raise ValueError("Tensor payload zip64 directory record is malformed.")
    if size > _TENSOR_ARCHIVE_MAX_DIRECTORY_BYTES:
        raise ValueError(
            f"Tensor payload archive's central directory is over "
            f"{_TENSOR_ARCHIVE_MAX_DIRECTORY_BYTES} bytes."
        )


def _read_tensor_archive(content: bytes, max_bytes: int) -> tuple[_TensorSpec, torch.Tensor]:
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
                raise ValueError("Tensor payload record names must be stored as is.")
            names = [m.filename for m in members]
            prefix = names[0].split("/", 1)[0] + "/" if names else ""
            records = [n[len(prefix) :] for n in names if n.startswith(prefix)]
            data = [r for r in records if r.startswith("data/")]
            if (
                len(records) != len(names)
                or len(set(names)) != len(names)
                or "data.pkl" not in records
                or len(data) > 1
                or any(
                    r not in _TENSOR_ARCHIVE_RECORDS for r in records if not r.startswith("data/")
                )
            ):
                raise ValueError(
                    "Tensor payload archive must hold only the records "
                    "torch.save writes for one tensor."
                )
            total = 0
            for member in members:
                # zipfile reads compress_size bytes even for a stored member,
                # so the two sizes must agree for file_size to bound reads.
                if (
                    member.compress_type != zipfile.ZIP_STORED
                    or member.compress_size != member.file_size
                    or member.flag_bits & 0x1
                ):
                    raise ValueError(
                        "Tensor payload members must be stored uncompressed and unencrypted."
                    )
                # A zip64 offset past the archive would overflow the seek.
                if not 0 <= member.header_offset <= len(content) - 30:
                    raise ValueError("Tensor payload record lies outside the archive.")
                total += member.file_size
            if total > max_bytes:
                raise ValueError(
                    f"Tensor payload expands to {total} bytes, over the {max_bytes}-byte limit."
                )
            # Metadata records are sized before they are read, and all are
            # read so that zipfile checks their CRCs.
            sized = [
                (m.filename[len(prefix) :], m)
                for m in members
                if not m.filename[len(prefix) :].startswith("data/")
            ]
            for record, member in sized:
                if record == "byteorder" and member.file_size != len(b"little"):
                    raise ValueError("Tensor payload must be little-endian.")
                if member.file_size > _TENSOR_METADATA_RECORD_MAX_BYTES:
                    raise ValueError(
                        f"Tensor payload record {record} is {member.file_size} "
                        f"bytes; one tensor needs far less than "
                        f"{_TENSOR_METADATA_RECORD_MAX_BYTES}."
                    )
            metadata = {r: archive.read(m) for r, m in sized}
            if metadata.get("byteorder", b"little") != b"little":
                raise ValueError("Tensor payload must be little-endian.")
            spec = _check_tensor_pickle(metadata["data.pkl"], max_bytes)
            storage_bytes = spec.storage_numel * spec.dtype.itemsize
            # The archive must hold the storage bytes before they are
            # allocated; the declared sizes alone are the client's to choose.
            if (
                data != [f"data/{spec.key}"]
                or archive.getinfo(prefix + data[0]).file_size != storage_bytes
                or storage_bytes > len(content)
            ):
                raise ValueError("Tensor payload storage record does not match its tensor.")
            # Copy in chunks into the tensor's buffer, so no second full copy
            # exists; zipfile checks the record's CRC once all of it is read.
            # The buffer is not zero-filled, since every byte is overwritten.
            storage = torch.empty(storage_bytes, dtype=torch.uint8, device="cpu")
            view, filled = memoryview(storage.numpy()), 0
            with archive.open(prefix + data[0]) as record:
                while chunk := record.read(1 << 20):
                    view[filled : filled + len(chunk)] = chunk
                    filled += len(chunk)
            if filled != storage_bytes:
                raise ValueError("Tensor payload storage record is truncated.")
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        EOFError,
        OSError,
        NotImplementedError,
        KeyError,
        struct.error,
    ) as e:
        # zipfile raises these on malformed archives.
        if str(e).startswith("Bad CRC-32") and all(m.CRC == 0 for m in members):
            raise ValueError(
                "Tensor payload records carry no CRC-32; save with "
                "torch.serialization.set_crc32_options(True)."
            ) from e
        raise ValueError(f"Tensor payload must be a torch.save zip archive: {e}") from e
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
        piece = text[start : start + _BASE64_SLICE_CHARS]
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
            raise ValueError(f"Tensor payload holds NaN, Inf or values outside +-{max_abs}.")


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


def load_base64_tensor(
    data: str, *, max_bytes: int, max_abs: Optional[float] = None
) -> torch.Tensor:
    """Decode one tensor from base64-encoded ``torch.save`` bytes.

    See :func:`load_base64_tensor_sized`, which also returns the decoded size.
    """
    return load_base64_tensor_sized(data, max_bytes=max_bytes, max_abs=max_abs)[0]


def load_base64_tensor_sized(
    data: str,
    *,
    max_bytes: int,
    max_abs: Optional[float] = None,
    _charge: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, int]:
    """Decode one tensor from base64-encoded ``torch.save`` bytes.

    The payload is never unpickled: its archive and pickle are checked and the
    tensor is built from the checked fields, as the saved (possibly
    non-contiguous) view over the saved storage. Ordered by stride, each of
    the view's dims must step past the elements the smaller strides reach, as
    in slices, transposes and permutes, so no element repeats.
    ``requires_grad`` is not restored. Peak allocation here is about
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
        _charge: Charge the archive size before reading the tensor storage.

    Returns:
        The decoded tensor on CPU, and the size of the decoded ``torch.save``
        file in bytes.

    Raises:
        TypeError: ``data`` is not a string.
        ValueError: ``max_bytes`` is invalid, or the payload is refused.
    """
    if type(max_bytes) is not int or not 0 < max_bytes <= sys.maxsize:
        raise ValueError(
            f"max_bytes must be a positive int of at most {sys.maxsize}, got {max_bytes!r}."
        )
    if not isinstance(data, str):
        raise TypeError(f"Tensor payload must be a base64 string, got {type(data).__name__}.")
    encoded_limit = base64_encoded_len(max_bytes)
    if len(data) > base64_char_limit(max_bytes):
        raise ValueError(
            f"Tensor payload is {len(data)} base64 characters, over the {max_bytes}-byte limit."
        )
    # The line-wrapping allowance is for whitespace only, so the decoded
    # slices never exceed the limit by more than base64's padding. It is
    # counted a slice at a time, like the decoding, to bound GIL holds.
    if len(data) > encoded_limit:
        whitespace = 0
        for start in range(0, len(data), _BASE64_SLICE_CHARS):
            piece = data[start : start + _BASE64_SLICE_CHARS]
            whitespace += sum(piece.count(c) for c in " \t\r\n")
        if len(data) - whitespace > encoded_limit:
            raise ValueError(f"Tensor payload's base64 data is over the {max_bytes}-byte limit.")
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
        raise ValueError(
            f"Tensor payload is {len(content)} bytes, over the {max_bytes}-byte limit."
        )
    if _charge is not None:
        _charge(len(content))
    spec, storage = _read_tensor_archive(content, max_bytes)
    tensor = storage.view(spec.dtype).as_strided(spec.size, spec.stride, spec.offset)
    if max_abs is not None:
        _check_values(tensor, max_abs)
    return tensor, len(content)


async def async_load_base64_tensor(
    data: str, *, max_bytes: int, max_abs: Optional[float] = None
) -> torch.Tensor:
    """Run :func:`load_base64_tensor` off the event loop.

    It runs on the media decode executor ``BaseMediaIO`` publishes, else on
    the loop's default executor.
    """
    kwargs = {} if max_abs is None else {"max_abs": max_abs}
    return await BaseMediaIO._run_in_executor(
        load_base64_tensor, data, max_bytes=max_bytes, **kwargs
    )


async def async_load_base64_tensor_sized(
    data: str,
    *,
    max_bytes: int,
    max_abs: Optional[float] = None,
    _charge: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, int]:
    """Run :func:`load_base64_tensor_sized` off the event loop, as :func:`async_load_base64_tensor` does."""
    kwargs = {} if max_abs is None else {"max_abs": max_abs}
    if _charge is not None:
        kwargs["_charge"] = _charge
    return await BaseMediaIO._run_in_executor(
        load_base64_tensor_sized, data, max_bytes=max_bytes, **kwargs
    )
