# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""LiDAR request inputs of joint camera + LiDAR Cosmos3-Nano-Transfer-Auto generation.

A joint request carries, next to the camera rig in ``extra_params["multiview"]``:

.. code-block:: python

    extra_params["lidar"] = {
        "control": Path("control.tar").read_bytes(),  # HD-map range-view control (required)
        "condition": Path("target.tar").read_bytes(),  # optional measured target prefix
        "num_conditional_sweeps": 1,  # sweeps read from the condition (default 1)
        "weight": 1.0,  # optional; 1.0 only (the model reads no LiDAR control weight)
    }
    extra_params["wsm"] = {}  # required; camera controls come from the views; weight 1.0 only

The LiDAR inputs are the file contents as ``bytes``; their format is identified from the bytes
themselves, and no file path is accepted. Over trtllm-serve (JSON) ``control`` and
``condition`` are sent as single-line base64 strings, which the server decodes to bytes.

This module validates those blocks against the camera request
(:func:`resolve_joint_lidar_request`) and loads the LiDAR control and the optional measured
prefix into metric range-view clips (:func:`load_joint_lidar_inputs`). A clip is float32
``[3, S, H, W_model]``: metric range in metres (0 on empty rays), unit intensity, and a
``{0, 1}`` validity mask, on the range-view canvas of the checkpoint's LiDAR VAE
(``lidar_vae/config.json`` ``range_projection``).

Accepted joint controls: a prepared sparse range-map tar archive (members
``<clip>.<source_frame_id>.lidar_{row,col,range[,intensity]}.npz``) or a safetensors file
holding only ``frames`` ``[3, T, H, W]``; a joint request needs one source frame ID per sweep
for its range-view output, which only these record or synthesize
(:func:`require_joint_control_frame_ids`). The measured prefix is a tar archive or a
``torch.save`` tensor clip. Native rays are pooled onto the semantic azimuth grid by keeping
the nearest non-empty return, and the semantic canvas is circularly padded to the model width.
HD-map controls carry no return intensity, so their occupied rays read unit intensity; a
measured prefix keeps its real intensity, taken from the same nearest return.
"""

import contextlib
import io
import json
import lzma
import math
import os
import pickle  # nosec B403 - for pickle.UnpicklingError only
import struct
import tarfile
import zipfile
import zlib
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load as load_safetensors

from .lidar_vae import CONFIG_NAME, LIDAR_CHANNELS, parse_range_projection
from .multiview_request import (
    MULTIVIEW_EXTRA_PARAM,
    Cosmos3MultiviewRequest,
    resolve_multiview_request,
)

LIDAR_EXTRA_PARAM = "lidar"
WSM_EXTRA_PARAM = "wsm"
DEFAULT_NUM_CONDITIONAL_SWEEPS = 1
# Camera model modes of a joint request (video2video is not a joint mode here).
JOINT_MODEL_MODES = ("image2video", "text2video")

_LIDAR_KEYS = frozenset({"control", "condition", "num_conditional_sweeps", "weight"})
# File path keys, refused with a pointer to the bytes key that carries the input instead.
_LIDAR_PATH_KEYS = {"control_path": "control", "condition_path": "condition"}
_WSM_KEYS = frozenset({"control_path", "weight"})

# LiDAR input formats, identified from the leading bytes of the input (:func:`_lidar_format`).
_TAR = "tar"
_SAFETENSORS = "safetensors"
_TORCH = "torch"
# Controls of a joint request: the only formats with source frame IDs per sweep.
_JOINT_CONTROL_FORMATS = frozenset({_TAR, _SAFETENSORS})
# Measured prefixes: a range-map archive or a tensor clip.
_CONDITION_FORMATS = frozenset({_TAR, _TORCH})
# POSIX ustar header: the magic "ustar" (POSIX "ustar\0", GNU "ustar ") at byte 257 of the
# first 512-byte block.
_TAR_BLOCK = 512
_TAR_MAGIC_OFFSET = 257
_TAR_MAGIC = b"ustar"
# gzip, bzip2 and xz streams, which ``tarfile.open(mode="r")`` decompresses transparently.
_COMPRESSED_TAR_MAGICS = (b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00")
# ``torch.save`` writes a zip archive, which starts with a local file header.
_ZIP_MAGIC = b"PK\x03\x04"
# The legacy (non-zip) ``torch.save`` format is a pickle stream: the PROTO opcode, then the
# protocol number.
_PICKLE_PROTO = 0x80
_PICKLE_PROTOCOLS = range(2, 6)
# safetensors: an 8-byte little-endian header length, then the JSON header object.
_SAFETENSORS_HEADER_LENGTH_BYTES = 8

# Sparse range-map file format: 128 beam rows; archives without a ``.lidar_metadata.json``
# member store 3600 azimuth columns, versioned archives declare 1800 or 3600.
_SPARSE_ROWS = 128
_LEGACY_SPARSE_WIDTH = 3600
_VERSIONED_SPARSE_WIDTHS = (1800, 3600)
_SPARSE_SUFFIXES = {
    "row": ".lidar_row.npz",
    "col": ".lidar_col.npz",
    "range": ".lidar_range.npz",
    "intensity": ".lidar_intensity.npz",
}
_METADATA_SUFFIX = ".lidar_metadata.json"
# Sweeps rasterized and pooled together when reading an archive.
_TAR_SWEEPS_PER_CHUNK = 8
# Accepted distance of float intensities outside [0, 1] before they are clipped.
_INTENSITY_TOLERANCE = 1e-3
# Array dtype kinds a sparse range-map member may hold: bool, signed/unsigned integer, float.
_SPARSE_DTYPE_KINDS = "biuf"

# Errors of reading a truncated or corrupt archive or compressed stream.
_UNREADABLE_INPUT_ERRORS = (
    OSError,
    EOFError,
    tarfile.TarError,
    zipfile.BadZipFile,
    zlib.error,
    lzma.LZMAError,
    SafetensorError,
)
# Errors the third-party decoders of request bytes raise for content they cannot decode, beyond
# the read errors above: ``tarfile`` (KeyError for a link whose target is not in the archive,
# RecursionError for a symbolic-link loop, ValueError for malformed pax headers), ``zipfile``
# under ``np.load`` (RuntimeError for an encrypted member, NotImplementedError for an unknown
# compression method), numpy and ``json`` (ValueError) and ``torch.load`` (UnpicklingError,
# RuntimeError; a truncated or malformed pickle can also stop its unpickler with IndexError,
# struct.error or TypeError). RecursionError and NotImplementedError are RuntimeErrors.
_DECODER_ERRORS = _UNREADABLE_INPUT_ERRORS + (
    pickle.UnpicklingError,
    struct.error,
    KeyError,
    IndexError,
    TypeError,
    ValueError,
    RuntimeError,
)


@contextlib.contextmanager
def _decoding(message: str) -> Iterator[None]:
    """Report a third-party decoder's failure on request bytes as ``ValueError(message)``.

    Wrap only the decoder calls (``tarfile``, ``np.load``, ``json.load``, ``torch.load``,
    ``safetensors``), never this module's own checks, whose messages it would replace. The
    decoder's exception is dropped (``from None``): its message can quote the request's bytes,
    and worker logs print an exception's whole chain.
    """
    try:
        yield
    except _DECODER_ERRORS:
        raise ValueError(message) from None


# ---------------------------------------------------------------------------------------------
# Range-view canvas
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LidarRangeProjection:
    """Range-view canvas of the LiDAR VAE: native rays, semantic grid and model width.

    Also carries the metric span and the validity probability cut of a ray, which the range-view
    output (``lidar_output``) applies.
    """

    native_height: int
    native_width: int
    semantic_width: int
    model_width: int
    min_range_m: float
    max_range_m: float
    validity_threshold: float

    @property
    def column_pool_factor(self) -> int:
        """Adjacent native columns pooled into one semantic ray."""
        return self.native_width // self.semantic_width

    @classmethod
    def from_config(cls, range_projection: Mapping[str, Any]) -> "LidarRangeProjection":
        """Build from a ``range_projection`` mapping, validated like the LiDAR VAE config."""
        parsed = parse_range_projection(range_projection)
        return cls(
            native_height=parsed["native_height"],
            native_width=parsed["native_width"],
            semantic_width=parsed["semantic_width"],
            model_width=parsed["model_width"],
            min_range_m=parsed["min_range_m"],
            max_range_m=parsed["max_range_m"],
            validity_threshold=parsed["validity_threshold"],
        )

    @classmethod
    def from_pretrained(
        cls, checkpoint_dir: str, subfolder: str = "lidar_vae"
    ) -> "LidarRangeProjection":
        """Read ``<checkpoint_dir>/<subfolder>/config.json`` ``range_projection``."""
        with open(os.path.join(checkpoint_dir, subfolder, CONFIG_NAME)) as f:
            config = json.load(f)
        range_projection = config.get("range_projection") if isinstance(config, dict) else None
        if not isinstance(range_projection, Mapping):
            raise ValueError("LiDAR VAE config needs a 'range_projection' mapping")
        return cls.from_config(range_projection)

    def with_native_width(self, native_width: int) -> "LidarRangeProjection":
        """The same canvas read from a source lattice of ``native_width`` columns."""
        if native_width < 1 or native_width % self.semantic_width:
            raise ValueError(
                f"semantic_width {self.semantic_width} must divide the source width {native_width}"
            )
        return replace(self, native_width=native_width)


def circular_pad_range_view(video: torch.Tensor, *, model_width: int) -> torch.Tensor:
    """Pad ``[..., W_semantic]`` symmetrically to ``model_width`` with wrapped azimuth columns."""
    semantic_width = int(video.shape[-1])
    if semantic_width < 1 or _LEGACY_SPARSE_WIDTH % semantic_width:
        raise ValueError(
            f"semantic width must be a positive divisor of {_LEGACY_SPARSE_WIDTH}, "
            f"got {semantic_width}"
        )
    if model_width < semantic_width or (model_width - semantic_width) % 2:
        raise ValueError(
            f"model width {model_width} must be semantic width {semantic_width} plus an even "
            "circular padding"
        )
    pad_each = (model_width - semantic_width) // 2
    if pad_each == 0:
        return video
    if pad_each > semantic_width:
        raise ValueError(
            f"Circular padding per side cannot exceed semantic width, got {pad_each} > "
            f"{semantic_width}"
        )
    return torch.cat((video[..., -pad_each:], video, video[..., :pad_each]), dim=-1)


def _conform_width(
    clip: torch.Tensor, *, projection: LidarRangeProjection, label: str
) -> torch.Tensor:
    """Accept a clip at model width, or at semantic width to be circularly padded."""
    width = clip.shape[-1]
    if width == projection.model_width:
        return clip
    if width == projection.semantic_width:
        return circular_pad_range_view(clip, model_width=projection.model_width)
    raise ValueError(
        f"{label} is {width} columns wide, but the LiDAR VAE reads "
        f"{projection.model_width}. Export it at {projection.model_width}, or at semantic width "
        f"{projection.semantic_width} to apply circular padding."
    )


# ---------------------------------------------------------------------------------------------
# Native rays -> range-view clip
# ---------------------------------------------------------------------------------------------


def _minimum_nonzero(groups: np.ndarray, axis: int) -> np.ndarray:
    sentinel = np.finfo(groups.dtype).max
    nonzero = np.where(groups == 0, sentinel, groups)
    minimum = nonzero.min(axis=axis)
    return np.where(minimum == sentinel, 0, minimum)


def _nearest_nonzero_range_and_value(
    range_groups: np.ndarray, value_groups: np.ndarray, *, axis: int
) -> Tuple[np.ndarray, np.ndarray]:
    sentinel = np.finfo(range_groups.dtype).max
    nonzero_range = np.where(range_groups == 0, sentinel, range_groups)
    nearest_index = nonzero_range.argmin(axis=axis, keepdims=True)
    nearest_range = np.take_along_axis(nonzero_range, nearest_index, axis=axis).squeeze(axis)
    nearest_value = np.take_along_axis(value_groups, nearest_index, axis=axis).squeeze(axis)
    valid = nearest_range != sentinel
    return np.where(valid, nearest_range, 0), np.where(valid, nearest_value, 0)


def _pool_columns(
    ranges: np.ndarray, values: Optional[np.ndarray], factor: int
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pool ``factor`` adjacent columns of ``[T, H, W]`` maps to their nearest non-empty return.

    Without ``values`` only the range is pooled; with them each pooled ray keeps the value of
    the return it took its range from (the first column on equal ranges).
    """
    ranges = np.asarray(ranges, dtype=np.float32)
    frames, height, width = ranges.shape
    if width % factor:
        raise ValueError(f"Width {width} is not divisible by {factor}")
    grouped = (frames, height, width // factor, factor)
    if values is None:
        return _minimum_nonzero(ranges.reshape(grouped), axis=3), None
    values = np.asarray(values, dtype=np.float32)
    if values.shape != ranges.shape:
        raise ValueError(f"Expected matching [T,H,W] arrays, got {ranges.shape} and {values.shape}")
    return _nearest_nonzero_range_and_value(
        ranges.reshape(grouped), values.reshape(grouped), axis=3
    )


def prepare_range_view(
    metric_ranges: np.ndarray,
    intensities: Optional[np.ndarray],
    *,
    projection: LidarRangeProjection,
) -> torch.Tensor:
    """Dense native ``[T, H, W_native]`` maps -> float32 ``[3, T, H, W_model]`` range-view clip.

    Channels: metric range (0 on empty rays), unit intensity, validity. ``intensities=None``
    marks a modality without return intensity (an HD-map control): its occupied rays read 1.
    """
    expected = (projection.native_height, projection.native_width)
    if metric_ranges.ndim != 3 or metric_ranges.shape[1:] != expected:
        raise ValueError(
            f"Expected range [T,{expected[0]},{expected[1]}], got {metric_ranges.shape}"
        )
    if intensities is not None and intensities.shape != metric_ranges.shape:
        raise ValueError(
            f"Intensity maps must match range shape {metric_ranges.shape}, got {intensities.shape}"
        )
    factor = projection.column_pool_factor
    if factor == 1:
        down_range = np.asarray(metric_ranges, dtype=np.float32)
        down_intensity = None if intensities is None else np.asarray(intensities, np.float32)
    else:
        down_range, down_intensity = _pool_columns(metric_ranges, intensities, factor)
    if down_range.shape[-1] != projection.semantic_width:
        raise ValueError(
            f"Expected semantic width {projection.semantic_width}, got {down_range.shape[-1]}"
        )

    valid = down_range > 0.0
    metric_range = np.where(valid, down_range, 0.0).astype(np.float32)
    if down_intensity is None:
        intensity_unit = valid.astype(np.float32)
    else:
        intensity_unit = np.clip(down_intensity.astype(np.float32), 0.0, 1.0)
        intensity_unit = np.where(valid, intensity_unit, 0.0).astype(np.float32)
    mask = valid.astype(np.float32)
    stacked = np.stack([metric_range, intensity_unit, mask], axis=1)  # [T, 3, H, W]
    video = torch.from_numpy(stacked).permute(1, 0, 2, 3).contiguous()  # [3, T, H, W]
    return circular_pad_range_view(video, model_width=projection.model_width).contiguous()


def rasterize_sparse_frame(
    rows: np.ndarray, cols: np.ndarray, values: np.ndarray, *, width: int
) -> np.ndarray:
    """Scatter one sweep's sparse returns onto a dense float32 ``[128, width]`` map."""
    if rows.shape != cols.shape or rows.shape != values.shape:
        raise ValueError(
            "Sparse range-map arrays must share one length: "
            f"rows={rows.shape}, cols={cols.shape}, values={values.shape}"
        )
    row_index = rows.astype(np.int64)
    col_index = cols.astype(np.int64)
    # The messages carry no array values: they are request content.
    if row_index.size and (row_index.min() < 0 or row_index.max() >= _SPARSE_ROWS):
        raise ValueError(f"Range-map rows must lie in [0, {_SPARSE_ROWS})")
    if col_index.size and (col_index.min() < 0 or col_index.max() >= width):
        raise ValueError(f"Range-map columns must lie in [0, {width})")
    dense = np.zeros((_SPARSE_ROWS, width), dtype=np.float32)
    dense[row_index, col_index] = values.astype(np.float32)
    return dense


def normalize_intensity_values(intensities: np.ndarray) -> np.ndarray:
    """Return intensities as float32 in ``[0, 1]``: integers are 0..255, floats are unit."""
    values = np.asarray(intensities)
    # The messages carry no array values: they are request content.
    if values.dtype.kind not in _SPARSE_DTYPE_KINDS:
        raise ValueError("LiDAR intensity values must be numeric")
    if not np.isfinite(values).all():
        raise ValueError("LiDAR intensity values must be finite")
    if values.size == 0:
        return values.astype(np.float32)
    if np.issubdtype(values.dtype, np.integer):
        minimum, maximum = int(values.min()), int(values.max())
        if minimum < 0 or maximum > 255:
            raise ValueError("LiDAR integer intensity values must lie in [0,255]")
        return values.astype(np.float32) / 255.0
    values = values.astype(np.float32)
    minimum, maximum = float(values.min()), float(values.max())
    if minimum < -_INTENSITY_TOLERANCE or maximum > 1.0 + _INTENSITY_TOLERANCE:
        raise ValueError(
            "LiDAR floating-point intensity values must lie in [0,1] within tolerance "
            f"{_INTENSITY_TOLERANCE}"
        )
    return np.clip(values, 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Sparse range-map archives
# ---------------------------------------------------------------------------------------------


def _check_npy_data_size(npz: np.lib.npyio.NpzFile, key: str, message: str) -> None:
    """Refuse an ``.npy`` zip member whose header declares more data than the member holds.

    numpy allocates the whole declared array before it reads a zip member, so a forged header
    shape would otherwise fail with MemoryError, a capacity error, rather than a request error.
    A member that is not ``.npy`` data is left to numpy, which reads it as raw bytes.
    """
    name = key if key in npz.zip.namelist() else f"{key}.npy"
    prefix = np.lib.format.MAGIC_PREFIX
    with _decoding(message):
        stream = npz.zip.open(name)
    with stream:
        with _decoding(message):
            is_npy = stream.read(len(prefix)) == prefix
    if not is_npy:
        return
    with _decoding(message):
        stream = npz.zip.open(name)
    with stream:
        with _decoding(message):
            version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            read_header = np.lib.format.read_array_header_1_0
        elif version in ((2, 0), (3, 0)):
            # Versions 2.0 and 3.0 share the header layout; they differ only in the encoding
            # of structured field names, which the numeric dtype check refuses anyway.
            read_header = np.lib.format.read_array_header_2_0
        else:
            raise ValueError(message)
        with _decoding(message):
            shape, _, dtype = read_header(stream)
            data_offset = stream.tell()
    with _decoding(message):
        member_size = npz.zip.getinfo(name).file_size
    if math.prod(shape) * dtype.itemsize > member_size - data_offset:
        raise ValueError(message)


def _read_npz_array(payload: bytes, kind: str) -> np.ndarray:
    """The numeric ``arr_0`` array of a ``.npz`` member; ``kind`` names it in errors.

    Error messages name the member kind only: the member name and the numpy error text are
    request content.
    """
    unreadable = f"LiDAR range-map {kind} member is not a readable .npz array"
    # Like the reference's ``with np.load(...)``, only a zip archive is accepted. The check runs
    # before ``np.load``, which reads a bare ``.npy`` file at once and allocates its declared
    # array before reading any data.
    if not payload.startswith(_ZIP_MAGIC):
        raise ValueError(f"LiDAR range-map {kind} member is not an .npz archive")
    with _decoding(unreadable):
        loaded = np.load(io.BytesIO(payload), allow_pickle=False)
    with loaded as npz:
        if "arr_0" not in npz.files:
            raise ValueError(f"LiDAR range-map {kind} member has no 'arr_0' array")
        _check_npy_data_size(npz, "arr_0", unreadable)
        with _decoding(unreadable):
            try:
                array = np.asarray(npz["arr_0"])
            except MemoryError:
                # The zip directory can also forge the member size the check above reads.
                raise ValueError(unreadable) from None
    if array.dtype.kind not in _SPARSE_DTYPE_KINDS:
        raise ValueError(f"LiDAR range-map {kind} member must hold a numeric array")
    return array


def _tar_npz_array(archive: tarfile.TarFile, member: tarfile.TarInfo, kind: str) -> np.ndarray:
    """Read a sparse member; like the reference, ``extractfile`` follows links in the archive."""
    unreadable = f"Could not read a LiDAR range-map {kind} member"
    with _decoding(unreadable):
        stream = archive.extractfile(member)
    if stream is None:
        raise ValueError(unreadable)
    with stream, _decoding(unreadable):
        payload = stream.read()
    return _read_npz_array(payload, kind)


def _sparse_frame_members(
    archive: tarfile.TarFile,
) -> Dict[int, Tuple[str, Dict[str, tarfile.TarInfo]]]:
    """Index sparse members by source frame ID: ``{id: (clip_key, {kind: member})}``.

    Error messages carry no member name, clip key or frame ID: they are request content.
    """
    frames: Dict[int, Tuple[str, Dict[str, tarfile.TarInfo]]] = {}
    for member in _tar_members(archive):
        name = member.name
        kind = next(
            (key for key, suffix in _SPARSE_SUFFIXES.items() if name.endswith(suffix)), None
        )
        if kind is None:
            continue
        prefix = name.removesuffix(_SPARSE_SUFFIXES[kind])
        try:
            clip_key, frame_token = prefix.rsplit(".", 1)
            source_frame_id = int(frame_token)
        except ValueError:
            # int()'s message quotes the frame token.
            raise ValueError(
                f"Malformed LiDAR range-map {kind} member name: expected "
                "'<clip>.<source_frame_id>' before the suffix"
            ) from None
        existing_clip_key, members = frames.setdefault(source_frame_id, (clip_key, {}))
        if existing_clip_key != clip_key:
            raise ValueError("A LiDAR source frame has members of more than one clip key")
        if kind in members:
            raise ValueError(f"Duplicate LiDAR {kind} member for one source frame")
        members[kind] = member
    if not frames:
        raise ValueError("No lidar_row/lidar_col/lidar_range arrays found in LiDAR rangemap tar")
    return frames


def _tar_width(archive: tarfile.TarFile, clip_keys: set) -> int:
    """Source lattice width: from the format-v2 metadata member, else the legacy 3600."""
    members = [m for m in _tar_members(archive) if m.name.endswith(_METADATA_SUFFIX)]
    if not members:
        return _LEGACY_SPARSE_WIDTH
    if len(members) != 1:
        raise ValueError("Expected one LiDAR metadata file per archive")
    member = members[0]
    if not member.isfile() or clip_keys != {member.name.removesuffix(_METADATA_SUFFIX)}:
        raise ValueError("LiDAR metadata does not match the archive's clip")
    with _decoding("Cannot read LiDAR metadata"):
        stream = archive.extractfile(member)
    if stream is None:
        raise ValueError("Cannot read LiDAR metadata")
    with stream, _decoding("LiDAR metadata is not valid JSON"):
        metadata = json.load(stream)
    if not isinstance(metadata, dict):
        raise ValueError("LiDAR metadata must be a JSON object")
    width = metadata.get("n_columns")
    # The message names the fields only: their values are request content.
    if metadata.get("format_version") != 2:
        raise ValueError("Unsupported LiDAR metadata: format_version must be 2")
    if metadata.get("n_rows") != _SPARSE_ROWS:
        raise ValueError(f"Unsupported LiDAR metadata: n_rows must be {_SPARSE_ROWS}")
    if type(width) is not int or width not in _VERSIONED_SPARSE_WIDTHS:
        raise ValueError(
            f"Unsupported LiDAR metadata: n_columns must be one of {list(_VERSIONED_SPARSE_WIDTHS)}"
        )
    return width


def _rasterize_tar_frame(
    archive: tarfile.TarFile,
    members: Mapping[str, tarfile.TarInfo],
    *,
    width: int,
    with_intensity: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    required = {"row", "col", "range", "intensity"} if with_intensity else {"row", "col", "range"}
    missing = required - members.keys()
    if missing:
        raise ValueError(f"Incomplete sparse LiDAR frame: missing {sorted(missing)}")
    rows = _tar_npz_array(archive, members["row"], "row")
    cols = _tar_npz_array(archive, members["col"], "col")
    ranges = _tar_npz_array(archive, members["range"], "range")
    metric = rasterize_sparse_frame(rows, cols, ranges, width=width)
    if not with_intensity:
        return metric, None
    intensities = normalize_intensity_values(
        _tar_npz_array(archive, members["intensity"], "intensity")
    )
    if intensities.shape != ranges.shape:
        raise ValueError(
            "Sparse LiDAR intensity and range arrays must share one length: "
            f"intensity={intensities.shape}, range={ranges.shape}"
        )
    return metric, rasterize_sparse_frame(rows, cols, intensities, width=width)


class _ForwardTarInfo(tarfile.TarInfo):
    """Tar member headers that must move the read offset forward.

    A negative member size moves ``tarfile``'s read offset backwards, and an interpreter
    without the CVE-2025-8194 fix then reads the same headers forever. ``TarFile.next`` reads
    every member through :meth:`fromtarfile`, which also applies pax and GNU sparse headers.
    """

    @classmethod
    def fromtarfile(cls, archive: tarfile.TarFile) -> tarfile.TarInfo:
        info = super().fromtarfile(archive)
        if info.size < 0 or archive.offset <= info.offset:
            raise tarfile.HeaderError("tar member header moves the read offset backwards")
        return info


def _open_tar(data: bytes) -> tarfile.TarFile:
    with _decoding("LiDAR range-map input is not a readable tar archive"):
        return tarfile.open(fileobj=io.BytesIO(data), mode="r", tarinfo=_ForwardTarInfo)


def _tar_members(archive: tarfile.TarFile) -> List[tarfile.TarInfo]:
    # The first call reads every member header (decompressing the whole stream).
    with _decoding("LiDAR range-map input is not a readable tar archive"):
        return archive.getmembers()


def list_rangemap_sweep_ids(data: bytes) -> List[int]:
    """Sorted source frame IDs of the sweeps in the bytes of a sparse range-map tar archive."""
    with _open_tar(data) as archive:
        return sorted(_sparse_frame_members(archive))


def load_rangemap_tar(
    data: bytes,
    *,
    min_source_frame_id: int,
    max_source_frame_id: int,
    projection: LidarRangeProjection,
    with_intensity: bool,
) -> Tuple[torch.Tensor, List[int]]:
    """Load every sweep whose source frame ID lies in ``[min, max]`` as ``[3, T, H, W_model]``.

    ``data`` is the bytes of a sparse range-map tar archive. Returns the clip and the sorted
    source frame IDs it holds. ``with_intensity=False`` reads an HD-map control (unit intensity
    on occupied rays).
    """
    # Frame IDs come from request archives, so the messages below carry none.
    if min_source_frame_id > max_source_frame_id:
        raise ValueError("min_source_frame_id must not exceed max_source_frame_id")
    with _open_tar(data) as archive:
        frame_members = _sparse_frame_members(archive)
        width = _tar_width(archive, {key for key, _ in frame_members.values()})
        source_projection = projection.with_native_width(width)
        selected_ids = sorted(
            frame_id
            for frame_id in frame_members
            if min_source_frame_id <= frame_id <= max_source_frame_id
        )
        if not selected_ids:
            raise ValueError("No LiDAR rangemap sweeps overlap the requested source-frame interval")
        chunks: List[torch.Tensor] = []
        for start in range(0, len(selected_ids), _TAR_SWEEPS_PER_CHUNK):
            metric_frames: List[np.ndarray] = []
            intensity_frames: List[np.ndarray] = []
            for frame_id in selected_ids[start : start + _TAR_SWEEPS_PER_CHUNK]:
                metric, intensity = _rasterize_tar_frame(
                    archive,
                    frame_members[frame_id][1],
                    width=width,
                    with_intensity=with_intensity,
                )
                metric_frames.append(metric)
                if intensity is not None:
                    intensity_frames.append(intensity)
            chunks.append(
                prepare_range_view(
                    np.stack(metric_frames),
                    np.stack(intensity_frames) if with_intensity else None,
                    projection=source_projection,
                )
            )
    return torch.cat(chunks, dim=1), selected_ids


# ---------------------------------------------------------------------------------------------
# Control and condition loaders
# ---------------------------------------------------------------------------------------------


def _lidar_format(data: Any, label: str) -> Optional[str]:
    """Format of a LiDAR input from its leading bytes: tar, safetensors, torch, or ``None``.

    Reads only the header bytes, so it is cheap enough to run before a request is queued. Tar
    is a ustar archive, a gzip/bzip2/xz stream (the inner archive is checked when the worker
    opens it) or a pre-POSIX archive whose first header checksum is valid; torch is a zip
    archive or a legacy pickle ``torch.save`` file. These are the files the reference reads
    with ``tarfile.open(..., "r")`` and ``torch.load``.

    Raises:
        ValueError: when ``data`` is not non-empty ``bytes``; a path is never opened.
    """
    if not isinstance(data, bytes):
        hint = ""
        if isinstance(data, (str, os.PathLike)):
            hint = "; file paths are not accepted, pass the file contents (Path(p).read_bytes())"
        raise ValueError(f"{label} must be bytes, got {type(data).__name__}{hint}.")
    if not data:
        raise ValueError(f"{label} must be non-empty bytes.")
    # The leading zip and safetensors magics are checked before the ustar magic at byte 257,
    # which a safetensors header or a zip member can contain.
    if data.startswith(_ZIP_MAGIC):
        return _TORCH
    length_bytes = _SAFETENSORS_HEADER_LENGTH_BYTES
    if len(data) > length_bytes:
        header_length = int.from_bytes(data[:length_bytes], "little")
        if (
            0 < header_length <= len(data) - length_bytes
            and data[length_bytes : length_bytes + 1] == b"{"
        ):
            return _SAFETENSORS
    # Checked after safetensors, whose header length can start with byte 0x80, and before the
    # ustar magic, which the pickle can contain at byte 257.
    if len(data) >= 2 and data[0] == _PICKLE_PROTO and data[1] in _PICKLE_PROTOCOLS:
        return _TORCH
    magic_end = _TAR_MAGIC_OFFSET + len(_TAR_MAGIC)
    if len(data) >= _TAR_BLOCK and data[_TAR_MAGIC_OFFSET:magic_end] == _TAR_MAGIC:
        return _TAR
    if data.startswith(_COMPRESSED_TAR_MAGICS):
        return _TAR
    if len(data) >= _TAR_BLOCK and _is_tar_header(data[:_TAR_BLOCK]):
        return _TAR
    return None


def _is_tar_header(block: bytes) -> bool:
    """Whether a 512-byte block is a tar header with a valid checksum (a pre-POSIX archive)."""
    try:
        tarfile.TarInfo.frombuf(block, "utf-8", "surrogateescape")
    except tarfile.HeaderError:
        return False
    return True


def _coerce_tensor_clip(tensor: torch.Tensor, *, max_sweeps: Optional[int]) -> torch.Tensor:
    """Accept ``[C, T, H, W]``, ``[T, C, H, W]`` or batched ``[1, ...]`` clips, ``C`` 1 or 3."""
    if tensor.ndim == 5:
        if tensor.shape[0] != 1:
            raise ValueError(f"Expected one LiDAR clip, got shape {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.ndim != 4:
        raise ValueError(f"Expected LiDAR clip [C,T,H,W] or [T,C,H,W], got {tuple(tensor.shape)}")
    if tensor.shape[0] in (1, 3):
        clip = tensor
    elif tensor.shape[1] in (1, 3):
        clip = tensor.permute(1, 0, 2, 3)
    else:
        raise ValueError(f"Expected a 1- or 3-channel LiDAR clip, got {tuple(tensor.shape)}")
    if max_sweeps is not None:
        clip = clip[:, :max_sweeps]
    return clip.float().contiguous()


def _load_safetensors_clip(
    data: bytes, *, max_sweeps: Optional[int], projection: LidarRangeProjection
) -> torch.Tensor:
    with _decoding(f"LiDAR control is not a readable safetensors file ({len(data)} bytes)"):
        tensors = load_safetensors(data)
    if list(tensors) != ["frames"]:
        raise ValueError("LiDAR safetensors controls must contain only physical 'frames'")
    frames = tensors["frames"]
    shape = list(frames.shape)
    if (
        frames.dtype != torch.float32
        or len(shape) != 4
        or shape[0] != LIDAR_CHANNELS
        or shape[1] < 1
        or shape[2] != projection.native_height
        or shape[3] not in (projection.semantic_width, projection.model_width)
    ):
        raise ValueError(f"Expected physical FP32 LiDAR [3,T,H,W] for this tokenizer, got {shape}")
    if max_sweeps is not None and (max_sweeps < 1 or shape[1] < max_sweeps):
        raise ValueError(f"LiDAR control needs {max_sweeps} sweeps but has {shape[1]}")
    clip = frames[:, :max_sweeps].contiguous()
    if not bool(torch.isfinite(clip).all()) or bool((clip < 0).any()) or bool((clip[1:] > 1).any()):
        raise ValueError(
            "LiDAR controls require finite metric range, unit intensity, and unit validity"
        )
    return clip


def load_lidar_control_clip(
    data: bytes,
    *,
    max_sweeps: Optional[int],
    projection: LidarRangeProjection,
    label: str = "LiDAR control",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Load LiDAR input bytes as a ``[C, T, H, W_model]`` clip plus its recorded frame IDs.

    The format is identified from the bytes. Only a range-map tar archive records source frame
    IDs (int64 ``[T]``); other formats return ``None``. A tar control is an HD-map range map:
    occupied rays get unit intensity. A safetensors control must hold at least ``max_sweeps``
    sweeps; a ``torch.save`` tensor clip (read for a measured prefix) may hold fewer. ``label``
    names the input in error messages.
    """
    input_format = _lidar_format(data, label)
    if input_format == _SAFETENSORS:
        clip = _load_safetensors_clip(data, max_sweeps=max_sweeps, projection=projection)
        return _conform_width(clip, projection=projection, label=label), None
    if input_format == _TORCH:
        with _decoding(f"{label} is not a readable tensor file ({len(data)} bytes)"):
            tensor = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{label} must contain a tensor, got {type(tensor).__name__}")
        if tensor.layout != torch.strided or tensor.is_complex() or tensor.is_quantized:
            raise ValueError(f"{label} must contain a dense real-valued tensor")
        clip = _coerce_tensor_clip(tensor, max_sweeps=max_sweeps)
        return _conform_width(clip, projection=projection, label=label), None
    if input_format == _TAR:
        sweep_ids = list_rangemap_sweep_ids(data)
        if max_sweeps is not None:
            sweep_ids = sweep_ids[:max_sweeps]
        video, selected_ids = load_rangemap_tar(
            data,
            min_source_frame_id=sweep_ids[0],
            max_source_frame_id=sweep_ids[-1],
            projection=projection,
            with_intensity=False,
        )
        frame_ids = torch.tensor(selected_ids, dtype=torch.int64)
        if frame_ids.shape[0] != video.shape[1]:
            raise ValueError(
                f"{label} returned {video.shape[1]} frames but {frame_ids.shape[0]} source IDs"
            )
        return video, frame_ids
    raise ValueError(
        f"Unsupported {label} ({len(data)} bytes of an unrecognized format). Use a prepared "
        "range-map tar archive or a safetensors 'frames' file."
    )


def load_lidar_condition_clip(
    data: bytes,
    *,
    num_conditional_sweeps: int,
    num_lidar_sweeps: int,
    control_frame_ids: Optional[torch.Tensor],
    projection: LidarRangeProjection,
) -> torch.Tensor:
    """Load the measured target prefix as float32 ``[3, P, H, W_model]`` with real intensity.

    ``data`` is the bytes of a range-map tar archive or of a ``torch.save`` tensor clip. A tar
    prefix reads the first ``P`` source frame IDs of the control (or of the archive when the
    control recorded none) and must hold exactly those sweeps. A tensor prefix records no IDs,
    so it is refused when the control recorded some.
    """
    label = "LiDAR condition"
    input_format = _lidar_format(data, "lidar.condition")
    count = num_conditional_sweeps
    if not 0 < count < num_lidar_sweeps:
        raise ValueError("lidar.num_conditional_sweeps must leave at least one sweep to generate")
    if input_format == _TAR:
        if control_frame_ids is None:
            selected_ids = list_rangemap_sweep_ids(data)[:count]
        else:
            selected_ids = control_frame_ids[:count].tolist()
        if len(selected_ids) != count:
            raise ValueError(f"{label} needs {count} sweeps, got {len(selected_ids)}")
        clip, frame_ids = load_rangemap_tar(
            data,
            min_source_frame_id=selected_ids[0],
            max_source_frame_id=selected_ids[-1],
            projection=projection,
            with_intensity=True,
        )
        if list(frame_ids) != selected_ids:
            raise ValueError(
                f"{label} source IDs do not match control prefix ({len(frame_ids)} sweeps read, "
                f"{len(selected_ids)} expected)"
            )
    elif input_format == _TORCH:
        if control_frame_ids is not None:
            raise _tensor_condition_error()
        clip, _ = load_lidar_control_clip(
            data, max_sweeps=count, projection=projection, label=label
        )
    else:
        raise _condition_format_error(data)
    if clip.shape[0] != LIDAR_CHANNELS or clip.shape[1] != count:
        raise ValueError(f"{label} must contain [3,{count},H,W], got {tuple(clip.shape)}")
    return _conform_width(clip, projection=projection, label=label)


def _tensor_condition_error() -> ValueError:
    return ValueError(
        "lidar.condition is a tensor clip, which records no source frame IDs, but the control "
        "is a range-map tar archive that does. Supply the condition as a range-map tar archive "
        "so its sweeps can be matched to the control prefix."
    )


def _condition_format_error(data: bytes) -> ValueError:
    return ValueError(
        "lidar.condition must be a metric 3-channel torch.save tensor clip or a prepared "
        f"range-map tar archive, got {len(data)} bytes of another format."
    )


def require_joint_control_frame_ids(control: bytes) -> None:
    """Reject a joint control from which no source frame IDs can be had, by its format alone.

    The generated range view is saved with one source frame ID per sweep. A range-map tar
    control records them and a safetensors control has them synthesized
    (:func:`synthesize_lidar_frame_ids`); any other control is refused before any generation
    runs, from its header bytes only.

    Raises:
        ValueError: when ``control`` is not the non-empty bytes of a tar archive or a
            safetensors file.
    """
    input_format = _lidar_format(control, "lidar.control")
    if input_format == _TORCH:
        raise ValueError(
            "Joint camera+LiDAR control is a zip archive or pickle (for example a torch.save "
            "tensor file), which records no source frame IDs, which the generated LiDAR range "
            "view requires; supply "
            "the control as a prepared range-map tar archive or a safetensors 'frames' file."
        )
    if input_format not in _JOINT_CONTROL_FORMATS:
        raise ValueError(
            f"Unsupported joint camera+LiDAR control ({len(control)} bytes of an unrecognized "
            "format): supply a prepared range-map tar archive or a safetensors 'frames' file."
        )


def synthesize_lidar_frame_ids(
    num_sweeps: int, *, camera_fps: float, lidar_fps: float
) -> torch.Tensor:
    """Source frame IDs of a control without recorded IDs: sweep ``i`` is camera frame ``i * r``.

    ``r = camera_fps / lidar_fps`` must be an integer.
    """
    if num_sweeps < 1 or not all(
        math.isfinite(rate) and rate > 0 for rate in (camera_fps, lidar_fps)
    ):
        raise ValueError(
            "Tensor LiDAR controls require positive sweep count and finite positive frame rates"
        )
    stride = camera_fps / lidar_fps
    if stride < 1 or not math.isclose(stride, round(stride)):
        raise ValueError(
            "Tensor LiDAR frame IDs require an integer camera-to-LiDAR frame-rate ratio"
        )
    return torch.arange(num_sweeps, dtype=torch.int64) * round(stride)


def pad_sweeps(clip: torch.Tensor, num_sweeps: int) -> torch.Tensor:
    """Extend ``[C, T, H, W]`` to ``num_sweeps`` by mirroring it back and forth in time.

    A single sweep is repeated. Clips already long enough are returned unchanged.
    """
    if clip.shape[1] >= num_sweeps:
        return clip
    if clip.shape[1] == 0:
        raise ValueError("Cannot pad an empty LiDAR clip.")
    padded = clip
    while padded.shape[1] < num_sweeps:
        pad_len = min(padded.shape[1] - 1, num_sweeps - padded.shape[1])
        if pad_len <= 0:
            tail = padded[:, -1:].repeat(1, num_sweeps - padded.shape[1], 1, 1)
            return torch.cat([padded, tail], dim=1)
        padded = torch.cat([padded, padded.flip(dims=[1])[:, :pad_len]], dim=1)
    return padded


# ---------------------------------------------------------------------------------------------
# Frame counts
# ---------------------------------------------------------------------------------------------


def joint_lidar_num_sweeps(num_camera_frames: int, *, camera_fps: float, lidar_fps: float) -> int:
    """LiDAR sweeps spanning ``num_camera_frames`` camera frames: ``max(1, round(F * l / c))``."""
    if num_camera_frames < 1:
        raise ValueError(f"num_camera_frames must be positive, got {num_camera_frames}")
    if camera_fps <= 0 or lidar_fps <= 0:
        raise ValueError(
            f"camera_fps and lidar_fps must be positive, got {camera_fps}, {lidar_fps}"
        )
    return max(1, round(num_camera_frames * lidar_fps / camera_fps))


# ---------------------------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    # An int is finite; float() of a very large one would raise OverflowError.
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _check_known_keys(value: Mapping, supported: frozenset) -> None:
    """Refuse keys outside ``supported``, reporting only how many there are.

    The names are client content, and keys from the Python API need not be sortable strings.
    """
    unknown = sum(1 for key in value if key not in supported)
    if unknown:
        raise ValueError(f"unknown keys ({unknown}); supported: {sorted(supported)}.")


def validate_lidar_extra_param(value: Any) -> None:
    """Check ``extra_params["lidar"]`` before the request is queued, from header bytes only.

    Every rule that needs no decoding is checked here: the formats are identified from the
    leading bytes of the inputs; the worker parses them.

    Raises:
        ValueError: on a non-mapping, a ``control_path`` / ``condition_path`` key (inputs are
            bytes), unknown keys, a missing, non-bytes or empty ``control``, a control that is
            not a range-map tar archive or a safetensors file
            (:func:`require_joint_control_frame_ids`), a ``condition`` that is not the
            non-empty bytes of a tar archive or a tensor clip, a tensor-clip condition with a
            tar control, a ``num_conditional_sweeps`` that is not a positive integer or is set
            without ``condition``, or a ``weight`` other than 1.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"must be an object, got {type(value).__name__}.")
    for path_key, bytes_key in _LIDAR_PATH_KEYS.items():
        if path_key in value:
            raise ValueError(
                f"lidar no longer accepts '{path_key}'; pass the file contents as "
                f"'{bytes_key}' bytes (Path(p).read_bytes())."
            )
    _check_known_keys(value, _LIDAR_KEYS)
    control = value.get("control")
    if control is None:
        raise ValueError(
            "lidar transfer requires lidar.control (the bytes of a prepared range-map tar "
            "archive or a safetensors 'frames' file)."
        )
    require_joint_control_frame_ids(control)
    condition = value.get("condition")
    if condition is not None:
        condition_format = _lidar_format(condition, "lidar.condition")
        if condition_format not in _CONDITION_FORMATS:
            raise _condition_format_error(condition)
        if condition_format == _TORCH and _lidar_format(control, "lidar.control") == _TAR:
            raise _tensor_condition_error()
    # The messages below name the type of a client value, never its repr.
    count = value.get("num_conditional_sweeps")
    if count is not None and (isinstance(count, bool) or not isinstance(count, int)):
        raise ValueError(
            f"num_conditional_sweeps must be a positive integer, got {type(count).__name__}."
        )
    if count is not None and count < 1:
        raise ValueError("num_conditional_sweeps must be a positive integer (at least 1).")
    if condition is None and count is not None:
        raise ValueError(
            "lidar.num_conditional_sweeps counts the sweeps read from lidar.condition; "
            "set lidar.condition or omit it."
        )
    weight = value.get("weight")
    if weight is not None and not _is_finite_number(weight):
        raise ValueError(f"weight must be a finite number, got {type(weight).__name__}.")
    if weight is not None and weight != 1:
        raise ValueError(
            "lidar.weight must be 1.0: the model reads no LiDAR control weight; omit it or set 1.0."
        )


def validate_wsm_extra_param(value: Any) -> None:
    """Check ``extra_params["wsm"]`` (``{}`` or ``{"weight": 1.0}``) before the request is queued.

    Raises:
        ValueError: on a non-mapping, unknown keys, a ``control_path`` (a joint request uses
            the view controls) or a ``weight`` other than 1.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"must be an object, got {type(value).__name__}.")
    _check_known_keys(value, _WSM_KEYS)
    if value.get("control_path") is not None:
        raise ValueError(
            "joint camera+LiDAR transfer uses the view controls; do not also set wsm.control_path"
        )
    weight = value.get("weight")
    if weight is not None and not _is_finite_number(weight):
        raise ValueError(f"weight must be a finite number, got {type(weight).__name__}.")
    if weight is not None and weight != 1:
        raise ValueError(
            "wsm.weight must be 1.0: a joint camera+LiDAR request has a single WSM control, "
            "whose weight the model does not read; omit it or set 1.0."
        )


@dataclass(frozen=True)
class Cosmos3LidarRequest:
    """The validated LiDAR part of a joint camera + LiDAR request.

    ``control`` and ``condition`` hold the encoded input bytes; they are left out of the repr.
    """

    control: bytes = field(repr=False)
    condition: Optional[bytes] = field(repr=False)
    # Measured target sweeps read from ``condition``; unused without it.
    num_conditional_sweeps: int
    num_lidar_sweeps: int
    camera_fps: float
    lidar_fps: float


@dataclass(frozen=True)
class Cosmos3JointRequest:
    """A validated joint camera + LiDAR request.

    ``camera`` is the camera rig request resolved by the multiview resolver; its ``num_frames``
    (rounded up to ``1 + 4k`` there) sets ``lidar.num_lidar_sweeps``.
    """

    camera: Cosmos3MultiviewRequest
    lidar: Cosmos3LidarRequest


def require_joint_camera_request(camera: Cosmos3MultiviewRequest) -> None:
    """Refuse a camera part that is not joint transfer.

    Raises:
        ValueError: without a control video on every camera, or in a model mode other than
            :data:`JOINT_MODEL_MODES`.
    """
    if not camera.has_control:
        raise ValueError(
            "joint camera+LiDAR transfer needs a WSM control video on every camera view."
        )
    if camera.model_mode not in JOINT_MODEL_MODES:
        raise ValueError(
            f"joint camera+LiDAR transfer supports model_mode {list(JOINT_MODEL_MODES)}, got "
            f"{camera.model_mode!r}."
        )


def _block_error(name: str, exc: ValueError) -> ValueError:
    return ValueError(f"Cosmos3 joint camera+LiDAR extra_params['{name}']: {exc}")


def resolve_joint_lidar_request(
    prompt: Any,
    params: Any,
    *,
    max_views: int = 1,
    lidar_fps: float,
    known_cameras: Optional[Collection[str]] = None,
) -> Optional[Cosmos3JointRequest]:
    """Validate a joint camera + LiDAR request; ``None`` when it has no ``extra_params["lidar"]``.

    ``prompt`` and ``params`` (``VisualGenParams`` fields) are those of the request;
    ``lidar_fps`` is the sweep rate of the checkpoint's LiDAR stream. The ``lidar`` and ``wsm``
    blocks are checked by :func:`validate_lidar_extra_param` and
    :func:`validate_wsm_extra_param`, the checks the server also runs before queueing the
    request. LiDAR is generated only jointly with a camera rig: it needs
    ``extra_params["wsm"]`` (no other control hint) and ``extra_params["multiview"]``. The
    camera part is validated by :func:`resolve_multiview_request` with the same rules as a
    camera-only request (cameras, captions, controls on every camera, ``model_mode`` and its
    conditioning media, frame rate, guidance, steps, seed, ``num_frames`` rounded up to
    ``1 + 4k``, ...). With ``known_cameras`` (the checkpoint rig's camera keys), a LiDAR key or a
    camera outside it is rejected as for a camera-only request. The sweep count is
    ``max(1, round(F * lidar_fps / fps))`` for that rounded frame count ``F``.

    Raises:
        ValueError: on any invalid or unsupported combination, including more than
            ``max_views`` cameras, a LiDAR key or a camera outside ``known_cameras``, and a
            LiDAR control other than the bytes of a range-map tar archive or a safetensors file
            (only these yield source frame IDs); nothing is coerced silently.
    """
    extra = getattr(params, "extra_params", None) or {}
    lidar = extra.get(LIDAR_EXTRA_PARAM)
    if lidar is None:
        return None
    try:
        validate_lidar_extra_param(lidar)
    except ValueError as exc:
        raise _block_error(LIDAR_EXTRA_PARAM, exc) from exc
    # Imported here: ``transfer`` pulls in the Triton control kernels, which the LiDAR loaders
    # do not need.
    from .transfer import TRANSFER_HINT_KEYS

    other_hints = [
        key for key in TRANSFER_HINT_KEYS if key != WSM_EXTRA_PARAM and extra.get(key) is not None
    ]
    if other_hints:
        raise ValueError(
            f"lidar transfer cannot be combined with other control hints (got {other_hints}); "
            "only extra_params['wsm'] may accompany extra_params['lidar']."
        )

    wsm = extra.get(WSM_EXTRA_PARAM)
    multiview = extra.get(MULTIVIEW_EXTRA_PARAM)
    if wsm is None:
        if multiview is not None:
            raise ValueError(
                "joint camera+LiDAR transfer requires extra_params['wsm'] (the camera control "
                "hint); LiDAR can only be combined with WSM."
            )
        raise ValueError(
            "LiDAR-only generation is not supported; joint camera+LiDAR transfer needs "
            "extra_params['wsm'] and extra_params['multiview']."
        )
    try:
        validate_wsm_extra_param(wsm)
    except ValueError as exc:
        raise _block_error(WSM_EXTRA_PARAM, exc) from exc
    if multiview is None:
        raise ValueError(
            "lidar + wsm requires extra_params['multiview'] with at least one camera view"
        )

    if params.height is None or params.width is None:
        raise ValueError("height and width (the resolution) are required for joint camera+LiDAR")
    for field_name in ("height", "width"):
        value = getattr(params, field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{field_name} must be a positive integer for joint camera+LiDAR, got {value!r}"
            )
    if params.num_frames is None:
        raise ValueError("num_frames is required for joint camera+LiDAR")
    num_frames = params.num_frames
    if isinstance(num_frames, bool) or not isinstance(num_frames, int):
        raise ValueError(f"num_frames must be an integer, got {num_frames!r}")
    # The camera rules, including the frame count rounded up to 1 + 4k, are the camera-only
    # path's.
    camera = resolve_multiview_request(
        prompt, params, max_views=max_views, known_cameras=known_cameras
    )
    require_joint_camera_request(camera)
    num_lidar_sweeps = joint_lidar_num_sweeps(
        camera.num_frames, camera_fps=camera.fps, lidar_fps=lidar_fps
    )

    condition = lidar.get("condition")
    count = lidar.get("num_conditional_sweeps")
    count = DEFAULT_NUM_CONDITIONAL_SWEEPS if count is None else count
    if condition is not None and not 0 < count < num_lidar_sweeps:
        raise ValueError(
            "lidar.num_conditional_sweeps must leave at least one sweep to generate: got "
            f"{count} of {num_lidar_sweeps} sweeps"
        )
    lidar_request = Cosmos3LidarRequest(
        control=lidar["control"],
        condition=condition,
        num_conditional_sweeps=int(count),
        num_lidar_sweeps=num_lidar_sweeps,
        camera_fps=camera.fps,
        lidar_fps=float(lidar_fps),
    )
    return Cosmos3JointRequest(camera=camera, lidar=lidar_request)


# ---------------------------------------------------------------------------------------------
# Joint inputs
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cosmos3LidarInputs:
    """LiDAR tensors of one joint request, on the CPU.

    Attributes:
        control: float32 ``[3, S, H, W_model]`` HD-map control, padded in time to ``S`` sweeps.
        frame_ids: int64 ``[S]`` source camera-frame IDs of the sweeps: recorded by a tar
            control, synthesized for a safetensors control, ``None`` otherwise.
        condition: float32 ``[3, P, H, W_model]`` measured target prefix (``0 < P < S``), or
            ``None``. It replaces the first ``P`` sweeps of the zero LiDAR target, which are
            clean (not denoised).
    """

    control: torch.Tensor
    frame_ids: Optional[torch.Tensor]
    condition: Optional[torch.Tensor]

    @property
    def num_condition_sweeps(self) -> int:
        return 0 if self.condition is None else int(self.condition.shape[1])


def load_joint_lidar_inputs(
    request: Cosmos3LidarRequest, projection: LidarRangeProjection
) -> Cosmos3LidarInputs:
    """Load the control (and the optional measured prefix) of a joint request.

    Raises:
        ValueError: when a LiDAR input cannot be read (unrecognized format, corrupt archive,
            array or tensor file), when the control does not hold the request's sweeps (a tar
            or safetensors control with fewer sweeps), is not a
            3-channel clip on the projection's rows, or when the measured prefix does not
            match the control.
    """
    try:
        return _load_joint_lidar_inputs(request, projection)
    except _UNREADABLE_INPUT_ERRORS as exc:
        # Read errors outside the wrapped decoder calls (for example on closing a compressed
        # stream). Their message can quote the request's bytes, so only the type is reported
        # and the chain is dropped.
        raise ValueError(
            f"Cannot read the joint camera+LiDAR inputs ({type(exc).__name__})"
        ) from None


def _load_joint_lidar_inputs(
    request: Cosmos3LidarRequest, projection: LidarRangeProjection
) -> Cosmos3LidarInputs:
    num_sweeps = request.num_lidar_sweeps
    control, recorded_ids = load_lidar_control_clip(
        request.control, max_sweeps=num_sweeps, projection=projection
    )
    if control.shape[0] != LIDAR_CHANNELS or control.shape[2] != projection.native_height:
        raise ValueError(
            f"Joint LiDAR control must be [3,T,{projection.native_height},W], got "
            f"{tuple(control.shape)}"
        )
    frame_ids = recorded_ids
    if frame_ids is None and _lidar_format(request.control, "lidar.control") == _SAFETENSORS:
        frame_ids = synthesize_lidar_frame_ids(
            num_sweeps, camera_fps=request.camera_fps, lidar_fps=request.lidar_fps
        )
    if frame_ids is not None and frame_ids.shape[0] != num_sweeps:
        raise ValueError(
            f"Joint LiDAR control needs {num_sweeps} sweeps but selected {frame_ids.shape[0]} "
            "source IDs"
        )
    condition = None
    if request.condition is not None:
        condition = load_lidar_condition_clip(
            request.condition,
            num_conditional_sweeps=request.num_conditional_sweeps,
            num_lidar_sweeps=num_sweeps,
            control_frame_ids=recorded_ids,
            projection=projection,
        )
    control = pad_sweeps(control.float(), num_sweeps)
    if condition is not None and (
        condition.ndim != 4
        or condition.shape[0] != control.shape[0]
        or condition.shape[2:] != control.shape[2:]
        or not 0 < condition.shape[1] < num_sweeps
    ):
        raise ValueError(
            "LiDAR condition must match control channels/grid and be a nonempty, proper prefix"
        )
    return Cosmos3LidarInputs(control=control, frame_ids=frame_ids, condition=condition)


__all__ = [
    "LIDAR_EXTRA_PARAM",
    "WSM_EXTRA_PARAM",
    "Cosmos3JointRequest",
    "Cosmos3LidarInputs",
    "Cosmos3LidarRequest",
    "LidarRangeProjection",
    "circular_pad_range_view",
    "joint_lidar_num_sweeps",
    "list_rangemap_sweep_ids",
    "load_joint_lidar_inputs",
    "load_lidar_condition_clip",
    "load_lidar_control_clip",
    "load_rangemap_tar",
    "normalize_intensity_values",
    "pad_sweeps",
    "prepare_range_view",
    "rasterize_sparse_frame",
    "require_joint_control_frame_ids",
    "resolve_joint_lidar_request",
    "synthesize_lidar_frame_ids",
    "validate_lidar_extra_param",
    "validate_wsm_extra_param",
]
