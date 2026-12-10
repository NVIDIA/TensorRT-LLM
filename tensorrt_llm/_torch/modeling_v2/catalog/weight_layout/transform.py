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
"""Pure-PyTorch orthogonal weight transform primitives and layout bundle helpers.

Layout steps consume one tensor. The shard preparation helpers slice and pad
column-parallel or row-parallel checkpoint tensors before those steps run.
Joint transforms explicitly consume and return a weight/scale pair.
Domain-specific layout bundles (such as ``MoEWeightLayout`` in
``catalog/weight_layout/moe/spec.py``) build on top of these primitives and
share ``layout_to_dict``, ``layout_fingerprint``, and ``layout_diff_summary``.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from itertools import zip_longest
from typing import Literal, Protocol, runtime_checkable

import torch

from tensorrt_llm.math_utils import ceil_div, pad_up

__all__ = [
    "AffineScale",
    "BitPack",
    "BitPermute",
    "BitReencode",
    "BitUnpack",
    "CastValue",
    "DtypeView",
    "JointTransform",
    "LutPermute",
    "Pad",
    "RepeatInterleave",
    "ReshapePermute",
    "ResmoothFP8ToUE8M0",
    "StridedView",
    "TransformPrimitive",
    "WeightTransform",
    "block_row_shuffle",
    "interleave_col_major",
    "interleave_rows",
    "layout_diff_summary",
    "layout_fingerprint",
    "layout_to_dict",
    "marlin_nvfp4_repack_perm",
    "prepare_column_parallel_shards",
    "prepare_row_parallel_shard",
    "round_up",
    "swap_halves",
    "swizzle_128x4",
    "tp_shard",
    "transpose_2d",
    "utccp_4x32_to_32x4",
]

_Context = Mapping[str, float | torch.Tensor]
_UE8M0_MIN = 2.0**-127
_UE8M0_MAX = 2.0**127


def _dtype_name(dt: torch.dtype | None) -> str | None:
    return None if dt is None else str(dt).removeprefix("torch.")


def round_up(n: int, align: int) -> int:
    """Round a non-negative size up to a positive alignment."""
    if n < 0 or align < 1:
        raise ValueError(f"Expected a non-negative size and positive alignment, got {n}, {align}")
    return pad_up(n, align)


def _normalize_axis(axis: int, ndim: int) -> int:
    if not -ndim <= axis < ndim:
        raise ValueError(f"Axis {axis} is out of range for a rank-{ndim} tensor")
    return axis % ndim


def _validate_permutation(perm: Sequence[int], size: int) -> None:
    if sorted(perm) != list(range(size)):
        raise ValueError(f"Expected a permutation of 0 through {size - 1}, got {perm}")


def _check_shape(x: torch.Tensor, expected: Sequence[int]) -> None:
    if tuple(x.shape) != tuple(expected):
        raise ValueError(f"Expected shape {tuple(expected)}, got {tuple(x.shape)}")


def _check_dtype(
    x: torch.Tensor, expected: torch.dtype, role: str, aliases: tuple[torch.dtype, ...] = ()
) -> None:
    if x.dtype != expected and x.dtype not in aliases:
        accepted = " or ".join(map(str, (expected, *aliases)))
        raise TypeError(f"Expected {role} dtype {accepted}, got {x.dtype}")


def _serialize_layout(value: object) -> str:
    return json.dumps(_value_to_dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint(fields: dict[str, object]) -> str:
    return hashlib.sha256(_serialize_layout(fields).encode()).hexdigest()[:16]


class TransformPrimitive(Protocol):
    """Single-tensor pure-PyTorch primitive."""

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor: ...

    def to_dict(self) -> dict[str, object]: ...


class JointTransform(Protocol):
    """Multi-tensor coupled transform (e.g., joint weight + scale requantization)."""

    def apply_pair(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        ctx: _Context | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def to_dict(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class Pad:
    """Pad high ends of specified dimensions.

    Specify each axis at most once in each field. Exact sizes override alignment targets.

    Example:
        >>> x = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int8)
        >>> pad = Pad(aligns=((-2, 4), (-1, 8)), exact_sizes=((-1, 3),), value=-1)
        >>> pad.apply(x).tolist()
        [[1, 2, -1], [3, 4, -1], [5, 6, -1], [-1, -1, -1]]
    """

    aligns: tuple[tuple[int, int], ...] = ()
    exact_sizes: tuple[tuple[int, int], ...] = ()
    value: int | float = 0

    def _padding(self, shape: Sequence[int]) -> list[int]:
        ndim = len(shape)
        pads = [0] * (2 * ndim)
        aligned_axes: set[int] = set()
        for dim, align in self.aligns:
            axis = _normalize_axis(dim, ndim)
            if axis in aligned_axes:
                raise ValueError(f"Duplicate Pad alignment for axis {axis}")
            aligned_axes.add(axis)
            pads[2 * (ndim - 1 - axis) + 1] = round_up(shape[axis], align) - shape[axis]
        exact_axes: set[int] = set()
        for dim, target in self.exact_sizes:
            axis = _normalize_axis(dim, ndim)
            if axis in exact_axes:
                raise ValueError(f"Duplicate Pad exact size for axis {axis}")
            exact_axes.add(axis)
            if target < shape[axis]:
                raise ValueError(f"Pad cannot shrink axis {dim} from {shape[axis]} to {target}")
            pads[2 * (ndim - 1 - axis) + 1] = target - shape[axis]
        return pads

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        pads = self._padding(x.shape)
        if not any(pads):
            return x
        if (
            x.dtype in (torch.int64, torch.uint64)
            and isinstance(self.value, int)
            and abs(self.value) > 2**53
        ):
            # functional.pad passes the fill through a double and can round large integers.
            shape = tuple(size + pad for size, pad in zip(x.shape, pads[1::2][::-1], strict=True))
            out = x.new_full(shape, self.value)
            out[tuple(slice(0, size) for size in x.shape)].copy_(x)
            return out
        return torch.nn.functional.pad(x, pads, value=self.value)

    def to_dict(self) -> dict[str, object]:
        value: object = self.value
        if isinstance(self.value, float) and not math.isfinite(self.value):
            value = {"float64_bits": struct.pack(">d", self.value).hex()}
        return {
            "op": "Pad",
            "aligns": [list(p) for p in self.aligns],
            "exact_sizes": [list(p) for p in self.exact_sizes],
            "value": value,
        }


@dataclass(frozen=True)
class RepeatInterleave:
    """Replicate each element along an axis, optionally cropping to ``exact_size``.

    Example:
        >>> x = torch.tensor([[10, 20], [30, 40]], dtype=torch.uint8)
        >>> RepeatInterleave(repeats=3, axis=-2, exact_size=5).apply(x).tolist()
        [[10, 20], [10, 20], [10, 20], [30, 40], [30, 40]]
    """

    repeats: int
    axis: int = -1
    exact_size: int | None = None

    def __post_init__(self) -> None:
        if self.repeats < 1:
            raise ValueError(f"RepeatInterleave requires repeats >= 1, got {self.repeats}")
        if self.exact_size is not None and self.exact_size < 0:
            raise ValueError(f"RepeatInterleave requires exact_size >= 0, got {self.exact_size}")

    def _target_size(self, orig_len: int) -> int:
        full = orig_len * self.repeats
        if self.exact_size is None:
            return full
        if orig_len == 0:
            if self.exact_size != 0:
                raise ValueError(
                    f"RepeatInterleave cannot produce exact_size={self.exact_size} "
                    "from an empty axis"
                )
            return 0
        if self.exact_size > full:
            raise ValueError(
                f"RepeatInterleave exact_size={self.exact_size} exceeds repeated extent {full} "
                f"for input length {orig_len} and repeats={self.repeats}"
            )
        return self.exact_size

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        d = _normalize_axis(self.axis, x.ndim)
        pre, orig_len, post = x.shape[:d], x.shape[d], x.shape[d + 1 :]
        target = self._target_size(orig_len)
        if self.repeats == 1 and target == orig_len:
            return x.contiguous()
        expanded = (
            x.unsqueeze(d + 1)
            .expand(*pre, orig_len, self.repeats, *post)
            .contiguous()
            .reshape(*pre, orig_len * self.repeats, *post)
        )
        if target != orig_len * self.repeats:
            expanded = expanded.narrow(d, 0, target)
        return expanded.contiguous()

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "RepeatInterleave",
            "repeats": self.repeats,
            "axis": self.axis,
            "exact_size": self.exact_size,
        }


@dataclass(frozen=True)
class ReshapePermute:
    """Factorize trailing dimensions, permute factor axes, and regroup output dimensions.

    Args:
        in_factors: Per-axis factorization for the last ``len(in_factors)`` dimensions.
            At most one ``-1`` per axis denotes the inferred quotient.
        perm: Permutation over the flattened list of all factor axes.
        out_groups: Consecutive groups of permuted factor axes to flatten. Defaults
            to matching the number of factors in each input axis.
        preserve_shape: Flatten the permuted factors back to the original shape.

    Example:
        >>> # Interleave two 2-row halves [u0, u1; g0, g1] -> [u0, g0, u1, g1]:
        >>> x = torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]])
        >>> step = ReshapePermute(in_factors=((2, -1), (-1,)), perm=(1, 0, 2), preserve_shape=True)
        >>> step.apply(x).tolist()
        [[10, 11], [30, 31], [20, 21], [40, 41]]
    """

    in_factors: tuple[tuple[int, ...], ...]
    perm: tuple[int, ...]
    out_groups: tuple[tuple[int, ...], ...] | None = None
    preserve_shape: bool = False

    def __post_init__(self) -> None:
        factor_count = sum(map(len, self.in_factors))
        _validate_permutation(self.perm, factor_count)
        if not self.in_factors or any(
            not factors or factors.count(-1) > 1 or any(f < -1 or f == 0 for f in factors)
            for factors in self.in_factors
        ):
            raise ValueError(
                f"Expected positive factors with at most one -1 per axis, got {self.in_factors}"
            )
        if self.out_groups is not None:
            groups = self.out_groups
            if (
                self.preserve_shape
                or not all(groups)
                or tuple(axis for group in groups for axis in group) != tuple(range(factor_count))
            ):
                raise ValueError("out_groups must partition permuted axes in order")

    def _resolve(
        self, shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        rank = len(self.in_factors)
        if rank > len(shape):
            raise ValueError(f"Expected rank at least {rank}, got shape {shape}")
        pre = shape[:-rank]
        tail = shape[-rank:]
        flat_in: list[int] = []
        for size, factors in zip(tail, self.in_factors, strict=True):
            known = math.prod(f for f in factors if f != -1)
            if -1 in factors:
                if size % known:
                    raise ValueError(f"Dimension {size} is not divisible by factor product {known}")
                flat_in.extend(size // known if f == -1 else f for f in factors)
            else:
                if size != known:
                    raise ValueError(f"Dimension {size} does not equal factor product {known}")
                flat_in.extend(factors)
        if self.preserve_shape:
            return pre, tuple(flat_in), tail

        permuted_dims = [flat_in[p] for p in self.perm]
        if self.out_groups is None:
            out_tail = []
            pos = 0
            for factors in self.in_factors:
                out_tail.append(math.prod(permuted_dims[pos : pos + len(factors)]))
                pos += len(factors)
        else:
            out_tail = [math.prod(permuted_dims[i] for i in group) for group in self.out_groups]
        return pre, tuple(flat_in), tuple(out_tail)

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        pre, flat_in, out_tail = self._resolve(tuple(x.shape))
        p_len = len(pre)
        y = x.reshape(*pre, *flat_in)
        full_perm = tuple(range(p_len)) + tuple(p_len + p for p in self.perm)
        return y.permute(*full_perm).contiguous().reshape(*pre, *out_tail)

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "ReshapePermute",
            "in_factors": [list(g) for g in self.in_factors],
            "perm": list(self.perm),
            "out_groups": None if self.out_groups is None else [list(g) for g in self.out_groups],
            "preserve_shape": self.preserve_shape,
        }


# --- Named Constructors over ReshapePermute (readability without multiplying primitive classes) ---


def transpose_2d() -> ReshapePermute:
    """Transpose the trailing matrix dimensions."""
    return ReshapePermute(
        in_factors=((-1,), (-1,)),
        perm=(1, 0),
        out_groups=((0,), (1,)),
    )


def swap_halves(axis: int = -2) -> LutPermute:
    """Swap [a; b] <-> [b; a] along axis (e.g. SM107 CuteDSL [w3;w1] -> [w1;w3])."""
    return LutPermute(perm=(1, 0), axis=axis, mode="chunks")


def interleave_rows(tile_size: int, axis: int = -2) -> ReshapePermute:
    """Interleave two concatenated halves [h0; h1] in chunks of tile_size.

    Equivalent to (2, H//T, T) -> (H//T, 2, T). Matches TRTLLM-Gen / CuteDSL
    interleave_linear_and_gate (tile_size=1, 8, 16, 32, 64) & reorder_rows_for_gated_act_gemm.
    """
    if axis == -2:
        return ReshapePermute(
            in_factors=((2, -1, tile_size), (-1,)),
            perm=(1, 0, 2, 3),
            preserve_shape=True,
        )
    if axis == -1:
        return ReshapePermute(
            in_factors=((2, -1, tile_size),),
            perm=(1, 0, 2),
            preserve_shape=True,
        )
    raise ValueError(f"Unsupported axis={axis}")


def block_row_shuffle(
    tile_factors: tuple[int, ...], perm: tuple[int, ...], axis: int = -2
) -> ReshapePermute:
    """Shuffle rows inside each epilogue tile (TRTLLM-Gen shuffle_matrix_a / shuffle_matrix_sf_a)."""
    k = len(tile_factors)
    if axis == -2:
        full_p = (0,) + tuple(1 + p for p in perm) + (1 + k,)
        return ReshapePermute(
            in_factors=((-1, *tile_factors), (-1,)),
            perm=full_p,
            preserve_shape=True,
        )
    if axis == -1:
        full_p = (0,) + tuple(1 + p for p in perm)
        return ReshapePermute(
            in_factors=((-1, *tile_factors),),
            perm=full_p,
            preserve_shape=True,
        )
    raise ValueError(f"Unsupported axis={axis}")


def swizzle_128x4(row_tile: int = 128, col_tile: int = 4, sub_rows: int = 32) -> ReshapePermute:
    """2D block-scale swizzle matching block_scale_interleave / CuTe 128x4 SF layout.

    The default tile indexes ``[..., M//128, 4, 32, K//4, 4]`` in
    ``(0, 3, 2, 1, 4)`` axis order before flattening back to ``[..., M, K]``.
    """
    if sub_rows < 1 or row_tile % sub_rows:
        raise ValueError("row_tile must be a multiple of positive sub_rows")
    groups = row_tile // sub_rows
    return ReshapePermute(
        in_factors=((-1, groups, sub_rows), (-1, col_tile)),
        perm=(0, 3, 2, 1, 4),
        preserve_shape=True,
    )


def utccp_4x32_to_32x4() -> ReshapePermute:
    """SM100 DeepGEMM UTCCP scale reorder inside 128-row chunks: (4, 32) -> (32, 4) along axis -2."""
    return ReshapePermute(
        in_factors=((-1, 4, 32), (-1,)),
        perm=(0, 2, 1, 3),
        preserve_shape=True,
    )


def marlin_nvfp4_repack_perm() -> ReshapePermute:
    """Marlin 4-bit repack (marlin_repack.cu:134-236) expressed as ONE 8-mode ReshapePermute."""
    return ReshapePermute(
        in_factors=((-1, 2, 4, 2), (-1, 4, 2, 8)),
        perm=(0, 4, 7, 2, 5, 3, 6, 1),
        out_groups=((0,), (1, 2, 3, 4, 5, 6, 7)),
    )


def interleave_col_major(columns_interleaved: int, rows_per_col_tile: int) -> ReshapePermute:
    """CUTLASS mixed-GEMM interleave_column_major_tensor: [N/I, I, K/R, R] -> [N/I, K/R, I, R]."""
    return ReshapePermute(
        in_factors=((-1, columns_interleaved), (-1, rows_per_col_tile)),
        perm=(0, 2, 1, 3),
        preserve_shape=True,
    )


@dataclass(frozen=True)
class LutPermute:
    """Arbitrary bijective lookup-table permutation over tiles along an axis.

    Handles finite LUT permutations (Marlin 64/32-element scale_perm, CUTLASS LDSM
    row permutation, register nibble reorder, [w3;w1] <-> [w1;w3] half swap).

    Example:
        >>> x = torch.tensor([10, 11, 12, 20, 21, 22])
        >>> LutPermute(perm=(2, 0, 1), mode="tile").apply(x).tolist()
        [12, 10, 11, 22, 20, 21]
        >>> LutPermute(perm=(1, 0), mode="chunks").apply(x).tolist()
        [20, 21, 22, 10, 11, 12]
    """

    perm: tuple[int, ...]
    axis: int = -1
    mode: Literal["tile", "chunks"] = "tile"

    def __post_init__(self) -> None:
        if not self.perm:
            raise ValueError("The LUT must have at least one index")
        _validate_permutation(self.perm, len(self.perm))
        if self.mode not in ("tile", "chunks"):
            raise ValueError(f"Unknown LutPermute mode {self.mode}")

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        d = _normalize_axis(self.axis, x.ndim)
        pre, n, post = x.shape[:d], x.shape[d], x.shape[d + 1 :]
        tile = len(self.perm)
        if n % tile != 0:
            raise ValueError(f"Axis {self.axis} size {n} not divisible by LUT size {tile}")
        idx = torch.tensor(self.perm, dtype=torch.long, device=x.device)
        if self.mode == "chunks":
            # Split axis into `tile` equal chunks and reorder the chunks (e.g. swap 2 halves)
            y = x.reshape(*pre, tile, n // tile, *post)
            y = torch.index_select(y, d, idx)
            return y.reshape(*pre, n, *post).contiguous()
        y = x.reshape(*pre, n // tile, tile, *post)
        y = torch.index_select(y, d + 1, idx)
        return y.reshape(*pre, n, *post).contiguous()

    def to_dict(self) -> dict[str, object]:
        return {"op": "LutPermute", "perm": list(self.perm), "axis": self.axis, "mode": self.mode}


def _integer_info(dtype: torch.dtype) -> torch.iinfo:
    try:
        return torch.iinfo(dtype)
    except TypeError as error:
        raise TypeError(f"Expected an integer dtype, got {dtype}") from error


def _pack_factor(bits: int, dtype: torch.dtype) -> int:
    width = _integer_info(dtype).bits
    if not 0 < bits <= 32 or width % bits:
        raise ValueError(f"Field width {bits} must be between 1 and 32 and divide {width}")
    return width // bits


def _field_mask(bits: int, dtype: torch.dtype) -> int:
    mask = (1 << bits) - 1
    if mask > _integer_info(dtype).max:
        raise ValueError(f"Dtype {dtype} cannot represent all {bits}-bit fields")
    return mask


def _bit_shifts(factor: int, bits: int, msb_first: bool) -> range:
    shifts = range(0, factor * bits, bits)
    return shifts[::-1] if msb_first else shifts


@dataclass(frozen=True)
class BitPack:
    """Pack sub-byte elements (e.g. 2x4-bit -> uint8, 8x4-bit -> int32) along axis.

    Example:
        >>> x = torch.tensor([[0x1, 0xA, 0x2, 0xB]], dtype=torch.uint8)
        >>> [hex(b) for b in BitPack(bits=4, dst_dtype=torch.uint8).apply(x)[0].tolist()]
        ['0xa1', '0xb2']
        >>> [hex(b) for b in BitPack(bits=4, msb_first=True).apply(x)[0].tolist()]
        ['0x1a', '0x2b']
    """

    bits: int = 4
    dst_dtype: torch.dtype = torch.uint8
    axis: int = -1
    msb_first: bool = False

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        pack_factor = _pack_factor(self.bits, self.dst_dtype)
        mask = _field_mask(self.bits, x.dtype)
        d = _normalize_axis(self.axis, x.ndim)
        pre, n, post = x.shape[:d], x.shape[d], x.shape[d + 1 :]
        if n % pack_factor:
            raise ValueError(f"Dimension {n} is not divisible by pack factor {pack_factor}")
        vals = x.to(torch.int64).reshape(*pre, n // pack_factor, pack_factor, *post)
        if not x.is_meta and bool(((vals < 0) | (vals > mask)).any()):
            raise ValueError(f"BitPack input values must fit in {self.bits} unsigned bits")

        out = torch.zeros((*pre, n // pack_factor, *post), dtype=torch.int64, device=x.device)
        for i, shift in enumerate(_bit_shifts(pack_factor, self.bits, self.msb_first)):
            out |= vals.select(d + 1, i) << shift
        return out.to(self.dst_dtype).contiguous()

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "BitPack",
            "bits": self.bits,
            "dst_dtype": _dtype_name(self.dst_dtype),
            "axis": self.axis,
            "msb_first": self.msb_first,
        }


@dataclass(frozen=True)
class BitUnpack:
    """Unpack packed elements along axis into uint8 nibbles/sub-bytes.

    Example:
        >>> y = torch.tensor([[0xA1, 0xB2]], dtype=torch.uint8)
        >>> [hex(v) for v in BitUnpack(bits=4, out_dtype=torch.uint8).apply(y)[0].tolist()]
        ['0x1', '0xa', '0x2', '0xb']
    """

    bits: int = 4
    axis: int = -1
    msb_first: bool = False
    out_dtype: torch.dtype = torch.uint8

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        pack_factor = _pack_factor(self.bits, x.dtype)
        mask = _field_mask(self.bits, self.out_dtype)
        d = _normalize_axis(self.axis, x.ndim)
        pre, n_packed, post = x.shape[:d], x.shape[d], x.shape[d + 1 :]
        raw = x.to(torch.int64)
        chunks = [
            (raw >> shift) & mask for shift in _bit_shifts(pack_factor, self.bits, self.msb_first)
        ]
        stacked = torch.stack(chunks, dim=d + 1)
        return stacked.reshape(*pre, n_packed * pack_factor, *post).to(self.out_dtype).contiguous()

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "BitUnpack",
            "bits": self.bits,
            "axis": self.axis,
            "msb_first": self.msb_first,
            "out_dtype": _dtype_name(self.out_dtype),
        }


@dataclass(frozen=True)
class BitPermute:
    """Permute bits within each little-endian 16- or 32-bit word of the byte stream.

    ``bit_perm[dst]`` selects the source bit index placed at destination bit ``dst``.

    Example:
        >>> # Rotate each 16-bit word left by 4 bits (0x1234 -> 0x2341):
        >>> x = torch.tensor([0x1234, 0x0123], dtype=torch.int16)
        >>> step = BitPermute(bit_perm=(*range(12, 16), *range(0, 12)), word_bits=16)
        >>> [hex(w) for w in step.apply(x).tolist()]
        ['0x2341', '0x1230']
    """

    bit_perm: tuple[int, ...]
    word_bits: int = 16

    def __post_init__(self) -> None:
        if self.word_bits not in (16, 32):
            raise ValueError("BitPermute supports 16- and 32-bit words")
        _validate_permutation(self.bit_perm, self.word_bits)

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        bytes_per_word = self.word_bits // 8
        if x.numel() * x.element_size() % bytes_per_word:
            raise ValueError(f"BitPermute needs whole {self.word_bits}-bit words")
        raw = DtypeView(torch.uint8).apply(x.reshape(-1))
        byte_columns = raw.reshape(-1, bytes_per_word).to(torch.int64).unbind(dim=1)
        words = torch.zeros_like(byte_columns[0])
        for byte, shift in zip(byte_columns, range(0, self.word_bits, 8), strict=True):
            words |= byte << shift

        out = torch.zeros_like(words)
        for dst_b, src_b in enumerate(self.bit_perm):
            out |= ((words >> src_b) & 1) << dst_b
        res = torch.stack([(out >> shift) & 0xFF for shift in range(0, self.word_bits, 8)], dim=-1)
        res = res.to(torch.uint8)
        return res.reshape(-1).view(x.dtype).reshape(x.shape)

    def to_dict(self) -> dict[str, object]:
        return {"op": "BitPermute", "bit_perm": list(self.bit_perm), "word_bits": self.word_bits}


@dataclass(frozen=True)
class DtypeView:
    """Bit-preserving reinterpret dtype view (float8_e4m3fn <-> uint8, uint8 <-> int64/int32).

    Example:
        >>> x = torch.tensor([[0x01, 0x02, 0x03, 0x04]], dtype=torch.uint8)
        >>> y = DtypeView(torch.int32).apply(x)
        >>> (y.shape, y.dtype, hex(int(y.item())))
        (torch.Size([1, 1]), torch.int32, '0x4030201')
    """

    dst_dtype: torch.dtype

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        source_size = x.element_size()
        target_size = self.dst_dtype.itemsize
        if source_size != target_size and x.ndim == 0:
            raise ValueError("DtypeView with different element widths requires a last axis")
        if source_size < target_size and x.size(-1) * source_size % target_size:
            raise ValueError(
                "DtypeView row width must be divisible by the destination element width"
            )
        contiguous = x.contiguous()
        if source_size != target_size:
            alignment = max(1, target_size // source_size)
            # Empty and singleton axes may have arbitrary strides even on contiguous tensors.
            if contiguous.stride(-1) != 1 or any(
                s % alignment for s in (contiguous.storage_offset(), *contiguous.stride()[:-1])
            ):
                if contiguous.numel() == 0:
                    width = x.size(-1) * source_size // target_size
                    return x.new_empty((*x.shape[:-1], width), dtype=self.dst_dtype)
                contiguous = contiguous.clone(memory_format=torch.contiguous_format)
        return contiguous.view(self.dst_dtype)

    def to_dict(self) -> dict[str, object]:
        return {"op": "DtypeView", "dst_dtype": _dtype_name(self.dst_dtype)}


@dataclass(frozen=True)
class StridedView:
    """Explicit shape/stride layout view (zero-copy or physical TMA stride allocation).

    Modes:
      - "reshape": contiguous reshape to target_shape
      - "transpose_2d": zero-copy transpose of the trailing matrix dimensions
      - "permute_view": zero-copy permute (e.g. FlashInfer B12x 6D MMA view)
      - "mn_major": logical [..., M, K] in a physical [..., K, padded_M] buffer.
        The column stride stays padded_M even when K is 1. M must be positive.

    Example:
        >>> x = torch.tensor([[1, 2], [3, 4], [5, 6]])
        >>> y = StridedView("mn_major", alignment=4).apply(x)
        >>> (y.shape, y.stride(), y.tolist())
        (torch.Size([3, 2]), (1, 4), [[1, 2], [3, 4], [5, 6]])
    """

    mode: Literal["reshape", "transpose_2d", "permute_view", "mn_major"]
    target_shape: tuple[int, ...] = ()
    perm: tuple[int, ...] = ()
    alignment: int = 1

    def __post_init__(self) -> None:
        if self.mode == "permute_view":
            _validate_permutation(self.perm, len(self.perm))
        elif self.perm:
            raise ValueError("StridedView perm only applies to permute_view")
        if self.mode != "reshape" and self.target_shape:
            raise ValueError("StridedView target_shape only applies to reshape")
        if self.alignment < 1 or (self.mode != "mn_major" and self.alignment != 1):
            raise ValueError("StridedView alignment must be positive and only applies to mn_major")
        if self.mode not in ("reshape", "transpose_2d", "permute_view", "mn_major"):
            raise ValueError(f"Unknown StridedView mode {self.mode}")

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        if self.mode == "reshape":
            return x.contiguous().reshape(self.target_shape)
        if self.mode == "transpose_2d":
            return x.transpose(-2, -1)
        if self.mode == "permute_view":
            if len(self.perm) != x.ndim:
                raise ValueError(f"Expected rank {len(self.perm)}, got shape {tuple(x.shape)}")
            return x.permute(self.perm)

        if x.ndim < 2:
            raise ValueError("StridedView mn_major needs at least two dimensions")
        pre, m, k = x.shape[:-2], x.size(-2), x.size(-1)
        if m == 0:
            raise ValueError("StridedView mn_major requires a positive row count")
        buf = x.new_zeros((*pre, k, round_up(m, self.alignment)))
        view = buf[..., :m].transpose(-2, -1)
        return view.copy_(x)

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "StridedView",
            "mode": self.mode,
            "target_shape": list(self.target_shape),
            "perm": list(self.perm),
            **({"alignment": self.alignment} if self.alignment != 1 else {}),
        }


@dataclass(frozen=True)
class AffineScale:
    """Multiply or divide values by a constant or named context tensor.

    When ``factor_axis`` is set, a 1D factor indexes that input axis. Scalars
    and explicitly broadcast-shaped factors keep their ordinary semantics.

    Example:
        >>> x = torch.tensor([[2.0, 4.0], [10.0, 20.0]], dtype=torch.float32)
        >>> step = AffineScale("alpha", op="div", factor_axis=0, output_dtype=torch.bfloat16)
        >>> y = step.apply(x, ctx={"alpha": torch.tensor([2.0, 10.0])})
        >>> (y.dtype, y.tolist())
        (torch.bfloat16, [[1.0, 2.0], [1.0, 2.0]])
    """

    factor: float | str
    op: Literal["mul", "div"] = "mul"
    compute_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    factor_axis: int | None = None

    def __post_init__(self) -> None:
        if self.op not in ("mul", "div"):
            raise ValueError(f"Unknown AffineScale operator {self.op}")

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        if isinstance(self.factor, str):
            if ctx is None or self.factor not in ctx:
                raise KeyError(f"Missing AffineScale factor {self.factor!r}")
            factor = ctx[self.factor]
        else:
            factor = self.factor
        values = x.to(self.compute_dtype or x.dtype)
        if isinstance(factor, torch.Tensor):
            if self.factor_axis is not None and factor.ndim == 1 and factor.numel() != 1:
                axis = _normalize_axis(self.factor_axis, x.ndim)
                if factor.numel() != x.size(axis):
                    raise ValueError(
                        f"AffineScale factor {self.factor!r} needs {x.size(axis)} values "
                        f"for axis {self.factor_axis}, got {factor.numel()}"
                    )
                shape = [1] * x.ndim
                shape[axis] = x.size(axis)
                factor = factor.reshape(shape)
            if self.compute_dtype is not None:
                factor = factor.to(self.compute_dtype)
        out = values * factor if self.op == "mul" else values / factor
        return out.to(self.output_dtype or x.dtype)

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "AffineScale",
            "factor": _value_to_dict(self.factor),
            "arith": self.op,
            "compute_dtype": _dtype_name(self.compute_dtype),
            "output_dtype": _dtype_name(self.output_dtype),
            **({"factor_axis": self.factor_axis} if self.factor_axis is not None else {}),
        }


@dataclass(frozen=True)
class CastValue:
    """Numeric dtype conversion (distinct from bit-preserving DtypeView).

    Example:
        >>> x = torch.tensor([1.75, 96.0], dtype=torch.float8_e4m3fn)
        >>> CastValue(torch.uint8).apply(x).tolist()
        [1, 96]
        >>> DtypeView(torch.uint8).apply(x).tolist()
        [62, 108]
    """

    dst_dtype: torch.dtype

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        return x.to(self.dst_dtype)

    def to_dict(self) -> dict[str, object]:
        return {"op": "CastValue", "dst_dtype": _dtype_name(self.dst_dtype)}


@dataclass(frozen=True)
class BitReencode:
    """Explicit bit-level format or signed-bias re-encoding.

    Example:
        >>> s = torch.tensor([-128, 0, 127], dtype=torch.int8)
        >>> BitReencode("add_unsigned_bias_i8").apply(s).view(torch.uint8).tolist()
        [0, 128, 255]
        >>> scales = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float32)
        >>> BitReencode("fp32_to_ue8m0").apply(scales).tolist()
        [126, 127, 129]
    """

    kind: Literal[
        "add_unsigned_bias_i8",
        "add_unsigned_bias_i4",
        "fp8_s1e4m3_to_marlin_s0e5m3",
        "e8m0_to_ue5m3",
        "fp32_exponent",
        "fp32_to_ue8m0",
    ]

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        if self.kind in ("add_unsigned_bias_i8", "add_unsigned_bias_i4"):
            if x.dtype not in (torch.int8, torch.uint8):
                raise TypeError(f"{self.kind} requires int8 or uint8 storage, got {x.dtype}")
            mask = 0x80 if self.kind == "add_unsigned_bias_i8" else 0x88
            return (x.contiguous().view(torch.uint8) ^ mask).view(x.dtype)
        if self.kind == "fp8_s1e4m3_to_marlin_s0e5m3":
            if x.dtype not in (torch.float8_e4m3fn, torch.float16):
                raise TypeError(f"Marlin scale requires E4M3 or its FP16 values, got {x.dtype}")
            half_bits = (x.to(torch.float16) * (2**7)).view(torch.int16)
            # Shift away the sign bit and retain the next eight bits from the FP16 value.
            return (half_bits >> 7).to(torch.uint8).view(torch.float8_e4m3fn).contiguous()
        if self.kind == "e8m0_to_ue5m3":
            if x.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise TypeError(f"E8M0 codes require uint8 or float8_e8m0fnu, got {x.dtype}")
            exponent = x.contiguous().view(torch.uint8).to(torch.int32) - 127
            if not x.is_meta and bool((exponent > 16).any()):
                raise ValueError("E8M0 scale above 2**16 (or NaN) cannot be represented in UE5M3")
            normal = (exponent + 15) << 3
            subnormal = 1 << (exponent + 17).clamp(0, 2)
            return torch.where(
                exponent >= -14, normal, torch.where(exponent >= -17, subnormal, 0)
            ).to(torch.uint8)
        if self.kind == "fp32_exponent":
            _check_dtype(x, torch.float32, "scale")
            return (x.contiguous().view(torch.int32) >> 23).to(torch.uint8)
        if self.kind == "fp32_to_ue8m0":
            _check_dtype(x, torch.float32, "scale")
            bits = x.clamp_min(_UE8M0_MIN).view(torch.int32)
            exponent = (bits >> 23) & 0xFF
            # Round up to a power of two and saturate to the largest finite exponent.
            round_up_bit = ((bits & 0x7FFFFF) != 0).to(torch.int32)
            codes = (exponent + round_up_bit).clamp_max(254)
            # The smallest UE8M0 power of two is an FP32 subnormal with mantissa 0x400000.
            codes = torch.where(bits == 0x400000, 0, codes)
            # The native scale packer emits the reserved code for nonfinite values.
            return torch.where(torch.isfinite(x), codes, 0xFF).to(torch.uint8)
        raise ValueError(f"Unknown BitReencode kind={self.kind}")

    def to_dict(self) -> dict[str, object]:
        return {"op": "BitReencode", "kind": self.kind}


def _ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.ceil(torch.log2(x)))


@dataclass(frozen=True)
class ResmoothFP8ToUE8M0:
    """Requantize FP8 per block and return power-of-two scales in FP32.

    Example:
        >>> w = torch.tensor([[64.0, 128.0], [128.0, 256.0]], dtype=torch.float8_e4m3fn)
        >>> s = torch.tensor([[3.0]], dtype=torch.float32)
        >>> new_w, new_s = ResmoothFP8ToUE8M0(block_m=2, block_k=2).apply_pair(w, s)
        >>> (new_w.float().tolist(), new_s.tolist())
        ([[96.0, 192.0], [192.0, 384.0]], [[2.0]])
    """

    block_m: int = 128
    block_k: int = 128
    scale_min: float = 1e-4
    fp8_max: float = 448.0

    def __post_init__(self) -> None:
        if self.block_m < 1 or self.block_k < 1:
            raise ValueError("ResmoothFP8ToUE8M0 block dimensions must be positive")
        if not 0 < self.scale_min <= torch.finfo(torch.float32).max:
            raise ValueError("ResmoothFP8ToUE8M0 scale_min must be positive and within FP32 range")
        if not 0 < self.fp8_max <= torch.finfo(torch.float8_e4m3fn).max:
            raise ValueError("ResmoothFP8ToUE8M0 fp8_max must be positive and within E4M3FN range")
        # An all-zero block uses the floor. Check the resulting scale in the
        # computation dtype so its reciprocal is finite even for that block.
        floor = torch.tensor(self.scale_min, dtype=torch.float32, device="cpu")
        min_scale = float(_ceil_pow2(floor / self.fp8_max))
        if not _UE8M0_MIN <= min_scale <= _UE8M0_MAX:
            raise ValueError(
                "ResmoothFP8ToUE8M0 scale_min must yield a finite, invertible UE8M0 scale"
            )

    def apply_pair(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        ctx: _Context | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resmooth blocks with the native FP32 arithmetic and round back to FP8.

        The dequantized product can overflow FP32 even for finite inputs.
        The FP32 logarithm can round to an integer at a power-of-two boundary
        before the ceiling is applied.

        Args:
            weight: Float8 E4M3FN tensor of shape ``[..., M, K]``.
            scale: Float32 tensor of shape ``[..., scale_M, scale_K]`` covering the blocks.
            ctx: Unused by this transform.
        """
        _check_dtype(weight, torch.float8_e4m3fn, "weight")
        _check_dtype(scale, torch.float32, "scale")
        if weight.ndim < 2 or weight.shape[:-2] != scale.shape[:-2] or scale.ndim != weight.ndim:
            raise ValueError(
                "Weight and scale need two trailing axes and matching batch dimensions"
            )
        if weight.device != scale.device:
            raise ValueError("Weight and scale must be on the same device")
        pre = weight.shape[:-2]
        m, k = weight.shape[-2:]
        bm, bk = self.block_m, self.block_k
        mb, kb = ceil_div(m, bm), ceil_div(k, bk)
        if scale.size(-2) < mb or scale.size(-1) < kb:
            raise ValueError(f"Scale shape {tuple(scale.shape)} does not cover {mb}x{kb} blocks")
        if weight.numel() == 0:
            return weight.clone(), scale.clone()

        padded = torch.nn.functional.pad(weight.float(), (0, kb * bk - k, 0, mb * bm - m))
        blocks = padded.reshape(*pre, mb, bm, kb, bk)
        block_scale_shape = (*pre, mb, 1, kb, 1)
        old_scales = scale[..., :mb, :kb].reshape(block_scale_shape)
        dequantized = blocks * old_scales
        # Triton's max reduction ignores NaNs. Keep infinities from FP32 overflow.
        amax = dequantized.abs().nan_to_num_(nan=0.0, posinf=math.inf).amax(dim=(-3, -1))
        amax = amax.clamp_min(self.scale_min)
        pow2_scale = _ceil_pow2(amax / self.fp8_max)
        requantized = dequantized * (1.0 / pow2_scale.reshape(block_scale_shape))
        output_weight = requantized.reshape(*pre, mb * bm, kb * bk)[..., :m, :k].to(weight.dtype)
        output_scale = scale.clone()
        output_scale[..., :mb, :kb] = pow2_scale
        return output_weight, output_scale

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "ResmoothFP8ToUE8M0",
            "block_m": self.block_m,
            "block_k": self.block_k,
            "scale_min": self.scale_min,
            "fp8_max": self.fp8_max,
        }


def tp_shard(
    x: torch.Tensor,
    axis: int,
    tp_size: int,
    tp_rank: int,
    *,
    shard_align: int | None = None,
    pad_value: int | float = 0,
) -> torch.Tensor:
    """Take an even TP shard, optionally aligning the global axis before slicing.

    `shard_align` is the per-rank alignment in stored elements of `x` along `axis`.
    """
    axis = _normalize_axis(axis, x.ndim)
    if not 0 <= tp_rank < tp_size:
        raise ValueError(f"Expected 0 <= tp_rank < tp_size, got {tp_rank}, {tp_size}")
    if shard_align is not None:
        x = Pad(aligns=((axis, shard_align * tp_size),), value=pad_value).apply(x)
    if x.size(axis) % tp_size:
        raise ValueError(f"Axis {axis} size {x.size(axis)} is not divisible by TP size {tp_size}")
    if tp_size == 1:
        return x
    shard_size = x.size(axis) // tp_size
    return x.narrow(axis, tp_rank * shard_size, shard_size).contiguous()


def prepare_column_parallel_shards(
    shards: Sequence[torch.Tensor],
    *,
    row_align: int = 1,
    col_align: int = 1,
    tp_size: int = 1,
    tp_rank: int = 0,
    pad_value: int | float = 0,
    pad_before_tp: bool = False,
) -> torch.Tensor:
    """TP-shard one or more ``[..., N_i, K]`` projections along ``-2``, pad each, and concatenate.

    When ``pad_before_tp`` is set, each shard's global output axis is aligned to
    ``row_align * tp_size`` before computing shard offsets. Alignments count stored elements.
    """
    if not shards:
        raise ValueError("prepare_column_parallel_shards requires at least one tensor")
    first = shards[0]
    if first.ndim < 2:
        raise ValueError(f"Expected rank at least 2, got shape {tuple(first.shape)}")
    for other in shards[1:]:
        _check_dtype(other, first.dtype, "shard")
        if (
            other.ndim != first.ndim
            or other.shape[:-2] != first.shape[:-2]
            or other.size(-1) != first.size(-1)
        ):
            raise ValueError(
                f"Column-parallel shards must share batch and K extents: "
                f"{tuple(first.shape)} vs {tuple(other.shape)}"
            )
    pad = Pad(aligns=((-2, row_align), (-1, col_align)), value=pad_value)
    shard_align = row_align if pad_before_tp else None
    prepared = [
        pad.apply(
            tp_shard(shard, -2, tp_size, tp_rank, shard_align=shard_align, pad_value=pad_value)
        )
        for shard in shards
    ]
    return prepared[0] if len(prepared) == 1 else torch.cat(prepared, dim=-2).contiguous()


def prepare_row_parallel_shard(
    weight: torch.Tensor,
    *,
    row_align: int = 1,
    col_align: int = 1,
    tp_size: int = 1,
    tp_rank: int = 0,
    pad_value: int | float = 0,
    pad_before_tp: bool = False,
) -> torch.Tensor:
    """Prepare a TP-local ``[..., N, K]`` row-parallel weight or scale tensor.

    N is the output row axis, and K is the reduction column axis. Both
    alignments count stored elements, so K alignment must be divided by
    the packing factor for packed weights or by the group size for scales.
    When ``pad_before_tp`` is set, align global K to ``col_align * tp_size``
    before computing shard offsets.
    """
    pad = Pad(aligns=((-2, row_align), (-1, col_align)), value=pad_value)
    return pad.apply(
        tp_shard(
            weight,
            -1,
            tp_size,
            tp_rank,
            shard_align=col_align if pad_before_tp else None,
            pad_value=pad_value,
        )
    )


@dataclass(frozen=True)
class WeightTransform:
    """Apply a sequence of layout or value transforms with explicit endpoint dtypes.

    Example:
        >>> x = torch.tensor([[0x1, 0x2, 0x3]], dtype=torch.uint8)
        >>> tf = WeightTransform(
        ...     torch.uint8,
        ...     (Pad(aligns=((-1, 4),), value=0), BitPack(bits=4, dst_dtype=torch.uint8)),
        ...     torch.uint8,
        ... )
        >>> [hex(b) for b in tf.apply(x)[0].tolist()]
        ['0x21', '0x3']
    """

    input_dtype: torch.dtype
    steps: tuple[TransformPrimitive, ...]
    output_dtype: torch.dtype
    input_dtype_aliases: tuple[torch.dtype, ...] = ()

    def apply(self, x: torch.Tensor, ctx: _Context | None = None) -> torch.Tensor:
        _check_dtype(x, self.input_dtype, "input", self.input_dtype_aliases)
        for step in self.steps:
            x = step.apply(x, ctx)
        _check_dtype(x, self.output_dtype, "output")
        return x

    def to_dict(self) -> dict[str, object]:
        description: dict[str, object] = {
            "input_dtype": _dtype_name(self.input_dtype),
            "steps": [_mapping_to_dict(s.to_dict().items()) for s in self.steps],
            "output_dtype": _dtype_name(self.output_dtype),
        }
        if self.input_dtype_aliases:
            description["input_dtype_aliases"] = [
                _dtype_name(dt) for dt in self.input_dtype_aliases
            ]
        return description

    def fingerprint(self) -> str:
        """Hash the serialized layout."""
        return _fingerprint(self.to_dict())

    def diff_summary(self, other: WeightTransform) -> str:
        """Describe changed dtypes and positions of changed steps."""
        diffs: list[str] = []
        if self.input_dtype != other.input_dtype:
            diffs.append(f"input_dtype: {self.input_dtype} != {other.input_dtype}")
        if self.input_dtype_aliases != other.input_dtype_aliases:
            diffs.append(
                f"input_dtype_aliases: {self.input_dtype_aliases} != {other.input_dtype_aliases}"
            )
        if self.output_dtype != other.output_dtype:
            diffs.append(f"output_dtype: {self.output_dtype} != {other.output_dtype}")
        steps = (step.to_dict() for step in self.steps)
        other_steps = (step.to_dict() for step in other.steps)
        for i, (sa, sb) in enumerate(zip_longest(steps, other_steps, fillvalue="<missing>")):
            if _serialize_layout(sa) != _serialize_layout(sb):
                diffs.append(f"step[{i}]: {sa} != {sb}")
        return "; ".join(diffs) or "identical"


@runtime_checkable
class _SerializableSpec(Protocol):
    def to_dict(self) -> Mapping[str, object]: ...


def _mapping_to_dict(items: Iterable[tuple[object, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if not isinstance(key, str):
            raise TypeError(f"Layout mapping keys must be strings, got {type(key).__name__}")
        result[key] = _value_to_dict(value)
    return result


def _value_to_dict(value: object) -> object:
    if isinstance(value, _SerializableSpec):
        return _mapping_to_dict(value.to_dict().items())
    if isinstance(value, torch.dtype):
        return _dtype_name(value)
    if isinstance(value, float) and not math.isfinite(value):
        return {"float64_bits": struct.pack(">d", value).hex()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Sequence):
        return [_value_to_dict(item) for item in value]
    if isinstance(value, Mapping):
        return _mapping_to_dict(value.items())
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _value_to_dict(getattr(value, f.name)) for f in fields(value)}
    raise TypeError(f"Unsupported layout specification field value of type {type(value).__name__}")


def layout_to_dict(layout_obj: object) -> dict[str, object]:
    """Serialize a layout specification into a canonical dictionary with string keys."""
    if isinstance(layout_obj, _SerializableSpec):
        return _mapping_to_dict(layout_obj.to_dict().items())
    if is_dataclass(layout_obj) and not isinstance(layout_obj, type):
        return {f.name: _value_to_dict(getattr(layout_obj, f.name)) for f in fields(layout_obj)}
    raise TypeError(
        f"Expected a layout dataclass or object implementing to_dict(), got {type(layout_obj).__name__}"
    )


def layout_fingerprint(layout_obj: object) -> str:
    """Compute the 16-hex-character SHA-256 fingerprint of a layout specification."""
    return _fingerprint(layout_to_dict(layout_obj))


def layout_diff_summary(lhs: object, rhs: object) -> str:
    """Summarize field-level and step-level differences between two layout specifications."""
    if type(lhs) is not type(rhs):
        return f"layout_type: {type(lhs).__name__} != {type(rhs).__name__}"
    if isinstance(lhs, WeightTransform) and isinstance(rhs, WeightTransform):
        return lhs.diff_summary(rhs)
    left_dict, right_dict = layout_to_dict(lhs), layout_to_dict(rhs)
    diffs: list[str] = []
    all_keys = tuple(dict.fromkeys((*left_dict.keys(), *right_dict.keys())))
    for name in all_keys:
        if name not in left_dict:
            diffs.append(f"{name}: <missing> != {right_dict[name]!r}")
            continue
        if name not in right_dict:
            diffs.append(f"{name}: {left_dict[name]!r} != <missing>")
            continue
        left_val, right_val = left_dict[name], right_dict[name]
        if _serialize_layout(left_val) == _serialize_layout(right_val):
            continue
        left_attr = getattr(lhs, name, None)
        right_attr = getattr(rhs, name, None)
        if isinstance(left_attr, WeightTransform) and isinstance(right_attr, WeightTransform):
            diffs.append(f"{name}: [{left_attr.diff_summary(right_attr)}]")
        else:
            diffs.append(f"{name}: {left_val} != {right_val}")
    return "\n".join(diffs) or "identical"
