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
"""Shared single-matrix weight and scale layouts across GEMM, Attention, and MoE."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from . import transform as wt

__all__ = [
    "COL_MAJOR_2D",
    "DeepGemmFP8Resmooth",
    "Fp8FusedShardRequant",
    "LDSM_I4_AFP8",
    "LDSM_I8",
    "MARLIN_8X8_SCALE_PERM",
    "ROW_MAJOR_2D",
    "SWIZZLE_128X4",
    "TRTLLM_GEN_BIAS_SHUFFLE",
    "TRTLLM_GEN_ROW_SHUFFLE",
    "UTCCP_4X32_TO_32X4",
    "cutedsl_k128_to_mxfp8_scale_steps",
    "cutlass_int8_woq_steps",
    "cutlass_wint4_afp8_sm89_steps",
    "deepgemm_tma_ue8m0_scale_transform",
    "group_scale_interleave",
    "marlin_nvfp4_scale_transform",
    "marlin_nvfp4_weight_transform",
    "mxfp8_block_scale_sf_transform",
    "nvfp4_block_scale_sf_transform",
    "nvfp4_block_scale_weight_transform",
]

_U8 = torch.uint8
_I8 = torch.int8
_I32 = torch.int32
_I64 = torch.int64
_FP32 = torch.float32
_FP8 = torch.float8_e4m3fn

# Named single-step building blocks shared across operator families.
ROW_MAJOR_2D = wt.ReshapePermute(in_factors=((-1,), (-1,)), perm=(0, 1))
COL_MAJOR_2D = wt.StridedView("mn_major")
SWIZZLE_128X4 = wt.swizzle_128x4()
UTCCP_4X32_TO_32X4 = wt.utccp_4x32_to_32x4()
TRTLLM_GEN_ROW_SHUFFLE = wt.block_row_shuffle((8, 4), (1, 0))
TRTLLM_GEN_BIAS_SHUFFLE = wt.block_row_shuffle((8, 4), (1, 0), axis=-1)

LDSM_I8 = (0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15)

# fmt: off
LDSM_I4_AFP8 = (
    0,  1,  2,  3, 16, 17, 18, 19,  4,  5,  6,  7, 20, 21, 22, 23,
    8,  9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31,
)
# fmt: on

MARLIN_8X8_SCALE_PERM = tuple(i + 8 * j for i in range(8) for j in range(8))


def group_scale_interleave(tile: int) -> wt.ReshapePermute:
    """Interleave K scale groups in tiles of ``tile`` groups along the output axis."""
    return wt.ReshapePermute(
        in_factors=((-1,), (-1, tile)),
        perm=(1, 0, 2),
        out_groups=((0,), (1, 2)),
    )


def nvfp4_block_scale_weight_transform(
    pad_aligns: tuple[tuple[int, int], ...],
    *,
    row_steps: tuple[wt.TransformPrimitive, ...] = (),
) -> wt.WeightTransform:
    """Pack uint8 E2M1x2 weight bytes into CUTLASS/CuTe's padded int64 storage."""
    return wt.WeightTransform(
        _U8,
        (wt.Pad(aligns=pad_aligns), *row_steps, wt.DtypeView(_I64)),
        _I64,
    )


def nvfp4_block_scale_sf_transform(
    *,
    plus: bool = False,
    swizzle: bool = True,
    pad_rows: bool = True,
    row_steps: tuple[wt.TransformPrimitive, ...] = (),
) -> wt.WeightTransform:
    """Pack NVFP4 or NVFP4_PLUS block scales into R128c4 swizzled (or linear) int32 storage."""
    raw_dtype = _U8 if plus else _FP8
    encode = wt.BitReencode("e8m0_to_ue5m3") if plus else wt.DtypeView(_U8)
    pad_aligns = ((-2, 128), (-1, 4)) if pad_rows else ((-1, 4),)
    swizzle_steps = (SWIZZLE_128X4,) if swizzle else ()
    return wt.WeightTransform(
        raw_dtype,
        (encode, wt.Pad(aligns=pad_aligns), *row_steps, *swizzle_steps, wt.DtypeView(_I32)),
        _I32,
        input_dtype_aliases=(torch.float8_e8m0fnu,) if plus else (),
    )


def mxfp8_block_scale_sf_transform(
    scale_dtype: torch.dtype,
    *,
    row_steps: tuple[wt.TransformPrimitive, ...] = (),
) -> wt.WeightTransform:
    """Pack raw or typed UE8M0 block scales into R128c4 swizzled int32 storage."""
    scale_dtypes = (torch.uint8, torch.float8_e8m0fnu)
    if scale_dtype not in scale_dtypes:
        raise TypeError(f"MXFP8 block scales must use uint8 or float8_e8m0fnu, got {scale_dtype}")
    return wt.WeightTransform(
        scale_dtype,
        (wt.DtypeView(_U8), *row_steps, SWIZZLE_128X4, wt.DtypeView(_I32)),
        _I32,
        input_dtype_aliases=tuple(dtype for dtype in scale_dtypes if dtype != scale_dtype),
    )


def cutlass_int8_woq_steps() -> tuple[wt.TransformPrimitive, ...]:
    """SM80+ CUTLASS mixed-GEMM int8 weight-only preprocessing before output reshape."""
    return (
        wt.transpose_2d(),
        wt.LutPermute(LDSM_I8, axis=-2),
        wt.transpose_2d(),
        wt.interleave_col_major(2, 64),
        wt.LutPermute((0, 2, 1, 3)),
        wt.BitReencode("add_unsigned_bias_i8"),
    )


def cutlass_wint4_afp8_sm89_steps(
    target_shape: tuple[int, ...],
    *,
    packed_axis: int = -1,
) -> tuple[wt.TransformPrimitive, ...]:
    """SM89 mixed-GEMM preprocessing for WInt4 bytes packed along ``packed_axis``."""
    return (
        wt.BitUnpack(4, axis=packed_axis),
        wt.transpose_2d(),
        wt.LutPermute(LDSM_I4_AFP8, axis=-2),
        wt.transpose_2d(),
        wt.interleave_col_major(2, 128),
        wt.LutPermute((0, 2, 4, 6, 1, 3, 5, 7)),
        wt.StridedView("reshape", target_shape),
        wt.BitPack(4, _I8),
        wt.BitReencode("add_unsigned_bias_i4"),
    )


def marlin_nvfp4_weight_transform() -> wt.WeightTransform:
    """Repack [..., N, K_bytes] uint8 NVFP4 bytes into Marlin's 8-mode int64 MMA tiles."""
    return wt.WeightTransform(
        _U8,
        (
            wt.DtypeView(_I32),
            wt.transpose_2d(),
            wt.BitUnpack(4, axis=-2),
            wt.marlin_nvfp4_repack_perm(),
            wt.BitPack(4, _I32),
            wt.DtypeView(_I64),
        ),
        _I64,
    )


@dataclass(frozen=True)
class _MarlinScalePermute:
    """Permute output channels according to the number of K groups in [..., K_groups, N]."""

    single: wt.LutPermute = wt.LutPermute(
        tuple(2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25))
    )
    grouped: wt.LutPermute = wt.LutPermute(MARLIN_8X8_SCALE_PERM)

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        perm = self.single if x.size(-2) == 1 else self.grouped
        return perm.apply(x.flatten(-2)).reshape(x.shape)

    def to_dict(self) -> dict[str, object]:
        return {
            "op": "MarlinScalePermute",
            "single_group": self.single.to_dict(),
            "multiple_groups": self.grouped.to_dict(),
        }


def marlin_nvfp4_scale_transform() -> wt.WeightTransform:
    """Repack [..., N, K_groups] E4M3FN NVFP4 scales into Marlin's S0E5M3 int32 layout."""
    return wt.WeightTransform(
        _FP8,
        (
            wt.CastValue(torch.bfloat16),
            wt.transpose_2d(),
            _MarlinScalePermute(),
            wt.CastValue(torch.float16),
            wt.LutPermute((0, 2, 1, 3)),
            wt.BitReencode("fp8_s1e4m3_to_marlin_s0e5m3"),
            wt.DtypeView(_I32),
        ),
        _I32,
    )


def _fp8_qdq_scales(
    factor: float | torch.Tensor,
    batch: torch.Size,
    shard_spans: tuple[int, ...],
    rows: int,
    name: str,
) -> tuple[float | torch.Tensor, ...]:
    experts = math.prod(batch)
    num_shards = len(shard_spans)
    if not isinstance(factor, torch.Tensor):
        return (factor,) * (experts * num_shards)
    if factor.numel() == 1:
        return (factor.reshape(()),) * (experts * num_shards)
    if num_shards > 1 and factor.shape == (num_shards,):
        return factor.unbind() * experts
    expected = (*batch, num_shards) if num_shards > 1 else tuple(batch)
    if factor.shape == expected:
        return factor.reshape(-1).unbind()
    if rows and factor.ndim >= 2 and factor.size(-1) == 1:
        # Accept row-broadcast factors, but reduce each shard to a 0-D scalar
        # so an expanded FP32 factor does not alter PyTorch's scalar promotion.
        # Legacy one-way MoE can supply factors for just the even prefix it processes.
        factor_rows = sum(shard_spans) if factor.size(-2) == sum(shard_spans) else rows
        try:
            expanded = factor.expand(*batch, factor_rows, 1).reshape(experts, factor_rows)
        except RuntimeError as error:
            raise ValueError(
                f"FP8 QDQ {name} cannot broadcast {factor.shape} to {(*batch, rows, 1)}"
            ) from error
        out: list[float | torch.Tensor] = []
        offset = 0
        for span in shard_spans:
            if span == 0:
                out.append(torch.ones((experts,), dtype=factor.dtype, device=factor.device))
                continue
            chunk = expanded[:, offset : offset + span]
            first = chunk[:, :1]
            if not torch.equal(chunk, first.expand_as(chunk)):
                raise ValueError(f"FP8 QDQ {name} must be constant within each projection")
            out.append(first.squeeze(-1))
            offset += span
        return tuple(torch.stack(out, dim=1).reshape(-1).unbind())
    raise ValueError(
        f"FP8 QDQ {name} requires a scalar, shape {expected}, or row-broadcast factors, "
        f"got {factor.shape}"
    )


@dataclass(frozen=True)
class Fp8FusedShardRequant:
    """Rescale concatenated FP8 output shards to a common ``max_half_scale`` before GEMM.

    Supports 1-way projections, equal-width 2-way projections (``GatedMLP`` / MoE FC1),
    and unequal-width N-way projections via ``shard_rows`` (e.g. GQA fused QKV).
    """

    act_dtype: torch.dtype
    num_shards: int = 2
    shard_rows: tuple[int, ...] | None = None
    tag: str = ""
    preserve_odd_tail: bool = False

    def __post_init__(self) -> None:
        if self.preserve_odd_tail and (self.num_shards != 1 or self.shard_rows is not None):
            raise ValueError("preserve_odd_tail is only supported for a single projection")
        if self.shard_rows is not None:
            if not self.shard_rows or any(r < 0 for r in self.shard_rows):
                raise ValueError(
                    f"shard_rows must be non-empty and non-negative: {self.shard_rows}"
                )
        elif self.num_shards < 1:
            raise ValueError(f"num_shards must be positive, got {self.num_shards}")

    def apply(
        self, x: torch.Tensor, ctx: Mapping[str, float | torch.Tensor] | None = None
    ) -> torch.Tensor:
        if x.dtype != _FP8:
            raise TypeError(f"FP8 QDQ requires {_FP8} weights, got {x.dtype}")
        if ctx is None or "half_scale" not in ctx or "max_half_scale" not in ctx:
            raise KeyError("FP8 QDQ requires half_scale and max_half_scale")
        rows, _ = x.shape[-2:]
        batch = x.shape[:-2]
        if self.shard_rows is not None:
            if sum(self.shard_rows) != rows:
                raise ValueError(
                    f"FP8 QDQ shard_rows {self.shard_rows} sum to {sum(self.shard_rows)}, "
                    f"expected {rows}"
                )
            spans = self.shard_rows
            active_rows = rows
        else:
            if self.num_shards > 1 and rows % self.num_shards:
                raise ValueError(
                    f"FP8 QDQ {self.num_shards}-shard tensor requires equal projections, "
                    f"got {rows} rows"
                )
            # Legacy 1-way MoE loader visits 2 * floor(N/2) rows, leaving an odd tail untouched.
            active_rows = 2 * (rows // 2) if self.preserve_odd_tail else rows
            spans = (active_rows // self.num_shards,) * self.num_shards

        scales = _fp8_qdq_scales(ctx["half_scale"], batch, spans, rows, "half_scale")
        maxima = _fp8_qdq_scales(
            ctx["max_half_scale"], batch, (active_rows,), rows, "max_half_scale"
        )
        values = x.reshape(math.prod(batch), rows, x.size(-1))
        packed = values.clone()
        num_s = len(spans)
        for item, maximum in enumerate(maxima):
            start = 0
            for shard_idx, width in enumerate(spans):
                if width:
                    src = values[item, start : start + width].to(self.act_dtype)
                    dequantized = src * scales[item * num_s + shard_idx]
                    packed[item, start : start + width].copy_((dequantized / maximum).to(_FP8))
                start += width
        return packed.reshape(x.shape)

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "op": "Fp8FusedShardRequant",
            "act_dtype": str(self.act_dtype).removeprefix("torch."),
            "num_shards": len(self.shard_rows) if self.shard_rows is not None else self.num_shards,
        }
        if self.shard_rows is not None:
            out["shard_rows"] = list(self.shard_rows)
        if self.num_shards == 1 and self.shard_rows is None:
            out["preserve_odd_tail"] = self.preserve_odd_tail
        if self.tag:
            out["tag"] = self.tag
        return out


@dataclass(frozen=True)
class DeepGemmFP8Resmooth:
    """Resmooth a 128x128 FP8 block scale and expand its output rows before UE8M0 packing."""

    def apply_pair(
        self,
        weight: torch.Tensor,
        scale: torch.Tensor,
        ctx: Mapping[str, torch.Tensor | float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resmooth = wt.ResmoothFP8ToUE8M0()
        if weight.ndim >= 2 and scale.ndim >= 2:
            rows, columns = weight.shape[-2:]
            grid = (
                wt.round_up(rows, resmooth.block_m) // resmooth.block_m,
                wt.round_up(columns, resmooth.block_k) // resmooth.block_k,
            )
            if scale.shape[-2:] != grid:
                raise ValueError(
                    f"DeepGEMM block scale grid must be {grid}, got {tuple(scale.shape[-2:])}"
                )
        weight, block_scales = resmooth.apply_pair(weight, scale, ctx)
        row_expand = wt.RepeatInterleave(
            repeats=resmooth.block_m, axis=-2, exact_size=weight.shape[-2]
        )
        return weight, row_expand.apply(block_scales)

    def to_dict(self) -> dict[str, object]:
        resmooth = wt.ResmoothFP8ToUE8M0()
        row_repeat = wt.RepeatInterleave(repeats=resmooth.block_m, axis=-2).to_dict()
        row_repeat["exact_size"] = {"input": "weight", "axis": -2}
        return {
            "resmooth": resmooth.to_dict(),
            "scale_row_repeat": row_repeat,
        }


def deepgemm_tma_ue8m0_scale_transform() -> wt.WeightTransform:
    """Pack per-row FP32 scales into DeepGEMM's TMA-aligned column-major int32 UE8M0 layout."""
    return wt.WeightTransform(
        _FP32,
        (
            wt.BitReencode("fp32_exponent"),
            wt.Pad(aligns=((-1, 4),)),
            wt.DtypeView(_I32),
            wt.StridedView("mn_major", alignment=4),
        ),
        _I32,
    )


def cutedsl_k128_to_mxfp8_scale_steps(
    rows: int,
    *,
    interleave_tile: int | None = None,
    flatten: bool = True,
    per_row: bool = False,
) -> tuple[wt.TransformPrimitive, ...]:
    """Expand K128 scales with one row per block or weight row into R128c4 MXFP8 atoms."""
    steps: list[wt.TransformPrimitive] = []
    if not per_row:
        steps.append(wt.RepeatInterleave(repeats=128, axis=-2, exact_size=rows))
    steps.append(wt.RepeatInterleave(repeats=4, axis=-1))
    if interleave_tile is not None:
        steps.append(wt.interleave_rows(interleave_tile))
    steps.extend(
        (
            wt.Pad(aligns=((-2, 128), (-1, 4))),
            SWIZZLE_128X4,
        )
    )
    if flatten:
        steps.append(wt.StridedView("reshape", target_shape=(-1,)))
    return tuple(steps)
