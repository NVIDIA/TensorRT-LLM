# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Activation quantization primitives for producer epilogues.

A producer kernel (RMSNorm, wide-residual read, clamped ReLU2) holds its BF16 output rows
in registers and can write quantized outputs explicitly for the downstream projection:

* FP8 with static per-tensor scale ``s``: ``e4m3(x * (1 / s))`` using IEEE reciprocal,
  FP32 product, and saturating round (matching ``static_quantize_e4m3_per_tensor``).
* NVFP4 with global scale ``g`` (matching ``fp4_quantize``): 16-value block absolute maximum
  ``m``, E4M3 scale ``e4m3(g * (m * rcp(6)))``, output scale ``rcp(f32(scale) * rcp(g))``
  (zero when ``m == 0``), and packed E2M1 codes with element 0 in the low nibble. Scales use
  the 128x4-swizzled layout with zeros in padding rows.
"""

from typing import Optional, Sequence

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int8, Int16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

NONE, FP8, NVFP4 = 0, 1, 2
SF_VEC = 16  # NVFP4 values per E4M3 scale
# Row counts at and below which the projections quantize inside their own decode kernels.
NVFP4_IN_GEMM_ROWS = 16
FP8_IN_GEMM_ROWS = 32


def _asm(result_types, args, text, constraints, loc, ip):
    return llvm.inline_asm(
        result_types,
        args,
        text,
        constraints,
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _f32(values, loc, ip):
    return [Float32(v).ir_value(loc=loc, ip=ip) for v in values]


@dsl_user_op
def rcp_rn(a: Float32, *, loc=None, ip=None) -> Float32:
    """IEEE ``1 / a`` (``div.rn.f32``), as ``1.0f / scale`` in the FP8 quantizer."""
    return Float32(
        _asm(T.f32(), _f32([a], loc, ip), "div.rn.f32 $0, 0f3F800000, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def rcp_approx_ftz(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), _f32([a], loc, ip), "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip))


@dsl_user_op
def abs_max4(v0, v1, v2, v3, *, loc=None, ip=None) -> Float32:
    """``max(|v0|, |v1|, |v2|, |v3|)``; like the quantizer's BF16 maximum, a NaN loses."""
    return Float32(
        _asm(
            T.f32(),
            _f32([v0, v1, v2, v3], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t"
            "abs.f32 a, $1;\n\tabs.f32 b, $2;\n\tabs.f32 c, $3;\n\tabs.f32 d, $4;\n\t"
            "max.f32 a, a, b;\n\tmax.f32 c, c, d;\n\tmax.f32 $0, a, c;\n\t}",
            "=f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def max_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(_asm(T.f32(), _f32([a, b], loc, ip), "max.f32 $0, $1, $2;", "=f,f,f", loc, ip))


@dsl_user_op
def e4m3x4(v0, v1, v2, v3, factor, *, loc=None, ip=None) -> Int32:
    """FP8 codes of four values, element 0 in the low byte: ``e4m3(v * factor)``."""
    return Int32(
        _asm(
            T.i32(),
            _f32([v0, v1, v2, v3, factor], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t.reg .b16 lo, hi;\n\t"
            "mul.rn.f32 a, $1, $5;\n\tmul.rn.f32 b, $2, $5;\n\t"
            "mul.rn.f32 c, $3, $5;\n\tmul.rn.f32 d, $4, $5;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 lo, b, a;\n\t"
            "cvt.rn.satfinite.e4m3x2.f32 hi, d, c;\n\t"
            "mov.b32 $0, {lo, hi};\n\t}",
            "=r,f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def nvfp4_block_scale(vmax, sf_scale, rcp_sf_scale, rcp_six, *, loc=None, ip=None):
    """(E4M3 scale byte, output scale) of a 16-value block with absolute maximum ``vmax``."""
    out = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        _f32([vmax, sf_scale, rcp_sf_scale, rcp_six], loc, ip),
        "{\n\t.reg .f32 t, sfv, sfb, os;\n\t.reg .b16 sfp, sl, sh;\n\t.reg .b32 sfh;\n\t"
        ".reg .pred pz;\n\t"
        "mul.rn.f32 t, $2, $5;\n\t"
        "mul.rn.f32 sfv, $3, t;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 sfp, 0f00000000, sfv;\n\t"
        "cvt.rn.f16x2.e4m3x2 sfh, sfp;\n\t"
        "mov.b32 {sl, sh}, sfh;\n\t"
        "cvt.f32.f16 sfb, sl;\n\t"
        "mul.rn.f32 t, sfb, $4;\n\t"
        "rcp.approx.ftz.f32 os, t;\n\t"
        "setp.eq.f32 pz, $2, 0f00000000;\n\t"
        "selp.f32 $1, 0f00000000, os, pz;\n\t"
        "cvt.u32.u16 $0, sfp;\n\t"
        "and.b32 $0, $0, 0xFF;\n\t}",
        "=r,=f,f,f,f,f",
        loc,
        ip,
    )
    byte = Int32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip))
    scale = Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip))
    return byte, scale


@dsl_user_op
def e2m1x4(v0, v1, v2, v3, out_scale, *, loc=None, ip=None) -> Int32:
    """NVFP4 codes of four values in the low 16 bits, element 0 in the lowest nibble."""
    return Int32(
        _asm(
            T.i32(),
            _f32([v0, v1, v2, v3, out_scale], loc, ip),
            "{\n\t.reg .f32 a, b, c, d;\n\t.reg .b8 q0, q1;\n\t.reg .b32 w;\n\t"
            "mul.rn.f32 a, $1, $5;\n\tmul.rn.f32 b, $2, $5;\n\t"
            "mul.rn.f32 c, $3, $5;\n\tmul.rn.f32 d, $4, $5;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 q0, b, a;\n\t"
            "cvt.rn.satfinite.e2m1x2.f32 q1, d, c;\n\t"
            "mov.b32 w, {q0, q1, q0, q1};\n\t"
            "and.b32 $0, w, 0xFFFF;\n\t}",
            "=r,f,f,f,f,f",
            loc,
            ip,
        )
    )


class QuantConstants:
    """Per-kernel constants of one quantized output, loaded once (they are model parameters)."""

    def __init__(self, kind: int, scale: cute.Tensor):
        self.kind = kind
        if kind == FP8:
            self.factor = rcp_rn(Float32(scale[0]))
        else:
            self.sf_scale = Float32(scale[0])
            self.rcp_sf_scale = rcp_approx_ftz(self.sf_scale)
            self.rcp_six = rcp_approx_ftz(Float32(6.0))


def quantize_vector(q: QuantConstants, values):
    """Codes of a lane's four values (FP32 holding BF16 values) and, for NVFP4, the scale byte.

    NVFP4 takes the block maximum over four consecutive lanes, so all 32 lanes of the warp
    must call this together, lanes past the row's end with zeros.
    """
    v0, v1, v2, v3 = values[0], values[1], values[2], values[3]
    if q.kind == FP8:
        return e4m3x4(v0, v1, v2, v3, q.factor), None
    vmax = abs_max4(v0, v1, v2, v3)
    vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=1))
    vmax = max_f32(vmax, cute.arch.shuffle_sync_bfly(vmax, offset=2))
    byte, out_scale = nvfp4_block_scale(vmax, q.sf_scale, q.rcp_sf_scale, q.rcp_six)
    return e2m1x4(v0, v1, v2, v3, out_scale), byte


def store_codes(kind: int, data: cute.Tensor, row, vector, code):
    """Four values' codes: one 32-bit word (FP8) or one 16-bit word (NVFP4) per vector."""
    if kind == FP8:
        data[row, vector] = code
    else:
        data[row, vector] = Int16(code)


def store_scale(scales: cute.Tensor, row, vector, padded_cols: int, byte):
    scales[sf_offset(row, vector // 4, padded_cols)] = Int8(byte)


@dsl_user_op
def _st_global_u32(addr, val, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def zero_scale_pad(
    scales: cute.Tensor,
    rows,
    padded_cols: cutlass.Constexpr[int],
    global_tid,
    total_threads,
):
    """Zero NVFP4 128x4-swizzled scale padding rows >= ``rows`` via coalesced 32-bit stores."""
    rem = Int32(rows) & Int32(127)
    if rem != Int32(0):
        base = Int64(scales.iterator.toint()) + Int64(Int32(rows) >> Int32(7)) * Int64(
            128 * padded_cols
        )
        tile_words = Int32(32 * padded_cols)
        for w in cutlass.range(Int32(global_tid), tile_words, Int32(total_threads), unroll=1):
            r_in_tile = ((w & Int32(3)) << Int32(5)) | ((w >> Int32(2)) & Int32(31))
            if r_in_tile >= rem:
                _st_global_u32(base + Int64(w) * Int64(4), Int32(0))


def sf_offset(row, block, padded_cols: int):
    """Byte offset of scale ``(row, block)`` in the 128x4-swizzled buffer."""
    return (
        block % 4
        + (block // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * (128 * padded_cols)
    )


def padded_scale_cols(k: int) -> int:
    return -(-(k // SF_VEC) // 4) * 4


def padded_rows(rows: int) -> int:
    return -(-rows // 128) * 128


def alloc_fp8(rows: int, k: int, device: torch.device) -> torch.Tensor:
    """Allocate the FP8 E4M3 output tensor ``[rows, k]``."""
    return torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=device)


def alloc_nvfp4(rows: int, k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate packed NVFP4 codes ``[rows, k // 2]`` and 128x4-swizzled scales."""
    data = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
    scales = torch.empty(padded_rows(rows) * padded_scale_cols(k), dtype=torch.uint8, device=device)
    return data, scales


def _byte_span(t: torch.Tensor) -> Optional[tuple[int, int]]:
    """Return the inclusive-exclusive byte range ``[start, end)`` of ``t``, or None if empty."""
    numel = t.numel()
    if numel == 0:
        return None
    elem = t.element_size()
    base = t.data_ptr()
    if t.is_contiguous():
        return base, base + numel * elem
    low = 0
    high = 0
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            span = (size - 1) * stride * elem
            if span < 0:
                low += span
            else:
                high += span
    return base + low, base + high + elem


def overlaps_any(
    t: torch.Tensor, others: Sequence[torch.Tensor], *, same_device: bool = False
) -> bool:
    """Return True when ``t`` shares any byte range with a same-device tensor in ``others``."""
    span_t = _byte_span(t)
    if span_t is None:
        return False
    t_start, t_end = span_t
    t_dev = None if same_device else t.device
    for other in others:
        if t_dev is not None and other.device != t_dev:
            continue
        numel = other.numel()
        if numel == 0:
            continue
        if other.is_contiguous():
            o_start = other.data_ptr()
            o_end = o_start + numel * other.element_size()
        else:
            span_o = _byte_span(other)
            if span_o is None:
                continue
            o_start, o_end = span_o
        if t_start < o_end and o_start < t_end:
            return True
    return False


def tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True when two tensors on the same device share any byte range."""
    return overlaps_any(a, (b,))
