# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SiTU-gated multiply with an MXFP8 (E4M3 + R128c4 UE8M0) epilogue (Triton).

Evaluates ``beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)`` in FP32,
rounds to BF16 identically to ``situ_and_mul_kernel``, and quantizes each 1x32 group in registers
using the pairwise BF16 maxima and FP8 conversion of ``quantize_with_block_size``. Supports skipping
the trailing padding-row scale memset (``zero_padding=False``) when feeding prequantized GEMMs
that never store padded rows, and optional column zero-padding (``d_pad``) for narrow TP shards
whose ``d`` is not a multiple of 128 (such as TP32 ``d = 192 -> 256``).
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._utils import get_sm_version

#: Values per UE8M0 scale group.
SF_VEC = 32

#: A lookup grid with more than 65535 rows exceeds the CUDA grid.y limit.
SITU_FLAT_GRID_MIN_ROWS = 65536


@triton.jit
def _mx_magnitude(yb):
    """15 magnitude bits of BF16 values as int32, or -1 for NaN."""
    mag = yb.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
    return tl.where(mag > 0x7F80, -1, mag)


@triton.jit
def _mx_amax(yb, GROUPS: tl.constexpr, PAIRS: tl.constexpr = False):
    """NaN-skipping max over even and odd elements of each 1x32 BF16 group."""
    mag = _mx_magnitude(yb)
    if PAIRS:
        even, odd = tl.split(tl.reshape(mag, (GROUPS, 16, 2)))
        even_max = tl.max(even, axis=1)
        odd_max = tl.max(odd, axis=1)
    else:
        mag = tl.reshape(mag, (GROUPS, 32))
        is_odd = (tl.arange(0, 32) % 2 == 1)[None, :]
        even_max = tl.max(tl.where(is_odd, -1, mag), axis=1)
        odd_max = tl.max(tl.where(is_odd, mag, -1), axis=1)
    return tl.where(odd_max < 0, -1, tl.maximum(even_max, odd_max))


@triton.jit
def _mx_scale(amax):
    """Return ``(UE8M0 byte, FP32 multiplier)`` matching ``trtllm::mxfp8_quantize``."""
    byte, mult = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 a, e;
        .reg .b16 e2;
        .reg .f32 f, s, t, r, k, q;
        .reg .pred pq, pn, pe, pr;
        setp.lt.s32 pq, $2, 0;
        shl.b32 a, $2, 16;
        @pq mov.b32 a, 0x7fff0000;
        mov.b32 f, a;
        mul.rn.f32 s, f, 0f3B124925;
        cvt.rp.satfinite.ue8m0x2.f32 e2, s, s;
        cvt.u32.u16 e, e2;
        and.b32 e, e, 255;
        setp.neu.f32 pn, f, 0f00000000;
        setp.ne.u32 pe, e, 0;
        cvt.rn.f32.u32 t, e;
        mov.f32 k, 0f42FE0000;
        sub.rn.f32 t, k, t;
        setp.geu.f32 pr, t, 0fC2FC0000;
        @!pr mul.rn.f32 t, t, 0f3F000000;
        ex2.approx.ftz.f32 r, t;
        @!pr mul.rn.f32 r, r, r;
        mov.f32 q, 0f3F800000;
        @pe mov.f32 q, r;
        @!pn mov.f32 q, 0f00000000;
        mov.b32 $0, e;
        mov.b32 $1, q;
        }
        """,
        constraints="=r,=r,r",
        args=[amax],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )
    return byte, mult.to(tl.float32, bitcast=True)


@triton.jit
def _mx_codes(yb, mult):
    """Convert scaled BF16 values to E4M3 codes with exact ``mul.rn.f32`` + satfinite rounding."""
    code = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 b, c;
        .reg .b16 c2;
        .reg .f32 x, q, z;
        shl.b32 b, $1, 16;
        mov.b32 x, b;
        mul.rn.f32 q, x, $2;
        mov.f32 z, 0f00000000;
        cvt.rn.satfinite.e4m3x2.f32 c2, z, q;
        cvt.u32.u16 c, c2;
        and.b32 $0, c, 255;
        }
        """,
        constraints="=r,r,f",
        args=[yb.to(tl.int16, bitcast=True).to(tl.int32), mult],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return code.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit
def _r128c4_offset(row, kb, kb_tiles):
    """Byte offset of ``(row, kb)`` in the flat R128c4 UE8M0 scale layout."""
    return (
        ((row // 128) * kb_tiles + kb // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + kb % 4
    )


@triton.jit
def _gate_up(gate, up, beta, linear_beta, HAS_LINEAR_BETA: tl.constexpr):
    gate = beta * tldevice.tanh(gate / beta) * tl.sigmoid(gate)
    if HAS_LINEAR_BETA:
        up = linear_beta * tldevice.tanh(up / linear_beta)
    return gate, up


@triton.jit
def _fill_bf16_situ_table(table, beta, linear_beta, BLOCK: tl.constexpr):
    bits = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    gate, up = _gate_up(value, value, beta, linear_beta, True)
    tl.store(table + bits, gate)
    tl.store(table + 65536 + bits, up)


@functools.cache
def _bf16_situ_table(
    device: torch.device, beta: float, linear_beta: float
) -> tuple[torch.Tensor, torch.cuda.Event]:
    with torch.cuda.device(device):
        table = torch.empty(2 * 65536, dtype=torch.float32, device=device)
        _fill_bf16_situ_table[(256,)](table, beta, linear_beta, 256)
        ready = torch.cuda.current_stream().record_event()
    return table, ready


def prepare_bf16_situ_table(device: torch.device, beta: float, linear_beta: float) -> torch.Tensor:
    """Prepare both FP32 factors for every BF16 bit pattern on the weight-loading stream."""
    table, ready = _bf16_situ_table(device, beta, linear_beta)
    torch.cuda.current_stream(device).wait_event(ready)
    return table


@triton.jit
def _situ_and_mul_mxfp8_kernel(
    q_ptr,  # [rows, d_pad] E4M3 codes
    s_ptr,  # flat R128c4 scales of the [rows, d_pad] operand
    x_ptr,  # [rows, 2 * d_real] packed [gate | up], unit last stride
    x_stride,
    d_real,
    d_pad,
    beta,
    linear_beta,
    kb_tiles,  # (d_pad // 32) // 4
    rows,
    BLOCK_SIZE: tl.constexpr,
    HAS_LINEAR_BETA: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    SHARED_VERIFY: tl.constexpr,
    FILL_PADDING: tl.constexpr,
    SHARED_CAPS: tl.constexpr,
    FLAT_TILES: tl.constexpr = 0,
    table=None,
) -> None:
    """Compute SiTU-gated multiply and store MXFP8 codes + R128c4 scales."""
    if FLAT_TILES > 0:
        pid = tl.program_id(axis=0).to(tl.int64)
        j = (pid % FLAT_TILES).to(tl.int32)
        i = pid // FLAT_TILES
    elif table is None:
        i = tl.program_id(axis=0).to(tl.int64)
        j = tl.program_id(axis=1)
    else:
        j = tl.program_id(axis=0)
        i = tl.program_id(axis=1).to(tl.int64)

    if SHARED_VERIFY:
        d_real = 6144
        d_pad = 6144
        x_stride = 2 * 6144
        kb_tiles = 6144 // 128
    x_row_ptr = x_ptr + x_stride * i

    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()

    offsets = j * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if SHARED_CAPS:
        # The 6144-wide shared projection has exactly three 2048-element tiles.
        mask_real = tl.full((BLOCK_SIZE,), True, tl.int1)
        mask_pad = mask_real
    else:
        mask_real = offsets < d_real
        mask_pad = offsets < d_pad

    gate = tl.load(x_row_ptr + offsets, mask=mask_real, other=0.0)
    up = tl.load(x_row_ptr + offsets + d_real, mask=mask_real, other=0.0)
    if table is None:
        if SHARED_CAPS:
            beta = 4.0
            linear_beta = 25.0
        gate, up = _gate_up(
            gate.to(tl.float32), up.to(tl.float32), beta, linear_beta, HAS_LINEAR_BETA
        )
    else:
        gate = tl.load(table + gate.to(tl.uint16, bitcast=True).to(tl.uint32), cache_modifier=".ca")
        upper = up.to(tl.uint16, bitcast=True).to(tl.uint32)
        up = tl.load(table + 65536 + upper, cache_modifier=".ca")
    yb = tl.where(mask_real, gate * up, 0.0).to(tl.bfloat16)

    groups: tl.constexpr = BLOCK_SIZE // 32
    amax = _mx_amax(yb, groups, PAIRS=SHARED_CAPS)
    byte, mult = _mx_scale(amax)
    mult = tl.reshape(tl.broadcast_to(mult[:, None], (groups, 32)), (BLOCK_SIZE,))
    if SHARED_VERIFY:
        q = (yb.to(tl.float32) * mult).to(tl.float8e4nv)
    else:
        q = _mx_codes(yb, mult)

    tl.store(q_ptr + i * d_pad + offsets, q, mask=mask_pad)
    kb = j * groups + tl.arange(0, groups)
    valid_scale = tl.full((groups,), True, tl.int1) if SHARED_CAPS else kb * 32 < d_pad
    tl.store(s_ptr + _r128c4_offset(i, kb, kb_tiles), byte.to(tl.uint8), mask=valid_scale)
    if FILL_PADDING:
        # Each live row initializes at most one padding row in the final scale tile.
        pad_row = rows + i
        mask = (pad_row < tl.cdiv(rows, 128) * 128) & valid_scale
        tl.store(s_ptr + _r128c4_offset(pad_row, kb, kb_tiles), 0, mask=mask)

    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def situ_and_mul_mxfp8(
    x: torch.Tensor,
    beta: float,
    linear_beta: Optional[float] = None,
    *,
    zero_padding: bool = True,
    use_pdl: Optional[bool] = None,
    d_pad: Optional[int] = None,
    table: Optional[torch.Tensor] = None,
    flat_grid: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ``mxfp8_quantize(situ_and_mul(x, beta, linear_beta), True, 32)`` in one kernel.

    Args:
        x: ``[rows, 2 * d_real]`` BF16 ``[gate | up]`` with unit last stride.
        beta: Gate tanh cap.
        linear_beta: Optional linear-branch tanh cap.
        use_pdl: Launch policy selected by the owning module.
        zero_padding: Zero padding rows of the last 128-row scale tile when ``rows % 128 != 0``.
            Set to ``False`` when feeding a prequantized GEMM that never stores padded rows.
        d_pad: Optional padded output column count (multiple of 128, ``>= d_real``). Columns
            ``[d_real, d_pad)`` are zero-filled in registers without an extra copy.
        table: FP32 factors from ``prepare_bf16_situ_table`` for this device and both caps.
        flat_grid: Use the flat lookup-table grid even for short inputs.

    Returns:
        ``(codes [rows, d_out] E4M3, scales [pad128(rows) * (d_out / 32)] R128c4 uint8)``.
    """
    rows, n = x.shape
    if n % 2 != 0:
        raise ValueError(f"situ_and_mul_mxfp8 requires even width [gate | up], got {n}")
    if x.stride(1) != 1:
        raise ValueError("situ_and_mul_mxfp8 requires a contiguous last dimension")
    if x.dtype != torch.bfloat16:
        raise ValueError(f"situ_and_mul_mxfp8 requires bfloat16 input, got {x.dtype}")
    d_real = n // 2
    d_out = d_pad if d_pad is not None else d_real
    if d_out < d_real or d_out % (SF_VEC * 4) != 0:
        raise ValueError(f"d_pad={d_out} must be a multiple of 128 and >= d_real={d_real}")
    codes = torch.empty((rows, d_out), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(
        triton.cdiv(rows, 128) * 128 * (d_out // SF_VEC), dtype=torch.uint8, device=x.device
    )
    shared_verify = (
        120 <= rows <= 192
        and d_real == d_out == 6144
        and x.is_contiguous()
        and table is None
        and get_sm_version() == 103
    )
    fill_padding = zero_padding and rows % 128 != 0
    if fill_padding and not shared_verify:
        scales[rows // 128 * 128 * (d_out // SF_VEC) :].zero_()
    if rows == 0:
        return codes, scales
    block = 256 if d_out <= 256 else (512 if d_out <= 512 else 1024)
    if shared_verify:
        block = 2048
    # The shared gate/up GEMM finishes before SiTU starts occupying SMs.
    pdl = get_env_enable_pdl() if use_pdl is None else use_pdl
    launch_with_pdl = not shared_verify and pdl and get_sm_version() >= 90
    tiles = triton.cdiv(d_out, block)
    flat_tiles = (
        tiles if table is not None and (rows >= SITU_FLAT_GRID_MIN_ROWS or flat_grid) else 0
    )
    if flat_tiles:
        grid = (tiles * rows,)
    else:
        grid = (rows, tiles) if table is None else (tiles, rows)
    _situ_and_mul_mxfp8_kernel[grid](
        q_ptr=codes,
        s_ptr=scales,
        x_ptr=x,
        x_stride=x.stride(0),
        d_real=d_real,
        d_pad=d_out,
        beta=float(beta),
        linear_beta=float(linear_beta) if linear_beta is not None else 1.0,
        kb_tiles=d_out // SF_VEC // 4,
        rows=rows,
        BLOCK_SIZE=block,
        HAS_LINEAR_BETA=linear_beta is not None,
        LAUNCH_WITH_PDL=launch_with_pdl,
        SHARED_VERIFY=shared_verify,
        FILL_PADDING=fill_padding and shared_verify,
        SHARED_CAPS=shared_verify and beta == 4.0 and linear_beta == 25.0,
        FLAT_TILES=flat_tiles,
        table=table,
        launch_pdl=launch_with_pdl,
    )
    return codes, scales


__all__ = ["SF_VEC", "SITU_FLAT_GRID_MIN_ROWS", "prepare_bf16_situ_table", "situ_and_mul_mxfp8"]
