# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused KDA prefill gated RMSNorm + MXFP8 quantization (FZ1 GNQ).

Replaces ``rms_norm_gated_token_major`` followed by ``mxfp8_quantize`` on the KDA prefill path so
the BF16 output core is neither written to HBM nor re-read before ``o_proj``.

Bits match ``_rms_norm_gated_fwd_multirow_kernel`` (4-row warp-per-row PTX reduction order,
``EMU_REDUCE=5``) rounded to BF16 and then quantized per 32-element group via the exact
``cvt_warp_fp16_to_mxfp8`` E4M3 + swizzled 128x4 UE8M0 arithmetic.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.ssm.rms_norm_gated import (
    _MULTIROW_NUM_WARPS,
    _MULTIROW_ROWS,
    _multirow_pdl,
)

_GROUP = 32


def _ftz_sf() -> bool:
    """Flush a subnormal SFValue to the zero byte (off by default to match C++ mxfp8_quantize)."""
    return os.environ.get("TLLM_K31_FZ1_FTZ_SF", "0") == "1"


def _gnq_grouped() -> int:
    """GNQ quantization mode: 1 = over [rows, N/32, 32] view, 2 = store codes directly, 0 = masked."""
    return int(os.environ.get("TLLM_K31_FZ1_GNQ_GROUPED", "1"))


def _gnq_emu() -> int:
    """Explicit warp-butterfly reduction matching the 4-row reference PTX (EMU 5)."""
    return int(os.environ.get("TLLM_K31_FZ1_GNQ_EMU", "5"))


def _gnq_rows() -> int:
    return int(os.environ.get("TLLM_K31_FZ1_GNQ_ROWS", "32"))


def _gnq_warps() -> int:
    return int(os.environ.get("TLLM_K31_FZ1_GNQ_WARPS", "4"))


def swizzled_sf_bytes(rows: int, cols: int) -> int:
    """Bytes of the 128 x 4 swizzled UE8M0 scale of a ``[rows, cols * 32]`` MXFP8 operand."""
    return -(-rows // 128) * 128 * (-(-cols // 4) * 4)


def _sf_buffer(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """1-D swizzled UE8M0 scale buffer with tail padding rows zeroed."""
    total = swizzled_sf_bytes(rows, cols)
    sf = torch.empty(total, dtype=torch.uint8, device=device)
    if rows % 128:
        tile = 128 * (-(-cols // 4) * 4)
        sf[(rows // 128) * tile :].zero_()
    return sf


@triton.jit
def _rcp_approx_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _ue8m0_and_scale(amax, r448, FTZ: tl.constexpr):
    """(UE8M0 byte as int32, FP32 output scale) of groups with absolute maximum ``amax``."""
    sfv = amax * r448
    bits = sfv.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if FTZ:
        sub = tl.zeros_like(ex)
    else:
        sub = tl.where(mant > 0x400000, 1, 0)
    e = tl.where(ex == 0, sub, ex + tl.where(mant != 0, 1, 0))
    e = tl.minimum(e, 254)
    # exp2f_rcp(e) = 2^(127 - e): normal for e in 1..253, subnormal 2^-127 for e = 254, 1 for e = 0.
    pw = tl.where(e == 254, 1 << 22, (254 - e) << 23).to(tl.float32, bitcast=True)
    scale = tl.where(e == 0, 1.0, pw)
    scale = tl.where(amax != 0.0, scale, 0.0)
    return e, scale


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _bfly_level(v, R: tl.constexpr, H: tl.constexpr):
    """One xor-butterfly level over ``[R, 2 * H]`` lanes."""
    a, b = tl.split(tl.permute(tl.reshape(v, [R, 2, H]), (0, 2, 1)))
    return _add_rn(a, b)


@triton.jit
def _butterfly_sum32(v, R: tl.constexpr):
    """``[R, 32]`` -> ``[R]`` warp xor-butterfly sum (offsets 16, 8, 4, 2, 1)."""
    v = _bfly_level(v, R, 16)
    v = _bfly_level(v, R, 8)
    v = _bfly_level(v, R, 4)
    v = _bfly_level(v, R, 2)
    v = _bfly_level(v, R, 1)
    return tl.reshape(v, [R])


@triton.jit
def _e4m3(v, scale):
    y = v * scale
    y = tl.minimum(tl.maximum(y, -448.0), 448.0)
    return y.to(tl.float8e4nv)


@triton.jit
def _mul_rn_f32x2(a, b):
    return tl.inline_asm_elementwise(
        "{ .reg .b64 x, y, z; mov.b64 x, {$2, $3}; mov.b64 y, {$4, $5}; "
        "mul.rn.f32x2 z, x, y; mov.b64 {$0, $1}, z; }",
        "=r,=r,r,r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=2,
    )


@triton.jit
def _packed_e4m3(v, scale):
    # Both inputs are exactly BF16. The scale is a power of two or zero. Preserve the
    # lower clamp's NaN result and use saturating conversion for the upper bound.
    return tl.inline_asm_elementwise(
        "{ .reg .b32 x, y, bound, a, b, c, d; .reg .b16 lo, hi; "
        "mul.rn.bf16x2 x, $1, $3; mul.rn.bf16x2 y, $2, $4; "
        "mov.b32 bound, 0xc3e0c3e0; max.bf16x2 x, x, bound; max.bf16x2 y, y, bound; "
        "shl.b32 a, x, 16; and.b32 b, x, 0xffff0000; "
        "shl.b32 c, y, 16; and.b32 d, y, 0xffff0000; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, b, a; cvt.rn.satfinite.e4m3x2.f32 hi, d, c; "
        "mov.b32 $0, {lo, hi}; }",
        "=r,r,r,r,r",
        [v.to(tl.bfloat16), scale.to(tl.bfloat16)],
        dtype=tl.float8e4nv,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _gated_rmsnorm_mxfp8_kernel(
    X,  # bf16 [M, N] rows (M = tokens * heads)
    W,  # bf16 [N]
    Z,  # bf16 gate, token-major [tokens, heads, N] view
    Q,  # fp8 [M, N] (= [tokens, heads * N])
    SF,  # int32 view of the swizzled UE8M0 scale of [tokens, heads * N / 32]
    stride_x_row,
    stride_z_tok,
    M,
    eps,
    SF_TILE_I32,  # int32 words per 128-row scale tile
    N: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS_PER_TOK: tl.constexpr,
    GATE_SIGMOID: tl.constexpr,
    FTZ: tl.constexpr,
    GROUPED: tl.constexpr,
    EMU_REDUCE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    PACKED: tl.constexpr = False,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < M
    cols = tl.arange(0, N)
    mask2d = row_mask[:, None]
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_wait()
    x_off = rows[:, None].to(tl.int64) * stride_x_row + cols[None, :]
    x = tl.load(X + x_off, mask=mask2d, other=0.0).to(tl.float32)
    if EMU_REDUCE:
        xs = tl.reshape(x, [ROWS, N // 4, 2, 2])
        ev, od = tl.split(xs)
        c0, c2 = tl.split(ev)
        c1, c3 = tl.split(od)
        if EMU_REDUCE == 5:
            lane = _add_rn(tl.fma(c0, c0, _mul_rn(c2, c2)), tl.fma(c1, c1, _mul_rn(c3, c3)))
        elif EMU_REDUCE == 1:
            lane = tl.fma(c3, c3, tl.fma(c2, c2, tl.fma(c1, c1, _mul_rn(c0, c0))))
        elif EMU_REDUCE == 2:
            lane = _add_rn(tl.fma(c1, c1, _mul_rn(c0, c0)), tl.fma(c3, c3, _mul_rn(c2, c2)))
        elif EMU_REDUCE == 3:
            lane = _add_rn(
                _add_rn(_add_rn(_mul_rn(c0, c0), _mul_rn(c1, c1)), _mul_rn(c2, c2)),
                _mul_rn(c3, c3),
            )
        else:
            lane = _add_rn(
                _add_rn(_mul_rn(c0, c0), _mul_rn(c1, c1)),
                _add_rn(_mul_rn(c2, c2), _mul_rn(c3, c3)),
            )
        lane = _butterfly_sum32(lane, ROWS)
        var = lane / N
    else:
        var = tl.sum(x * x, axis=1) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols).to(tl.float32)
    if PACKED:
        y = _mul_rn_f32x2(_mul_rn_f32x2(x, rstd[:, None]), w[None, :])
    else:
        y = x * rstd[:, None] * w[None, :]
    tok = rows // HEADS_PER_TOK
    head = rows % HEADS_PER_TOK
    z_off = tok[:, None].to(tl.int64) * stride_z_tok + head[:, None] * N + cols[None, :]
    z = tl.load(Z + z_off, mask=mask2d, other=0.0).to(tl.float32)
    gate = tl.sigmoid(z)
    if not GATE_SIGMOID:
        gate *= z
    if PACKED:
        y = _mul_rn_f32x2(y, gate)
    else:
        y *= gate
    yb = y.to(tl.bfloat16).to(tl.float32)
    if GROUPED:
        yg = tl.reshape(yb, [ROWS, N // 32, 32])
        amax = tl.max(tl.abs(yg), axis=2)
        r448g = _rcp_approx_ftz(tl.full([ROWS, N // 32], 448.0, tl.float32))
        e, sc = _ue8m0_and_scale(amax, r448g, FTZ)
        if PACKED:
            q = tl.reshape(_packed_e4m3(yg, sc[:, :, None]), [ROWS, N])
        elif GROUPED == 2:
            qg = _e4m3(yg, sc[:, :, None])
            g3 = tl.arange(0, N // 32)[None, :, None]
            k3 = tl.arange(0, 32)[None, None, :]
            tl.store(
                Q + rows[:, None, None].to(tl.int64) * N + g3 * 32 + k3,
                qg,
                mask=row_mask[:, None, None],
            )
        else:
            q = tl.reshape(_e4m3(yg, sc[:, :, None]), [ROWS, N])
        g = tl.arange(0, N // 32)
        if PACKED:
            # Four consecutive per-head groups are the four bytes of one R128c4 scale word.
            sf_word = tl.sum((e.to(tl.uint32) & 255) << (8 * g[None, :]), axis=1)
            off = (
                (tok // 128).to(tl.int64) * SF_TILE_I32
                + head.to(tl.int64) * 128
                + (tok % 32) * 4
                + (tok % 128) // 32
            )
            tl.store(SF + off, sf_word.to(tl.int32, bitcast=True), mask=row_mask)
        else:
            c = head[:, None] * (N // 32) + g[None, :]
            off = (
                (tok[:, None] // 128).to(tl.int64) * (SF_TILE_I32 * 4)
                + (c // 4).to(tl.int64) * 512
                + (tok[:, None] % 32) * 16
                + ((tok[:, None] % 128) // 32) * 4
                + c % 4
            )
            tl.store(SF.to(tl.pointer_type(tl.uint8)) + off, e.to(tl.uint8), mask=row_mask[:, None])
    else:
        ay = tl.abs(yb)
        grp = cols // 32
        r448 = _rcp_approx_ftz(tl.full([ROWS], 448.0, tl.float32))
        scale_el = tl.zeros([ROWS, N], dtype=tl.float32)
        packed = tl.zeros([ROWS], dtype=tl.int32)
        for j in tl.static_range(N // 32):
            amax_j = tl.max(tl.where(grp[None, :] == j, ay, 0.0), axis=1)
            e_j, s_j = _ue8m0_and_scale(amax_j, r448, FTZ)
            scale_el = tl.where(grp[None, :] == j, s_j[:, None], scale_el)
            packed = packed | (e_j << (8 * (j % 4)))
            if j % 4 == 3:
                c4 = head * (N // 128) + j // 4
                off = (
                    (tok // 128).to(tl.int64) * SF_TILE_I32
                    + c4.to(tl.int64) * 128
                    + (tok % 32) * 4
                    + (tok % 128) // 32
                )
                tl.store(SF + off, packed, mask=row_mask)
                packed = tl.zeros([ROWS], dtype=tl.int32)
        q = _e4m3(yb, scale_el)
    if GROUPED != 2:
        q_off = rows[:, None].to(tl.int64) * N + cols[None, :]
        tl.store(Q + q_off, q, mask=mask2d)
    if LAUNCH_WITH_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def gnq_supported(n: int) -> bool:
    """Whether :func:`gated_rmsnorm_mxfp8` serves rows of ``n`` with its default reduction."""
    if n % 128 or n > 256 or n & (n - 1):
        return False
    if _gnq_emu():
        return n == 128 and _MULTIROW_ROWS == _MULTIROW_NUM_WARPS and _MULTIROW_ROWS <= 8
    return True


def gated_rmsnorm_mxfp8(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gate_activation: str = "sigmoid",
    rows_per_program: Optional[int] = None,
    num_warps: Optional[int] = None,
    grouped: Optional[int] = None,
    emu: Optional[int] = None,
    *,
    packed_quant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused ``mxfp8_quantize(rms_norm_gated_token_major(...).view(T, H * N), True)``.

    Returns ``(E4M3 [T, H * N], swizzled 128x4 UE8M0 1-D)``.
    """
    m, n = x.shape
    t, heads, n_z = z.shape
    if n_z != n or t * heads != m:
        raise ValueError(f"gated_rmsnorm_mxfp8: z {tuple(z.shape)} vs x {tuple(x.shape)}")
    if not (
        x.stride(-1) == 1
        and z.stride(2) == 1
        and z.stride(1) == n
        and n % 128 == 0
        and n <= 256
        and (n & (n - 1)) == 0
        and x.dtype == torch.bfloat16
        and z.dtype == torch.bfloat16
    ):
        raise ValueError("gated_rmsnorm_mxfp8: shape / layout outside the multi-row kernel")
    if gate_activation not in ("silu", "sigmoid"):
        raise ValueError(gate_activation)
    use_emu = int(_gnq_emu() if emu is None else emu)
    if use_emu and (n != 128 or _MULTIROW_ROWS != _MULTIROW_NUM_WARPS or _MULTIROW_ROWS > 8):
        raise ValueError(
            "gated_rmsnorm_mxfp8: the written-out row reduction covers N = 128 at a "
            "one-row-per-warp multirow launch only"
        )
    gnq_rows = _gnq_rows()
    gnq_warps = _gnq_warps()
    rows = rows_per_program or (gnq_rows if use_emu and gnq_rows else _MULTIROW_ROWS)
    warps = num_warps or (gnq_warps if use_emu and gnq_warps else _MULTIROW_NUM_WARPS)
    k = heads * n
    q = torch.empty((t, k), dtype=torch.float8_e4m3fn, device=x.device)
    sf = _sf_buffer(t, k // _GROUP, x.device)
    if m == 0:
        return q, sf
    weight = weight.contiguous()
    grid = triton.cdiv(m, rows)
    pdl = _multirow_pdl(grid, x.device.index)
    group_mode = int(_gnq_grouped() if grouped is None else grouped)
    ftz = _ftz_sf()
    packed = (
        packed_quant
        and group_mode in (1, 2)
        and (n, heads, rows, warps, use_emu) == (128, 96, 32, 4, 5)
        and gate_activation == "sigmoid"
        and weight.dtype == torch.bfloat16
        and weight.shape == (n,)
        and z.stride(0) == 4 * heads * n
        and x.stride(0) == n
        and x.data_ptr() % 16 == 0
        and z.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and not pdl
        and not ftz
        and torch.cuda.get_device_capability(x.device) == (10, 3)
    )
    with torch.cuda.device(x.device.index):
        _gated_rmsnorm_mxfp8_kernel[(grid,)](
            x,
            weight,
            z,
            q,
            sf.view(torch.int32),
            x.stride(0),
            z.stride(0),
            m,
            eps,
            128 * (-(-(k // _GROUP) // 4) * 4) // 4,
            N=n,
            ROWS=rows,
            HEADS_PER_TOK=heads,
            GATE_SIGMOID=gate_activation == "sigmoid",
            FTZ=ftz,
            # Packed Triton writes four scale bytes together and stores the codes as a row.
            GROUPED=1 if packed else group_mode,
            EMU_REDUCE=use_emu,
            LAUNCH_WITH_PDL=pdl,
            PACKED=packed,
            num_warps=warps,
            launch_pdl=pdl,
        )
    return q, sf


__all__ = [
    "gated_rmsnorm_mxfp8",
    "gnq_supported",
    "swizzled_sf_bytes",
]
