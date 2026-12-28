# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton residual-add + RMSNorm + FP8 UE8M0 (+ NVFP4 E2M1/E4M3) quantize kernels.

Produces in one pass over ``(x, residual, weight)``:
1. Updated ``residual = bf16(x + residual)`` in place;
2. Optional BF16 normalized hidden state ``o_bf16 = bf16(h * rsqrt(mean(h^2) + eps) * weight)``
   (needed by the BF16 MoE router GEMM; skipped on dense layer 0);
3. DeepGEMM MN-major 1x128 FP8 E4M3 codes and packed ``int32`` UE8M0 scales matching
   ``fp8_quantize_1x128_packed_ue8m0(o_bf16)`` bit-for-bit;
4. Optional linear-layout NVFP4 packed E2M1 codes and per-16 E4M3 scales matching
   ``fp4_quantize(o_bf16, gscale, 16, False, False)`` bit-for-bit via exact inline PTX
   ``cvt.rn.satfinite.e4m3x2.f32`` / ``cvt.rn.satfinite.e2m1x2.f32``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels._fp8_dg_prologue_kernels import (
    SCALE_LD_ALIGN,
    quantize_k128_ue8m0_exponents,
)

#: Single-wave row cutoff on GB300 (152 SMs) and tiled chunk width (exact divisor of 6144).
_ONEPASS_MAX_ROWS = 152
_TILED_BLOCK_C = 2048

__all__ = [
    "add2_rmsnorm_quantize_launch",
    "fused_add_rmsnorm_quantize_launch",
]


@triton.jit
def _cvt_f32_to_bf16(x):
    """Round fp32 to bf16 (RN) without letting the compiler fold a subsequent widen."""
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )


@triton.jit
def _rcp_approx_ftz(x):
    """``rcp.approx.ftz.f32`` matching ``cvt_warp_fp16_to_fp4`` in ``quantization.cuh``."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _mul_rn(a, b):
    """``mul.rn.f32`` preserving subnormals, matching ``quantization.cuh``."""
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _cvt_e4m3_bits(x):
    """Low byte = ``e4m3(x)`` round-to-nearest-even with satfinite."""
    return tl.inline_asm_elementwise(
        "{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, $2, $1;\ncvt.u32.u16 $0, t;\n}",
        "=r,f,f",
        [x, tl.zeros_like(x)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_e2m1x8(e0, e1, e2, e3, e4, e5, e6, e7):
    """Pack eight fp32 values into eight E2M1 nibbles in one little-endian ``int32`` word."""
    return tl.inline_asm_elementwise(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte0, $2, $1;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte1, $4, $3;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte2, $6, $5;\n"
        "cvt.rn.satfinite.e2m1x2.f32   byte3, $8, $7;\n"
        "mov.b32 $0, {byte0, byte1, byte2, byte3};\n"
        "}",
        "=r,f,f,f,f,f,f,f,f",
        [e0, e1, e2, e3, e4, e5, e6, e7],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _quantize_fp4_block(y, s_scalar, NUM_ELEMS: tl.constexpr):
    """Quantize a ``[NUM_ELEMS]`` bf16-rounded fp32 vector into linear NVFP4 codes & E4M3 scales."""
    NSF: tl.constexpr = NUM_ELEMS // 16
    NWORDS: tl.constexpr = NUM_ELEMS // 8
    y16 = tl.reshape(y, [NSF, 16])
    vmax = tl.max(tl.abs(y16), axis=1)
    s_v = tl.full([NSF], 0.0, tl.float32) + s_scalar
    r6 = _rcp_approx_ftz(tl.full([NSF], 6.0, tl.float32))
    sf_val = _mul_rn(s_v, _mul_rn(vmax, r6))
    sf_u8 = _cvt_e4m3_bits(sf_val).to(tl.uint8)
    sf_f = sf_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    out_scale = tl.where(vmax != 0.0, _rcp_approx_ftz(_mul_rn(sf_f, _rcp_approx_ftz(s_v))), 0.0)
    q = _mul_rn(y16, tl.broadcast_to(out_scale[:, None], [NSF, 16]))
    q8 = tl.reshape(q, [NWORDS, 2, 2, 2])
    p, qq = tl.split(q8)
    p0, p1 = tl.split(p)
    q0, q1 = tl.split(qq)
    p00, p01 = tl.split(p0)
    p10, p11 = tl.split(p1)
    q00, q01 = tl.split(q0)
    q10, q11 = tl.split(q1)
    packed = _cvt_e2m1x8(p00, q00, p10, q10, p01, q01, p11, q11)
    return packed, sf_u8


@triton.jit
def _emit_chunk_exact(
    h_chunk,
    c0,
    row_i64,
    rstd,
    w_ptr,
    o_bf16_ptr,
    fp8_ptr,
    fp8_scale_ptr,
    scale_ld,
    fp4_i32_ptr,
    fp4_scale_ptr,
    gscale_ptr,
    shifts,
    N_CONST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_FP4: tl.constexpr,
):
    """Normalize and emit BF16 / FP8 / NVFP4 for one unmasked ``BLOCK_C``-wide slice at ``c0``."""
    BLOCKS_C: tl.constexpr = BLOCK_C // 128
    WORDS_C: tl.constexpr = BLOCKS_C // 4
    NSF_C: tl.constexpr = BLOCK_C // 16
    FP4_WORDS_C: tl.constexpr = BLOCK_C // 8
    cols = c0 + tl.arange(0, BLOCK_C)
    w = tl.load(w_ptr + cols, eviction_policy="evict_last").to(tl.float32)
    y_bf16 = _cvt_f32_to_bf16(h_chunk * rstd * w)
    if WRITE_BF16:
        tl.store(o_bf16_ptr + row_i64 * N_CONST + cols, y_bf16)
    y = y_bf16.to(tl.float32)

    y128 = tl.reshape(y, [BLOCKS_C, 128])
    fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS_C)
    tl.store(fp8_ptr + row_i64 * N_CONST + tl.reshape(cols, [BLOCKS_C, 128]), fp8_codes)
    wc = (c0 // 512) + tl.arange(0, WORDS_C)
    exp4 = tl.reshape(exponent.to(tl.uint32), [WORDS_C, 4])
    scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
    tl.store(fp8_scale_ptr + wc.to(tl.int64) * scale_ld + row_i64, scale_word)

    if WRITE_FP4:
        s_scalar = tl.load(gscale_ptr)
        packed, sf_u8 = _quantize_fp4_block(y, s_scalar, BLOCK_C)
        tl.store(
            fp4_i32_ptr + row_i64 * (N_CONST // 8) + (c0 // 8) + tl.arange(0, FP4_WORDS_C),
            packed,
        )
        tl.store(
            fp4_scale_ptr + row_i64 * (N_CONST // 16) + (c0 // 16) + tl.arange(0, NSF_C),
            sf_u8,
        )


@triton.jit
def fused_add_rmsnorm_quantize_onepass_kernel(
    x_ptr,
    x_st,
    res_ptr,
    res_st,
    w_ptr,
    gscale_ptr,
    o_bf16_ptr,
    fp8_ptr,
    fp8_scale_ptr,
    fp4_i32_ptr,
    fp4_scale_ptr,
    rows,
    scale_ld,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_FP4: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    """General single-pass fused add + RMSNorm + FP8 (+ NVFP4) kernel for any ``N % 128 == 0``."""
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
        tl.assume(res_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    WORDS: tl.constexpr = BLOCKS // 4
    num_blocks = N // 128
    num_words = (num_blocks + 3) // 4
    wc = tl.arange(0, WORDS)
    scale_off = wc.to(tl.int64) * scale_ld + row_i64
    if USE_PDL:
        gdc_wait()
    if row < rows:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(
            x_ptr + row_i64 * x_st + cols, mask=mask, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        r = tl.load(res_ptr + row_i64 * res_st + cols, mask=mask, other=0.0).to(tl.float32)
        h = x + r
        tl.store(res_ptr + row_i64 * res_st + cols, h.to(tl.bfloat16), mask=mask)
        rstd = tl.math.rsqrt(tl.sum(h * h, axis=0) / N + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        y_bf16 = _cvt_f32_to_bf16(h * rstd * w)
        if WRITE_BF16:
            tl.store(o_bf16_ptr + row_i64 * N + cols, y_bf16, mask=mask)
        y = tl.where(mask, y_bf16.to(tl.float32), 0.0)

        y128 = tl.reshape(y, [BLOCKS, 128])
        fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(fp8_ptr + row_i64 * N + cols2, fp8_codes, mask=cols2 < N)

        kb = tl.arange(0, BLOCKS)
        valid_exp = tl.where(kb < num_blocks, exponent, 0).to(tl.uint32)
        exp4 = tl.reshape(valid_exp, [WORDS, 4])
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
        tl.store(fp8_scale_ptr + scale_off, scale_word, mask=wc < num_words)

        if WRITE_FP4:
            s_scalar = tl.load(gscale_ptr)
            packed, sf_u8 = _quantize_fp4_block(y, s_scalar, BLOCK_N)
            fw = tl.arange(0, BLOCK_N // 8)
            tl.store(fp4_i32_ptr + row_i64 * (N // 8) + fw, packed, mask=fw < (N // 8))
            fb = tl.arange(0, BLOCK_N // 16)
            tl.store(fp4_scale_ptr + row_i64 * (N // 16) + fb, sf_u8, mask=fb < (N // 16))
    else:
        tl.store(fp8_scale_ptr + scale_off, tl.zeros([WORDS], tl.int32), mask=wc < num_words)
    if USE_PDL:
        gdc_launch_dependents()


@triton.jit
def fused_add_rmsnorm_quantize_tiled_kernel(
    x_ptr,
    x_st,
    res_ptr,
    res_st,
    w_ptr,
    gscale_ptr,
    o_bf16_ptr,
    fp8_ptr,
    fp8_scale_ptr,
    fp4_i32_ptr,
    fp4_scale_ptr,
    rows,
    scale_ld,
    eps,
    N_CONST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_FP4: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    """2048-wide tiled kernel for ``rows > 152`` when ``N % 2048 == 0`` (low reg pressure)."""
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
        tl.assume(res_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS_C: tl.constexpr = BLOCK_C // 128
    WORDS_C: tl.constexpr = BLOCKS_C // 4
    num_words: tl.constexpr = N_CONST // 512
    if USE_PDL:
        gdc_wait()
    if row < rows:
        row_x = x_ptr + row_i64 * x_st
        row_r = res_ptr + row_i64 * res_st
        ss_vec = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            h = tl.load(row_x + cols).to(tl.float32) + tl.load(row_r + cols).to(tl.float32)
            ss_vec += h * h
        rstd = tl.math.rsqrt(tl.sum(ss_vec, axis=0) / N_CONST + eps)
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            h = tl.load(row_x + cols, eviction_policy="evict_first").to(tl.float32) + tl.load(
                row_r + cols
            ).to(tl.float32)
            tl.store(row_r + cols, h.to(tl.bfloat16))
            _emit_chunk_exact(
                h, c0, row_i64, rstd, w_ptr, o_bf16_ptr, fp8_ptr, fp8_scale_ptr, scale_ld,
                fp4_i32_ptr, fp4_scale_ptr, gscale_ptr, shifts,
                N_CONST, BLOCK_C, WRITE_BF16, WRITE_FP4,
            )  # fmt: skip
    else:
        for w0 in tl.static_range(0, num_words, WORDS_C):
            wc = w0 + tl.arange(0, WORDS_C)
            tl.store(
                fp8_scale_ptr + wc.to(tl.int64) * scale_ld + row_i64,
                tl.zeros([WORDS_C], tl.int32),
            )
    if USE_PDL:
        gdc_launch_dependents()


def fused_add_rmsnorm_quantize_launch(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    gscale: torch.Tensor | None = None,
    write_bf16: bool = True,
    write_fp4: bool = True,
    use_pdl: bool | None = None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Launch fused residual-add + RMSNorm + FP8 UE8M0 (+ optional BF16 & NVFP4).

    Updates ``residual`` in place and returns
    ``(o_bf16, fp8_codes, fp8_scale, fp4_codes, fp4_scales, residual)``.
    """
    rows, n = x.shape
    num_blocks = n // 128
    num_words = (num_blocks + 3) // 4
    scale_ld = (rows + SCALE_LD_ALIGN - 1) // SCALE_LD_ALIGN * SCALE_LD_ALIGN

    o_bf16 = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device) if write_bf16 else None
    fp8_codes = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    fp8_scale_buf = torch.empty((num_words, scale_ld), dtype=torch.int32, device=x.device)
    if write_fp4:
        fp4_codes = torch.empty((rows, n // 2), dtype=torch.uint8, device=x.device)
        fp4_scales = torch.empty((rows * (n // 16),), dtype=torch.uint8, device=x.device)
        fp4_i32_view = fp4_codes.view(torch.int32)
        gscale_arg = gscale
    else:
        fp4_codes = None
        fp4_scales = None
        fp4_i32_view = fp8_scale_buf
        gscale_arg = weight

    o_bf16_arg = o_bf16 if write_bf16 else residual
    fp4_scales_arg = fp4_scales if write_fp4 else fp8_codes

    if rows:
        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        aligned = (x.stride(0) % 8 == 0) and (residual.stride(0) % 8 == 0)
        if rows > _ONEPASS_MAX_ROWS and n % _TILED_BLOCK_C == 0:
            fused_add_rmsnorm_quantize_tiled_kernel[(scale_ld,)](
                x,
                x.stride(0),
                residual,
                residual.stride(0),
                weight,
                gscale_arg,
                o_bf16_arg,
                fp8_codes,
                fp8_scale_buf,
                fp4_i32_view,
                fp4_scales_arg,
                rows,
                scale_ld,
                float(eps),
                N_CONST=n,
                BLOCK_C=_TILED_BLOCK_C,
                USE_PDL=pdl,
                WRITE_BF16=write_bf16,
                WRITE_FP4=write_fp4,
                ALIGNED_STRIDE=aligned,
                num_warps=4,
                launch_pdl=pdl,
            )
        else:
            fused_add_rmsnorm_quantize_onepass_kernel[(scale_ld,)](
                x,
                x.stride(0),
                residual,
                residual.stride(0),
                weight,
                gscale_arg,
                o_bf16_arg,
                fp8_codes,
                fp8_scale_buf,
                fp4_i32_view,
                fp4_scales_arg,
                rows,
                scale_ld,
                n,
                float(eps),
                BLOCK_N=triton.next_power_of_2(n),
                USE_PDL=pdl,
                WRITE_BF16=write_bf16,
                WRITE_FP4=write_fp4,
                ALIGNED_STRIDE=aligned,
                num_warps=16 if rows <= _ONEPASS_MAX_ROWS else 4,
                launch_pdl=pdl,
            )

    return o_bf16, fp8_codes, fp8_scale_buf[:, :rows].t(), fp4_codes, fp4_scales, residual


@triton.jit
def add2_rmsnorm_quantize_onepass_kernel(
    routed_ptr,
    routed_st,
    shared_ptr,
    shared_st,
    res_ptr,
    res_st,
    w_ptr,
    o_bf16_ptr,
    fp8_ptr,
    fp8_scale_ptr,
    rows,
    scale_ld,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
    EMIT_FP8: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    """Single-pass ``residual = bf16(residual + bf16(routed + shared))`` + RMSNorm (+ FP8 UE8M0)."""
    if ALIGNED_STRIDE:
        tl.assume(routed_st % 8 == 0)
        tl.assume(shared_st % 8 == 0)
        tl.assume(res_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    WORDS: tl.constexpr = BLOCKS // 4
    num_blocks = N // 128
    num_words = (num_blocks + 3) // 4
    wc = tl.arange(0, WORDS)
    scale_off = wc.to(tl.int64) * scale_ld + row_i64
    if USE_PDL:
        gdc_wait()
    if row < rows:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        rt = tl.load(
            routed_ptr + row_i64 * routed_st + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        sh = tl.load(
            shared_ptr + row_i64 * shared_st + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        mlp = _cvt_f32_to_bf16(rt + sh).to(tl.float32)
        r = tl.load(res_ptr + row_i64 * res_st + cols, mask=mask, other=0.0).to(tl.float32)
        h_bf16 = _cvt_f32_to_bf16(r + mlp)
        tl.store(res_ptr + row_i64 * res_st + cols, h_bf16, mask=mask)
        hf = tl.where(mask, h_bf16.to(tl.float32), 0.0)
        rstd = tl.math.rsqrt(tl.sum(hf * hf, axis=0) / N + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        y_bf16 = _cvt_f32_to_bf16(hf * rstd * w)
        tl.store(o_bf16_ptr + row_i64 * N + cols, y_bf16, mask=mask)
        if EMIT_FP8:
            y = tl.where(mask, y_bf16.to(tl.float32), 0.0)
            y128 = tl.reshape(y, [BLOCKS, 128])
            fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS)
            cols2 = tl.reshape(cols, [BLOCKS, 128])
            tl.store(fp8_ptr + row_i64 * N + cols2, fp8_codes, mask=cols2 < N)
            kb = tl.arange(0, BLOCKS)
            valid_exp = tl.where(kb < num_blocks, exponent, 0).to(tl.uint32)
            exp4 = tl.reshape(valid_exp, [WORDS, 4])
            shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
            scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
            tl.store(fp8_scale_ptr + scale_off, scale_word, mask=wc < num_words)
    elif EMIT_FP8:
        tl.store(fp8_scale_ptr + scale_off, tl.zeros([WORDS], tl.int32), mask=wc < num_words)
    if USE_PDL:
        gdc_launch_dependents()


@triton.jit
def add2_rmsnorm_quantize_tiled_kernel(
    routed_ptr,
    routed_st,
    shared_ptr,
    shared_st,
    res_ptr,
    res_st,
    w_ptr,
    o_bf16_ptr,
    fp8_ptr,
    fp8_scale_ptr,
    rows,
    scale_ld,
    eps,
    N_CONST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    EMIT_FP8: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    """2048-wide tiled kernel for ``rows > 152`` when ``N % 2048 == 0``.

    Pass 1 updates ``residual`` in place (evicting ``routed`` and ``shared`` from L2) and
    accumulates ``sum(h^2)``; Pass 2 reloads only ``residual`` (hot in L2) to emit BF16 and
    optional DeepGEMM MN-major 1x128 FP8 UE8M0.
    """
    if ALIGNED_STRIDE:
        tl.assume(routed_st % 8 == 0)
        tl.assume(shared_st % 8 == 0)
        tl.assume(res_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS_C: tl.constexpr = BLOCK_C // 128
    WORDS_C: tl.constexpr = BLOCKS_C // 4
    num_words: tl.constexpr = N_CONST // 512
    if USE_PDL:
        gdc_wait()
    if row < rows:
        row_rt = routed_ptr + row_i64 * routed_st
        row_sh = shared_ptr + row_i64 * shared_st
        row_res = res_ptr + row_i64 * res_st
        ss_vec = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            rt = tl.load(row_rt + cols, eviction_policy="evict_first").to(tl.float32)
            sh = tl.load(row_sh + cols, eviction_policy="evict_first").to(tl.float32)
            mlp = _cvt_f32_to_bf16(rt + sh).to(tl.float32)
            r = tl.load(row_res + cols).to(tl.float32)
            h_bf16 = _cvt_f32_to_bf16(r + mlp)
            tl.store(row_res + cols, h_bf16)
            hf = h_bf16.to(tl.float32)
            ss_vec += hf * hf
        rstd = tl.math.rsqrt(tl.sum(ss_vec, axis=0) / N_CONST + eps)
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            hf = tl.load(row_res + cols).to(tl.float32)
            w = tl.load(w_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            y_bf16 = _cvt_f32_to_bf16(hf * rstd * w)
            tl.store(o_bf16_ptr + row_i64 * N_CONST + cols, y_bf16)
            if EMIT_FP8:
                y = y_bf16.to(tl.float32)
                y128 = tl.reshape(y, [BLOCKS_C, 128])
                fp8_codes, exponent = quantize_k128_ue8m0_exponents(y128, BLOCKS_C)
                tl.store(
                    fp8_ptr + row_i64 * N_CONST + tl.reshape(cols, [BLOCKS_C, 128]),
                    fp8_codes,
                )
                wc = (c0 // 512) + tl.arange(0, WORDS_C)
                exp4 = tl.reshape(exponent.to(tl.uint32), [WORDS_C, 4])
                scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
                tl.store(fp8_scale_ptr + wc.to(tl.int64) * scale_ld + row_i64, scale_word)
    elif EMIT_FP8:
        for w0 in tl.static_range(0, num_words, WORDS_C):
            wc = w0 + tl.arange(0, WORDS_C)
            tl.store(
                fp8_scale_ptr + wc.to(tl.int64) * scale_ld + row_i64,
                tl.zeros([WORDS_C], tl.int32),
            )
    if USE_PDL:
        gdc_launch_dependents()


def add2_rmsnorm_quantize_launch(
    routed: torch.Tensor,
    shared: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    emit_fp8: bool = True,
    use_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Launch fused ``residual += bf16(routed + shared)`` + RMSNorm (+ optional FP8 UE8M0).

    Updates ``residual`` in place and returns ``(o_bf16, fp8_codes, fp8_scale, residual)``.
    """
    rows, n = routed.shape
    num_blocks = n // 128
    num_words = (num_blocks + 3) // 4
    scale_ld = (rows + SCALE_LD_ALIGN - 1) // SCALE_LD_ALIGN * SCALE_LD_ALIGN

    o_bf16 = torch.empty((rows, n), dtype=torch.bfloat16, device=routed.device)
    if emit_fp8:
        fp8_codes = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=routed.device)
        fp8_scale_buf = torch.empty((num_words, scale_ld), dtype=torch.int32, device=routed.device)
        fp8_codes_arg = fp8_codes
        fp8_scale_arg = fp8_scale_buf
    else:
        fp8_codes = None
        fp8_scale_buf = None
        fp8_codes_arg = o_bf16
        fp8_scale_arg = o_bf16

    grid_rows = scale_ld if emit_fp8 else rows
    if grid_rows:
        pdl = get_env_enable_pdl() if use_pdl is None else bool(use_pdl)
        aligned = (
            (routed.stride(0) % 8 == 0)
            and (shared.stride(0) % 8 == 0)
            and (residual.stride(0) % 8 == 0)
        )
        if rows > _ONEPASS_MAX_ROWS and n % _TILED_BLOCK_C == 0:
            add2_rmsnorm_quantize_tiled_kernel[(grid_rows,)](
                routed,
                routed.stride(0),
                shared,
                shared.stride(0),
                residual,
                residual.stride(0),
                weight,
                o_bf16,
                fp8_codes_arg,
                fp8_scale_arg,
                rows,
                scale_ld,
                float(eps),
                N_CONST=n,
                BLOCK_C=_TILED_BLOCK_C,
                USE_PDL=pdl,
                EMIT_FP8=emit_fp8,
                ALIGNED_STRIDE=aligned,
                num_warps=4,
                launch_pdl=pdl,
            )
        else:
            add2_rmsnorm_quantize_onepass_kernel[(grid_rows,)](
                routed,
                routed.stride(0),
                shared,
                shared.stride(0),
                residual,
                residual.stride(0),
                weight,
                o_bf16,
                fp8_codes_arg,
                fp8_scale_arg,
                rows,
                scale_ld,
                n,
                float(eps),
                BLOCK_N=triton.next_power_of_2(n),
                USE_PDL=pdl,
                EMIT_FP8=emit_fp8,
                ALIGNED_STRIDE=aligned,
                num_warps=16 if rows <= _ONEPASS_MAX_ROWS else 4,
                launch_pdl=pdl,
            )

    fp8_scale = fp8_scale_buf[:, :rows].t() if fp8_scale_buf is not None else None
    return o_bf16, fp8_codes, fp8_scale, residual
