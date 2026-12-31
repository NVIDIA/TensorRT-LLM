# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused Triton FP8 1x128 UE8M0 prologues (LayerNorm and MLA V-up).

Provides both:
- DeepGEMM MN-major packed ``int32`` UE8M0 scale layout
  (``[M, ceil(K / 512)]``, stride ``(1, align(M, 4))``) via ``layer_norm_fp8_quantize_dg``
  and ``v_up_fp8_quantize_dg`` / ``v_up_fp8_quantize_into``; and
- SM107 Rubin MXFP8 R128c4 packed ``uint8`` UE8M0 scale layout
  (``[ceil(M / 128), K // 128, 32, 4, 4]``) via ``layer_norm_fp8_quantize_r128c4``
  and ``v_up_fp8_quantize_r128c4`` / ``v_up_fp8_quantize_r128c4_into``.

Both layouts share exact bf16 rounding (``cvt.rn.bf16.f32``) and ``rcp.approx.ftz.f32``
reciprocal scaling matching ``fp8_quantize_1x128_packed_ue8m0``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_wait

#: Leading-dimension alignment (in int32 words = 16 bytes) for DeepGEMM TMA scale loads.
SCALE_LD_ALIGN = 4
#: Rows of one R128c4 scale tile for SM107 Rubin MXFP8 GEMM.
R128C4_TILE_ROWS = 128
#: Single-wave row cutoff on GB300 (152 SMs) and tiled chunk width (exact divisor of 6144).
_ONEPASS_MAX_ROWS = 152
#: Single-wave row cutoff on SM107 (212 SMs) for R128c4 prologues.
_R128C4_ONEPASS_MAX_ROWS = 212
_TILED_BLOCK_C = 2048

__all__ = [
    "R128C4_TILE_ROWS",
    "SCALE_LD_ALIGN",
    "layer_norm_fp8_quantize_dg",
    "layer_norm_fp8_quantize_kernel",
    "layer_norm_fp8_quantize_r128c4",
    "layer_norm_fp8_quantize_r128c4_kernel",
    "layer_norm_fp8_quantize_r128c4_tiled_kernel",
    "layer_norm_fp8_quantize_tiled_kernel",
    "quantize_k128_ue8m0_exponents",
    "r128c4_scale_word_index",
    "rcp_approx",
    "round_bf16",
    "v_up_fp8_quantize_dg",
    "v_up_fp8_quantize_into",
    "v_up_fp8_quantize_kernel",
    "v_up_fp8_quantize_r128c4",
    "v_up_fp8_quantize_r128c4_into",
    "v_up_fp8_quantize_r128c4_kernel",
]


@triton.jit
def round_bf16(x):
    """fp32 rounded to bf16 (to nearest, ties to even) and widened back.

    An inline ``cvt.rn.bf16.f32`` prevents the compiler from folding a bare
    ``.to(bf16).to(fp32)`` pair away.
    """
    r = tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;", "=h,r", [x], dtype=tl.bfloat16, is_pure=True, pack=1
    )
    return r.to(tl.float32)


@triton.jit
def rcp_approx(x):
    """``rcp.approx.ftz.f32``, the reciprocal ``fp8_quantize_1x128_packed_ue8m0`` scales amax by."""
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def r128c4_scale_word_index(row, block_idx, num_blocks):
    """Int64 word offset in an R128c4 scale buffer for ``(row, block_idx)``.

    R128c4 is ``[ceil(rows / 128), num_blocks, 32, 4, 4]`` bytes: a row's K128 exponent fills
    its four K32 slots as one packed int32 word at ``(row % 32, (row % 128) // 32)``.
    Works for both runtime Triton scalar and ``tl.constexpr`` Python ``int`` ``num_blocks``.
    """
    row_i64 = row.to(tl.int64)
    blk_i64 = block_idx.to(tl.int64)
    return (
        ((row_i64 // 128) * num_blocks) * 128
        + blk_i64 * 128
        + (row_i64 % 32) * 4
        + (row_i64 % 128) // 32
    )


@triton.jit
def quantize_k128_ue8m0_exponents(y, NUM_ROWS: tl.constexpr):
    """Quantize a ``[NUM_ROWS, 128]`` fp32 block into e4m3 codes and biased UE8M0 exponents.

    Matches ``fp8_quantize_1x128_packed_ue8m0``: amax floored at ``1e-10``, multiplied by
    ``rcp.approx(448.0)``, biased exponent rounded up to a power-of-two UE8M0 byte (clamped
    at 254), and ``y`` scaled by the exact inverse power of two before e4m3 conversion.
    Returns ``(codes, exponent)`` where ``exponent`` is ``[NUM_ROWS]`` int32 in ``[85, 254]``.
    """
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1.0e-10)
    raw = (amax * rcp_approx(tl.full([NUM_ROWS], 448.0, tl.float32))).to(tl.int32, bitcast=True)
    exponent = tl.minimum((raw >> 23) + ((raw & 0x7FFFFF) != 0).to(tl.int32), 254)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    codes = (y * inverse[:, None]).to(tl.float8e4nv)
    return codes, exponent


@triton.jit
def layer_norm_fp8_quantize_kernel(
    x_ptr,  # bf16 [rows, N], unit stride over N
    x_st,
    w_ptr,  # [N]
    b_ptr,  # [N]
    codes_ptr,  # e4m3 [rows, N], contiguous
    scale_ptr,  # int32 [num_words, scale_ld] MN-major packed UE8M0
    rows,
    scale_ld,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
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
            x_ptr + row_i64 * x_st + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        y = tl.reshape(round_bf16(xbar * rstd * w + b), [BLOCKS, 128])
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(codes_ptr + row_i64 * N + cols2, codes, mask=cols2 < N)

        kb = tl.arange(0, BLOCKS)
        valid_exp = tl.where(kb < num_blocks, exponent, 0).to(tl.uint32)
        exp4 = tl.reshape(valid_exp, [WORDS, 4])
        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
        tl.store(scale_ptr + scale_off, scale_word, mask=wc < num_words)
    else:
        tl.store(scale_ptr + scale_off, tl.zeros([WORDS], tl.int32), mask=wc < num_words)


@triton.jit
def layer_norm_fp8_quantize_tiled_kernel(
    x_ptr,  # bf16 [rows, N], unit stride over N
    x_st,
    w_ptr,  # [N]
    b_ptr,  # [N]
    codes_ptr,  # e4m3 [rows, N], contiguous
    scale_ptr,  # int32 [N // 512, scale_ld] MN-major packed UE8M0
    rows,
    scale_ld,
    N,
    eps,
    N_CONST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS_C: tl.constexpr = BLOCK_C // 128
    WORDS_C: tl.constexpr = BLOCKS_C // 4
    num_words: tl.constexpr = N_CONST // 512
    if USE_PDL:
        gdc_wait()
    if row < rows:
        row_x = x_ptr + row_i64 * x_st
        s = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            s += tl.load(row_x + cols).to(tl.float32)
        mean = tl.sum(s, axis=0) / N

        vs = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            xb = tl.load(row_x + cols).to(tl.float32) - mean
            vs += xb * xb
        rstd = 1.0 / tl.sqrt(tl.sum(vs, axis=0) / N + eps)

        shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            x = tl.load(row_x + cols, eviction_policy="evict_first").to(tl.float32)
            w = tl.load(w_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            b = tl.load(b_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            y = tl.reshape(round_bf16((x - mean) * rstd * w + b), [BLOCKS_C, 128])
            codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS_C)
            cols2 = tl.reshape(cols, [BLOCKS_C, 128])
            tl.store(codes_ptr + row_i64 * N_CONST + cols2, codes)
            wc = (c0 // 512) + tl.arange(0, WORDS_C)
            exp4 = tl.reshape(exponent.to(tl.uint32), [WORDS_C, 4])
            scale_word = tl.sum(exp4 << shifts[None, :], axis=1).to(tl.int32, bitcast=True)
            tl.store(scale_ptr + wc.to(tl.int64) * scale_ld + row_i64, scale_word)
    else:
        for w0 in tl.static_range(0, num_words, WORDS_C):
            wc = w0 + tl.arange(0, WORDS_C)
            tl.store(
                scale_ptr + wc.to(tl.int64) * scale_ld + row_i64, tl.zeros([WORDS_C], tl.int32)
            )


def layer_norm_fp8_quantize_dg(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    eps: float,
    *,
    use_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm + 1x128 FP8 E4M3 quantization with DeepGEMM MN-major UE8M0 scales.

    Uses a single-pass ``num_warps=16`` kernel for ``rows <= 152`` (single wave on GB300) and a
    2048-wide tiled ``num_warps=4`` kernel for ``rows > 152`` when ``N % 2048 == 0``.
    """
    if x.dim() != 2 or x.shape[1] % 128 != 0 or x.stride(1) != 1:
        raise ValueError(
            f"layer_norm_fp8_quantize_dg requires 2-D unit last stride and N%128==0, got {x.shape}"
        )
    rows, n = x.shape
    num_blocks = n // 128
    num_words = (num_blocks + 3) // 4
    scale_ld = (rows + SCALE_LD_ALIGN - 1) // SCALE_LD_ALIGN * SCALE_LD_ALIGN
    codes = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    scale_buf = torch.empty((num_words, scale_ld), dtype=torch.int32, device=x.device)
    if rows:
        pdl = True if use_pdl is None else bool(use_pdl)
        aligned = x.stride(0) % 8 == 0
        if rows > _ONEPASS_MAX_ROWS and n % _TILED_BLOCK_C == 0:
            layer_norm_fp8_quantize_tiled_kernel[(scale_ld,)](
                x,
                x.stride(0),
                norm_w,
                norm_b,
                codes,
                scale_buf,
                rows,
                scale_ld,
                n,
                float(eps),
                N_CONST=n,
                BLOCK_C=_TILED_BLOCK_C,
                USE_PDL=pdl,
                ALIGNED_STRIDE=aligned,
                num_warps=4,
                launch_pdl=pdl,
            )
        else:
            warps = 16 if rows <= _ONEPASS_MAX_ROWS else 4
            layer_norm_fp8_quantize_kernel[(scale_ld,)](
                x,
                x.stride(0),
                norm_w,
                norm_b,
                codes,
                scale_buf,
                rows,
                scale_ld,
                n,
                float(eps),
                BLOCK_N=triton.next_power_of_2(n),
                USE_PDL=pdl,
                ALIGNED_STRIDE=aligned,
                num_warps=warps,
                launch_pdl=pdl,
            )
    return codes, scale_buf[:, :rows].t()


@triton.jit
def v_up_fp8_quantize_kernel(
    lat_ptr,  # bf16 [slice_rows, heads, KV], unit stride over KV
    lat_st_m,
    lat_st_h,
    v_ptr,  # bf16 [heads, KV, V], any strides
    v_st_h,
    v_st_k,
    v_st_n,
    codes_ptr,  # e4m3 [total_rows, heads * V], contiguous
    scale_u8_ptr,  # uint8 view of int32 [ceil(heads / 4), scale_ld] MN-major packed UE8M0
    slice_rows,
    row_offset,
    scale_end,
    scale_ld,
    heads,
    KV: tl.constexpr,
    V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
    V_K_CONTIG: tl.constexpr,
    V_N_CONTIG: tl.constexpr,
    ALIGNED_STRIDES: tl.constexpr,
):
    if ALIGNED_STRIDES:
        tl.assume(lat_st_m % 8 == 0)
        tl.assume(lat_st_h % 8 == 0)
        tl.assume(v_st_h % 8 == 0)
        if V_K_CONTIG:
            tl.assume(v_st_n % 8 == 0)
        elif V_N_CONTIG:
            tl.assume(v_st_k % 8 == 0)
    h = tl.program_id(0)
    h_i64 = h.to(tl.int64)
    pid_m = tl.program_id(1)
    m_local = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_global = row_offset + m_local
    n = tl.arange(0, V)
    live = m_local < slice_rows
    in_scale = m_global < scale_end
    scale_off = ((h_i64 // 4) * scale_ld + m_global.to(tl.int64)) * 4 + (h_i64 % 4)
    if USE_PDL:
        gdc_wait()
    if pid_m * BLOCK_M < slice_rows:
        acc = tl.zeros([BLOCK_M, V], dtype=tl.float32)
        lat_base = lat_ptr + m_local[:, None].to(tl.int64) * lat_st_m + h_i64 * lat_st_h
        v_base = v_ptr + h_i64 * v_st_h
        for k0 in range(0, KV, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                lat_base + k[None, :],
                mask=live[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if V_K_CONTIG:
                b_t = tl.load(
                    v_base + n[:, None] * v_st_n + k[None, :],
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, tl.trans(b_t), acc)
            elif V_N_CONTIG:
                b = tl.load(
                    v_base + k[:, None] * v_st_k + n[None, :],
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, b, acc)
            else:
                b = tl.load(
                    v_base + k[:, None] * v_st_k + n[None, :] * v_st_n,
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, b, acc)
        y = round_bf16(acc)
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCK_M)
        tl.store(
            codes_ptr + m_global[:, None].to(tl.int64) * (heads * V) + h_i64 * V + n[None, :],
            codes,
            mask=live[:, None],
        )
        tl.store(scale_u8_ptr + scale_off, tl.where(live, exponent, 0).to(tl.uint8), mask=in_scale)
    else:
        tl.store(scale_u8_ptr + scale_off, tl.zeros([BLOCK_M], tl.uint8), mask=in_scale)


def _v_up_launch_config(rows: int, kv: int = 512) -> tuple[int, int, int, int]:
    """``(BLOCK_M, BLOCK_K, num_warps, num_stages)`` tuned for GB300 (152 SMs).

    ``rows <= 128`` uses ``BLOCK_K=128`` when ``kv % 128 == 0`` (4 K-steps instead of 8), and
    falls back to ``BLOCK_K=64`` when ``kv`` is only 64-aligned; ``rows > 128`` uses
    ``(128, 64, 8, 3)`` (96 KB SMEM, 2 CTAs/SM occupancy, 2x ``v_b_t`` reuse).
    """
    if rows <= 16:
        block_m, block_k, warps, stages = 16, 128, 4, 4
    elif rows <= 64:
        block_m, block_k, warps, stages = 32, 128, 4, 3
    elif rows <= 128:
        block_m, block_k, warps, stages = 64, 128, 8, 3
    else:
        block_m, block_k, warps, stages = 128, 64, 8, 3
    if kv % block_k != 0:
        block_k = 64
    return block_m, block_k, warps, stages


def v_up_fp8_quantize_into(
    lat: torch.Tensor,
    v_b_t: torch.Tensor,
    codes: torch.Tensor,
    scale_buf: torch.Tensor,
    row_offset: int,
    scale_end: int,
    *,
    use_pdl: bool | None = None,
) -> None:
    """Compute fused V up-projection + K128 FP8 quantize for ``lat`` into a row slice of
    preallocated ``(codes, scale_buf)`` starting at ``row_offset``.

    ``scale_buf`` is contiguous int32 ``[ceil(heads / 4), scale_ld]``. Pass
    ``scale_end = scale_ld`` on the final slice to zero trailing alignment rows
    ``[total_rows, scale_ld)``, or ``scale_end = row_offset + lat.shape[0]`` on earlier slices.
    """
    slice_rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    if v != 128 or kv <= 0 or kv % 64 != 0:
        raise ValueError(
            f"v_up_fp8_quantize_into requires V=128, KV>0, KV%64==0; got {lat.shape}, {v_b_t.shape}"
        )
    if slice_rows == 0 and scale_end <= row_offset:
        return
    scale_ld = scale_buf.shape[1]
    span = max(slice_rows, scale_end - row_offset)
    block_m, block_k, warps, stages = _v_up_launch_config(max(slice_rows, 1), kv)
    pdl = True if use_pdl is None else bool(use_pdl)
    v_st_h, v_st_k, v_st_n = v_b_t.stride(0), v_b_t.stride(1), v_b_t.stride(2)
    v_k_contig = v_st_k == 1
    v_n_contig = (not v_k_contig) and (v_st_n == 1)
    aligned = (
        lat.stride(0) % 8 == 0
        and lat.stride(1) % 8 == 0
        and v_st_h % 8 == 0
        and ((v_st_n % 8 == 0) if v_k_contig else ((v_st_k % 8 == 0) if v_n_contig else False))
    )
    v_up_fp8_quantize_kernel[(heads, triton.cdiv(span, block_m))](
        lat,
        lat.stride(0),
        lat.stride(1),
        v_b_t,
        v_st_h,
        v_st_k,
        v_st_n,
        codes,
        scale_buf.view(torch.uint8),
        slice_rows,
        row_offset,
        scale_end,
        scale_ld,
        heads,
        KV=kv,
        V=v,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        USE_PDL=pdl,
        V_K_CONTIG=v_k_contig,
        V_N_CONTIG=v_n_contig,
        ALIGNED_STRIDES=aligned,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=pdl,
    )


def v_up_fp8_quantize_dg(
    lat: torch.Tensor,
    v_b_t: torch.Tensor,
    *,
    use_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MLA V-up BMM (``lat @ v_b_t``) + 1x128 FP8 E4M3 quantization with DeepGEMM scales."""
    if lat.dim() != 3 or lat.stride(2) != 1:
        raise ValueError(
            f"v_up_fp8_quantize_dg requires 3-D lat with unit last stride, got {lat.shape}"
        )
    rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    if v != 128 or kv <= 0 or kv % 64 != 0:
        raise ValueError(
            f"v_up_fp8_quantize_dg requires V=128, KV>0, KV%64==0; got {lat.shape}, {v_b_t.shape}"
        )
    scale_ld = (rows + SCALE_LD_ALIGN - 1) // SCALE_LD_ALIGN * SCALE_LD_ALIGN
    n_words = (heads + 3) // 4
    codes = torch.empty((rows, heads * v), dtype=torch.float8_e4m3fn, device=lat.device)
    if heads % 4 == 0:
        scale_buf = torch.empty((n_words, scale_ld), dtype=torch.int32, device=lat.device)
    else:
        scale_buf = torch.zeros((n_words, scale_ld), dtype=torch.int32, device=lat.device)
    if rows:
        v_up_fp8_quantize_into(lat, v_b_t, codes, scale_buf, 0, scale_ld, use_pdl=use_pdl)
    return codes, scale_buf[:, :rows].t()


@triton.jit
def layer_norm_fp8_quantize_r128c4_kernel(
    x_ptr,  # bf16 [rows, N], unit stride over N
    x_st,
    w_ptr,  # [N]
    b_ptr,  # [N]
    codes_ptr,  # e4m3 [rows, N], contiguous
    scale_ptr,  # int32 words of uint8 R128c4 scale [ceil(rows / 128) * 128 * (N // 128)]
    rows,
    N,
    eps,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS: tl.constexpr = BLOCK_N // 128
    num_blocks = N // 128
    kb = tl.arange(0, BLOCKS)
    word = r128c4_scale_word_index(row, kb, num_blocks)
    if USE_PDL:
        gdc_wait()
    if row < rows:
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(
            x_ptr + row_i64 * x_st + cols,
            mask=mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xbar = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0, eviction_policy="evict_last").to(tl.float32)
        y = tl.reshape(round_bf16(xbar * rstd * w + b), [BLOCKS, 128])
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS)
        cols2 = tl.reshape(cols, [BLOCKS, 128])
        tl.store(codes_ptr + row_i64 * N + cols2, codes, mask=cols2 < N)
        tl.store(scale_ptr + word, exponent * 0x01010101, mask=kb < num_blocks)
    else:
        tl.store(scale_ptr + word, tl.zeros([BLOCKS], tl.int32), mask=kb < num_blocks)


@triton.jit
def layer_norm_fp8_quantize_r128c4_tiled_kernel(
    x_ptr,  # bf16 [rows, N], unit stride over N
    x_st,
    w_ptr,  # [N]
    b_ptr,  # [N]
    codes_ptr,  # e4m3 [rows, N], contiguous
    scale_ptr,  # int32 words of uint8 R128c4 scale
    rows,
    N,
    eps,
    N_CONST: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr,
    ALIGNED_STRIDE: tl.constexpr,
):
    if ALIGNED_STRIDE:
        tl.assume(x_st % 8 == 0)
    row = tl.program_id(0)
    row_i64 = row.to(tl.int64)
    BLOCKS_C: tl.constexpr = BLOCK_C // 128
    num_blocks: tl.constexpr = N_CONST // 128
    if USE_PDL:
        gdc_wait()
    if row < rows:
        row_x = x_ptr + row_i64 * x_st
        s = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            s += tl.load(row_x + cols).to(tl.float32)
        mean = tl.sum(s, axis=0) / N

        vs = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            xb = tl.load(row_x + cols).to(tl.float32) - mean
            vs += xb * xb
        rstd = 1.0 / tl.sqrt(tl.sum(vs, axis=0) / N + eps)

        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            cols = c0 + tl.arange(0, BLOCK_C)
            x = tl.load(row_x + cols, eviction_policy="evict_first").to(tl.float32)
            w = tl.load(w_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            b = tl.load(b_ptr + cols, eviction_policy="evict_last").to(tl.float32)
            y = tl.reshape(round_bf16((x - mean) * rstd * w + b), [BLOCKS_C, 128])
            codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCKS_C)
            cols2 = tl.reshape(cols, [BLOCKS_C, 128])
            tl.store(codes_ptr + row_i64 * N_CONST + cols2, codes)
            kb = (c0 // 128) + tl.arange(0, BLOCKS_C)
            word = r128c4_scale_word_index(row, kb, num_blocks)
            tl.store(scale_ptr + word, exponent * 0x01010101)
    else:
        for c0 in tl.static_range(0, N_CONST, BLOCK_C):
            kb = (c0 // 128) + tl.arange(0, BLOCKS_C)
            word = r128c4_scale_word_index(row, kb, num_blocks)
            tl.store(scale_ptr + word, tl.zeros([BLOCKS_C], tl.int32))


def layer_norm_fp8_quantize_r128c4(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    eps: float,
    *,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm + 1x128 FP8 E4M3 quantization with SM107 R128c4 uint8 UE8M0 scales.

    Uses a single-pass kernel for ``rows <= 212`` and a 2048-wide tiled kernel for
    ``rows > 212`` when ``N % 2048 == 0``, matching
    ``fp8_quantize_1x128_packed_ue8m0(layer_norm(x, ...), use_r128c4_layout=True)``.
    """
    if x.dim() != 2 or x.shape[1] % 128 != 0 or x.stride(1) != 1:
        raise ValueError(
            "layer_norm_fp8_quantize_r128c4 requires 2-D unit last stride and N%128==0, "
            f"got {x.shape}"
        )
    rows, n = x.shape
    padded = (rows + R128C4_TILE_ROWS - 1) // R128C4_TILE_ROWS * R128C4_TILE_ROWS
    codes = torch.empty((rows, n), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((padded * n // 32,), dtype=torch.uint8, device=x.device)
    if rows:
        pdl = bool(use_pdl)
        aligned = x.stride(0) % 8 == 0
        if rows > _R128C4_ONEPASS_MAX_ROWS and n % _TILED_BLOCK_C == 0:
            layer_norm_fp8_quantize_r128c4_tiled_kernel[(padded,)](
                x,
                x.stride(0),
                norm_w,
                norm_b,
                codes,
                scale.view(torch.int32),
                rows,
                n,
                float(eps),
                N_CONST=n,
                BLOCK_C=_TILED_BLOCK_C,
                USE_PDL=pdl,
                ALIGNED_STRIDE=aligned,
                num_warps=4,
                launch_pdl=pdl,
            )
        else:
            warps = 8 if rows <= _R128C4_ONEPASS_MAX_ROWS else 4
            layer_norm_fp8_quantize_r128c4_kernel[(padded,)](
                x,
                x.stride(0),
                norm_w,
                norm_b,
                codes,
                scale.view(torch.int32),
                rows,
                n,
                float(eps),
                BLOCK_N=triton.next_power_of_2(n),
                USE_PDL=pdl,
                ALIGNED_STRIDE=aligned,
                num_warps=warps,
                launch_pdl=pdl,
            )
    return codes, scale


@triton.jit
def v_up_fp8_quantize_r128c4_kernel(
    lat_ptr,  # bf16 [slice_rows, heads, KV], unit stride over KV
    lat_st_m,
    lat_st_h,
    v_ptr,  # bf16 [heads, KV, V], any strides
    v_st_h,
    v_st_k,
    v_st_n,
    codes_ptr,  # e4m3 [total_rows, heads * V], contiguous
    scale_i32_ptr,  # int32 words of uint8 R128c4 scale [ceil(total_rows / 128) * 128 * heads]
    slice_rows,
    row_offset,
    scale_end,
    heads,
    KV: tl.constexpr,
    V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PDL: tl.constexpr,
    V_K_CONTIG: tl.constexpr,
    V_N_CONTIG: tl.constexpr,
    ALIGNED_STRIDES: tl.constexpr,
):
    if ALIGNED_STRIDES:
        tl.assume(lat_st_m % 8 == 0)
        tl.assume(lat_st_h % 8 == 0)
        tl.assume(v_st_h % 8 == 0)
        if V_K_CONTIG:
            tl.assume(v_st_n % 8 == 0)
        elif V_N_CONTIG:
            tl.assume(v_st_k % 8 == 0)
    h = tl.program_id(0)
    h_i64 = h.to(tl.int64)
    pid_m = tl.program_id(1)
    m_local = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_global = row_offset + m_local
    n = tl.arange(0, V)
    live = m_local < slice_rows
    in_scale = m_global < scale_end
    word = r128c4_scale_word_index(m_global, h, heads)
    if USE_PDL:
        gdc_wait()
    if pid_m * BLOCK_M < slice_rows:
        acc = tl.zeros([BLOCK_M, V], dtype=tl.float32)
        lat_base = lat_ptr + m_local[:, None].to(tl.int64) * lat_st_m + h_i64 * lat_st_h
        v_base = v_ptr + h_i64 * v_st_h
        for k0 in range(0, KV, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                lat_base + k[None, :],
                mask=live[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            if V_K_CONTIG:
                b_t = tl.load(
                    v_base + n[:, None] * v_st_n + k[None, :],
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, tl.trans(b_t), acc)
            elif V_N_CONTIG:
                b = tl.load(
                    v_base + k[:, None] * v_st_k + n[None, :],
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, b, acc)
            else:
                b = tl.load(
                    v_base + k[:, None] * v_st_k + n[None, :] * v_st_n,
                    eviction_policy="evict_last",
                )
                acc = tl.dot(a, b, acc)
        y = round_bf16(acc)
        codes, exponent = quantize_k128_ue8m0_exponents(y, BLOCK_M)
        tl.store(
            codes_ptr + m_global[:, None].to(tl.int64) * (heads * V) + h_i64 * V + n[None, :],
            codes,
            mask=live[:, None],
        )
        scale_word = tl.where(live, exponent * 0x01010101, 0)
        tl.store(scale_i32_ptr + word, scale_word, mask=in_scale)
    else:
        tl.store(scale_i32_ptr + word, tl.zeros([BLOCK_M], dtype=tl.int32), mask=in_scale)


def v_up_fp8_quantize_r128c4_into(
    lat: torch.Tensor,
    v_b_t: torch.Tensor,
    codes: torch.Tensor,
    scale_u8: torch.Tensor,
    row_offset: int,
    scale_end: int,
    *,
    use_pdl: bool = True,
) -> None:
    """Fused V up-projection + K128 FP8 quantize into preallocated SM107 R128c4 ``(codes, scale_u8)``.

    ``scale_u8`` is flat contiguous uint8 of length ``padded * heads * 4`` where
    ``padded = align(total_rows, 128)``. Pass ``scale_end = padded`` on the final slice to zero
    trailing R128c4 tile-padding rows ``[total_rows, padded)``, or
    ``scale_end = row_offset + lat.shape[0]`` on earlier slices.
    """
    slice_rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    if v != 128 or kv <= 0 or kv % 64 != 0:
        raise ValueError(
            f"v_up_fp8_quantize_r128c4_into requires V=128, KV>0, KV%64==0; "
            f"got {lat.shape}, {v_b_t.shape}"
        )
    if slice_rows == 0 and scale_end <= row_offset:
        return
    span = max(slice_rows, scale_end - row_offset)
    block_m, block_k, warps, stages = _v_up_launch_config(max(slice_rows, 1), kv)
    pdl = bool(use_pdl)
    v_st_h, v_st_k, v_st_n = v_b_t.stride(0), v_b_t.stride(1), v_b_t.stride(2)
    v_k_contig = v_st_k == 1
    v_n_contig = (not v_k_contig) and (v_st_n == 1)
    aligned = (
        lat.stride(0) % 8 == 0
        and lat.stride(1) % 8 == 0
        and v_st_h % 8 == 0
        and ((v_st_n % 8 == 0) if v_k_contig else ((v_st_k % 8 == 0) if v_n_contig else False))
    )
    v_up_fp8_quantize_r128c4_kernel[(heads, triton.cdiv(span, block_m))](
        lat,
        lat.stride(0),
        lat.stride(1),
        v_b_t,
        v_st_h,
        v_st_k,
        v_st_n,
        codes,
        scale_u8.view(torch.int32),
        slice_rows,
        row_offset,
        scale_end,
        heads,
        KV=kv,
        V=v,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        USE_PDL=pdl,
        V_K_CONTIG=v_k_contig,
        V_N_CONTIG=v_n_contig,
        ALIGNED_STRIDES=aligned,
        num_warps=warps,
        num_stages=stages,
        launch_pdl=pdl,
    )


def v_up_fp8_quantize_r128c4(
    lat: torch.Tensor,
    v_b_t: torch.Tensor,
    *,
    use_pdl: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused MLA V-up BMM (``lat @ v_b_t``) + 1x128 FP8 E4M3 quantization with SM107 R128c4 scales."""
    if lat.dim() != 3 or lat.stride(2) != 1:
        raise ValueError(
            f"v_up_fp8_quantize_r128c4 requires 3-D lat with unit last stride, got {lat.shape}"
        )
    rows, heads, kv = lat.shape
    v = v_b_t.shape[2]
    if v != 128 or kv % 64 != 0:
        raise ValueError(
            f"v_up_fp8_quantize_r128c4 requires V=128, KV%64==0; got {lat.shape}, {v_b_t.shape}"
        )
    padded = (rows + R128C4_TILE_ROWS - 1) // R128C4_TILE_ROWS * R128C4_TILE_ROWS
    codes = torch.empty((rows, heads * v), dtype=torch.float8_e4m3fn, device=lat.device)
    scale = torch.empty((padded * heads * v // 32,), dtype=torch.uint8, device=lat.device)
    if rows:
        v_up_fp8_quantize_r128c4_into(lat, v_b_t, codes, scale, 0, padded, use_pdl=use_pdl)
    return codes, scale
