# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernel for fused MTP embedding lookup + dual RMSNorm + optional FP8/NVFP4 quantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.flashinfer_utils import get_env_enable_pdl
from tensorrt_llm._torch.modules.fla.op import gdc_wait_with_memory_clobber

from ...ops.attention.qsa_paged_kv_store_nvfp4 import _e2m1x2

_E4M3_MAX_C = tl.constexpr(448.0)

QUANT_NONE = 0
QUANT_FP8 = 1
QUANT_NVFP4 = 2

_ENABLE_PDL = (
    bool(get_env_enable_pdl())
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 9
)


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )


def _padded_rows(rows: int) -> int:
    return -(-rows // 128) * 128


def _padded_scale_cols(k: int) -> int:
    return -(-(k // 16) // 4) * 4


@triton.jit(do_not_specialize=["rows", "padded_rows", "vocab", "h_stride", "eps"])
def _mtp_embed_eh_norm_kernel(
    ids_ptr,
    embed_ptr,
    hidden_ptr,
    enorm_ptr,
    hnorm_ptr,
    gs_ptr,
    out_bf16,
    out_q,
    out_sf,
    rows,
    padded_rows,
    vocab,
    h_stride,
    eps,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    QUANT_NVFP4: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Grid (padded_rows, 2): half 0 computes enorm(embed[id]), half 1 computes hnorm(hidden)."""
    N_BLK: tl.constexpr = H // 16
    N_BLK_PAD: tl.constexpr = H_PAD // 16
    HALF_H: tl.constexpr = H // 2
    HALF_H_PAD: tl.constexpr = H_PAD // 2
    TOTAL_BLK: tl.constexpr = 2 * N_BLK

    row = tl.program_id(0)
    half = tl.program_id(1)
    row64 = row.to(tl.int64)
    if USE_PDL:
        gdc_wait_with_memory_clobber()
    if row >= rows:
        if QUANT_NVFP4:
            blk = tl.arange(0, N_BLK_PAD)
            blk_ok = blk < N_BLK
            gblk = half * N_BLK + blk
            sf_off = (
                (gblk % 4)
                + (gblk // 4) * 512
                + (row64 % 32) * 16
                + ((row64 % 128) // 32) * 4
                + (row64 // 128) * (128 * TOTAL_BLK)
            )
            tl.store(out_sf + sf_off, tl.zeros([N_BLK_PAD], tl.uint8), mask=blk_ok)
        if USE_PDL:
            tl.debug_barrier()
            tl.extra.cuda.gdc_launch_dependents()
        return

    cols = tl.arange(0, H_PAD)
    col_ok = cols < H
    if half == 0:
        tok = tl.load(ids_ptr + row64).to(tl.int64)
        row_ok = (tok >= 0) & (tok < vocab)
        safe_tok = tl.where(row_ok, tok, 0)
        x_bf = tl.load(embed_ptr + safe_tok * H + cols, mask=col_ok & row_ok, other=0.0)
        w_f = tl.load(enorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)
    else:
        row_ok = row < rows
        x_bf = tl.load(hidden_ptr + row64 * h_stride + cols, mask=col_ok, other=0.0)
        w_f = tl.load(hnorm_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)

    x_f = tl.where(col_ok, x_bf.to(tl.float32), 0.0)
    inv = tl.math.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / H) + eps)
    # Match family branch RMSNorm contract: round normalized activations to BF16 before weight scale.
    out_f = (x_f * inv).to(tl.bfloat16).to(tl.float32) * w_f
    # Zero invalid token outputs after normalization so eps=0 cannot emit NaN.
    out_bf = tl.where(col_ok & row_ok, out_f, 0.0).to(tl.bfloat16)

    dst_col_off = row64 * (2 * H) + half * H + cols
    tl.store(out_bf16 + dst_col_off, out_bf, mask=col_ok)

    if QUANT_FP8:
        inv_s = tl.math.div_rn(1.0, tl.load(gs_ptr))
        q_fp8 = tl.clamp(out_bf.to(tl.float32) * inv_s, -_E4M3_MAX_C, _E4M3_MAX_C).to(tl.float8e4nv)
        tl.store(out_q + dst_col_off, q_fp8.to(tl.uint8, bitcast=True), mask=col_ok)
    elif QUANT_NVFP4:
        gs = tl.load(gs_ptr)
        inv_gs = _rcp_approx(gs)
        rcp_6 = _rcp_approx(tl.full([N_BLK_PAD], 6.0, tl.float32))
        blk = tl.arange(0, N_BLK_PAD)
        blk_ok = blk < N_BLK
        half_cols = tl.arange(0, HALF_H_PAD)
        half_ok = half_cols < HALF_H
        v_blk = tl.reshape(tl.where(col_ok, out_bf.to(tl.float32), 0.0), [N_BLK_PAD, 16])
        block_max = tl.max(tl.abs(v_blk), axis=1)
        sf_val = tl.minimum(gs * (block_max * rcp_6), _E4M3_MAX_C)
        sf_code = sf_val.to(tl.float8e4nv)
        sf_rnd = sf_code.to(tl.float32)
        out_sc = tl.where((block_max != 0.0) & (sf_rnd > 0.0), _rcp_approx(sf_rnd * inv_gs), 0.0)
        v_sc = v_blk * out_sc[:, None]
        v_even, v_odd = tl.split(tl.reshape(v_sc, [HALF_H_PAD, 2]))
        codes = (_e2m1x2(v_even, v_odd) & 0xFF).to(tl.uint8)
        tl.store(out_q + row64 * H + half * HALF_H + half_cols, codes, mask=half_ok)
        sf_u8 = sf_code.to(tl.uint8, bitcast=True)
        gblk = half * N_BLK + blk
        sf_off = (
            (gblk % 4)
            + (gblk // 4) * 512
            + (row64 % 32) * 16
            + ((row64 % 128) // 32) * 4
            + (row64 // 128) * (128 * TOTAL_BLK)
        )
        tl.store(out_sf + sf_off, sf_u8, mask=blk_ok)

    if USE_PDL:
        tl.debug_barrier()
        tl.extra.cuda.gdc_launch_dependents()


def supports_mtp_embed_eh_norm(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    *,
    quant: int = QUANT_NONE,
    q_scale: torch.Tensor | None = None,
) -> bool:
    """Return True if all inputs satisfy the fused MTP embed+eh_norm kernel preconditions."""
    if hidden_states.ndim != 2 or not hidden_states.is_cuda:
        return False
    rows, h = hidden_states.shape
    dev = hidden_states.device
    if (
        rows <= 0
        or h <= 0
        or h % 64 != 0
        or h > 8192
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.stride(1) != 1
        or input_ids.ndim != 1
        or input_ids.shape != (rows,)
        or input_ids.dtype not in (torch.int32, torch.int64)
        or not input_ids.is_contiguous()
        or input_ids.device != dev
        or embed_tokens.ndim != 2
        or embed_tokens.shape[0] <= 0
        or embed_tokens.shape[1] != h
        or embed_tokens.dtype != torch.bfloat16
        or not embed_tokens.is_contiguous()
        or embed_tokens.device != dev
        or enorm.shape != (h,)
        or enorm.dtype != torch.bfloat16
        or not enorm.is_contiguous()
        or enorm.device != dev
        or hnorm.shape != (h,)
        or hnorm.dtype != torch.bfloat16
        or not hnorm.is_contiguous()
        or hnorm.device != dev
    ):
        return False
    if quant != QUANT_NONE:
        if (
            q_scale is None
            or q_scale.dtype != torch.float32
            or q_scale.numel() != 1
            or not q_scale.is_contiguous()
            or q_scale.device != dev
        ):
            return False
    return True


def launch_mtp_embed_eh_norm(
    input_ids: torch.Tensor,
    embed_tokens: torch.Tensor,
    hidden_states: torch.Tensor,
    enorm: torch.Tensor,
    hnorm: torch.Tensor,
    eps: float,
    *,
    quant: int = QUANT_NONE,
    q_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Launch fused MTP embed+eh_norm and return explicit ``(out_bf16, out_q, out_sf)``."""
    rows, h = hidden_states.shape
    dev = hidden_states.device
    out_bf16 = torch.empty((rows, 2 * h), dtype=torch.bfloat16, device=dev)
    if quant == QUANT_NVFP4:
        assert q_scale is not None
        out_q = torch.empty((rows, h), dtype=torch.uint8, device=dev)
        out_sf = torch.empty(
            _padded_rows(rows) * _padded_scale_cols(2 * h), dtype=torch.uint8, device=dev
        )
        q_ptr = out_q
        sf_ptr = out_sf
        gs_ptr = q_scale
        p_rows = _padded_rows(rows)
    elif quant == QUANT_FP8:
        assert q_scale is not None
        out_q = torch.empty((rows, 2 * h), dtype=torch.float8_e4m3fn, device=dev)
        out_sf = None
        q_ptr = out_q.view(torch.uint8)
        sf_ptr = out_bf16.view(torch.uint8)
        gs_ptr = q_scale
        p_rows = rows
    else:
        out_q = None
        out_sf = None
        q_ptr = out_bf16.view(torch.uint8)
        sf_ptr = out_bf16.view(torch.uint8)
        gs_ptr = enorm
        p_rows = rows

    h_pad = triton.next_power_of_2(h)
    pdl = _ENABLE_PDL
    _mtp_embed_eh_norm_kernel[(p_rows, 2)](
        input_ids,
        embed_tokens,
        hidden_states,
        enorm,
        hnorm,
        gs_ptr,
        out_bf16,
        q_ptr,
        sf_ptr,
        rows,
        p_rows,
        embed_tokens.shape[0],
        hidden_states.stride(0),
        float(eps),
        H=h,
        H_PAD=h_pad,
        QUANT_FP8=(quant == QUANT_FP8),
        QUANT_NVFP4=(quant == QUANT_NVFP4),
        USE_PDL=pdl,
        num_warps=8,
        launch_pdl=pdl,
    )
    return out_bf16, out_q, out_sf
