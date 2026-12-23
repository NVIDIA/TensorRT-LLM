# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context step's pre-attention prep, Q quantization and KV append, in one launch.

On a context step the fmk context FMHA path (``kernels/fmk_context_fmha``) runs, per layer,
``preattn_prep`` (``_preattn_prep_rows_vec_kernel``) and then the context preprocess
(``thop.trtllm_gen_context_preprocess``: the decoder-info kernel and
``applyBiasRopeUpdateKVCacheV2``, which on this model rotates nothing -- RoPE is prep's --
and writes Q in E4M3, K and V in E4M3 into the paged cache, and the FMHA's scale words).
``ctx_prep_append`` is prep's vectorized rows kernel with those writes folded in:

* ``qkv_out`` and ``gate_out``: bit for bit ``preattn_prep``'s (the kernel body is copied
  verbatim; the fused operand is still written so a call that ends up on the built-in
  preprocess reads the same operand);
* ``q_fp8[t, h, :] = e4m3(q'[t, h])``, ``e4m3(x) = e4m3_rn_satfinite(bf16(x * bf16(s)))``,
  ``s = kv_scale_orig_quant[0]`` (``store_8bits_vec``, as ``preattn_prep_append``);
* ``kv_pool[block_tables[r, 0, p // P], g, p % P, :] = e4m3(k'[t, g])`` and the V page
  likewise with ``e4m3(v[t, g])``, ``r = row_req[t]``, ``p = row_pos[t]``;
* ``bmm1[0:2] = [u * u * bmm1_host, that * log2(e)]``, ``bmm2[0] = o_scale * u``,
  ``u = kv_scale_quant_orig[0]``.

The equality of the Q bytes, the cache bytes and the scale words with the built-in
preprocess on served steps is checked in-server by the fmk path's shadow mode
(``SHADOW``), which runs both on the same step and compares.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice
except ImportError:  # the pre-3.2 layout
    from triton.language.extra.cuda import libdevice

from .paged_decode_attention import _to_cache_fp8
from .preattn_prep import (
    HEAD_DIM,
    ROW_VEC_BLOCK,
    ROW_VEC_WARPS,
    _normalize,
    _rotate,
    _rsqrt_approx_ftz,
    is_rope_table,
)


@triton.jit(do_not_specialize=["rows"])
def _ctx_prep_append_kernel(
    qkv_ptr,
    qkv_out_ptr,
    gate_out_ptr,
    cos_sin_ptr,
    positions_ptr,
    rows,
    qkv_stride,
    qkv_out_stride,
    gate_out_stride,
    eps,
    q_scale,
    q8_ptr,
    pool_ptr,
    bt_ptr,
    bt_stride_req,
    bt_stride_kv,
    row_req_ptr,
    row_pos_ptr,
    orig_quant_ptr,
    quant_orig_ptr,
    bmm1_ptr,
    bmm2_ptr,
    bmm1_host,
    o_scale,
    P: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    QKV_PERMUTED: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    LAUNCH_WITH_PDL: tl.constexpr,
    BLOCK: tl.constexpr,
    WRITE_QKV: tl.constexpr = True,
    TRIGGER_AT_ENTRY: tl.constexpr = False,
    WRITE_GATE: tl.constexpr = True,
):
    """``_preattn_prep_rows_vec_kernel`` (same loads, arithmetic and BF16 outputs, copied
    verbatim) plus what the context preprocess's QKV kernel (``applyBiasRopeUpdateKVCacheV2``,
    no rotation on this model: RoPE is prep's) and its decoder-info kernel write for the FMHA:
    Q in E4M3 ``[rows, H, 64]``, K and V in E4M3 at the row's cache slot, and the two FMHA
    scale words. ``row_req`` / ``row_pos``: each row's request (block-table row) and cache
    position."""
    D: tl.constexpr = 64
    HALF: tl.constexpr = 32
    if LAUNCH_WITH_PDL:
        if TRIGGER_AT_ENTRY:
            tl.extra.cuda.gdc_launch_dependents()
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    row = row.to(tl.int64)
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    kv_head = head - NUM_Q_HEADS
    in_row = qkv_ptr + row * qkv_stride
    out_row = qkv_out_ptr + row * qkv_out_stride
    PAGE_BYTES: tl.constexpr = NUM_KV_HEADS * P * 64
    scale_bf16 = tl.load(orig_quant_ptr).to(tl.bfloat16)
    req = tl.load(row_req_ptr + row, mask=valid, other=0).to(tl.int64)
    pos = tl.load(row_pos_ptr + row, mask=valid, other=0).to(tl.int64)

    d = tl.arange(0, D)[None, :]
    valid2 = valid[:, None]
    if is_q:
        if QKV_PERMUTED:
            gate_in = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * D + head * D
        else:
            gate_in = head * 2 * D + D
        if (
            WRITE_GATE
        ):  # False skips the gate copy only (the caller keeps the gate as a view of qkv)
            gate = tl.load(in_row[:, None] + gate_in + d, mask=valid2)
            tl.store(
                gate_out_ptr + row[:, None] * gate_out_stride + head * D + d, gate, mask=valid2
            )
    else:
        if QKV_PERMUTED:
            v_in = NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
        else:
            v_in = 2 * NUM_Q_HEADS * D + NUM_KV_HEADS * D + kv_head * D
        value = tl.load(in_row[:, None] + v_in + d, mask=valid2)
        if WRITE_QKV:
            tl.store(
                out_row[:, None] + (NUM_Q_HEADS + NUM_KV_HEADS) * D + kv_head * D + d,
                value,
                mask=valid2,
            )
        page_v = tl.load(
            bt_ptr + req * bt_stride_req + bt_stride_kv + pos // P, mask=valid, other=0
        )
        dst_v = pool_ptr + page_v.to(tl.int64) * PAGE_BYTES + (kv_head * P + pos % P) * D
        tl.store(dst_v[:, None] + d, _to_cache_fp8(value, scale_bf16), mask=valid2)

    if QKV_PERMUTED:
        in_off = tl.where(is_q, head * D, NUM_Q_HEADS * D + kv_head * D)
    else:
        in_off = tl.where(is_q, head * 2 * D, 2 * NUM_Q_HEADS * D + kv_head * D)
    out_off = tl.where(is_q, head * D, NUM_Q_HEADS * D + kv_head * D)
    scale = tl.where(is_q, q_scale, 1.0)

    lane = tl.arange(0, 8)[None, :, None]
    element = tl.arange(0, 8)[None, None, :]
    valid3 = valid[:, None, None]
    x = tl.load(in_row[:, None, None] + in_off + lane * 8 + element, mask=valid3, other=0.0)
    # Element e = 4a + 2b + c of a lane: split off c, then b, then a.
    x = tl.reshape(x.to(tl.float32), (BLOCK, 8, 2, 2, 2))
    x_c0, x_c1 = tl.split(x)
    x_c0b0, x_c0b1 = tl.split(x_c0)
    x_c1b0, x_c1b1 = tl.split(x_c1)
    x0, x4 = tl.split(x_c0b0)
    x2, x6 = tl.split(x_c0b1)
    x1, x5 = tl.split(x_c1b0)
    x3, x7 = tl.split(x_c1b1)
    s = libdevice.add_rn(x0 * x0, x1 * x1)
    s = libdevice.add_rn(s, x2 * x2)
    s = libdevice.add_rn(s, x3 * x3)
    s = libdevice.add_rn(s, x4 * x4)
    s = libdevice.add_rn(s, x5 * x5)
    s = libdevice.add_rn(s, x6 * x6)
    s = libdevice.add_rn(s, x7 * x7)
    # Lane l = 4 * bit2 + 2 * bit1 + bit0: sum over bit 0, then bit 1, then bit 2.
    s = tl.reshape(s, (BLOCK, 2, 2, 2))
    total = tl.sum(tl.sum(tl.sum(s, axis=3), axis=2), axis=1)
    inverse_rms = _rsqrt_approx_ftz(total / 64.0 + eps)[:, None]
    y0 = _normalize(x0, inverse_rms, scale)
    y1 = _normalize(x1, inverse_rms, scale)
    y2 = _normalize(x2, inverse_rms, scale)
    y3 = _normalize(x3, inverse_rms, scale)
    y4 = _normalize(x4, inverse_rms, scale)
    y5 = _normalize(x5, inverse_rms, scale)
    y6 = _normalize(x6, inverse_rms, scale)
    y7 = _normalize(x7, inverse_rms, scale)

    if APPLY_ROPE:
        position = tl.load(positions_ptr + row, mask=valid, other=0).to(tl.int64)
        table = (
            cos_sin_ptr + position[:, None, None] * D + lane * 4 + tl.arange(0, 4)[None, None, :]
        )
        # Pair j = 2 * j1 + j0 of a lane (elements 2j, 2j + 1): split off j0, then j1.
        cos = tl.reshape(tl.load(table, mask=valid3, other=0.0), (BLOCK, 8, 2, 2))
        sin = tl.reshape(tl.load(table + HALF, mask=valid3, other=0.0), (BLOCK, 8, 2, 2))
        cos_even, cos_odd = tl.split(cos)
        cos0, cos2 = tl.split(cos_even)
        cos1, cos3 = tl.split(cos_odd)
        sin_even, sin_odd = tl.split(sin)
        sin0, sin2 = tl.split(sin_even)
        sin1, sin3 = tl.split(sin_odd)
        y0, y1 = _rotate(y0, y1, cos0, sin0)
        y2, y3 = _rotate(y2, y3, cos1, sin1)
        y4, y5 = _rotate(y4, y5, cos2, sin2)
        y6, y7 = _rotate(y6, y7, cos3, sin3)

    y_c0 = tl.join(
        tl.join(y0.to(tl.bfloat16), y4.to(tl.bfloat16)),
        tl.join(y2.to(tl.bfloat16), y6.to(tl.bfloat16)),
    )
    y_c1 = tl.join(
        tl.join(y1.to(tl.bfloat16), y5.to(tl.bfloat16)),
        tl.join(y3.to(tl.bfloat16), y7.to(tl.bfloat16)),
    )
    y = tl.reshape(tl.join(y_c0, y_c1), (BLOCK, 8, 8))
    if WRITE_QKV:
        tl.store(out_row[:, None, None] + out_off + lane * 8 + element, y, mask=valid3)
    # The E4M3 copies of the BF16 values just stored: Q into the FMHA's query buffer, K into
    # the cache's K page at the row's slot.
    y8 = _to_cache_fp8(y, scale_bf16)
    if is_q:
        dst = q8_ptr + (row * NUM_Q_HEADS + head) * D
    else:
        page_k = tl.load(bt_ptr + req * bt_stride_req + pos // P, mask=valid, other=0)
        dst = pool_ptr + page_k.to(tl.int64) * PAGE_BYTES + (kv_head * P + pos % P) * D
    tl.store(dst[:, None, None] + lane * 8 + element, y8, mask=valid3)
    if (tl.program_id(0) == 0) & (head == 0):
        # The FMHA's scale words, in the built-in kernel's operation order:
        # (s_q * s_k) * bmm1_host, then that * log2(e); o_scale * s_v.
        uq = tl.load(quant_orig_ptr)
        bmm1 = uq * uq * bmm1_host
        tl.store(bmm1_ptr, bmm1)
        tl.store(bmm1_ptr + 1, bmm1 * 1.4426950408889634)
        tl.store(bmm2_ptr, o_scale * uq)


def ctx_prep_append(
    qkv: torch.Tensor,
    cos_sin: Optional[torch.Tensor],
    position_ids: Optional[torch.Tensor],
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
    qkv_permuted: bool,
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    row_req: torch.Tensor,
    row_pos: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    q_fp8: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    bmm1_host_scale: float,
    o_scale: float = 1.0,
    enable_pdl: bool = False,
    write_qkv: bool = True,
    write_gate: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """See the module docstring. ``kv_pool`` E4M3 ``[pages, G, P, 64]`` (contiguous);
    ``block_tables`` int32 ``[R, 2, width]`` (unit last stride); ``row_req`` / ``row_pos`` int32
    ``[rows]``; ``q_fp8`` E4M3 with at least ``rows * H * 64`` elements; scales fp32."""
    rows, width = qkv.shape
    page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
    if (
        qkv.dtype != torch.bfloat16
        or qkv.stride(-1) != 1
        or width != 2 * (num_q_heads + num_kv_heads) * HEAD_DIM
        or kv_pool.dtype != torch.float8_e4m3fn
        or kv_pool.dim() != 4
        or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
        or not kv_pool.is_contiguous()
        or page & (page - 1) != 0
        or block_tables.dtype != torch.int32
        or block_tables.dim() != 3
        or block_tables.shape[1] != 2
        or block_tables.stride(-1) != 1
        or row_req.numel() < rows
        or row_pos.numel() < rows
        or q_fp8.numel() < rows * num_q_heads * HEAD_DIM
    ):
        raise ValueError(
            f"ctx_prep_append: unsupported inputs (qkv {qkv.dtype} {tuple(qkv.shape)}, pool "
            f"{kv_pool.dtype} {tuple(kv_pool.shape)}, table {block_tables.dtype} "
            f"{tuple(block_tables.shape)} strides {block_tables.stride()})"
        )
    qkv_out = torch.empty(
        (rows, (num_q_heads + 2 * num_kv_heads) * HEAD_DIM), dtype=qkv.dtype, device=qkv.device
    )
    gate_out = (
        torch.empty((rows, num_q_heads * HEAD_DIM), dtype=qkv.dtype, device=qkv.device)
        if write_gate
        else torch.empty((1, num_q_heads * HEAD_DIM), dtype=qkv.dtype, device=qkv.device)
    )
    positions = None
    if cos_sin is not None:
        positions = position_ids.reshape(-1)
        if positions.numel() != rows or not is_rope_table(cos_sin):
            raise ValueError("ctx_prep_append: RoPE needs one position per row and a cos/sin table")
    if rows == 0:
        return qkv_out, gate_out
    _ctx_prep_append_kernel[(triton.cdiv(rows, ROW_VEC_BLOCK), num_q_heads + num_kv_heads)](
        qkv,
        qkv_out,
        gate_out,
        cos_sin,
        positions,
        rows,
        qkv.stride(0),
        qkv_out.stride(0),
        gate_out.stride(0),
        eps,
        q_scale,
        q_fp8,
        kv_pool,
        block_tables,
        block_tables.stride(0),
        block_tables.stride(1),
        row_req,
        row_pos,
        kv_scale_orig_quant,
        kv_scale_quant_orig,
        bmm1_scale,
        bmm2_scale,
        float(bmm1_host_scale),
        float(o_scale),
        P=page,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        QKV_PERMUTED=qkv_permuted,
        APPLY_ROPE=cos_sin is not None,
        LAUNCH_WITH_PDL=enable_pdl,
        BLOCK=ROW_VEC_BLOCK,
        WRITE_QKV=bool(write_qkv),
        WRITE_GATE=bool(write_gate),
        num_warps=ROW_VEC_WARPS,
        launch_pdl=enable_pdl,
    )
    return qkv_out, gate_out


@triton.jit(do_not_specialize=["rows"])
def _ctx_append_kernel(
    qkv_ptr,
    qkv_stride,
    q8_ptr,
    pool_ptr,
    bt_ptr,
    bt_stride_req,
    bt_stride_kv,
    row_req_ptr,
    row_pos_ptr,
    orig_quant_ptr,
    quant_orig_ptr,
    bmm1_ptr,
    bmm2_ptr,
    bmm1_host,
    o_scale,
    rows,
    P: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program: BLOCK rows of one head of the fused operand ``[q' | k' | v]`` -> E4M3 Q, or the
    K / V cache slot of each row (``store_8bits_vec``)."""
    D: tl.constexpr = 64
    PAGE_BYTES: tl.constexpr = NUM_KV_HEADS * P * 64
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < rows
    row = row.to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, D)[None, :]
    valid2 = valid[:, None]
    scale_bf16 = tl.load(orig_quant_ptr).to(tl.bfloat16)
    x = tl.load(qkv_ptr + row[:, None] * qkv_stride + head * D + d, mask=valid2, other=0.0)
    y8 = _to_cache_fp8(x, scale_bf16)
    if head < NUM_Q_HEADS:
        tl.store(q8_ptr + (row[:, None] * NUM_Q_HEADS + head) * D + d, y8, mask=valid2)
    else:
        kvh = head - NUM_Q_HEADS
        is_v = (kvh >= NUM_KV_HEADS).to(tl.int64)
        g = kvh % NUM_KV_HEADS
        req = tl.load(row_req_ptr + row, mask=valid, other=0).to(tl.int64)
        pos = tl.load(row_pos_ptr + row, mask=valid, other=0).to(tl.int64)
        page = tl.load(
            bt_ptr + req * bt_stride_req + is_v * bt_stride_kv + pos // P, mask=valid, other=0
        )
        dst = pool_ptr + page.to(tl.int64) * PAGE_BYTES + (g * P + pos % P) * D
        tl.store(dst[:, None] + d, y8, mask=valid2)
    if (tl.program_id(0) == 0) & (head == 0):
        uq = tl.load(quant_orig_ptr)
        bmm1 = uq * uq * bmm1_host
        tl.store(bmm1_ptr, bmm1)
        tl.store(bmm1_ptr + 1, bmm1 * 1.4426950408889634)
        tl.store(bmm2_ptr, o_scale * uq)


APPEND_BLOCK = 64


def ctx_append(
    qkv: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    kv_pool: torch.Tensor,
    block_tables: torch.Tensor,
    row_req: torch.Tensor,
    row_pos: torch.Tensor,
    kv_scale_orig_quant: torch.Tensor,
    kv_scale_quant_orig: torch.Tensor,
    q_fp8: torch.Tensor,
    bmm1_scale: torch.Tensor,
    bmm2_scale: torch.Tensor,
    bmm1_host_scale: float,
    o_scale: float = 1.0,
) -> None:
    """``ctx_append``: what the context preprocess writes for the FMHA, from the fused operand
    ``qkv`` ``[rows, (H + 2G) * 64]`` (``[q' | k' | v]``, BF16): E4M3 Q, the K / V cache append at
    each row's slot and the two scale words -- the same conversions and operation order as
    ``ctx_prep_append`` (``store_8bits_vec``), in one launch, run eagerly by the fmk call (never
    inside a captured graph piece)."""
    rows, width = qkv.shape
    page = kv_pool.shape[2] if kv_pool.dim() == 4 else 0
    if (
        qkv.dtype != torch.bfloat16
        or qkv.stride(-1) != 1
        or width != (num_q_heads + 2 * num_kv_heads) * HEAD_DIM
        or kv_pool.dtype != torch.float8_e4m3fn
        or kv_pool.dim() != 4
        or tuple(kv_pool.shape[1:]) != (num_kv_heads, page, HEAD_DIM)
        or not kv_pool.is_contiguous()
        or page & (page - 1) != 0
        or block_tables.dtype != torch.int32
        or block_tables.dim() != 3
        or block_tables.stride(-1) != 1
        or row_req.numel() < rows
        or row_pos.numel() < rows
        or q_fp8.numel() < rows * num_q_heads * HEAD_DIM
    ):
        raise ValueError(
            f"ctx_append: unsupported inputs (qkv {qkv.dtype} {tuple(qkv.shape)} strides {qkv.stride()}, pool "
            f"{kv_pool.dtype} {tuple(kv_pool.shape)}, table {block_tables.dtype} {tuple(block_tables.shape)})"
        )
    if rows == 0:
        return
    _ctx_append_kernel[(triton.cdiv(rows, APPEND_BLOCK), num_q_heads + 2 * num_kv_heads)](
        qkv,
        qkv.stride(0),
        q_fp8,
        kv_pool,
        block_tables,
        block_tables.stride(0),
        block_tables.stride(1),
        row_req,
        row_pos,
        kv_scale_orig_quant,
        kv_scale_quant_orig,
        bmm1_scale,
        bmm2_scale,
        float(bmm1_host_scale),
        float(o_scale),
        rows,
        P=page,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        BLOCK=APPEND_BLOCK,
        num_warps=4,
    )


__all__ = ["ctx_append", "ctx_prep_append"]
