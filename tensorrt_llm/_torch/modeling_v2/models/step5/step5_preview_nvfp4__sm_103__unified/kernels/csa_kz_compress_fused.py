# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 Triton kernels for Step-5 CSA Kz store and region compression.

Implements exact Step-5 CSA region compression semantics:
  m_r        = max_{t in 0..7, d in 0..255} z[r, t, d]
  w[r, t, d] = exp(z[r, t, d] - m_r)
  den[r, d]  = sum_t w[r, t, d]
  s[r, d]    = sum_t w[r, t, d] * k[r, t, d] / max(den[r, d], 1e-20)  (0 where den == 0)
  out[r, d]  = bf16(s[r, d])
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _compute_region_summary(k_f32, z_f32):
    """Exact Step-5 CSA region compression over `[T_REGION, D]` fp32 tensors."""
    shift = tl.max(z_f32)
    weights = tl.math.exp(z_f32 - shift)
    den = tl.sum(weights, axis=0)
    num = tl.sum(weights * k_f32, axis=0)
    floored = tl.maximum(den, 1e-20)
    summary = tl.where(den > 0.0, tl.math.div_rn(num, floored), 0.0)
    return summary.to(tl.bfloat16)


@triton.jit
def _csa_region_compress_kernel(
    k_ptr,
    z_ptr,
    out_ptr,
    k_stride_r,
    k_stride_t,
    z_stride_r,
    z_stride_t,
    out_stride_r,
    T_REGION: tl.constexpr,
    DIM: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs_t = tl.arange(0, T_REGION).to(tl.int64)
    offs_d = tl.arange(0, DIM).to(tl.int64)

    k_ptrs = k_ptr + r * k_stride_r + offs_t[:, None] * k_stride_t + offs_d[None, :]
    z_ptrs = z_ptr + r * z_stride_r + offs_t[:, None] * z_stride_t + offs_d[None, :]

    k_f32 = tl.load(k_ptrs).to(tl.float32)
    z_f32 = tl.load(z_ptrs).to(tl.float32)

    out_vals = _compute_region_summary(k_f32, z_f32)
    tl.store(out_ptr + r * out_stride_r + offs_d, out_vals)


def triton_csa_region_compress(
    k: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Single-kernel CSA region compression: `[R, 8, 256]` bf16 -> `[R, 256]`."""
    regions, t_region, dim = k.shape
    out = torch.empty((regions, dim), dtype=torch.bfloat16, device=k.device)
    if regions == 0:
        return out
    _csa_region_compress_kernel[(regions,)](
        k,
        z,
        out,
        k.stride(0),
        k.stride(1),
        z.stride(0),
        z.stride(1),
        out.stride(0),
        T_REGION=t_region,
        DIM=dim,
        num_warps=4,
    )
    return out


# ==============================================================================
# 2. Decode Fused Kz Store + Region Compress (1 CTA per request, CUDA-graph safe)
# ==============================================================================


@triton.jit
def _csa_decode_kz_store_and_compress_kernel(
    k_ptr,
    z_ptr,
    kz_ptr,  # [kz_pages, tpb, 2, D] bf16
    summary_ptr,  # [full_pages, rpb, D] bf16
    block_table_ptr,  # [slots, table_width] int32 (full-attention summary slots)
    kz_block_table_ptr,  # [slots, table_width] int32 (kz slots; aliases block_table_ptr in 2-pool mode)
    req_idx_ptr,  # [B] int32
    positions_ptr,  # [B] int32 or int64
    k_stride_row,
    z_stride_row,
    kz_stride_page,
    kz_stride_tok,
    kz_stride_kz,
    s_stride_page,
    s_stride_reg,
    bt_stride_row,
    kz_bt_stride_row,
    TOKENS_PER_BLOCK: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    REGIONS_PER_BLOCK: tl.constexpr,
    DIM: tl.constexpr,
    ONLY_COMPLETED: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, DIM).to(tl.int64)

    pos = tl.load(positions_ptr + row).to(tl.int64)
    req = tl.load(req_idx_ptr + row).to(tl.int64)
    bt_row = block_table_ptr + req * bt_stride_row
    kz_bt_row = kz_block_table_ptr + req * kz_bt_stride_row

    lpage = pos // TOKENS_PER_BLOCK
    tok_off = pos % TOKENS_PER_BLOCK
    sum_slot = tl.load(bt_row + lpage).to(tl.int64)
    kz_slot = tl.load(kz_bt_row + lpage).to(tl.int64)

    k_cur = tl.load(k_ptr + row * k_stride_row + offs_d)
    z_cur = tl.load(z_ptr + row * z_stride_row + offs_d)

    kz_dst_base = kz_ptr + kz_slot * kz_stride_page + tok_off * kz_stride_tok
    tl.store(kz_dst_base + offs_d, k_cur)
    tl.store(kz_dst_base + kz_stride_kz + offs_d, z_cur)

    if ONLY_COMPLETED:
        if (pos % REGION_SIZE) != (REGION_SIZE - 1):
            return
        reg_idx = tok_off // REGION_SIZE
        reg_base = reg_idx * REGION_SIZE
        offs_t = tl.arange(0, REGION_SIZE).to(tl.int64)
        is_last = offs_t == (REGION_SIZE - 1)
        prev_off = reg_base + offs_t

        kz_page_base = kz_ptr + kz_slot * kz_stride_page
        k_prev = tl.load(
            kz_page_base + prev_off[:, None] * kz_stride_tok + offs_d[None, :],
            mask=(~is_last)[:, None],
            other=0.0,
        )
        z_prev = tl.load(
            kz_page_base + prev_off[:, None] * kz_stride_tok + kz_stride_kz + offs_d[None, :],
            mask=(~is_last)[:, None],
            other=0.0,
        )
        k_mat = tl.where(is_last[:, None], k_cur[None, :], k_prev).to(tl.float32)
        z_mat = tl.where(is_last[:, None], z_cur[None, :], z_prev).to(tl.float32)

        out_vals = _compute_region_summary(k_mat, z_mat)
        tl.store(summary_ptr + sum_slot * s_stride_page + reg_idx * s_stride_reg + offs_d, out_vals)
    else:
        offs_t = tl.arange(0, REGION_SIZE).to(tl.int64)
        src_pos = tl.maximum(pos - (REGION_SIZE - 1) + offs_t, 0)
        is_cur = src_pos == pos
        src_lpages = src_pos // TOKENS_PER_BLOCK
        src_offs = src_pos % TOKENS_PER_BLOCK
        src_slots = tl.load(kz_bt_row + src_lpages).to(tl.int64)

        k_prev = tl.load(
            kz_ptr
            + src_slots[:, None] * kz_stride_page
            + src_offs[:, None] * kz_stride_tok
            + offs_d[None, :],
            mask=(~is_cur)[:, None],
            other=0.0,
        )
        z_prev = tl.load(
            kz_ptr
            + src_slots[:, None] * kz_stride_page
            + src_offs[:, None] * kz_stride_tok
            + kz_stride_kz
            + offs_d[None, :],
            mask=(~is_cur)[:, None],
            other=0.0,
        )
        k_mat = tl.where(is_cur[:, None], k_cur[None, :], k_prev).to(tl.float32)
        z_mat = tl.where(is_cur[:, None], z_cur[None, :], z_prev).to(tl.float32)

        out_vals = _compute_region_summary(k_mat, z_mat)
        sum_reg = (pos // REGION_SIZE) % REGIONS_PER_BLOCK
        tl.store(summary_ptr + sum_slot * s_stride_page + sum_reg * s_stride_reg + offs_d, out_vals)


def triton_csa_decode_kz_store_and_compress(
    k: torch.Tensor,
    z: torch.Tensor,
    kz_cache: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    tokens_per_block: int,
    region_size: int = 8,
    *,
    only_completed: bool = True,
    kz_block_table: torch.Tensor | None = None,
) -> None:
    """Single-kernel decode Kz store + region compress (1 token per request, CUDA-graph safe)."""
    assert kz_cache.dtype == summary_cache.dtype == torch.bfloat16
    rows, dim = k.shape
    if rows == 0:
        return
    assert tokens_per_block % region_size == 0
    kz_bt = block_table if kz_block_table is None else kz_block_table
    _csa_decode_kz_store_and_compress_kernel[(rows,)](
        k,
        z,
        kz_cache,
        summary_cache,
        block_table,
        kz_bt,
        request_indices,
        positions,
        k.stride(0),
        z.stride(0),
        kz_cache.stride(0),
        kz_cache.stride(1),
        kz_cache.stride(2),
        summary_cache.stride(0),
        summary_cache.stride(1),
        block_table.stride(0),
        kz_bt.stride(0),
        TOKENS_PER_BLOCK=tokens_per_block,
        REGION_SIZE=region_size,
        REGIONS_PER_BLOCK=tokens_per_block // region_size,
        DIM=dim,
        ONLY_COMPLETED=only_completed,
        num_warps=4,
    )


# ==============================================================================
# 3. General Prefill / Multi-Token Race-Free Kz Scatter + Paged Region Compress
# ==============================================================================


@triton.jit
def _csa_kz_scatter_kernel(
    k_ptr,
    z_ptr,
    kz_ptr,
    kz_slot_ptr,
    kz_off_ptr,
    k_stride_row,
    z_stride_row,
    kz_stride_page,
    kz_stride_tok,
    kz_stride_kz,
    num_tokens,
    BLOCK_T: tl.constexpr,
    DIM: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    t_mask = offs_t < num_tokens
    offs_d = tl.arange(0, DIM).to(tl.int64)

    slots = tl.load(kz_slot_ptr + offs_t, mask=t_mask, other=0).to(tl.int64)
    toks = tl.load(kz_off_ptr + offs_t, mask=t_mask, other=0).to(tl.int64)

    k_vals = tl.load(k_ptr + offs_t[:, None] * k_stride_row + offs_d[None, :], mask=t_mask[:, None])
    z_vals = tl.load(z_ptr + offs_t[:, None] * z_stride_row + offs_d[None, :], mask=t_mask[:, None])

    dst = kz_ptr + slots[:, None] * kz_stride_page + toks[:, None] * kz_stride_tok
    tl.store(dst + offs_d[None, :], k_vals, mask=t_mask[:, None])
    tl.store(dst + kz_stride_kz + offs_d[None, :], z_vals, mask=t_mask[:, None])


@triton.jit
def _csa_paged_region_compress_scatter_kernel(
    kz_ptr,
    summary_ptr,
    comp_slot_ptr,
    comp_off_ptr,
    sum_slot_ptr,
    sum_reg_ptr,
    kz_stride_page,
    kz_stride_tok,
    kz_stride_kz,
    s_stride_page,
    s_stride_reg,
    comp_slot_stride_r,
    comp_off_stride_r,
    T_REGION: tl.constexpr,
    DIM: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    offs_t = tl.arange(0, T_REGION).to(tl.int64)
    offs_d = tl.arange(0, DIM).to(tl.int64)

    c_slots = tl.load(comp_slot_ptr + r * comp_slot_stride_r + offs_t).to(tl.int64)
    c_offs = tl.load(comp_off_ptr + r * comp_off_stride_r + offs_t).to(tl.int64)

    src = kz_ptr + c_slots[:, None] * kz_stride_page + c_offs[:, None] * kz_stride_tok
    k_f32 = tl.load(src + offs_d[None, :]).to(tl.float32)
    z_f32 = tl.load(src + kz_stride_kz + offs_d[None, :]).to(tl.float32)

    out_vals = _compute_region_summary(k_f32, z_f32)

    s_slot = tl.load(sum_slot_ptr + r).to(tl.int64)
    s_reg = tl.load(sum_reg_ptr + r).to(tl.int64)
    tl.store(summary_ptr + s_slot * s_stride_page + s_reg * s_stride_reg + offs_d, out_vals)


def triton_csa_prefill_kz_store_and_compress(
    k: torch.Tensor,
    z: torch.Tensor,
    kz_cache: torch.Tensor,
    summary_cache: torch.Tensor,
    kz_slot: torch.Tensor,
    kz_off: torch.Tensor,
    comp_slot: torch.Tensor | None,
    comp_off: torch.Tensor | None,
    sum_slot: torch.Tensor | None,
    sum_reg: torch.Tensor | None,
) -> None:
    """Two-kernel race-free Kz scatter + paged region compress-scatter for arbitrary prefill/verify batches."""
    assert kz_cache.dtype == summary_cache.dtype == torch.bfloat16
    num_tokens, dim = k.shape
    if num_tokens > 0:
        block_t = 4
        _csa_kz_scatter_kernel[(triton.cdiv(num_tokens, block_t),)](
            k,
            z,
            kz_cache,
            kz_slot,
            kz_off,
            k.stride(0),
            z.stride(0),
            kz_cache.stride(0),
            kz_cache.stride(1),
            kz_cache.stride(2),
            num_tokens,
            BLOCK_T=block_t,
            DIM=dim,
            num_warps=4,
        )
    if comp_slot is not None and comp_slot.shape[0] > 0:
        regions, t_region = comp_slot.shape
        _csa_paged_region_compress_scatter_kernel[(regions,)](
            kz_cache,
            summary_cache,
            comp_slot,
            comp_off,
            sum_slot,
            sum_reg,
            kz_cache.stride(0),
            kz_cache.stride(1),
            kz_cache.stride(2),
            summary_cache.stride(0),
            summary_cache.stride(1),
            comp_slot.stride(0),
            comp_off.stride(0),
            T_REGION=t_region,
            DIM=dim,
            num_warps=4,
        )


@triton.jit
def _csa_verify_kz_store_and_compress_v2_kernel(
    k_ptr,
    z_ptr,
    kz_ptr,
    summary_ptr,
    block_table_ptr,
    kz_block_table_ptr,
    req_idx_ptr,
    positions_ptr,
    k_stride_row,
    z_stride_row,
    kz_stride_page,
    kz_stride_tok,
    kz_stride_kz,
    s_stride_page,
    s_stride_reg,
    bt_stride_row,
    kz_bt_stride_row,
    req_idx_stride,
    P_VERIFY: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    DIM: tl.constexpr,
):
    """Race-free and zero-RAW 1-CTA-per-request multi-token verify CSA KZ store + compress.

    Stores all ``P_VERIFY`` consecutive ``[k | z]`` rows into ``kz_cache`` (using
    ``kz_block_table_ptr`` to support both 2-pool and compact 3-pool layouts). When a
    token completes a ``REGION_SIZE``-token region (``pos % REGION_SIZE == REGION_SIZE - 1``),
    earlier tokens in the region (``reg_pos < base_pos``) are read from pre-existing
    read-only ``kz_cache``, while tokens from this verify step (``base_pos <= reg_pos
    <= comp_pos``) are read directly from the read-only input tensors ``(k_ptr, z_ptr)``.
    Eliminates both inter-CTA and intra-CTA warp-to-warp global RAW hazards, and is
    100% deterministic and CUDA-graph safe.
    """
    b = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, DIM).to(tl.int64)
    req = tl.load(req_idx_ptr + b * req_idx_stride).to(tl.int64)
    bt_row = block_table_ptr + req * bt_stride_row
    kz_bt_row = kz_block_table_ptr + req * kz_bt_stride_row
    base_pos = tl.load(positions_ptr + b * P_VERIFY).to(tl.int64)

    comp_pos = tl.full((), -1, dtype=tl.int64)
    for t in tl.static_range(0, P_VERIFY):
        row = b * P_VERIFY + t
        pos = tl.load(positions_ptr + row).to(tl.int64)
        lpage = pos // TOKENS_PER_BLOCK
        tok_off = pos % TOKENS_PER_BLOCK
        kz_slot = tl.load(kz_bt_row + lpage).to(tl.int64)

        k_cur = tl.load(k_ptr + row * k_stride_row + offs_d)
        z_cur = tl.load(z_ptr + row * z_stride_row + offs_d)
        dst = kz_ptr + kz_slot * kz_stride_page + tok_off * kz_stride_tok
        tl.store(dst + offs_d, k_cur)
        tl.store(dst + kz_stride_kz + offs_d, z_cur)

        if (pos % REGION_SIZE) == (REGION_SIZE - 1):
            comp_pos = pos

    if comp_pos < 0:
        return

    c_lpage = comp_pos // TOKENS_PER_BLOCK
    c_tok_off = comp_pos % TOKENS_PER_BLOCK
    c_slot = tl.load(bt_row + c_lpage).to(tl.int64)
    c_kz_slot = tl.load(kz_bt_row + c_lpage).to(tl.int64)
    reg_idx = c_tok_off // REGION_SIZE
    reg_base = reg_idx * REGION_SIZE
    reg_pos0 = comp_pos - (REGION_SIZE - 1)

    offs_t = tl.arange(0, REGION_SIZE).to(tl.int64)
    reg_offs = reg_base + offs_t
    reg_pos = reg_pos0 + offs_t
    is_cur = (reg_pos >= base_pos) & (reg_pos <= comp_pos)
    cur_t = tl.minimum(tl.maximum(reg_pos - base_pos, 0), P_VERIFY - 1)
    cur_rows = b * P_VERIFY + cur_t

    kz_page_base = kz_ptr + c_kz_slot * kz_stride_page
    k_old = tl.load(
        kz_page_base + reg_offs[:, None] * kz_stride_tok + offs_d[None, :],
        mask=(~is_cur)[:, None],
        other=0.0,
    )
    z_old = tl.load(
        kz_page_base + reg_offs[:, None] * kz_stride_tok + kz_stride_kz + offs_d[None, :],
        mask=(~is_cur)[:, None],
        other=0.0,
    )
    k_new = tl.load(
        k_ptr + cur_rows[:, None] * k_stride_row + offs_d[None, :],
        mask=is_cur[:, None],
        other=0.0,
    )
    z_new = tl.load(
        z_ptr + cur_rows[:, None] * z_stride_row + offs_d[None, :],
        mask=is_cur[:, None],
        other=0.0,
    )
    k_mat = tl.where(is_cur[:, None], k_new, k_old).to(tl.float32)
    z_mat = tl.where(is_cur[:, None], z_new, z_old).to(tl.float32)

    out_vals = _compute_region_summary(k_mat, z_mat)
    tl.store(
        summary_ptr + c_slot * s_stride_page + reg_idx * s_stride_reg + offs_d,
        out_vals,
    )


def triton_csa_verify_kz_store_and_compress(
    k: torch.Tensor,
    z: torch.Tensor,
    kz_cache: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    positions: torch.Tensor,
    p_verify: int,
    tokens_per_block: int,
    region_size: int,
    kz_block_table: torch.Tensor | None = None,
) -> None:
    """Zero-RAW 1-CTA-per-request ``[k | z]`` scatter + completion-only region summary
    compression for uniform ``p_verify``-token speculative verify batches
    (``1 <= p_verify <= region_size``, ``k.shape[0] == num_seqs * p_verify``)."""
    assert kz_cache.dtype == summary_cache.dtype == torch.bfloat16
    rows, dim = k.shape
    if rows == 0:
        return
    assert 1 <= p_verify <= region_size, (
        f"p_verify={p_verify} must satisfy 1 <= p_verify <= region_size ({region_size})"
    )
    assert rows % p_verify == 0, f"rows={rows} not divisible by p_verify={p_verify}"
    num_seqs = rows // p_verify
    kz_bt = block_table if kz_block_table is None else kz_block_table
    req_idx_stride = p_verify if req_idx.shape[0] == rows else 1
    _csa_verify_kz_store_and_compress_v2_kernel[(num_seqs,)](
        k,
        z,
        kz_cache,
        summary_cache,
        block_table,
        kz_bt,
        req_idx,
        positions,
        k.stride(0),
        z.stride(0),
        kz_cache.stride(0),
        kz_cache.stride(1),
        kz_cache.stride(2),
        summary_cache.stride(0),
        summary_cache.stride(1),
        block_table.stride(0),
        kz_bt.stride(0),
        req_idx_stride,
        P_VERIFY=p_verify,
        TOKENS_PER_BLOCK=tokens_per_block,
        REGION_SIZE=region_size,
        DIM=dim,
        num_warps=4,
    )
