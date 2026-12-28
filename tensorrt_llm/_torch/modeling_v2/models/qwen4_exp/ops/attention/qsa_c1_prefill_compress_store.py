# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused QSA C1 hot-compact index compress + store + per-layer PG1 tail update.

Replaces the 4-launch prefill chain (qsa_paged_index_store -> qsa_prefill_compress ->
index_anchors_to_fp8 -> qsa_cold_index_mark) with 2 lightweight RAW-free Triton launches:
  - Part A (_c1_compress_anchors_kernel): reads raw keys directly from token_k (and from
    PG1 tail_k_read/tail_pos_read for chunk-straddling first groups), executes the EXACT
    stock rounding sequence (FP32 mean -> BF16 -> _qsa_gemma_norm_rope -> BF16 -> E4M3),
    and writes 128-byte e4m3 anchors to compact QSA_SIDE_PLANES [pages, 8, 1, 128].
  - Part B (_c1_update_tail_kernel): updates each request's trailing r = (E % 4) raw keys
    and per-layer group-first coordinates in tail_k_write/tail_pos_write (supporting both
    in-place live updates and in-forward snapshot live->stage split without mutating live).

Padding / dummy rows (logical < 0, req < 0, req >= num_reqs, slot < 0) are strictly masked.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.sparse.qsa.kernels import _qsa_gemma_norm_rope


@triton.jit
def _c1_compress_anchors_kernel(
    token_k,
    coords,
    index_cache8,
    tail_k_read,
    tail_pos_read,
    read_slots,
    request_indices,
    logical_positions,
    block_table,
    k_norm_weight,
    cos_sin,
    eps,
    rows,
    num_reqs,
    table_width,
    num_pages,
    cos_sin_rows,
    layer_ord,
    tk_stride_row,
    tk_stride_dim,
    c_stride_row,
    c_stride_axis,
    ic_stride_page,
    ic_stride_group,
    ic_stride_dim,
    tailk_s0,
    tailk_s1,
    tailk_s2,
    tailk_s3,
    tailp_s0,
    tailp_s1,
    tailp_s2,
    bt_stride_req,
    bt_stride_page,
    cos_sin_stride: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    IS_MROPE: tl.constexpr,
    MROPE_H: tl.constexpr,
    MROPE_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    logical = tl.load(logical_positions + row).to(tl.int64)
    req = tl.load(request_indices + row).to(tl.int64)
    if logical < 0 or req < 0 or req >= num_reqs:
        return
    if (logical + 1) % COMPRESS_RATIO != 0:
        return

    dims = tl.arange(0, HEAD_DIM)
    slot_r = tl.load(read_slots + req).to(tl.int64)
    first_pos = logical - (COMPRESS_RATIO - 1)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    # First member (m = 0): also supplies the group-first (t, h, w) coordinates.
    r0 = row - (COMPRESS_RATIO - 1)
    in0 = False
    if r0 >= 0:
        req0 = tl.load(request_indices + r0).to(tl.int64)
        pos0 = tl.load(logical_positions + r0).to(tl.int64)
        in0 = (req0 == req) & (pos0 == first_pos)
    if in0:
        k0 = tl.load(token_k + r0 * tk_stride_row + dims * tk_stride_dim).to(tl.float32)
        first_pos_t = tl.load(coords + r0 * c_stride_row + 0 * c_stride_axis)
        first_pos_h = tl.load(coords + r0 * c_stride_row + 1 * c_stride_axis)
        first_pos_w = tl.load(coords + r0 * c_stride_row + 2 * c_stride_axis)
    else:
        if slot_r < 0:
            return
        k0 = tl.load(
            tail_k_read + slot_r * tailk_s0 + layer_ord * tailk_s1 + 0 * tailk_s2 + dims * tailk_s3
        ).to(tl.float32)
        pbase = tail_pos_read + slot_r * tailp_s0 + layer_ord * tailp_s1
        first_pos_t = tl.load(pbase + 0 * tailp_s2)
        first_pos_h = tl.load(pbase + 1 * tailp_s2)
        first_pos_w = tl.load(pbase + 2 * tailp_s2)
    acc = acc + k0

    # Remaining members m = 1..COMPRESS_RATIO-1 (m = COMPRESS_RATIO-1 is `row` itself).
    for m in tl.static_range(1, COMPRESS_RATIO):
        rm = row - (COMPRESS_RATIO - 1) + m
        pm = first_pos + m
        in_m = False
        if rm >= 0:
            req_m = tl.load(request_indices + rm).to(tl.int64)
            pos_m = tl.load(logical_positions + rm).to(tl.int64)
            in_m = (req_m == req) & (pos_m == pm)
        if in_m:
            km = tl.load(token_k + rm * tk_stride_row + dims * tk_stride_dim).to(tl.float32)
        else:
            if slot_r < 0:
                return
            km = tl.load(
                tail_k_read
                + slot_r * tailk_s0
                + layer_ord * tailk_s1
                + m * tailk_s2
                + dims * tailk_s3
            ).to(tl.float32)
        acc = acc + km

    # Clamp loaded coordinates to [0, cos_sin_rows - 1] so padding/dummy slots cannot fault.
    max_pos = cos_sin_rows - 1
    first_pos_t = tl.minimum(tl.maximum(first_pos_t, 0), max_pos)
    first_pos_h = tl.minimum(tl.maximum(first_pos_h, 0), max_pos)
    first_pos_w = tl.minimum(tl.maximum(first_pos_w, 0), max_pos)

    # Exact stock rounding: FP32 mean -> BF16 -> Gemma RMSNorm + mRoPE -> BF16 -> E4M3.
    pooled = (acc / COMPRESS_RATIO).to(tl.bfloat16)
    compressed_bf16 = tl.reshape(
        _qsa_gemma_norm_rope(
            pooled[None, :],
            first_pos_t,
            first_pos_h,
            first_pos_w,
            cos_sin,
            cos_sin_stride,
            k_norm_weight,
            eps,
            NUM_ROWS=1,
            HEAD_DIM=HEAD_DIM,
            ROTARY_PAIRS=ROTARY_PAIRS,
            IS_MROPE=IS_MROPE,
            MROPE_H=MROPE_H,
            MROPE_W=MROPE_W,
        ),
        (HEAD_DIM,),
    )
    compressed_fp8 = compressed_bf16.to(tl.float8e4nv)

    col = logical // TOKENS_PER_BLOCK
    if col >= table_width:
        return
    anchor_page = tl.load(block_table + req * bt_stride_req + col * bt_stride_page).to(tl.int64)
    if anchor_page < 0 or anchor_page >= num_pages:
        return
    anchor_group = (logical % TOKENS_PER_BLOCK) // COMPRESS_RATIO
    tl.store(
        index_cache8
        + anchor_page * ic_stride_page
        + anchor_group * ic_stride_group
        + dims * ic_stride_dim,
        compressed_fp8,
    )


@triton.jit
def _c1_update_tail_kernel(
    token_k,
    coords,
    tail_k_read,
    tail_pos_read,
    tail_k_write,
    tail_pos_write,
    read_slots,
    write_slots,
    request_indices,
    logical_positions,
    rows,
    num_reqs,
    layer_ord,
    tk_stride_row,
    tk_stride_dim,
    c_stride_row,
    c_stride_axis,
    tailk_r_s0,
    tailk_r_s1,
    tailk_r_s2,
    tailk_r_s3,
    tailp_r_s0,
    tailp_r_s1,
    tailp_r_s2,
    tailk_w_s0,
    tailk_w_s1,
    tailk_w_s2,
    tailk_w_s3,
    tailp_w_s0,
    tailp_w_s1,
    tailp_w_s2,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    DIFFERENT_DEST: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= rows:
        return
    logical = tl.load(logical_positions + row).to(tl.int64)
    req = tl.load(request_indices + row).to(tl.int64)
    if logical < 0 or req < 0 or req >= num_reqs:
        return

    # Only the last contiguous row of each request segment updates the trailing tail.
    if row + 1 < rows:
        next_req = tl.load(request_indices + row + 1).to(tl.int64)
        next_pos = tl.load(logical_positions + row + 1).to(tl.int64)
        if next_req == req and next_pos == logical + 1:
            return

    end_len = logical + 1
    r_new = end_len % COMPRESS_RATIO
    slot_w = tl.load(write_slots + req).to(tl.int64)
    if slot_w < 0:
        return
    pw = tail_pos_write + slot_w * tailp_w_s0 + layer_ord * tailp_w_s1
    if r_new == 0:
        tl.store(pw + 3 * tailp_w_s2, 0)
        return
    slot_r = tl.load(read_slots + req).to(tl.int64)
    group_start = end_len - r_new
    dims = tl.arange(0, HEAD_DIM)

    for m in tl.static_range(0, COMPRESS_RATIO - 1):
        if m < r_new:
            pm = group_start + m
            rm = row - (r_new - 1) + m
            in_m = False
            if rm >= 0:
                req_m = tl.load(request_indices + rm).to(tl.int64)
                pos_m = tl.load(logical_positions + rm).to(tl.int64)
                in_m = (req_m == req) & (pos_m == pm)
            if in_m:
                km = tl.load(token_k + rm * tk_stride_row + dims * tk_stride_dim)
                tl.store(
                    tail_k_write
                    + slot_w * tailk_w_s0
                    + layer_ord * tailk_w_s1
                    + m * tailk_w_s2
                    + dims * tailk_w_s3,
                    km.to(tail_k_write.dtype.element_ty),
                )
                if m == 0:
                    tl.store(
                        pw + 0 * tailp_w_s2, tl.load(coords + rm * c_stride_row + 0 * c_stride_axis)
                    )
                    tl.store(
                        pw + 1 * tailp_w_s2, tl.load(coords + rm * c_stride_row + 1 * c_stride_axis)
                    )
                    tl.store(
                        pw + 2 * tailp_w_s2, tl.load(coords + rm * c_stride_row + 2 * c_stride_axis)
                    )
            elif DIFFERENT_DEST and slot_r >= 0:
                # Copy pre-chunk prefix from read_slot into distinct destination (inforward stage).
                km = tl.load(
                    tail_k_read
                    + slot_r * tailk_r_s0
                    + layer_ord * tailk_r_s1
                    + m * tailk_r_s2
                    + dims * tailk_r_s3
                )
                tl.store(
                    tail_k_write
                    + slot_w * tailk_w_s0
                    + layer_ord * tailk_w_s1
                    + m * tailk_w_s2
                    + dims * tailk_w_s3,
                    km,
                )
                if m == 0:
                    pr = tail_pos_read + slot_r * tailp_r_s0 + layer_ord * tailp_r_s1
                    tl.store(pw + 0 * tailp_w_s2, tl.load(pr + 0 * tailp_r_s2))
                    tl.store(pw + 1 * tailp_w_s2, tl.load(pr + 1 * tailp_r_s2))
                    tl.store(pw + 2 * tailp_w_s2, tl.load(pr + 2 * tailp_r_s2))
    tl.store(pw + 3 * tailp_w_s2, r_new.to(tl.int32))


def qsa_c1_prefill_compress_store(
    *,
    token_k: torch.Tensor,
    coords: torch.Tensor,
    index_cache: torch.Tensor,
    tail_k_read: torch.Tensor,
    tail_pos_read: torch.Tensor,
    read_slots: torch.Tensor,
    request_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    block_table: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    layer_ord: int,
    tokens_per_block: int = 32,
    compress_ratio: int = 4,
    mrope_section: Optional[tuple[int, int, int]] = None,
    tail_k_write: Optional[torch.Tensor] = None,
    tail_pos_write: Optional[torch.Tensor] = None,
    write_slots: Optional[torch.Tensor] = None,
    update_tail: bool = True,
) -> None:
    """Fused C1 prefill compress & compact e4m3 anchor store + per-layer PG1 tail update."""
    rows = int(logical_positions.shape[0])
    if rows == 0:
        return
    assert index_cache.dtype == torch.float8_e4m3fn, (
        f"C1 requires float8_e4m3fn index_cache, got {index_cache.dtype}"
    )
    assert compress_ratio == 4 and tokens_per_block % compress_ratio == 0
    tk = token_k.reshape(rows, -1)
    head_dim = tk.shape[1]
    rotary_pairs = cos_sin.shape[1] // 2
    num_reqs = int(read_slots.shape[0])

    if mrope_section is None:
        is_mrope, mrope_h, mrope_w = False, 0, 0
    else:
        is_mrope = True
        mrope_h = int(mrope_section[1])
        mrope_w = int(mrope_section[2])

    # Part A: compress all completed groups into compact [pages, 8, 1, 128] e4m3 anchors (read-only on tail_*).
    _c1_compress_anchors_kernel[(rows,)](
        tk,
        coords,
        index_cache,
        tail_k_read,
        tail_pos_read,
        read_slots,
        request_indices,
        logical_positions,
        block_table,
        k_norm_weight,
        cos_sin,
        float(eps),
        rows,
        num_reqs,
        block_table.shape[1],
        index_cache.shape[0],
        cos_sin.shape[0],
        int(layer_ord),
        tk.stride(0),
        tk.stride(1),
        coords.stride(0),
        coords.stride(1),
        index_cache.stride(0),
        index_cache.stride(1),
        index_cache.stride(3),
        tailk_s0=tail_k_read.stride(0),
        tailk_s1=tail_k_read.stride(1),
        tailk_s2=tail_k_read.stride(2),
        tailk_s3=tail_k_read.stride(3),
        tailp_s0=tail_pos_read.stride(0),
        tailp_s1=tail_pos_read.stride(1),
        tailp_s2=tail_pos_read.stride(2),
        bt_stride_req=block_table.stride(0),
        bt_stride_page=block_table.stride(1),
        cos_sin_stride=cos_sin.stride(0),
        HEAD_DIM=head_dim,
        ROTARY_PAIRS=rotary_pairs,
        TOKENS_PER_BLOCK=tokens_per_block,
        COMPRESS_RATIO=compress_ratio,
        IS_MROPE=is_mrope,
        MROPE_H=mrope_h,
        MROPE_W=mrope_w,
        num_warps=4,
    )

    if not update_tail:
        return

    tk_w = tail_k_read if tail_k_write is None else tail_k_write
    tp_w = tail_pos_read if tail_pos_write is None else tail_pos_write
    w_slots = read_slots if write_slots is None else write_slots
    different_dest = (tk_w.data_ptr() != tail_k_read.data_ptr()) or (
        w_slots.data_ptr() != read_slots.data_ptr()
    )

    # Part B: update trailing 0..3 keys & per-layer coord at each request segment end.
    _c1_update_tail_kernel[(rows,)](
        tk,
        coords,
        tail_k_read,
        tail_pos_read,
        tk_w,
        tp_w,
        read_slots,
        w_slots,
        request_indices,
        logical_positions,
        rows,
        num_reqs,
        int(layer_ord),
        tk.stride(0),
        tk.stride(1),
        coords.stride(0),
        coords.stride(1),
        tailk_r_s0=tail_k_read.stride(0),
        tailk_r_s1=tail_k_read.stride(1),
        tailk_r_s2=tail_k_read.stride(2),
        tailk_r_s3=tail_k_read.stride(3),
        tailp_r_s0=tail_pos_read.stride(0),
        tailp_r_s1=tail_pos_read.stride(1),
        tailp_r_s2=tail_pos_read.stride(2),
        tailk_w_s0=tk_w.stride(0),
        tailk_w_s1=tk_w.stride(1),
        tailk_w_s2=tk_w.stride(2),
        tailk_w_s3=tk_w.stride(3),
        tailp_w_s0=tp_w.stride(0),
        tailp_w_s1=tp_w.stride(1),
        tailp_w_s2=tp_w.stride(2),
        HEAD_DIM=head_dim,
        COMPRESS_RATIO=compress_ratio,
        DIFFERENT_DEST=different_dest,
        num_warps=2,
    )


@triton.jit
def _c1_rebuild_tail_at_points_kernel(
    token_k,
    coords,
    logical_positions,
    tail_k,
    tail_pos,
    tail_slots,
    points,
    layer_ord,
    tk_s0,
    tk_s1,
    c_s0,
    c_s1,
    tailk_s0,
    tailk_s1,
    tailk_s2,
    tailk_s3,
    tailp_s0,
    tailp_s1,
    tailp_s2,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    j = tl.program_id(0).to(tl.int64)
    slot = tl.load(tail_slots + j).to(tl.int64)
    if slot < 0:
        return
    p_row = tl.load(points + j).to(tl.int64)
    if p_row <= 0:
        return
    pos_before = tl.load(logical_positions + p_row - 1).to(tl.int64)
    if pos_before < 0:
        return
    rem = (pos_before + 1) % COMPRESS_RATIO
    pw = tail_pos + slot * tailp_s0 + layer_ord * tailp_s1
    if rem == 0:
        tl.store(pw + 3 * tailp_s2, 0)
        return
    dims = tl.arange(0, HEAD_DIM)
    for m in tl.static_range(0, COMPRESS_RATIO - 1):
        if m < rem:
            rm = p_row - rem + m
            if rm >= 0:
                km = tl.load(token_k + rm * tk_s0 + dims * tk_s1)
                tl.store(
                    tail_k
                    + slot * tailk_s0
                    + layer_ord * tailk_s1
                    + m * tailk_s2
                    + dims * tailk_s3,
                    km.to(tail_k.dtype.element_ty),
                )
                if m == 0:
                    tl.store(pw + 0 * tailp_s2, tl.load(coords + rm * c_s0 + 0 * c_s1))
                    tl.store(pw + 1 * tailp_s2, tl.load(coords + rm * c_s0 + 1 * c_s1))
                    tl.store(pw + 2 * tailp_s2, tl.load(coords + rm * c_s0 + 2 * c_s1))
    tl.store(pw + 3 * tailp_s2, rem.to(tl.int32))


def qsa_c1_rebuild_tail_at_points(
    token_k: torch.Tensor,
    coords: torch.Tensor,
    logical_positions: torch.Tensor,
    tail_k: torch.Tensor,
    tail_pos: torch.Tensor,
    tail_slots: torch.Tensor,
    points: torch.Tensor,
    layer_ord: int,
    compress_ratio: int = 4,
) -> None:
    """Rebuild live PG1 tail at each in-forward snapshot point P (`points[j]` = packed row of P)."""
    k = int(points.shape[0])
    if k == 0:
        return
    tk = token_k.reshape(token_k.shape[0], -1)
    _c1_rebuild_tail_at_points_kernel[(k,)](
        tk,
        coords,
        logical_positions,
        tail_k,
        tail_pos,
        tail_slots,
        points,
        int(layer_ord),
        tk.stride(0),
        tk.stride(1),
        coords.stride(0),
        coords.stride(1),
        tail_k.stride(0),
        tail_k.stride(1),
        tail_k.stride(2),
        tail_k.stride(3),
        tail_pos.stride(0),
        tail_pos.stride(1),
        tail_pos.stride(2),
        HEAD_DIM=tk.shape[1],
        COMPRESS_RATIO=compress_ratio,
        num_warps=2,
    )


@triton.jit
def _c1_commit_tail_kernel(
    accepted,
    slots,
    tail_k,
    tail_pos,
    verify_raw_k,
    verify_coords,
    logical_positions,
    rows,
    tk_s0,
    tk_s1,
    tk_s2,
    tk_s3,
    tp_s0,
    tp_s1,
    tp_s2,
    vk_s0,
    vk_s1,
    vc_s0,
    vc_s1,
    P: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    slot = tl.load(slots + i).to(tl.int64)
    if slot < 0:
        return
    pos0 = tl.load(logical_positions + i * P).to(tl.int64)
    if pos0 < 0:
        return
    a = tl.load(accepted + i).to(tl.int64)
    if a <= 0:
        return
    p64 = tl.full([], P, dtype=tl.int64)
    a = tl.minimum(a, p64)
    l_new = pos0 + a
    rem_new = l_new % COMPRESS_RATIO
    group_start = l_new - rem_new
    pw = tail_pos + slot * tp_s0 + layer * tp_s1
    if rem_new == 0:
        tl.store(pw + 3 * tp_s2, 0)
        return
    dims = tl.arange(0, HEAD_DIM)
    for m in tl.static_range(0, COMPRESS_RATIO - 1):
        if m < rem_new:
            tok_pos = group_start + m
            if tok_pos >= pos0 and (tok_pos - pos0) < P:
                src_r = i * P + (tok_pos - pos0)
                kv = tl.load(verify_raw_k + layer * vk_s0 + src_r * vk_s1 + dims)
                tl.store(
                    tail_k + slot * tk_s0 + layer * tk_s1 + m * tk_s2 + dims * tk_s3,
                    kv.to(tail_k.dtype.element_ty),
                )
    if group_start >= pos0 and (group_start - pos0) < P:
        gs_r = i * P + (group_start - pos0)
        tl.store(pw + 0 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 0 * vc_s1))
        tl.store(pw + 1 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 1 * vc_s1))
        tl.store(pw + 2 * tp_s2, tl.load(verify_coords + gs_r * vc_s0 + 2 * vc_s1))
    tl.store(pw + 3 * tp_s2, rem_new.to(tl.int32))


def qsa_c1_commit_tail(
    accepted: torch.Tensor,
    slots: torch.Tensor,
    tail_k: torch.Tensor,
    tail_pos: torch.Tensor,
    verify_raw_k: torch.Tensor,
    verify_coords: torch.Tensor,
    logical_positions: torch.Tensor,
    p: int,
    n_tail_layers: int,
    compress_ratio: int = 4,
) -> None:
    """Non-fused PG1 QSA tail commit for all `n_tail_layers` (bitwise identical to fused commit)."""
    n = int(accepted.shape[0])
    if n == 0 or n_tail_layers == 0:
        return
    _c1_commit_tail_kernel[(n, n_tail_layers)](
        accepted,
        slots,
        tail_k,
        tail_pos,
        verify_raw_k,
        verify_coords,
        logical_positions,
        verify_raw_k.shape[1],
        tail_k.stride(0),
        tail_k.stride(1),
        tail_k.stride(2),
        tail_k.stride(3),
        tail_pos.stride(0),
        tail_pos.stride(1),
        tail_pos.stride(2),
        verify_raw_k.stride(0),
        verify_raw_k.stride(1),
        verify_coords.stride(0),
        verify_coords.stride(1),
        P=p,
        HEAD_DIM=tail_k.shape[3],
        COMPRESS_RATIO=compress_ratio,
        num_warps=2,
    )


@triton.jit
def _c1_init_draft_work_tail_kernel(
    tail_k,
    tail_pos,
    slots,
    verify_raw_k_draft,
    verify_coords,
    logical_d0,
    logical_d1,
    work_k,
    work_pos,
    draft_layer_ord,
    req_offset,
    tk_s0,
    tk_s1,
    tk_s2,
    tk_s3,
    tp_s0,
    tp_s1,
    tp_s2,
    vk_s0,
    vc_s0,
    vc_s1,
    wk_s0,
    wk_s2,
    wk_s3,
    wp_s0,
    wp_s2,
    P: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64)
    dst_req = req_offset + i
    slot = tl.load(slots + i).to(tl.int64)
    pos0 = tl.load(logical_d0 + i * P).to(tl.int64)
    l_new = tl.load(logical_d1 + dst_req).to(tl.int64)
    pw = work_pos + dst_req * wp_s0
    if slot < 0 or pos0 < 0 or l_new < 0:
        tl.store(pw + 0 * wp_s2, 0)
        tl.store(pw + 1 * wp_s2, 0)
        tl.store(pw + 2 * wp_s2, 0)
        tl.store(pw + 3 * wp_s2, 0)
        return
    rem_new = l_new % COMPRESS_RATIO
    group_start = l_new - rem_new
    if rem_new == 0:
        tl.store(pw + 3 * wp_s2, 0)
        return
    dims = tl.arange(0, HEAD_DIM)
    for m in tl.static_range(0, COMPRESS_RATIO - 1):
        if m < rem_new:
            tok_pos = group_start + m
            if tok_pos >= pos0 and (tok_pos - pos0) < P:
                src_r = i * P + (tok_pos - pos0)
                kv = tl.load(verify_raw_k_draft + src_r * vk_s0 + dims)
            else:
                kv = tl.load(
                    tail_k + slot * tk_s0 + draft_layer_ord * tk_s1 + m * tk_s2 + dims * tk_s3
                )
            tl.store(
                work_k + dst_req * wk_s0 + m * wk_s2 + dims * wk_s3, kv.to(work_k.dtype.element_ty)
            )
    if group_start >= pos0 and (group_start - pos0) < P:
        gs_r = i * P + (group_start - pos0)
        tl.store(pw + 0 * wp_s2, tl.load(verify_coords + gs_r * vc_s0 + 0 * vc_s1))
        tl.store(pw + 1 * wp_s2, tl.load(verify_coords + gs_r * vc_s0 + 1 * vc_s1))
        tl.store(pw + 2 * wp_s2, tl.load(verify_coords + gs_r * vc_s0 + 2 * vc_s1))
    else:
        pr = tail_pos + slot * tp_s0 + draft_layer_ord * tp_s1
        tl.store(pw + 0 * wp_s2, tl.load(pr + 0 * tp_s2))
        tl.store(pw + 1 * wp_s2, tl.load(pr + 1 * tp_s2))
        tl.store(pw + 2 * wp_s2, tl.load(pr + 2 * tp_s2))
    tl.store(pw + 3 * wp_s2, rem_new.to(tl.int32))


def qsa_c1_init_draft_work_tail(
    tail_k: torch.Tensor,
    tail_pos: torch.Tensor,
    slots: torch.Tensor,
    verify_raw_k_draft: torch.Tensor,
    verify_coords: torch.Tensor,
    logical_d0: torch.Tensor,
    logical_d1: torch.Tensor,
    work_k: torch.Tensor,
    work_pos: torch.Tensor,
    p: int,
    draft_layer_ord: int,
    req_offset: int = 0,
    compress_ratio: int = 4,
) -> None:
    """Populate transient `work_k/work_pos[req_offset:req_offset+n, 0]` for draft steps d=1,2
    at `L_new = logical_d1[req_offset+i]` without mutating live PG1 `tail_k/tail_pos`."""
    n = int(slots.shape[0])
    if n == 0:
        return
    _c1_init_draft_work_tail_kernel[(n,)](
        tail_k,
        tail_pos,
        slots,
        verify_raw_k_draft,
        verify_coords,
        logical_d0,
        logical_d1,
        work_k,
        work_pos,
        int(draft_layer_ord),
        int(req_offset),
        tail_k.stride(0),
        tail_k.stride(1),
        tail_k.stride(2),
        tail_k.stride(3),
        tail_pos.stride(0),
        tail_pos.stride(1),
        tail_pos.stride(2),
        verify_raw_k_draft.stride(0),
        verify_coords.stride(0),
        verify_coords.stride(1),
        work_k.stride(0),
        work_k.stride(2),
        work_k.stride(3),
        work_pos.stride(0),
        work_pos.stride(2),
        P=p,
        HEAD_DIM=tail_k.shape[3],
        COMPRESS_RATIO=compress_ratio,
        num_warps=2,
    )
