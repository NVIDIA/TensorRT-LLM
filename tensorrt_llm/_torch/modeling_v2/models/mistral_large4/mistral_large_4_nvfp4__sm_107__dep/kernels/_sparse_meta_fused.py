# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): internal int32 index-remapping Triton kernels for the SM107 DEP
# sparse-KV cache-arena lifecycle (parallel to _torch/attention/backends/sparse/offload_kernels.py)
# rather than standalone model math ops; verified bit-identically against reference formulas.
"""Fused Triton sparse-offload metadata kernels for SM107 DEP.

Two drop-in, CUDA-graph-safe Triton kernels eliminate per-step index-wrangling overhead on
host-offloaded sparse decode layers (e.g. ``off45`` = 18 selection groups, 27 followers):

1. ``fused_remap_verify_slots_group``:
   Replaces the group owner's ``remap_verify_slots`` PLUS every follower's
   ``offset_sparse_slots_inplace`` by loading ``fetched_slots``, ``in_flight_slots``,
   ``topk_indices``, and ``remap`` ONCE and simultaneously writing all ``G in {1, 2, 3}``
   member layers' shifted arena row slots into ``out_group_slots[G, B * Q_len, K]``.
   Follower layers execute ZERO metadata kernels and pass ``out_group_slots[member_idx]``
   directly to ``flash_mla_sparse_decode``.

2. ``fused_select_sparse_history_units``:
   Single-pass replacement for ``out.fill_(-1)`` + ``_select_sparse_history_units_kernel``.
   Launched with grid ``(NUM_ROWS, cdiv(TOPK, BLOCK_K))`` over native Batch rows: each CTA
   maps its native Batch row back to the owning live query (via a tiny register scan of
   ``batch_rows[:active_count]`` — at most ``NUM_ROWS <= 64`` int32 loads from L1/const
   cache) and writes either the masked history unit ordinal or ``-1`` (inactive / padded /
   in-flight / out-of-range) in a single coalesced store pass without a prior ``out.fill_(-1)``.

Both kernels support a CPU reference path for pure-CPU unit testing and obey Triton 3.9
constraints (zero ``.to(...)`` calls on ``tl.constexpr`` Python ints).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.attention.backends.sparse.offload_kernels import (
    check_sparse_offload_tensor,
)

__all__ = [
    "fused_remap_verify_slots_group",
    "fused_select_sparse_history_units",
]


@triton.jit(
    do_not_specialize=[
        "stride_fb",
        "stride_ib",
        "stride_tb",
        "stride_tq",
        "stride_tk",
        "stride_rb",
        "stride_rq",
        "stride_rk",
        "stride_og",
        "stride_oq",
        "stride_ok",
        "off1",
        "off2",
    ]
)
def _fused_remap_verify_slots_group_kernel(
    fetched,
    in_flight,
    batch_rows,
    history_lengths,
    topk,
    remap,
    out_group_slots,
    stride_fb,
    stride_ib,
    stride_tb,
    stride_tq,
    stride_tk,
    stride_rb,
    stride_rq,
    stride_rk,
    stride_og,
    stride_oq,
    stride_ok,
    off1,
    off2,
    GROUP_SIZE: tl.constexpr,
    Q_LEN: tl.constexpr,
    TOPK: tl.constexpr,
    MAX_IN_FLIGHT: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    TILE: tl.constexpr,
):
    """Remap ``[B, Q_len, K]`` verify selections and emit ``G in {1, 2, 3}`` shifted copies."""
    req = tl.program_id(0)
    q = tl.program_id(1)
    tile = tl.program_id(2)

    k_offs = tile * TILE + tl.arange(0, TILE)
    in_k = k_offs < TOPK
    row = tl.load(batch_rows + req)
    live = row >= 0
    hist_tokens = tl.load(history_lengths + row, mask=live, other=0)
    hist_units = hist_tokens // UNIT_TOKENS

    ord_val = tl.load(
        topk + req * stride_tb + q * stride_tq + k_offs * stride_tk,
        mask=in_k,
        other=-1,
    )
    rem_idx = tl.load(
        remap + req * stride_rb + q * stride_rq + k_offs * stride_rk,
        mask=in_k,
        other=-1,
    )

    valid = live & in_k & (ord_val >= 0) & (rem_idx >= 0)
    is_inflight = valid & (ord_val >= hist_units)
    inflight_off = ord_val - hist_units
    inflight_ok = is_inflight & (inflight_off < MAX_IN_FLIGHT)

    hist_slot = tl.load(
        fetched + row * stride_fb + rem_idx,
        mask=valid & (~is_inflight),
        other=-1,
    )
    inf_slot = tl.load(
        in_flight + row * stride_ib + inflight_off,
        mask=inflight_ok,
        other=-1,
    )
    slot0 = tl.where(
        is_inflight,
        tl.where(inflight_ok, inf_slot, -1),
        tl.where(valid, hist_slot, -1),
    )

    out_row = req * Q_LEN + q
    base_ptr = out_group_slots + out_row * stride_oq + k_offs * stride_ok
    tl.store(base_ptr, slot0, mask=in_k)
    if GROUP_SIZE >= 2:
        slot1 = tl.where(slot0 >= 0, slot0 + off1, slot0)
        tl.store(base_ptr + stride_og, slot1, mask=in_k)
    if GROUP_SIZE >= 3:
        slot2 = tl.where(slot0 >= 0, slot0 + off2, slot0)
        tl.store(base_ptr + 2 * stride_og, slot2, mask=in_k)


def fused_remap_verify_slots_group(
    fetched_slots: torch.Tensor,
    in_flight_slots: torch.Tensor,
    batch_rows: torch.Tensor,
    history_lengths: torch.Tensor,
    topk_indices: torch.Tensor,
    remap: torch.Tensor,
    out_group_slots: torch.Tensor,
    group_offsets: tuple[int, ...],
    *,
    unit_tokens: int,
) -> None:
    """Resolve ``[B, Q_len, K]`` verify selections into ``out_group_slots[:G, B * Q_len, K]``.

    ``group_offsets`` is a tuple of length ``G >= 1`` giving each group member's constant
    arena slot delta from the group owner (``group_offsets[0] == 0`` for the owner,
    ``group_offsets[m] == plan.offset_from_owner`` for follower ``m``).

    For ``G in {1, 2, 3}`` (all Mistral Large 4 shared-indexer groups have ``G <= 3``), a
    single Triton launch writes all ``G`` shifted slot tables in one pass with zero extra
    HBM loads, leaving ``-1`` (invalid, padded, or missing) entries untouched. If a caller
    ever supplies ``G > 3``, member indices ``0..2`` are written by the fused launch and
    any trailing members ``>= 3`` are emitted by additional fused slices so no group size
    fails silently.
    """
    group_size = len(group_offsets)
    if group_size <= 0:
        raise ValueError("group_offsets must contain at least the group owner offset (0)")
    if int(group_offsets[0]) != 0:
        raise ValueError(f"group_offsets[0] must be 0 for the group owner, got {group_offsets[0]}")
    if unit_tokens <= 0:
        raise ValueError(f"unit_tokens must be positive, got {unit_tokens}")

    batch, q_len, topk = topk_indices.shape
    max_in_flight = in_flight_slots.shape[1]
    rows = batch * q_len
    if (
        out_group_slots.ndim != 3
        or out_group_slots.shape[0] < group_size
        or out_group_slots.shape[1:] != (rows, topk)
    ):
        raise ValueError(
            f"out_group_slots shape {tuple(out_group_slots.shape)} must have "
            f"shape[0] >= {group_size} and trailing shape {(rows, topk)}"
        )

    if batch == 0 or q_len == 0 or topk == 0:
        return

    if topk_indices.device.type != "cuda":
        # Exact CPU reference path matching remap_verify_slots + offset_sparse_slots_inplace.
        for b in range(batch):
            row = int(batch_rows[b].item())
            if row < 0:
                out_group_slots[:group_size, b * q_len : (b + 1) * q_len, :] = -1
                continue
            hist_units = int(history_lengths[row].item()) // unit_tokens
            for q in range(q_len):
                out_r = b * q_len + q
                for k in range(topk):
                    ord_val = int(topk_indices[b, q, k].item())
                    rem_idx = int(remap[b, q, k].item())
                    if ord_val < 0 or rem_idx < 0:
                        slot0 = -1
                    elif ord_val >= hist_units:
                        off = ord_val - hist_units
                        slot0 = int(in_flight_slots[row, off].item()) if off < max_in_flight else -1
                    else:
                        slot0 = int(fetched_slots[row, rem_idx].item())
                    for g_idx, g_off in enumerate(group_offsets):
                        out_group_slots[g_idx, out_r, k] = (
                            slot0 + int(g_off) if slot0 >= 0 else slot0
                        )
        return

    tile = 256 if topk >= 256 else triton.next_power_of_2(max(topk, 16))
    grid = (batch, q_len, triton.cdiv(topk, tile))
    prim_g = min(group_size, 3)
    off1 = int(group_offsets[1]) if prim_g >= 2 else 0
    off2 = int(group_offsets[2]) if prim_g >= 3 else 0

    with torch.cuda.device(out_group_slots.device):
        _fused_remap_verify_slots_group_kernel[grid](
            fetched_slots,
            in_flight_slots,
            batch_rows,
            history_lengths,
            topk_indices,
            remap,
            out_group_slots,
            fetched_slots.stride(0),
            in_flight_slots.stride(0),
            *topk_indices.stride(),
            *remap.stride(),
            *out_group_slots.stride(),
            off1,
            off2,
            GROUP_SIZE=prim_g,
            Q_LEN=q_len,
            TOPK=topk,
            MAX_IN_FLIGHT=max_in_flight,
            UNIT_TOKENS=unit_tokens,
            TILE=tile,
        )
        # Fallback for hypothetical groups with G > 3 (ML4 always has G <= 3).
        if group_size > 3:
            owner_view = out_group_slots[0]
            neg_mask = owner_view >= 0
            for g_idx in range(3, group_size):
                g_off = int(group_offsets[g_idx])
                torch.where(neg_mask, owner_view + g_off, owner_view, out=out_group_slots[g_idx])


@triton.jit(
    do_not_specialize=[
        "num_queries",
        "num_lengths",
        "topk_stride0",
        "topk_stride1",
        "request_indices_stride",
        "batch_rows_stride",
        "unit_lengths_stride",
        "history_lengths_stride",
        "out_stride0",
        "out_stride1",
        "masks_stride0",
        "masks_stride1",
        "masks_out_stride0",
        "masks_out_stride1",
    ]
)
def _fused_select_sparse_history_units_kernel(
    topk_ptr,
    request_indices_ptr,
    batch_rows_ptr,
    active_request_count_ptr,
    unit_lengths_ptr,
    history_lengths_ptr,
    out_ptr,
    topk_stride0,
    topk_stride1,
    request_indices_stride,
    batch_rows_stride,
    unit_lengths_stride,
    history_lengths_stride,
    out_stride0,
    out_stride1,
    masks_ptr,
    masks_out_ptr,
    masks_stride0,
    masks_stride1,
    masks_out_stride0,
    masks_out_stride1,
    num_queries,
    num_lengths,
    NUM_ROWS: tl.constexpr,
    ROW_SCAN_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_MASKS: tl.constexpr,
):
    """Single-pass select + inactive-row ``-1`` clear over all ``NUM_ROWS`` native Batch rows.

    Grid: ``(NUM_ROWS, cdiv(TOPK, BLOCK_K))``.
    Each CTA owns one ``(batch_row, k_tile)`` slice of ``out`` (and ``masks_out`` when
    ``HAS_MASKS`` is True). It identifies the unique live ``query in [0, min(num_queries,
    active_count))`` whose ``request = request_indices[query]`` satisfies
    ``batch_rows[request] == batch_row`` via a single vectorized scan of length
    ``ROW_SCAN_BLOCK >= NUM_ROWS`` (<= 64 elements for ML4, resident in L1/constant cache),
    then writes either the masked history ordinal or ``-1`` in one coalesced store pass.
    """
    row = tl.program_id(0)
    k_tile = tl.program_id(1)
    k = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    in_k = k < TOPK

    active_count = tl.load(active_request_count_ptr)
    q_limit = tl.minimum(num_queries, active_count)
    q_limit = tl.minimum(q_limit, NUM_ROWS)

    q_idx = tl.arange(0, ROW_SCAN_BLOCK)
    q_valid = q_idx < q_limit
    req_vec = tl.load(
        request_indices_ptr + q_idx * request_indices_stride,
        mask=q_valid,
        other=-1,
    )
    req_ok = (
        q_valid
        & (req_vec >= 0)
        & (req_vec < active_count)
        & (req_vec < NUM_ROWS)
        & (req_vec < num_lengths)
    )
    row_vec = tl.load(
        batch_rows_ptr + req_vec * batch_rows_stride,
        mask=req_ok,
        other=-1,
    )
    matches = req_ok & (row_vec == row)
    # Every live query owns a distinct Batch row; guard against degenerate duplicates by taking
    # the highest matching query index (matching the last-writer behavior of scatter) and
    # checking whether any lane matched.
    matched_q = tl.max(tl.where(matches, q_idx, -1), axis=0)
    has_match = matched_q >= 0

    matched_req = tl.load(
        request_indices_ptr + matched_q * request_indices_stride,
        mask=has_match,
        other=0,
    )
    length = tl.load(
        unit_lengths_ptr + matched_req * unit_lengths_stride,
        mask=has_match,
        other=0,
    )
    history = tl.load(
        history_lengths_ptr + row * history_lengths_stride,
        mask=has_match,
        other=0,
    )
    hist_units = history // UNIT_TOKENS

    unit = tl.load(
        topk_ptr + matched_q * topk_stride0 + k * topk_stride1,
        mask=has_match & in_k,
        other=-1,
    )
    valid = has_match & (unit >= 0) & (unit < length) & (unit < hist_units)
    tl.store(
        out_ptr + row * out_stride0 + k * out_stride1,
        tl.where(valid, unit, -1),
        mask=in_k,
    )
    if HAS_MASKS:
        chunk_mask = tl.load(
            masks_ptr + matched_q * masks_stride0 + k * masks_stride1,
            mask=has_match & in_k,
            other=0,
        )
        tl.store(
            masks_out_ptr + row * masks_out_stride0 + k * masks_out_stride1,
            tl.where(valid, chunk_mask, 0),
            mask=in_k,
        )


def fused_select_sparse_history_units(
    topk_indices: torch.Tensor,
    request_indices: torch.Tensor,
    batch_rows: torch.Tensor,
    active_request_count: torch.Tensor,
    unit_lengths: torch.Tensor,
    history_lengths: torch.Tensor,
    out: torch.Tensor,
    *,
    unit_tokens: int,
    masks: torch.Tensor | None = None,
    masks_out: torch.Tensor | None = None,
) -> None:
    """Single-pass history selection and inactive-row ``-1`` clearing (no prior ``out.fill_(-1)``).

    Bitwise-equivalent to ``offload_kernels.select_sparse_history_units`` across all active
    rows, inactive/free Batch rows (including when ``Q < B`` or ``active_count < Q``),
    out-of-range / in-flight ordinals, and optional chunk masks.
    """
    device = out.device
    is_cuda = device.type == "cuda"
    if is_cuda:
        for tensor, name, ndim in (
            (topk_indices, "topk_indices", 2),
            (request_indices, "request_indices", 1),
            (batch_rows, "batch_rows", 1),
            (active_request_count, "active_request_count", 1),
            (unit_lengths, "unit_lengths", 1),
            (history_lengths, "history_lengths", 1),
            (out, "out", 2),
        ):
            check_sparse_offload_tensor(tensor, name, ndim, device)
    else:
        for tensor, name, ndim in (
            (topk_indices, "topk_indices", 2),
            (request_indices, "request_indices", 1),
            (batch_rows, "batch_rows", 1),
            (active_request_count, "active_request_count", 1),
            (unit_lengths, "unit_lengths", 1),
            (history_lengths, "history_lengths", 1),
            (out, "out", 2),
        ):
            if tensor.dtype != torch.int32 or tensor.ndim != ndim:
                raise ValueError(f"{name} must be a {ndim}D int32 tensor")
            if tensor.device != device:
                raise ValueError(f"{name} must be on device {device}")

    num_rows, width = out.shape
    num_queries, topk = topk_indices.shape
    if (masks is None) != (masks_out is None):
        raise ValueError("masks and masks_out must be given together")
    if masks is not None:
        if is_cuda:
            check_sparse_offload_tensor(masks, "masks", 2, device)
            check_sparse_offload_tensor(masks_out, "masks_out", 2, device)
        if masks.shape != topk_indices.shape or masks_out.shape != out.shape:
            raise ValueError("masks and masks_out must have the shapes of topk_indices and out")
    if unit_tokens <= 0:
        raise ValueError("unit_tokens must be positive")
    if topk != width:
        raise ValueError("top-k width must match the configured sparse selection width")
    if request_indices.shape != (num_queries,) or active_request_count.shape != (1,):
        raise ValueError("request_indices must be [Q] and active_request_count must be [1]")
    if history_lengths.shape != (num_rows,) or batch_rows.shape != (num_rows,):
        raise ValueError("history_lengths and batch_rows must cover the native Batch capacity")
    if not num_queries <= unit_lengths.numel() <= num_rows:
        raise ValueError("Query and unit-length rows must fit the native Batch capacity")

    if num_rows == 0 or topk == 0:
        return

    if not is_cuda:
        out.fill_(-1)
        if masks_out is not None:
            masks_out.fill_(0)
        active_count = int(active_request_count[0].item())
        num_lengths = unit_lengths.numel()
        for q in range(min(num_queries, active_count)):
            req = int(request_indices[q].item())
            if req < 0 or req >= active_count or req >= num_rows or req >= num_lengths:
                continue
            row = int(batch_rows[req].item())
            if row < 0 or row >= num_rows:
                continue
            length = int(unit_lengths[req].item())
            hist_units = int(history_lengths[row].item()) // unit_tokens
            units = topk_indices[q]
            valid = (units >= 0) & (units < length) & (units < hist_units)
            out[row] = torch.where(valid, units, -1)
            if masks is not None and masks_out is not None:
                masks_out[row] = torch.where(valid, masks[q], 0)
        return

    # Tiled K dimension (BLOCK_K=1024 -> 8 CTAs/row at width=8192 -> 512 CTAs at B=64) keeps
    # SM107's 212 SMs saturated while avoiding 8192-element register pressure per CTA.
    block_k = min(1024, triton.next_power_of_2(max(topk, 16)))
    row_scan_block = triton.next_power_of_2(max(num_rows, 16))
    grid = (num_rows, triton.cdiv(topk, block_k))

    with torch.cuda.device(device):
        _fused_select_sparse_history_units_kernel[grid](
            topk_indices,
            request_indices,
            batch_rows,
            active_request_count,
            unit_lengths,
            history_lengths,
            out,
            *topk_indices.stride(),
            request_indices.stride(0),
            batch_rows.stride(0),
            unit_lengths.stride(0),
            history_lengths.stride(0),
            *out.stride(),
            masks if masks is not None else out,
            masks_out if masks_out is not None else out,
            *(masks.stride() if masks is not None else (0, 0)),
            *(masks_out.stride() if masks_out is not None else (0, 0)),
            num_queries,
            unit_lengths.numel(),
            NUM_ROWS=num_rows,
            ROW_SCAN_BLOCK=row_scan_block,
            TOPK=topk,
            UNIT_TOKENS=unit_tokens,
            BLOCK_K=block_k,
            HAS_MASKS=masks is not None,
        )
