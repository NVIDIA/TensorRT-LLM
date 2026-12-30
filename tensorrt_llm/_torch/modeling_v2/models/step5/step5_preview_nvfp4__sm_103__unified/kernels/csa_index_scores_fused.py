# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused SM103 BF16 Tensor-Core Triton kernels for Step-5 CSA Indexer Scores.

Computes for query row `t`, provider group `g`, and region column `c`:
    out[g * T + t, c] = sum_{h in group g} relu(q[t, h] . s_c) * weights[t, h]
for `c < positions[t] // region_size`, and `-inf` past the row's visible bound when `fill_oob=True`.

When paired with `Step5TopkExpandKernel` (which reads only `[0 .. pos // 8)`), callers may pass
`fill_oob=False` to skip all out-of-bounds score writes completely (CUDA-graph safe even when
`num_columns = max_seq_len // 8` is 16K-32K).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Triton consumes these launch options separately from the kernels' typed arguments.
_GATHER_LAUNCH: dict[str, int] = {"num_warps": 4}
_PREFILL_LAUNCH: dict[str, int] = {"num_warps": 8, "num_stages": 2}
_DECODE_LAUNCH: dict[str, int] = {"num_warps": 4, "num_stages": 2}


@triton.jit(do_not_specialize=["num_rows", "num_columns", "table_width"])
def _csa_index_scores_decode_triton_kernel(
    q_ptr,  # [T, H, D] bf16
    w_ptr,  # [T, H] fp32
    summary_ptr,  # [pages, R, D] bf16
    block_table_ptr,  # [slots, table_width] int32
    req_idx_ptr,  # [T] int32
    positions_ptr,  # [T] int32 or int64
    out_ptr,  # [G * T, num_columns] fp32
    num_rows,
    num_columns,
    table_width,
    q_stride_row,
    q_stride_head,
    w_stride_row,
    w_stride_head,
    s_stride_page,
    s_stride_reg,
    bt_stride_row,
    out_stride_row,
    NUM_GROUPS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    HEADS_TOTAL: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    DIM: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    REGIONS_PER_PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FILL_OOB: tl.constexpr,
    CTAS_PER_ROW: tl.constexpr,
):
    """Persistent BF16 Tensor Core decode kernel: grid = (num_rows, CTAS_PER_ROW)."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)

    pos = tl.load(positions_ptr + row).to(tl.int64)
    bound = tl.minimum(pos // REGION_SIZE, num_columns.to(tl.int64))
    req = tl.load(req_idx_ptr + row).to(tl.int64)
    bt_row = block_table_ptr + req * bt_stride_row

    total_tiles = (num_columns.to(tl.int64) + BLOCK_N - 1) // BLOCK_N
    vis_tiles = (bound + BLOCK_N - 1) // BLOCK_N
    active_tiles = total_tiles if FILL_OOB else vis_tiles

    tiles_per_cta = (active_tiles + CTAS_PER_ROW - 1) // CTAS_PER_ROW
    t_start = split * tiles_per_cta
    t_end = tl.minimum(t_start + tiles_per_cta, active_tiles)
    if t_start >= t_end:
        return

    offs_h = tl.arange(0, HEADS_PAD).to(tl.int64)
    h_mask = offs_h < HEADS_TOTAL
    offs_d = tl.arange(0, DIM).to(tl.int64)
    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)

    vis_end = tl.minimum(t_end, vis_tiles)
    if t_start < vis_end:
        q_raw = tl.load(
            q_ptr + row * q_stride_row + offs_h[:, None] * q_stride_head + offs_d[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        w_vec = tl.load(
            w_ptr + row * w_stride_row + offs_h * w_stride_head,
            mask=h_mask,
            other=0.0,
        ).to(tl.float32)

        for tile in range(t_start, vis_end):
            cols = tile * BLOCK_N + offs_n
            col_vis = cols < bound
            lpages = cols // REGIONS_PER_PAGE
            in_page = cols % REGIONS_PER_PAGE
            safe_lpages = tl.where(col_vis, lpages, 0)
            phys = tl.load(bt_row + safe_lpages, mask=col_vis, other=0).to(tl.int64)
            phys = tl.maximum(phys, 0)

            s_ptrs = (
                summary_ptr
                + phys[:, None] * s_stride_page
                + in_page[:, None] * s_stride_reg
                + offs_d[None, :]
            )
            s_raw = tl.load(s_ptrs, mask=col_vis[:, None], other=0.0)

            dots = tl.dot(q_raw, tl.trans(s_raw), out_dtype=tl.float32)
            weighted = tl.maximum(dots, 0.0) * w_vec[:, None]

            if NUM_GROUPS == 1:
                g0 = tl.sum(weighted, axis=0)
                g0 = tl.where(g0 == 0.0, 0.0, g0)
                if FILL_OOB:
                    col_in_range = cols < num_columns
                    g0 = tl.where(col_vis, g0, -float("inf"))
                    tl.store(out_ptr + row * out_stride_row + cols, g0, mask=col_in_range)
                else:
                    tl.store(out_ptr + row * out_stride_row + cols, g0, mask=col_vis)
            else:
                g_scores = tl.sum(
                    tl.reshape(weighted, (NUM_GROUPS, HEADS_PER_GROUP, BLOCK_N)), axis=1
                )
                g_scores = tl.where(g_scores == 0.0, 0.0, g_scores)
                offs_g = tl.arange(0, NUM_GROUPS).to(tl.int64)
                out_ptrs = (
                    out_ptr + (offs_g[:, None] * num_rows + row) * out_stride_row + cols[None, :]
                )
                if FILL_OOB:
                    col_in_range = cols < num_columns
                    g_scores = tl.where(col_vis[None, :], g_scores, -float("inf"))
                    tl.store(out_ptrs, g_scores, mask=col_in_range[None, :])
                else:
                    tl.store(out_ptrs, g_scores, mask=col_vis[None, :])

    if FILL_OOB:
        oob_start = tl.maximum(t_start, vis_tiles)
        if oob_start < t_end:
            neg_inf = tl.full([BLOCK_N], -float("inf"), tl.float32)
            for tile in range(oob_start, t_end):
                cols = tile * BLOCK_N + offs_n
                col_in_range = cols < num_columns
                for g in tl.static_range(NUM_GROUPS):
                    tl.store(
                        out_ptr + (g * num_rows + row) * out_stride_row + cols,
                        neg_inf,
                        mask=col_in_range,
                    )


@triton.jit
def _gather_summaries_kernel(
    summary_ptr,
    block_table_ptr,  # [1, table_width] int32
    dst_ptr,  # [num_columns, DIM] bf16
    num_columns,
    table_width,
    s_stride_page,
    s_stride_reg,
    REGIONS_PER_PAGE: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
    m = cols < num_columns
    offs_d = tl.arange(0, DIM).to(tl.int64)
    lpages = cols // REGIONS_PER_PAGE
    in_page = cols % REGIONS_PER_PAGE
    phys = tl.load(block_table_ptr + tl.where(m, lpages, 0), mask=m, other=0).to(tl.int64)
    phys = tl.maximum(phys, 0)
    raw = tl.load(
        summary_ptr
        + phys[:, None] * s_stride_page
        + in_page[:, None] * s_stride_reg
        + offs_d[None, :],
        mask=m[:, None],
        other=0.0,
    )
    tl.store(dst_ptr + cols[:, None] * DIM + offs_d[None, :], raw, mask=m[:, None])


@triton.jit(do_not_specialize=["num_rows", "num_columns"])
def _csa_index_scores_prefill_contig_kernel(
    q_ptr,  # [T, H, D] bf16
    w_ptr,  # [T, H] fp32
    keys_ptr,  # [C, D] contiguous bf16
    positions_ptr,  # [T] int32 or int64
    out_ptr,  # [G * T, num_columns] fp32
    num_rows,
    num_columns,
    q_stride_row,
    q_stride_head,
    w_stride_row,
    w_stride_head,
    out_stride_row,
    NUM_GROUPS: tl.constexpr,
    HEADS_PER_GROUP: tl.constexpr,
    DIM: tl.constexpr,
    REGION_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    N_SPLITS: tl.constexpr,
    FILL_OOB: tl.constexpr,
):
    """Contiguous shared-table prefill kernel: grid = (cdiv(T, BLOCK_M), N_SPLITS, NUM_GROUPS)."""
    pid_m = tl.program_id(0)
    pid_ns = tl.program_id(1)
    g = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < num_rows
    offs_d = tl.arange(0, DIM)
    offs_n = tl.arange(0, BLOCK_N)

    pos_m = tl.load(positions_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
    bound_m = pos_m // REGION_SIZE
    max_bound = tl.minimum(tl.max(bound_m, axis=0), num_columns.to(tl.int64))

    total_tiles = (num_columns.to(tl.int64) + BLOCK_N - 1) // BLOCK_N
    vis_tiles = (max_bound + BLOCK_N - 1) // BLOCK_N
    active_tiles = total_tiles if FILL_OOB else vis_tiles

    tiles_per_split = (active_tiles + N_SPLITS - 1) // N_SPLITS
    t_start = pid_ns.to(tl.int64) * tiles_per_split
    t_end = tl.minimum(t_start + tiles_per_split, active_tiles)
    if t_start >= t_end:
        return

    m64 = offs_m.to(tl.int64)
    g_h0 = g * HEADS_PER_GROUP
    out_row_base = (g.to(tl.int64) * num_rows.to(tl.int64) + m64) * out_stride_row

    vis_end = tl.minimum(t_end, vis_tiles)
    if t_start < vis_end:
        q_base = q_ptr + m64[:, None] * q_stride_row + offs_d[None, :]
        w_base = w_ptr + m64 * w_stride_row

        q0 = tl.load(q_base + (g_h0 + 0) * q_stride_head, mask=m_mask[:, None], other=0.0)
        q1 = tl.load(q_base + (g_h0 + 1) * q_stride_head, mask=m_mask[:, None], other=0.0)
        q2 = tl.load(q_base + (g_h0 + 2) * q_stride_head, mask=m_mask[:, None], other=0.0)
        q3 = tl.load(q_base + (g_h0 + 3) * q_stride_head, mask=m_mask[:, None], other=0.0)
        w0 = tl.load(w_base + (g_h0 + 0) * w_stride_head, mask=m_mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + (g_h0 + 1) * w_stride_head, mask=m_mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + (g_h0 + 2) * w_stride_head, mask=m_mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + (g_h0 + 3) * w_stride_head, mask=m_mask, other=0.0).to(tl.float32)

        for tile in range(t_start, vis_end):
            cols = tile * BLOCK_N + offs_n.to(tl.int64)
            col_needed = cols < max_bound
            summaries = tl.load(
                keys_ptr + cols[:, None] * DIM + offs_d[None, :],
                mask=col_needed[:, None],
                other=0.0,
            )
            s_t = tl.trans(summaries)

            acc = tl.maximum(tl.dot(q0, s_t, out_dtype=tl.float32), 0.0) * w0[:, None]
            acc += tl.maximum(tl.dot(q1, s_t, out_dtype=tl.float32), 0.0) * w1[:, None]
            acc += tl.maximum(tl.dot(q2, s_t, out_dtype=tl.float32), 0.0) * w2[:, None]
            acc += tl.maximum(tl.dot(q3, s_t, out_dtype=tl.float32), 0.0) * w3[:, None]
            acc = tl.where(acc == 0.0, 0.0, acc)

            vis_mask = cols[None, :] < bound_m[:, None]
            col_in_range = cols < num_columns
            if FILL_OOB:
                acc = tl.where(vis_mask, acc, -float("inf"))
                tl.store(
                    out_ptr + out_row_base[:, None] + cols[None, :],
                    acc,
                    mask=m_mask[:, None] & col_in_range[None, :],
                )
            else:
                tl.store(
                    out_ptr + out_row_base[:, None] + cols[None, :],
                    acc,
                    mask=m_mask[:, None] & vis_mask & col_in_range[None, :],
                )

    if FILL_OOB:
        oob_start = tl.maximum(t_start, vis_tiles)
        if oob_start < t_end:
            neg_inf = tl.full([BLOCK_M, BLOCK_N], -float("inf"), tl.float32)
            for tile in range(oob_start, t_end):
                cols = tile * BLOCK_N + offs_n.to(tl.int64)
                col_in_range = cols < num_columns
                tl.store(
                    out_ptr + out_row_base[:, None] + cols[None, :],
                    neg_inf,
                    mask=m_mask[:, None] & col_in_range[None, :],
                )


def triton_csa_index_scores(
    q: torch.Tensor,
    weights: torch.Tensor,
    summary_cache: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor,
    positions: torch.Tensor,
    num_groups: int,
    region_size: int,
    num_columns: int,
    *,
    fill_oob: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused SM103 BF16 Tensor-Core CSA indexer scoring."""
    assert q.dtype == summary_cache.dtype == torch.bfloat16
    rows, heads, dim = q.shape
    _, regions_per_page, summary_dim = summary_cache.shape
    if heads % num_groups:
        raise ValueError(f"{heads} q heads do not split into {num_groups} groups")
    if weights.shape != (rows, heads):
        raise ValueError(f"weights must be [{rows}, {heads}], got {tuple(weights.shape)}")
    if positions.shape != (rows,) or request_indices.shape != (rows,):
        raise ValueError("positions and request_indices need one entry per row")
    if summary_dim != dim:
        raise ValueError(f"summary width {summary_dim} != q head dim {dim}")
    table_pages = -(-num_columns // regions_per_page)
    if block_table.dim() != 2 or block_table.shape[1] < table_pages:
        raise ValueError(
            f"block_table must be [rows, >= {table_pages}] for {num_columns} columns "
            f"at {regions_per_page} regions per page, got {tuple(block_table.shape)}"
        )

    if out is None:
        out = torch.empty((num_groups * rows, num_columns), dtype=torch.float32, device=q.device)
    if rows == 0 or num_columns == 0:
        return out

    per_group = heads // num_groups

    if block_table.shape[0] == 1 and per_group == 4:
        keys = torch.empty((num_columns, dim), dtype=torch.bfloat16, device=q.device)
        _gather_summaries_kernel[(triton.cdiv(num_columns, 32),)](
            summary_cache,
            block_table,
            keys,
            num_columns,
            block_table.shape[1],
            summary_cache.stride(0),
            summary_cache.stride(1),
            REGIONS_PER_PAGE=regions_per_page,
            DIM=dim,
            BLOCK_C=32,
            **_GATHER_LAUNCH,
        )
        bm, bn = 32, 64
        m_blocks = triton.cdiv(rows, bm)
        n_blocks = triton.cdiv(num_columns, bn)
        base_ctas = m_blocks * num_groups
        n_splits = 2 if n_blocks >= 4 else 1
        while base_ctas * n_splits < 304 and n_splits * 2 <= n_blocks:
            n_splits *= 2
        n_splits = min(n_splits, max(1, n_blocks))
        _csa_index_scores_prefill_contig_kernel[(m_blocks, n_splits, num_groups)](
            q,
            weights,
            keys,
            positions,
            out,
            rows,
            num_columns,
            q.stride(0),
            q.stride(1),
            weights.stride(0),
            weights.stride(1),
            out.stride(0),
            NUM_GROUPS=num_groups,
            HEADS_PER_GROUP=per_group,
            DIM=dim,
            REGION_SIZE=region_size,
            BLOCK_M=bm,
            BLOCK_N=bn,
            N_SPLITS=n_splits,
            FILL_OOB=fill_oob,
            **_PREFILL_LAUNCH,
        )
        return out

    # Per-row decode (or general shared-table fallback with non-4 heads/group)
    heads_pad = max(16, triton.next_power_of_2(heads))
    block_n = 128 if num_columns >= 128 else 64
    max_tiles = triton.cdiv(num_columns, block_n)
    raw = max(1, 608 // max(rows, 1))
    ctas_per_row = min(128, triton.next_power_of_2(raw))
    while ctas_per_row > max_tiles and ctas_per_row > 1:
        ctas_per_row //= 2

    req_use = torch.zeros_like(request_indices) if block_table.shape[0] == 1 else request_indices
    _csa_index_scores_decode_triton_kernel[(rows, ctas_per_row)](
        q,
        weights,
        summary_cache,
        block_table,
        req_use,
        positions,
        out,
        rows,
        num_columns,
        block_table.shape[1],
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        weights.stride(1),
        summary_cache.stride(0),
        summary_cache.stride(1),
        block_table.stride(0),
        out.stride(0),
        NUM_GROUPS=num_groups,
        HEADS_PER_GROUP=per_group,
        HEADS_TOTAL=heads,
        HEADS_PAD=heads_pad,
        DIM=dim,
        REGION_SIZE=region_size,
        REGIONS_PER_PAGE=regions_per_page,
        BLOCK_N=block_n,
        FILL_OOB=fill_oob,
        CTAS_PER_ROW=ctas_per_row,
        **_DECODE_LAUNCH,
    )
    return out
