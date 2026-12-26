# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-tile batch-invariant BF16 grouped GEMM for Hopper (SM90) deterministic mode."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

_BLOCK_M = 16
_BLOCK_N = 64
_BLOCK_K = 64


@triton.jit
def _grouped_mm_sm90_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    starts_ptr,
    offs_ptr,
    tile_ends_ptr,
    m_total,
    n_dim,
    k_dim,
    a_stride_m,
    a_stride_k,
    b_stride_g,
    b_stride_k,
    b_stride_n,
    out_stride_m,
    out_stride_n,
    NUM_GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute one fixed-tile (16x64x64) single-expert GEMM block with FP32 accumulation.

    Each active expert row uses an identical K-loop and MMA tile regardless of total
    batch size or per-expert token count, and inactive experts (zero tiles) are never
    selected or read from memory.
    """
    pid_t = tl.program_id(0)
    pid_n = tl.program_id(1)

    total_tiles = tl.load(tile_ends_ptr + (NUM_GROUPS - 1))
    if pid_t >= total_tiles:
        return

    # Find the smallest group g with tile_ends[g] > pid_t. Inactive groups have
    # zero width (tile_ends[g] == tile_ends[g - 1]) and are never returned.
    lo = 0
    hi = NUM_GROUPS - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if tl.load(tile_ends_ptr + mid) > pid_t:
            hi = mid
        else:
            lo = mid + 1
    group = lo

    prev_tiles = tl.load(tile_ends_ptr + (group - 1), mask=group > 0, other=0)
    local_tile = (pid_t - prev_tiles).to(tl.int64)
    row_start = tl.load(starts_ptr + group).to(tl.int64) + local_tile * BLOCK_M
    row_end = tl.minimum(tl.load(offs_ptr + group).to(tl.int64), tl.cast(m_total, tl.int64))
    if row_start >= row_end:
        return

    m_i64 = row_start + tl.arange(0, BLOCK_M).to(tl.int64)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_i64 < row_end
    n_mask = n_offs < n_dim

    g_i64 = group.to(tl.int64)
    n_i64 = n_offs.to(tl.int64)
    b_base = b_ptr + g_i64 * b_stride_g

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, k_dim, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offs < k_dim
        k_i64 = k_offs.to(tl.int64)
        a_tile = tl.load(
            a_ptr + m_i64[:, None] * a_stride_m + k_i64[None, :] * a_stride_k,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            b_base + k_i64[:, None] * b_stride_k + n_i64[None, :] * b_stride_n,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc, out_dtype=tl.float32)

    out_tile = acc.to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + m_i64[:, None] * out_stride_m + n_i64[None, :] * out_stride_n,
        out_tile,
        mask=m_mask[:, None] & n_mask[None, :],
    )


class GroupedMmSm90(OpWrapper):
    """Fixed-tile BF16 grouped GEMM with exact row-level batch invariance on SM90."""

    ARCHS = frozenset({Arch.SM_90})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="decode single-token routing with inactive experts and NaN-poisoned unused weights",
            spec=dict(counts=(0, 1, 0, 0), k=128, n=96, trailing=1, nan_inactive=True),
        ),
        Cell(
            why="mixed multi-expert batch with non-64-aligned K/N and trailing remote rows",
            spec=dict(counts=(7, 0, 19, 3, 0, 16), k=96, n=160, trailing=5, nan_inactive=True),
        ),
        Cell(
            why="large batch (m_avg > 128) crossing PyTorch SM90 grouped_mm Pingpong/Cooperative switch",
            spec=dict(counts=(224, 0, 176, 160), k=128, n=256, trailing=1, batch_check=True),
        ),
    )

    def __call__(self, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        m_total, k_dim = a.shape
        num_groups, _, n_dim = b.shape
        out = torch.zeros((m_total, n_dim), dtype=a.dtype, device=a.device)
        if m_total == 0:
            return out

        offs_i64 = offs.to(torch.int64)
        starts_i64 = torch.zeros_like(offs_i64)
        if num_groups > 1:
            starts_i64[1:] = offs_i64[:-1]
        counts_i64 = (offs_i64 - starts_i64).clamp_min(0)
        tiles_per_group = (counts_i64 + (_BLOCK_M - 1)) // _BLOCK_M
        tile_ends = torch.cumsum(tiles_per_group, dim=0, dtype=torch.int32)
        starts = starts_i64.to(torch.int32)

        # Static upper bound on active 16-row tiles across all groups: CUDA-graph safe.
        max_tiles = m_total // _BLOCK_M + num_groups
        grid = (max_tiles, triton.cdiv(n_dim, _BLOCK_N))
        _grouped_mm_sm90_kernel[grid](
            a,
            b,
            out,
            starts,
            offs,
            tile_ends,
            m_total,
            n_dim,
            k_dim,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            out.stride(0),
            out.stride(1),
            NUM_GROUPS=num_groups,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
        return out

    def reference(self, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        m_total, _ = a.shape
        num_groups, _, n_dim = b.shape
        out = torch.zeros((m_total, n_dim), dtype=a.dtype, device=a.device)
        if m_total == 0:
            return out
        ends = offs.tolist()
        start = 0
        for g in range(num_groups):
            end = min(int(ends[g]), m_total)
            if end > start:
                out[start:end] = (a[start:end].float() @ b[g].float()).to(a.dtype)
            start = max(start, end)
        return out

    def is_valid(self, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor) -> None:
        assert a.ndim == 2 and a.dtype == torch.bfloat16
        assert b.ndim == 3 and b.dtype == torch.bfloat16
        assert offs.ndim == 1 and offs.dtype == torch.int32 and offs.is_contiguous()
        assert b.shape[0] == offs.shape[0] and b.shape[0] > 0
        assert a.shape[1] == b.shape[1] and a.shape[1] > 0 and b.shape[2] > 0
        assert a.is_cuda and b.is_cuda and offs.is_cuda
        assert a.device == b.device == offs.device
        assert int(offs[0].item()) >= 0, "offs must be non-negative"
        assert int(offs[-1].item()) <= a.shape[0], "offs must not exceed a.shape[0]"
        if offs.shape[0] > 1:
            assert bool((offs[1:] >= offs[:-1]).all().item()), (
                "offs must be monotonically non-decreasing"
            )


grouped_mm_sm90 = GroupedMmSm90()
