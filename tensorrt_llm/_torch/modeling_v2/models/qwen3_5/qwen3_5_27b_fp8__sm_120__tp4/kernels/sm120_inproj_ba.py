# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton split-K kernel of the in_proj_ba projection (op: `ops/gemm/sm120_inproj_ba.py`)."""

import triton
import triton.language as tl


@triton.jit
def ba_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    K_PER_SPLIT,
    SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    s = tl.program_id(0)
    nb = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    k0 = s * K_PER_SPLIT
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K_PER_SPLIT, BLOCK_K):
        k = k0 + kk + offs_k
        xt = tl.load(x_ptr + offs_m[:, None] * K + k[None, :], mask=m_mask[:, None], other=0.0)
        wt = tl.load(w_ptr + offs_n[None, :] * K + k[:, None], mask=n_mask[None, :], other=0.0)
        acc = tl.dot(xt, wt, acc)
    tile = nb * SPLITS * BLOCK_M * BLOCK_N
    p_ptr = (
        ws_ptr
        + tile
        + s * BLOCK_M * BLOCK_N
        + offs_m[:, None] * BLOCK_N
        + tl.arange(0, BLOCK_N)[None, :]
    )
    tl.store(p_ptr, acc)
    tl.debug_barrier()  # every thread's partial store precedes the single arrival below
    old = tl.atomic_add(cnt_ptr + nb, 1, sem="acq_rel", scope="gpu")
    if old == SPLITS - 1:
        tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        base = ws_ptr + tile + offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        for i in tl.static_range(SPLITS):
            tot += tl.load(base + i * BLOCK_M * BLOCK_N, cache_modifier=".cg")
        tl.store(
            y_ptr + offs_m[:, None] * N + offs_n[None, :],
            tot.to(tl.bfloat16),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(cnt_ptr + nb, 0)
