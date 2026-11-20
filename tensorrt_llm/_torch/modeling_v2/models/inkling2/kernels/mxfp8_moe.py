# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton grouped MoE for Inkling 2's MXFP8 experts: one launch per GEMM for all local experts.

The routes `(token, slot)` that land on this rank's experts are grouped by expert into blocks of
`BLOCK_M` rows (`align_routes`, on the device, without a host synchronization; the block count is
bounded by `T * top_k / BLOCK_M + E`). Then:

* `gemm1`: per block and 128 intermediate columns, `x^ @ gate^T` and `x^ @ up^T` (gate rows `2j`,
  up rows `2j + 1` of `w13`) as block-scaled MMAs of the E4M3 values and their UE8M0 scales
  (`tl.dot_scaled`, fp32 accumulation), then SiTU and the MXFP8 rounding of the result per 32
  columns; writes `h^` `[routes, I]` as E4M3 values and exponents.
* `gemm2`: per block and 128 hidden columns, `h^ @ down^T`, block-scaled likewise, times the
  route's weight, added atomically into the fp32 output row of its token.

The weight rows are the MMAs' M side and a block's routes their N side: a decode step's blocks
hold a few routes each. `x^`, the MXFP8 input, is quantized once per call by the caller.

Both activation roundings, `x^` (the caller's `mxfp8_quantize`) and `h^`, take the block scale
`2^ceil(log2(amax / 448))`, as SGLang's Inkling 2 MoE does (`_mxfp8_block` in
`sglang/kernels/ops/moe/inkling2_moe.py`), so that no value of a block saturates. The OCP MX rule
`2^(floor(log2(amax)) - 8)` would instead clip a block whose `amax` lies in
`(448 * 2^k, 512 * 2^k)`.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK_M = 32
#: The K tile of both GEMMs: the hidden and intermediate sizes must be multiples of it.
K_TILE = 128


def align_routes(
    topk_ids: torch.Tensor, local_expert_offset: int, num_local: int, block_m: int = BLOCK_M
):
    """Group this rank's routes by expert into blocks of `block_m` rows, on the device and without
    a host synchronization.

    Returns `route_of_row` `[max_blocks * block_m]` int32 (the flat route `token * top_k + slot` of
    each row, -1 for padding), `expert_of_block` `[max_blocks]` int32 (-1 past the last used block)
    and `max_blocks`, a bound on the blocks any routing needs.
    """
    num_tokens, top_k = topk_ids.shape
    device = topk_ids.device
    flat = topk_ids.reshape(-1).long() - local_expert_offset
    is_local = (flat >= 0) & (flat < num_local)
    expert = torch.where(
        is_local, flat, torch.full_like(flat, num_local)
    )  # non-local routes sort last
    counts = torch.zeros(num_local + 1, dtype=torch.long, device=device)
    counts.scatter_add_(0, expert, torch.ones_like(expert))
    counts = counts[:num_local]
    blocks_per_expert = (counts + block_m - 1) // block_m
    block_end = torch.cumsum(blocks_per_expert, 0)
    block_start = block_end - blocks_per_expert
    max_blocks = num_tokens * top_k // block_m + num_local
    order = torch.argsort(expert, stable=True)
    sorted_expert = expert[order]
    sorted_local = sorted_expert < num_local
    e = sorted_expert.clamp(max=num_local - 1)
    rank_in_expert = (
        torch.arange(order.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[e]
    )
    rows = max_blocks * block_m
    # Non-local routes write to one spare slot past the end.
    row = torch.where(
        sorted_local, block_start[e] * block_m + rank_in_expert, torch.full_like(e, rows)
    )
    route_of_row = torch.full((rows + 1,), -1, dtype=torch.int32, device=device)
    route_of_row.scatter_(0, row, order.to(torch.int32))
    owner = torch.searchsorted(block_end, torch.arange(max_blocks, device=device), right=True)
    expert_of_block = torch.where(owner < num_local, owner, torch.full_like(owner, -1)).to(
        torch.int32
    )
    return route_of_row[:rows], expert_of_block, max_blocks


@triton.jit
def _round_e4m3(x):
    """Round fp32 values in [-448, 448] to the nearest E4M3 value (ties to even), in fp32.

    The quantum is 2^(e - 3) for a value in [2^e, 2^(e + 1)), and 2^-9 below 2^-6 (subnormals);
    dividing by a power of two is exact, so `rint` gives the E4M3 rounding.
    """
    exponent = ((x.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    quantum = tl.exp2((tl.maximum(exponent, -6) - 3).to(tl.float32))
    return libdevice.rint(x / quantum) * quantum


@triton.jit
def _gemm1_kernel(
    X,
    XS,
    W13,
    S13,
    ROUTE,
    EXPERT,
    HQ,
    HS,
    top_k,
    hidden,
    inter,
    stride_x,
    stride_xs,
    stride_we,
    stride_wr,
    stride_se,
    stride_sr,
    stride_hq,
    stride_hs,
    gate_softcap,
    up_softcap,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    block = tl.program_id(0)
    expert = tl.load(EXPERT + block)
    if expert < 0:
        return
    rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
    route = tl.load(ROUTE + rows)
    row_ok = route >= 0
    token = tl.where(row_ok, route // top_k, 0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)  # intermediate columns j
    col_ok = cols < inter
    offs_k = tl.arange(0, BLOCK_K)
    offs_s = tl.arange(0, BLOCK_K // 32)
    w_base = W13 + expert.to(tl.int64) * stride_we
    s_base = S13 + expert.to(tl.int64) * stride_se
    gate_rows = (2 * cols).to(tl.int64)
    up_rows = gate_rows + 1
    # Weights are the MMA's M side and the routes its N side: a step's blocks hold few routes.
    acc_g = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        k = k0 + offs_k
        ks = k0 // 32 + offs_s
        x = tl.load(X + token[:, None] * stride_x + k[None, :], mask=row_ok[:, None], other=0.0)
        xs = tl.load(XS + token[:, None] * stride_xs + ks[None, :], mask=row_ok[:, None], other=127)
        g = tl.load(w_base + gate_rows[:, None] * stride_wr + k[None, :], mask=col_ok[:, None])
        gs = tl.load(
            s_base + gate_rows[:, None] * stride_sr + ks[None, :], mask=col_ok[:, None], other=127
        )
        u = tl.load(w_base + up_rows[:, None] * stride_wr + k[None, :], mask=col_ok[:, None])
        us = tl.load(
            s_base + up_rows[:, None] * stride_sr + ks[None, :], mask=col_ok[:, None], other=127
        )
        xt = tl.trans(x)
        acc_g = tl.dot_scaled(g, gs, "e4m3", xt, xs, "e4m3", acc=acc_g, fast_math=True)
        acc_u = tl.dot_scaled(u, us, "e4m3", xt, xs, "e4m3", acc=acc_u, fast_math=True)
    gate = tl.trans(acc_g)  # [BLOCK_M, BLOCK_N]
    up = tl.trans(acc_u)
    h = (
        gate_softcap
        * libdevice.tanh(gate / gate_softcap)
        * tl.sigmoid(gate)
        * up_softcap
        * libdevice.tanh(up / up_softcap)
    )
    # MXFP8 rounding per 32 columns: scale 2^ceil(log2(amax / 448)), values to E4M3.
    groups = tl.reshape(h, [BLOCK_M, BLOCK_N // 32, 32])
    raw = tl.max(tl.abs(groups), axis=2) / 448.0
    bits = raw.to(tl.int32, bitcast=True)
    exponent = ((bits + 0x007FFFFF) & 0x7F800000) >> 23
    # 2^-127 (an fp32 subnormal) and 2^127, built from their bits: as Python literals Triton
    # would type the subnormal as fp64.
    min_scale = tl.full([1, 1], 1 << 22, tl.int32).to(tl.float32, bitcast=True)
    max_inverse = tl.full([1, 1], 254 << 23, tl.int32).to(tl.float32, bitcast=True)
    exponent = tl.where(raw <= min_scale, 0, tl.minimum(exponent, 254))
    scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), min_scale)
    inverse = tl.where(exponent == 0, max_inverse, 1.0 / scale)
    q = _round_e4m3(tl.clamp(groups * inverse[:, :, None], -448.0, 448.0))
    rows64 = rows.to(tl.int64)
    tl.store(
        HQ + rows64[:, None] * stride_hq + cols[None, :],
        tl.reshape(q, [BLOCK_M, BLOCK_N]).to(tl.float8e4nv),
        mask=row_ok[:, None] & col_ok[None, :],
    )
    scale_cols = tl.program_id(1) * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
    tl.store(
        HS + rows64[:, None] * stride_hs + scale_cols[None, :],
        exponent.to(tl.uint8),
        mask=row_ok[:, None] & (scale_cols < inter // 32)[None, :],
    )


@triton.jit
def _gemm2_kernel(
    HQ,
    HS,
    W2,
    S2,
    ROUTE,
    EXPERT,
    WEIGHTS,
    OUT,
    top_k,
    hidden,
    inter,
    stride_hq,
    stride_hs,
    stride_we,
    stride_wr,
    stride_se,
    stride_sr,
    stride_out,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    block = tl.program_id(0)
    expert = tl.load(EXPERT + block)
    if expert < 0:
        return
    rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
    route = tl.load(ROUTE + rows)
    row_ok = route >= 0
    rows64 = rows.to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)  # hidden columns
    col_ok = cols < hidden
    offs_k = tl.arange(0, BLOCK_K)
    offs_s = tl.arange(0, BLOCK_K // 32)
    w_base = W2 + expert.to(tl.int64) * stride_we
    s_base = S2 + expert.to(tl.int64) * stride_se
    cols64 = cols.to(tl.int64)
    acc = tl.zeros([BLOCK_N, BLOCK_M], dtype=tl.float32)
    for k0 in range(0, inter, BLOCK_K):
        k = k0 + offs_k
        ks = k0 // 32 + offs_s
        h = tl.load(HQ + rows64[:, None] * stride_hq + k[None, :], mask=row_ok[:, None], other=0.0)
        hs = tl.load(
            HS + rows64[:, None] * stride_hs + ks[None, :], mask=row_ok[:, None], other=127
        )
        w = tl.load(w_base + cols64[:, None] * stride_wr + k[None, :], mask=col_ok[:, None])
        ws = tl.load(
            s_base + cols64[:, None] * stride_sr + ks[None, :], mask=col_ok[:, None], other=127
        )
        acc = tl.dot_scaled(w, ws, "e4m3", tl.trans(h), hs, "e4m3", acc=acc, fast_math=True)
    out = tl.trans(acc)  # [BLOCK_M, BLOCK_N]
    weight = tl.load(WEIGHTS + tl.where(row_ok, route, 0), mask=row_ok, other=0.0)
    token = tl.where(row_ok, route // top_k, 0).to(tl.int64)
    tl.atomic_add(
        OUT + token[:, None] * stride_out + cols[None, :],
        out * weight[:, None],
        mask=row_ok[:, None] & col_ok[None, :],
        sem="relaxed",
    )


def grouped_mxfp8_moe(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_s: torch.Tensor,
    w2: torch.Tensor,
    w2_s: torch.Tensor,
    local_expert_offset: int,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    """`x_q` `[T, H]` E4M3 and `x_s` `[T, H / 32]` uint8 exponents (the MXFP8 input) -> fp32
    `[T, H]`, this rank's experts' weighted sum."""
    num_tokens, hidden = x_q.shape
    local, rows, _ = w13.shape
    inter = rows // 2
    if hidden % K_TILE or inter % K_TILE:
        # Neither GEMM masks a partial K tile.
        raise ValueError(
            f"grouped MXFP8 MoE needs hidden ({hidden}) and intermediate ({inter}) sizes that are "
            f"multiples of {K_TILE}"
        )
    top_k = topk_ids.shape[1]
    out = torch.zeros(num_tokens, hidden, dtype=torch.float32, device=x_q.device)
    if num_tokens == 0:
        return out
    route_of_row, expert_of_block, max_blocks = align_routes(topk_ids, local_expert_offset, local)
    h_q = torch.empty(max_blocks * BLOCK_M, inter, dtype=torch.float8_e4m3fn, device=x_q.device)
    h_s = torch.empty(max_blocks * BLOCK_M, inter // 32, dtype=torch.uint8, device=x_q.device)
    block_n, block_k = 128, K_TILE
    _gemm1_kernel[(max_blocks, triton.cdiv(inter, block_n))](
        x_q,
        x_s,
        w13,
        w13_s,
        route_of_row,
        expert_of_block,
        h_q,
        h_s,
        top_k,
        hidden,
        inter,
        x_q.stride(0),
        x_s.stride(0),
        w13.stride(0),
        w13.stride(1),
        w13_s.stride(0),
        w13_s.stride(1),
        h_q.stride(0),
        h_s.stride(0),
        float(gate_softcap),
        float(up_softcap),
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    _gemm2_kernel[(max_blocks, triton.cdiv(hidden, block_n))](
        h_q,
        h_s,
        w2,
        w2_s,
        route_of_row,
        expert_of_block,
        topk_weights.reshape(-1).contiguous(),
        out,
        top_k,
        hidden,
        inter,
        h_q.stride(0),
        h_s.stride(0),
        w2.stride(0),
        w2.stride(1),
        w2_s.stride(0),
        w2_s.stride(1),
        out.stride(0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out
