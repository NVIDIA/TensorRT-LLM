# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The drafter's later-key merge in one launch, laid out per shape as the compiled merge it reproduces.

A non-causal sliding-window drafter layer runs the trtllm-gen causal decode with its log-sum-exp, then adds for each
block query `j` the block keys `j < k <= j + window_right`. The merge this module reproduces is the unrolled
sigmoid form compiled by inductor in deterministic mode: a q.k reduction, the per-head softmax / sigmoid weight and
the per-element accumulation, in fp32. `_merge_kernel` evaluates the same expression graph in the same order, with
the q.k reduction laid out as one of the compiled reduction's launch configs (heads per program, warps, chunk). Its
summation order follows the chunk and the rows per warp, so the output bits depend on the layout.

`LAYOUT` is the layout of every shape this ModelCore runs: the blocks in `BLOCKS` (DSpark's block is its max_draft_len,
7 in every recipe), 64 query heads over 4 KV heads, head 128, 1 to 24 requests per rank. The compiled merge's own config
follows the shape and the compile mode (sm_103, torch 2.15, compiled per shape: `LAYOUT` at 1 to 2 requests, 1 to 3 at
block 7, and 16 heads per program, 4 warps, chunk 64 above); the configs evaluate the same expression and differ only in
the last bit of a few outputs per million.

`launch` takes the causal attention's statistics either as the base-2 log-sum-exp per row or as the decode's float2
(max, sum) softmax stats per row; from the stats it computes the log-sum-exp with the instructions of FlashInfer's
`ComputeLSEFromMDKernel` (`lg2.approx.ftz`, then `fma.rn.ftz` with the fp32 `log2(e)`), so both give the same
output. `merge_later_keys` is the drafter's `_dflash_merge_future_op`.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice
from torch._inductor.runtime.triton_helpers import math as tl_math

#: Query heads per KV head and head size of this ModelCore's drafter.
GROUP = 16
HEAD_DIM = 128
#: The blocks the merge takes, each tested bit for bit against the stock path: DSpark's (its max_draft_len, 7 in
#: every recipe) and 8, the block it took first.
BLOCKS = (7, 8)
#: The largest batch (requests per rank) the merge takes.
MAX_BATCH = 24
#: (heads per program, num_warps, reduction chunk) of the compiled q.k reduction.
LAYOUT: Tuple[int, int, int] = (8, 4, 128)


@triton.jit
def _later_logit(
    q_ptr,
    q_rows,
    k_ptr,
    key_offset,
    row_valid,
    j,
    k: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    R0: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
):
    # The masked selects keep each product rounded on its own (one chunk) or fused only into its own lane's running
    # sum (chunked), as the compiled reduction does.
    if R0 == HEAD_DIM:
        cols = tl.arange(0, HEAD_DIM)[None, :]
        q = tl.load(q_ptr + (cols + HEAD_DIM * q_rows), row_valid, other=0.0).to(tl.float32)
        key = tl.load(k_ptr + (key_offset + cols) + 0 * q_rows, row_valid, other=0.0).to(tl.float32)
        logit = tl.sum(tl.where(row_valid, q * key, 0), 1)
    else:
        acc = tl.full([HEADS, R0], 0, tl.float32)
        for r0 in tl.range(0, HEAD_DIM, R0):
            cols = r0 + tl.arange(0, R0)[None, :]
            col_valid = cols < HEAD_DIM
            q = tl.load(q_ptr + (cols + HEAD_DIM * q_rows), col_valid & row_valid, other=0.0).to(
                tl.float32
            )
            key = tl.load(
                k_ptr + (key_offset + cols) + 0 * q_rows, col_valid & row_valid, other=0.0
            ).to(tl.float32)
            acc = tl.where(col_valid & row_valid, acc + q * key, acc)
        logit = tl.sum(acc, 1)
    distance = k - j
    later = distance > 0
    if WINDOW_RIGHT >= 0:
        later = later & (distance <= WINDOW_RIGHT)
    scaled = logit * tl.full([1], SCALE, tl.float32)
    return tl.where(later == 0, tl.full([1], float("-inf"), tl.float32), scaled)


@triton.jit
def _lse_from_stats(md_max, md_sum):
    """FlashInfer's ComputeLSEFromMDKernel: log2(e) * max + lg2.approx.ftz(sum), contracted to one fma.rn.ftz."""
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 lg;
        lg2.approx.ftz.f32 lg, $2;
        fma.rn.ftz.f32 $0, $1, 0f3FB8AA3B, lg;
        }""",
        "=r,r,r",
        [md_max, md_sum],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _merge_kernel(
    out_ptr,
    lse_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    num_rows,
    v_stride_b,
    v_stride_t,
    v_stride_h,
    BLK: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEADS: tl.constexpr,
    R0: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW_RIGHT: tl.constexpr,
    USE_PDL: tl.constexpr,
    LSE_FROM_STATS: tl.constexpr,
):
    if USE_PDL:
        # Nothing is read or written before the predecessor grid (the attention, or its LSE) completes.
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    NUM_HEADS: tl.constexpr = NUM_KV_HEADS * GROUP
    HEAD_TILES: tl.constexpr = NUM_HEADS // HEADS
    pid = tl.program_id(0)
    token = pid // HEAD_TILES
    h0 = (pid % HEAD_TILES) * HEADS
    b = token // BLK
    j = token % BLK
    kvh = h0 // GROUP

    heads = token * NUM_HEADS + h0 + tl.arange(0, HEADS)
    q_rows = heads[:, None]
    row_valid = q_rows < num_rows
    key_base = (b * BLK * NUM_KV_HEADS + kvh) * HEAD_DIM
    key_stride: tl.constexpr = NUM_KV_HEADS * HEAD_DIM

    max_logit = _later_logit(
        q_ptr, q_rows, k_ptr, key_base, row_valid, j, 0, HEAD_DIM, R0, HEADS, SCALE, WINDOW_RIGHT
    )
    for k in tl.static_range(1, BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            R0,
            HEADS,
            SCALE,
            WINDOW_RIGHT,
        )
        max_logit = tl.maximum(max_logit, logit, tl.PropagateNan.ALL)
    finite = (max_logit == max_logit) & (
        tl_math.abs(max_logit) != tl.full([1], float("inf"), tl.float32)
    )
    zero = tl.full([1], 0.0, tl.float32)
    one = tl.full([1], 1.0, tl.float32)
    max_logit = tl.where(finite, max_logit, zero)

    first = _later_logit(
        q_ptr, q_rows, k_ptr, key_base, row_valid, j, 0, HEAD_DIM, R0, HEADS, SCALE, WINDOW_RIGHT
    )
    sum_exp = libdevice.exp(first - max_logit)
    for k in tl.static_range(1, BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            R0,
            HEADS,
            SCALE,
            WINDOW_RIGHT,
        )
        sum_exp = sum_exp + libdevice.exp(logit - max_logit)
    has_later = sum_exp > zero
    sum_safe = tl.where(has_later, sum_exp, one)
    row_ok = heads < num_rows
    if LSE_FROM_STATS:
        lse = _lse_from_stats(
            tl.load(lse_ptr + 2 * heads, row_ok), tl.load(lse_ptr + 2 * heads + 1, row_ok)
        )
    else:
        lse = tl.load(lse_ptr + heads, row_ok)
    sig_arg = (max_logit + tl_math.log(sum_safe)) - lse * tl.full(
        [1], 0.6931471805599453, tl.float32
    )
    weight = tl.where(has_later, tl.sigmoid(sig_arg), zero)
    prob_scale = weight / sum_safe

    cols = tl.arange(0, HEAD_DIM)[None, :]
    out_ptrs = out_ptr + (cols + HEAD_DIM * q_rows)
    value_base = v_ptr + (cols + b * v_stride_b + kvh * v_stride_h)
    merged = tl.load(out_ptrs).to(tl.float32) * (one - weight)[:, None]
    for k in tl.static_range(BLK):
        logit = _later_logit(
            q_ptr,
            q_rows,
            k_ptr,
            key_base + k * key_stride,
            row_valid,
            j,
            k,
            HEAD_DIM,
            R0,
            HEADS,
            SCALE,
            WINDOW_RIGHT,
        )
        coef = prob_scale * libdevice.exp(logit - max_logit)
        merged = merged + coef[:, None] * tl.load(value_base + k * v_stride_t).to(tl.float32)
    tl.store(out_ptrs, merged)


def takes(out, query, block_key, block_value) -> bool:
    """Whether the merge takes these operands: bf16 contiguous `query` [B, blk, 16 * Hkv, 128] and `block_key`
    [B, blk, Hkv, 128], `block_value` of that shape with unit inner stride, contiguous bf16 `out`
    [B * blk, 16 * Hkv, 128], blk in `BLOCKS` and B 1 to `MAX_BATCH`. Shapes, dtypes and layouts only."""
    if query.dim() != 4 or block_key.dim() != 4 or block_value.dim() != 4:
        return False
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    return (
        blk in BLOCKS
        and 1 <= B <= MAX_BATCH
        and num_kv_heads > 0
        and num_heads == GROUP * num_kv_heads
        and head_dim == HEAD_DIM
        and query.dtype == torch.bfloat16
        and block_key.dtype == torch.bfloat16
        and block_value.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and tuple(block_key.shape) == (B, blk, num_kv_heads, head_dim)
        and tuple(block_value.shape) == (B, blk, num_kv_heads, head_dim)
        and tuple(out.shape) == (B * blk, num_heads, head_dim)
        and query.is_contiguous()
        and block_key.is_contiguous()
        and out.is_contiguous()
        and block_value.stride(3) == 1
    )


def launch(
    out,
    stats,
    query,
    block_key,
    block_value,
    scale: float,
    window_right: int,
    *,
    pdl: bool,
    from_stats: bool,
) -> None:
    """The merge, in place in `out`, for operands `takes` accepts. `stats`: float32, the base-2 log-sum-exp
    [B * blk * Hq], or with `from_stats` the decode's float2 (max, sum) softmax stats of those rows. `pdl`: launch
    with programmatic dependent launch (the same arithmetic)."""
    B, blk, num_heads, head_dim = query.shape
    num_kv_heads = block_key.shape[2]
    heads, num_warps, r0 = LAYOUT
    _merge_kernel[(B * blk * (num_heads // heads),)](
        out,
        stats,
        query,
        block_key,
        block_value,
        B * blk * num_heads,
        block_value.stride(0),
        block_value.stride(1),
        block_value.stride(2),
        BLK=blk,
        NUM_KV_HEADS=num_kv_heads,
        GROUP=GROUP,
        HEAD_DIM=head_dim,
        HEADS=heads,
        R0=r0,
        SCALE=float(scale),
        WINDOW_RIGHT=int(window_right),
        USE_PDL=bool(pdl),
        LSE_FROM_STATS=bool(from_stats),
        num_warps=num_warps,
        num_stages=1,
        launch_pdl=bool(pdl),
    )


def merge_later_keys(
    out: torch.Tensor,
    lse_log2: torch.Tensor,
    query: torch.Tensor,
    block_key: torch.Tensor,
    block_value: torch.Tensor,
    scale: float,
    window_right: int,
    *,
    pdl_max_requests: int,
) -> bool:
    """The drafter's `_dflash_merge_future_op`: adds each block query's later keys to its causal attention `out`
    [B * blk, Hq, D] in place, given the base-2 log-sum-exp `lse_log2` [B * blk, Hq], with PDL when the block has
    at most `pdl_max_requests` requests. FP8 E4M3 block keys / values (an FP8 draft pool's) are widened to bf16
    first, which is exact. False (nothing written) for operands it does not take."""
    if block_key.dtype == torch.float8_e4m3fn and block_value.dtype == torch.float8_e4m3fn:
        block_key = block_key.to(torch.bfloat16)
        block_value = block_value.to(torch.bfloat16)
    if not (
        takes(out, query, block_key, block_value)
        and lse_log2.dtype == torch.float32
        and lse_log2.numel() == out.shape[0] * out.shape[1]
        and lse_log2.is_contiguous()
    ):
        return False
    launch(
        out,
        lse_log2,
        query,
        block_key,
        block_value,
        scale,
        window_right,
        pdl=0 < query.shape[0] <= pdl_max_requests,
        from_stats=False,
    )
    return True
