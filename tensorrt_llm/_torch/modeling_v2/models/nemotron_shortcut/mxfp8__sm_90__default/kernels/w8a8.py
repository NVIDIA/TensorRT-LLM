# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the Hopper (SM90) W8A8 recipe: rowwise E4M3 projections and 128x128 experts.

A rowwise projection of a few rows reads each weight byte once, so the HBM bandwidth of the
launch sets its time. At a narrow N, one program per 64 weight rows leaves most SMs idle, so the
small-M kernel can split K. A second kernel adds the FP32 partial sums of the splits in split
order. The op picks each launch from the shape and the SM count alone.

The routed experts run three kernels. ``_moe_up_kernel`` is FC1 with the activation and the
1 x 128 quantization of FC2's input. For a few dozen pairs, it also aligns the pairs and
quantizes the tokens. ``_grouped_block128_kernel`` is FC2, the FP8-activation kernel of
``tensorrt_llm/_torch/moe/fused_moe/fused_moe_triton_fp8_block_scale.py`` with a sentinel bin.
A block of the sentinel bin (an expert outside this rank's slots) returns without reading
weights. ``_moe_topk_sum_kernel`` adds each token's expert outputs in slot order. No kernel uses
atomics, so a result depends only on the operands and the launch configuration.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

#: Rows of one routed-expert block; the alignment helpers pad every expert to it.
EXPERT_BLOCK_M = 16
#: Side of a weight scale block and length of an activation scale group.
SCALE_BLOCK = 128
#: Smallest group amax of the quantization of FC2's input in ``_relu2_weight_quantize``.
ACT_AMAX_FLOOR = 1e-10
_FP8_MAX = 448.0
#: Weight rows of one small-M program: the 64-row side of the swapped WGMMA.
SMALL_M_BLOCK_N = 64
#: Smallest K step of the small-M kernel, the interval of its FP32 promotion.
SMALL_M_MIN_BLOCK_K = 128
# The default W8A16 recipe imports this module too. The floor below names its dtype and device,
# so torch's defaults at import time (FP16, BF16, the meta device) do not change it.
#: Smallest per-token scale of ``vectorized_per_token_fp8_quant``, FP32 1 / (448 * 512); the
#: op's reference repeats it.
TOKEN_SCALE_FLOOR = (
    torch.ones((), dtype=torch.float32, device="cpu")
    / torch.full((), _FP8_MAX * 512.0, dtype=torch.float32, device="cpu")
).item()


def small_m_block_rows(rows: int) -> int:
    """Activation rows of one small-M program, the narrow side of the swapped WGMMA."""
    return 16 if rows <= 16 else (32 if rows <= 32 else 64)


@triton.jit
def _rowwise_small_m_kernel(
    qx_ptr,
    stride_xm,
    sx_ptr,
    w_ptr,
    stride_wn,
    sw_ptr,
    out_ptr,
    stride_om,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr = False,
):
    """out[M, N] = (qx[M, K] @ w[N, K].T) * sx[M] * sw[N], with operands swapped for WGMMA.

    The 64-row weight tile is the wide WGMMA operand, so even M = 1 issues full-width
    tensor-core instructions. K must be a multiple of BK. By default, Triton on SM90 accumulates
    FP8 dots in the reduced precision of the tensor cores, which drifts like
    ``use_fast_accum=True`` at the model's K. The kernel promotes the partial sums to FP32 every
    128 elements, as accurate as torch._scaled_mm without fast accumulation.

    With SPLIT, program (n, m, s) of S along axis 2 sums K blocks [s*B//S, (s+1)*B//S) of the
    B = K / BK blocks. It stores the unscaled FP32 sum in slice s of a contiguous [S, M, N]
    ``out``. ``_rowwise_split_k_reduce_kernel`` then adds the S sums in order and applies the
    scales.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mask_n = offs_n < N
    mask_m = offs_m < M
    if SPLIT:
        split = tl.program_id(2)
        num_splits = tl.num_programs(2)
        k_blocks = K // BK
        k_start = split * k_blocks // num_splits * BK
        k_end = (split + 1) * k_blocks // num_splits * BK
    else:
        k_start = 0
        k_end = K

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for k in range(k_start, k_end, BK):
        offs_k = k + tl.arange(0, BK)
        w = tl.load(
            w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        qx = tl.load(
            qx_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc = tl.dot(w, tl.trans(qx), acc, max_num_imprecise_acc=128)

    if SPLIT:
        tl.store(
            out_ptr
            + split.to(tl.int64) * M * stride_om
            + offs_m[:, None].to(tl.int64) * stride_om
            + offs_n[None, :],
            tl.trans(acc),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        sx = tl.load(sx_ptr + offs_m, mask=mask_m, other=0.0)
        sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
        out = tl.trans(acc * (sw[:, None] * sx[None, :])).to(tl.bfloat16)
        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :],
            out,
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _rowwise_split_k_reduce_kernel(
    part_ptr,
    stride_ps,
    stride_pm,
    sx_ptr,
    sw_ptr,
    out_ptr,
    stride_om,
    N,
    num_splits,
    BLOCK_N: tl.constexpr,
):
    """out[m, n] = (part[0, m, n] + part[1, m, n] + ... + part[S - 1, m, n]) * sw[n] * sx[m].

    The sums run in split order, one FP32 rounding per split. The scale product is the one that
    the unsplit kernel applies. So a launch configuration always gives the same bits.
    """
    pid_n = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    ptrs = part_ptr + row * stride_pm + offs_n
    acc = tl.load(ptrs, mask=mask_n, other=0.0)
    for split in range(1, num_splits):
        acc += tl.load(ptrs + split * stride_ps, mask=mask_n, other=0.0)
    sw = tl.load(sw_ptr + offs_n, mask=mask_n, other=0.0)
    sx = tl.load(sx_ptr + row)
    tl.store(out_ptr + row * stride_om + offs_n, (acc * (sw * sx)).to(tl.bfloat16), mask=mask_n)


def split_k_block(k: int, num_splits: int) -> int:
    """K step of a split launch: 256 while every split keeps two such steps, else 128."""
    return 256 if k % 256 == 0 and k // 256 >= 2 * num_splits else SMALL_M_MIN_BLOCK_K


def rowwise_split_partials(
    q_x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    num_splits: int,
) -> torch.Tensor:
    """The FP32 partial sums of a split launch of the small-M kernel, before the reduction.

    Same arguments as ``rowwise_small_m``, with ``num_splits`` at least 2.

    Returns:
        [num_splits, M, out_features] FP32: split s holds the unscaled sum over its slice of K.
    """
    rows, k = q_x.shape
    bm = small_m_block_rows(rows)
    grid = (triton.cdiv(out_features, SMALL_M_BLOCK_N), triton.cdiv(rows, bm), num_splits)
    bk = split_k_block(k, num_splits)
    # Every element of the workspace is written by one split before the reduction reads it.
    part = torch.empty((num_splits, rows, out_features), dtype=torch.float32, device=q_x.device)
    _rowwise_small_m_kernel[grid](
        q_x,
        q_x.stride(0),
        x_scales,
        weight,
        weight.stride(0),
        row_scales,
        part,
        part.stride(1),
        rows,
        out_features,
        k,
        BM=bm,
        BN=SMALL_M_BLOCK_N,
        BK=bk,
        SPLIT=True,
        num_warps=4,
        num_stages=3 if bk == 256 else 4,
    )
    return part


def rowwise_small_m(
    q_x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    row_scales: torch.Tensor,
    out_features: int,
    num_splits: int = 1,
) -> torch.Tensor:
    """Launch the small-M rowwise GEMM, over ``num_splits`` slices of K.

    Args:
        q_x: [M, K] E4M3 activations, contiguous, K a multiple of 128.
        x_scales: [M] FP32 per-token dequantization scales.
        weight: [N_pad, K] E4M3 weights.
        row_scales: [N_pad] FP32 per-row dequantization scales.
        out_features: Columns to write, at most N_pad.
        num_splits: Slices of K, at most K // 128. Above 1 the slices write FP32 partial
            sums to a [num_splits, M, out_features] workspace that a second kernel adds.

    Returns:
        [M, out_features] BF16.
    """
    rows, k = q_x.shape
    out = torch.empty((rows, out_features), dtype=torch.bfloat16, device=q_x.device)
    bm = small_m_block_rows(rows)
    bn = SMALL_M_BLOCK_N
    grid = (triton.cdiv(out_features, bn), triton.cdiv(rows, bm))
    if num_splits == 1:
        bk = 256 if k % 256 == 0 else 128
        _rowwise_small_m_kernel[grid](
            q_x,
            q_x.stride(0),
            x_scales,
            weight,
            weight.stride(0),
            row_scales,
            out,
            out.stride(0),
            rows,
            out_features,
            k,
            BM=bm,
            BN=bn,
            BK=bk,
            SPLIT=False,
            num_warps=4,
            num_stages=3,
        )
        return out
    part = rowwise_split_partials(q_x, x_scales, weight, row_scales, out_features, num_splits)
    reduce_n = 512
    _rowwise_split_k_reduce_kernel[(triton.cdiv(out_features, reduce_n), rows)](
        part,
        part.stride(0),
        part.stride(1),
        x_scales,
        row_scales,
        out,
        out.stride(0),
        out_features,
        num_splits,
        BLOCK_N=reduce_n,
        num_warps=4,
    )
    return out


# ``num_valid_tokens`` changes with the batch and only bounds a mask; specializing on it
# would compile another kernel for new batch sizes during serving.
@triton.jit(do_not_specialize=["num_valid_tokens"])
def _grouped_block128_kernel(
    a_ptr,
    a_scale_ptr,
    b_ptr,
    b_scale_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N,
    K,
    num_valid_tokens,
    num_local_experts,
    stride_am,
    stride_ak,
    stride_asm,
    stride_ask,
    stride_be,
    stride_bn,
    stride_bk,
    stride_bse,
    stride_bsn,
    stride_bsk,
    stride_cm,
    stride_cn,
    GROUP: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    top_k: tl.constexpr,
):
    """C[r, n] = sum_k A_fp8[r // top_k, k] B_fp8[e, n, k] * A_scale * B_scale for sorted rows r.

    A carries one scale per 1 x GROUP slice, B one per GROUP x GROUP block. Programs whose
    block belongs to an expert id outside ``[0, num_local_experts)`` return at once.
    """
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m * BLOCK_SIZE_M >= tl.load(num_tokens_post_padded_ptr):
        return
    off_expert = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_expert < 0 or off_expert >= num_local_experts:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, GROUP)
    a_row = offs_token // top_k
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = (
        b_ptr + off_expert * stride_be + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
    )
    a_scale_ptrs = a_scale_ptr + a_row * stride_asm
    b_scale_ptrs = b_scale_ptr + off_expert * stride_bse + (offs_bn // GROUP) * stride_bsn

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, GROUP)):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        a_scale = tl.load(a_scale_ptrs + k * stride_ask, mask=token_mask, other=0.0)
        b_scale = tl.load(b_scale_ptrs + k * stride_bsk)
        accumulator += tl.dot(a, b) * (a_scale[:, None] * b_scale[None, :])
        a_ptrs += GROUP * stride_ak
        b_ptrs += GROUP * stride_bk

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, accumulator.to(tl.bfloat16), mask=c_mask)


#: Warps and pipeline stages of the fused path of ``_moe_up_kernel``, where it aligns the pairs
#: and quantizes the tokens. Four warps keep more loads in flight than eight. The warps split the
#: tile's rows and columns, not K, so every element adds its K steps in the same order. The
#: aligned path also runs four warps and three stages.
MOE_UP_FUSED_WARPS = 4
MOE_UP_FUSED_STAGES = 3
#: Pairs that one step of the in-kernel alignment compares.
_ALIGN_SCAN = 128
#: Output columns of one program of the top-k sum.
_TOPK_SUM_BLOCK = 512


def grouped_block128_gemm(
    a: torch.Tensor,
    a_scales: torch.Tensor,
    b: torch.Tensor,
    b_scales: torch.Tensor,
    c: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    block_expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_m_blocks: int,
    top_k: int,
) -> None:
    """Launch the grouped GEMM over at most ``num_m_blocks`` expert blocks.

    Args:
        a: [R, K] E4M3 activations; sorted row r reads row r // top_k.
        a_scales: [R, K // 128] FP32.
        b: [E, N, K] E4M3 expert weights.
        b_scales: [E, N // 128, K // 128] FP32.
        c: [R * top_k, N] BF16 output; rows of blocks outside the E experts stay unwritten.
        sorted_token_ids: [at least num_m_blocks * EXPERT_BLOCK_M] INT32 rows sorted by expert,
            padded per expert to EXPERT_BLOCK_M.
        block_expert_ids: [at least num_m_blocks] INT32 expert id of each block; ids >= E mark
            the sentinel bin.
        num_tokens_post_padded: [1] INT32 count of sorted rows in use.
        num_m_blocks: Host upper bound on the blocks in use.
        top_k: Rows of ``c`` per row of ``a``.
    """
    num_experts, n, k = b.shape
    # With few expert blocks and a long K, narrower N tiles spread the weight panels over
    # more programs.
    if k >= 2048 and num_m_blocks <= 32:
        block_n, num_warps, num_stages = 64, 4, 4
    else:
        block_n, num_warps, num_stages = 128, 4, 3
    _grouped_block128_kernel[(num_m_blocks * triton.cdiv(n, block_n),)](
        a,
        a_scales,
        b,
        b_scales,
        c,
        sorted_token_ids,
        block_expert_ids,
        num_tokens_post_padded,
        n,
        k,
        c.shape[0],
        num_experts,
        a.stride(0),
        a.stride(1),
        a_scales.stride(0),
        a_scales.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b_scales.stride(0),
        b_scales.stride(1),
        b_scales.stride(2),
        c.stride(0),
        c.stride(1),
        GROUP=SCALE_BLOCK,
        BLOCK_SIZE_M=EXPERT_BLOCK_M,
        BLOCK_SIZE_N=block_n,
        top_k=top_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )


@triton.jit
def _relu2_weight_quantize(h, weight, clamp, FP8_MAX: tl.constexpr, AMAX_FLOOR: tl.constexpr):
    """E4M3 values and scale of ``clamped_relu2(h) * weight`` in each row of a 1 x 128 slice.

    ``h`` holds BF16 values in FP32, one row per (token, expert) pair. ``weight`` holds the
    routing weights of the pairs. The roundings follow the BF16 ``clamped_relu2`` of the family.
    The tanh limit and its square each round to BF16. The weighted product rounds to BF16 before
    the quantization. A row with weight 0 quantizes to zeros with scale 1, whatever h holds.
    """
    limited = (clamp * libdevice.tanh(h / clamp)).to(tl.bfloat16).to(tl.float32)
    positive = tl.maximum(limited, 0.0)
    square = (positive * positive).to(tl.bfloat16).to(tl.float32)
    unweighted = weight == 0.0
    y = (square * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    y = tl.where(unweighted[:, None], 0.0, y)
    quant_scale = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(y), axis=1), AMAX_FLOOR))
    q = (y * quant_scale[:, None]).to(tl.float8e4nv)
    return q, tl.where(unweighted, 1.0, tl.math.div_rn(1.0, quant_scale))


# The pair count changes with the batch and only bounds loops and masks.
@triton.jit(do_not_specialize=["num_pairs"])
def _moe_up_kernel(
    x_ptr,
    x_scale_ptr,
    ids_ptr,
    weights_ptr,
    sorted_ids_ptr,
    block_experts_ptr,
    used_rows_ptr,
    w_ptr,
    w_scale_ptr,
    q_ptr,
    q_scale_ptr,
    num_pairs,
    expert_base,
    num_local_experts,
    N,
    K,
    clamp,
    stride_xm,
    stride_xsm,
    stride_xsk,
    stride_we,
    stride_wn,
    stride_wk,
    stride_wse,
    stride_wsn,
    stride_wsk,
    stride_qm,
    stride_qsm,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP: tl.constexpr,
    FUSED: tl.constexpr,
    SCAN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    X_AMAX_FLOOR: tl.constexpr,
    ACT_FLOOR: tl.constexpr,
):
    """FC1 of the routed experts, with the activation and the 1 x 128 quantization of FC2's input.

    Program (m, n) takes block m of BLOCK_M (token, expert) pairs of one local expert e and the
    n-th 128-wide slice of the intermediate dimension. For each pair r of the block, it computes
        h[r, n] = BF16(sum_k A_fp8[r // TOP_K, k] W_fp8[e, n, k] * A_scale * W_scale).
    The FP32 sum adds the FP32 product of each 1 x 128 step of K, as the grouped GEMM does. The
    kernel stores the E4M3 values and scale of ``clamped_relu2(h) * weights[r]`` in row r of q
    and q_scale. Rows of remote pairs stay unwritten.

    Without FUSED, the blocks come from an alignment of the pairs. The alignment gives pair ids
    sorted by expert and padded with ``num_pairs``, the expert of each block and the rows in use.
    A and its scales come from ``fp8_quantize_1x128``. Blocks of an expert outside
    ``[0, num_local_experts)`` return at once.

    With FUSED, the kernel aligns the pairs and quantizes each 1 x 128 slice of the BF16 tokens
    as ``fp8_quantize_1x128`` does. Program (m, n) then takes pair m. The pair leads a block if
    it is local and the number of earlier pairs of its expert is a multiple of BLOCK_M. The block
    holds the pair and the next pairs of that expert, in pair order. Programs (m, 0) store the
    block table that FC2 reads: the expert of block m and the pair ids of the block. When pair m
    leads no block, its expert is the sentinel ``num_local_experts``.
    """
    pid = tl.program_id(0)
    num_pid_n = N // GROUP
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    slots = tl.arange(0, BLOCK_M)
    if FUSED:
        expert = tl.load(ids_ptr + pid_m).to(tl.int32) - expert_base
        # Pairs before this one that go to the same expert.
        rank = pid_m * 0
        for start in range(0, pid_m, SCAN):
            offs = start + tl.arange(0, SCAN)
            other = tl.load(ids_ptr + offs, mask=offs < pid_m, other=0).to(tl.int32)
            rank += tl.sum(((other - expert_base == expert) & (offs < pid_m)).to(tl.int32), axis=0)
        lead = (expert >= 0) & (expert < num_local_experts) & (rank % BLOCK_M == 0)
        members = tl.zeros((BLOCK_M,), dtype=tl.int32) + num_pairs
        if lead:
            # The block holds the pairs of this expert whose rank is in [rank, rank + BLOCK_M).
            seen = rank
            for start in range(pid_m, num_pairs, SCAN):
                offs = start + tl.arange(0, SCAN)
                valid = offs < num_pairs
                other = tl.load(ids_ptr + offs, mask=valid, other=0).to(tl.int32)
                same = (other - expert_base == expert) & valid
                slot = seen + tl.cumsum(same.to(tl.int32), axis=0) - 1 - rank
                hit = same[None, :] & (slot[None, :] == slots[:, None])
                found = tl.max(hit.to(tl.int32), axis=1) > 0
                members = tl.where(found, tl.sum(tl.where(hit, offs[None, :], 0), axis=1), members)
                seen += tl.sum(same.to(tl.int32), axis=0)
        if pid_n == 0:
            tl.store(block_experts_ptr + pid_m, tl.where(lead, expert, num_local_experts))
            tl.store(sorted_ids_ptr + pid_m * BLOCK_M + slots, members)
            if pid_m == 0:
                tl.store(used_rows_ptr, num_pairs * BLOCK_M)
        if (expert < 0) | (expert >= num_local_experts) | (rank % BLOCK_M != 0):
            return
    else:
        if pid_m * BLOCK_M >= tl.load(used_rows_ptr):
            return
        expert = tl.load(block_experts_ptr + pid_m).to(tl.int32)
        if (expert < 0) | (expert >= num_local_experts):
            return
        members = tl.load(sorted_ids_ptr + pid_m * BLOCK_M + slots)

    token_mask = members < num_pairs
    pairs = members.to(tl.int64)
    rows = pairs // TOP_K
    offs_k = tl.arange(0, GROUP)
    offs_n = pid_n * GROUP + tl.arange(0, GROUP)
    e64 = expert.to(tl.int64)
    x_ptrs = x_ptr + rows[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + e64 * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
    w_scale_ptrs = w_scale_ptr + e64 * stride_wse + pid_n * stride_wsn
    acc = tl.zeros((BLOCK_M, GROUP), dtype=tl.float32)
    for k in range(0, K // GROUP):
        if FUSED:
            wide = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0).to(tl.float32)
            factor = tl.math.div_rn(FP8_MAX, tl.maximum(tl.max(tl.abs(wide), axis=1), X_AMAX_FLOOR))
            a = (wide * factor[:, None]).to(tl.float8e4nv)
            a_scale = tl.math.div_rn(1.0, factor)
        else:
            a = tl.load(x_ptrs, mask=token_mask[:, None], other=0.0)
            a_scale = tl.load(
                x_scale_ptr + rows * stride_xsm + k * stride_xsk, mask=token_mask, other=0.0
            )
        b = tl.load(w_ptrs)
        b_scale = tl.load(w_scale_ptrs + k * stride_wsk)
        acc += tl.dot(a, b) * (a_scale[:, None] * b_scale)
        x_ptrs += GROUP
        w_ptrs += GROUP * stride_wk

    hidden = acc.to(tl.bfloat16).to(tl.float32)
    weight = tl.load(weights_ptr + pairs, mask=token_mask, other=0.0).to(tl.float32)
    q, scale = _relu2_weight_quantize(hidden, weight, clamp, FP8_MAX, ACT_FLOOR)
    tl.store(q_ptr + pairs[:, None] * stride_qm + offs_n[None, :], q, mask=token_mask[:, None])
    tl.store(q_scale_ptr + pairs * stride_qsm + pid_n, scale, mask=token_mask)


def _launch_moe_up(
    x: torch.Tensor,
    x_scales: torch.Tensor | None,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_experts: torch.Tensor,
    used_rows: torch.Tensor,
    q: torch.Tensor,
    q_scales: torch.Tensor,
    num_m_blocks: int,
    expert_base: int,
    top_k: int,
    clamp: float,
    x_amax_floor: float,
) -> None:
    num_local, n, k = up_weight.shape
    num_pairs = weights.numel()
    fused = x_scales is None
    _moe_up_kernel[(num_m_blocks * (n // SCALE_BLOCK),)](
        x,
        q_scales if fused else x_scales,
        expert_ids,
        weights,
        sorted_ids,
        block_experts,
        used_rows,
        up_weight,
        up_scales,
        q,
        q_scales,
        num_pairs,
        expert_base,
        num_local,
        n,
        k,
        float(clamp),
        x.stride(0),
        0 if fused else x_scales.stride(0),
        0 if fused else x_scales.stride(1),
        up_weight.stride(0),
        up_weight.stride(1),
        up_weight.stride(2),
        up_scales.stride(0),
        up_scales.stride(1),
        up_scales.stride(2),
        q.stride(0),
        q_scales.stride(0),
        TOP_K=top_k,
        BLOCK_M=EXPERT_BLOCK_M,
        GROUP=SCALE_BLOCK,
        FUSED=fused,
        SCAN=_ALIGN_SCAN,
        FP8_MAX=_FP8_MAX,
        X_AMAX_FLOOR=x_amax_floor,
        ACT_FLOOR=ACT_AMAX_FLOOR,
        num_warps=MOE_UP_FUSED_WARPS if fused else 4,
        num_stages=MOE_UP_FUSED_STAGES if fused else 3,
    )


def moe_up_fused(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    expert_base: int,
    clamp: float,
    x_amax_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """FC1 of the routed experts that aligns the pairs and quantizes the tokens in the kernel.

    Every program compares its pair with the pairs before it, so the launch suits a few
    dozen pairs; see ``_moe_up_kernel``.

    Args:
        x: [T, K] BF16 tokens.
        expert_ids: [T, top_k] slot ids; slots outside [expert_base, expert_base + E) are remote.
        weights: [T, top_k] routing weights.
        up_weight: [E, N, K] E4M3 FC1 weights, N and K multiples of 128.
        up_scales: [E, N // 128, K // 128] FP32.
        expert_base: First slot of this rank.
        clamp: Limit of ``clamped_relu2``.
        x_amax_floor: Smallest 1 x 128 amax of x, the floor of ``fp8_quantize_1x128``.

    Returns:
        Five tensors for the P = T * top_k pairs. The first two are FC2's input: [P, N] E4M3
        values and [P, N // 128] FP32 scales, with rows of remote pairs unwritten. The block
        table of FC2 follows. It holds the [P * EXPERT_BLOCK_M] INT32 pair ids of the blocks and
        the [P] INT32 expert of each block (E for no block). The last tensor is the [1] INT32
        count of block rows.
    """
    tokens, k = x.shape
    num_local, n, _ = up_weight.shape
    top_k = expert_ids.shape[1]
    pairs = tokens * top_k
    if x.stride(1) != 1:
        x = x.contiguous()
    device = x.device
    q = torch.empty((pairs, n), dtype=torch.float8_e4m3fn, device=device)
    q_scales = torch.empty((pairs, n // SCALE_BLOCK), dtype=torch.float32, device=device)
    sorted_ids = torch.empty((pairs * EXPERT_BLOCK_M,), dtype=torch.int32, device=device)
    block_experts = torch.empty((pairs,), dtype=torch.int32, device=device)
    used_rows = torch.empty((1,), dtype=torch.int32, device=device)
    _launch_moe_up(
        x,
        None,
        expert_ids.reshape(-1),
        weights.reshape(-1),
        up_weight,
        up_scales,
        sorted_ids,
        block_experts,
        used_rows,
        q,
        q_scales,
        pairs,
        expert_base,
        top_k,
        clamp,
        x_amax_floor,
    )
    return q, q_scales, sorted_ids, block_experts, used_rows


def moe_up_aligned(
    x_q: torch.Tensor,
    x_scales: torch.Tensor,
    weights: torch.Tensor,
    up_weight: torch.Tensor,
    up_scales: torch.Tensor,
    sorted_ids: torch.Tensor,
    block_experts: torch.Tensor,
    used_rows: torch.Tensor,
    num_m_blocks: int,
    top_k: int,
    clamp: float,
    q: torch.Tensor,
    q_scales: torch.Tensor,
) -> None:
    """FC1 of the routed experts over aligned blocks of E4M3 tokens; see ``_moe_up_kernel``.

    Args:
        x_q: [T, K] E4M3 tokens.
        x_scales: [T, K // 128] FP32 view of the 1 x 128 scales of ``x_q``.
        weights: [T, top_k] routing weights.
        up_weight: [E, N, K] E4M3 FC1 weights.
        up_scales: [E, N // 128, K // 128] FP32.
        sorted_ids: INT32 pair ids sorted by expert and padded per expert to EXPERT_BLOCK_M,
            as ``moe_align_block_size`` returns them.
        block_experts: INT32 expert of each block; experts >= E mark the sentinel bin.
        used_rows: [1] INT32 count of sorted rows in use.
        num_m_blocks: Host upper bound on the blocks in use.
        top_k: Pairs per token.
        clamp: Limit of ``clamped_relu2``.
        q: [T * top_k, N] E4M3 output; rows of pairs outside the local blocks stay unwritten.
        q_scales: [T * top_k, N // 128] FP32 output scales, unwritten in the same rows as ``q``.
    """
    _launch_moe_up(
        x_q,
        x_scales,
        block_experts,
        weights.reshape(-1),
        up_weight,
        up_scales,
        sorted_ids,
        block_experts,
        used_rows,
        q,
        q_scales,
        num_m_blocks,
        0,
        top_k,
        clamp,
        0.0,
    )


@triton.jit(do_not_specialize=["num_pairs"])
def _moe_local_bins_kernel(
    ids_ptr, bins_ptr, num_pairs, expert_base, num_local_experts, BLOCK: tl.constexpr
):
    """bins[p] = ids[p] - expert_base for a local slot, ``num_local_experts`` for a remote one."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_pairs
    local = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32) - expert_base
    remote = (local < 0) | (local >= num_local_experts)
    tl.store(bins_ptr + offs, tl.where(remote, num_local_experts, local), mask=mask)


def moe_local_bins(expert_ids: torch.Tensor, expert_base: int, num_local: int) -> torch.Tensor:
    """[P] INT32 local expert of each pair, with the sentinel ``num_local`` for remote pairs.

    Args:
        expert_ids: [T, top_k] slot ids of the P = T * top_k pairs.
        expert_base: First slot of this rank.
        num_local: Expert slots of this rank.
    """
    ids = expert_ids.reshape(-1)
    bins = torch.empty(ids.shape, dtype=torch.int32, device=ids.device)
    block = 1024
    if ids.numel():
        _moe_local_bins_kernel[(triton.cdiv(ids.numel(), block),)](
            ids, bins, ids.numel(), expert_base, num_local, BLOCK=block
        )
    return bins


@triton.jit
def _moe_topk_sum_kernel(
    rows_ptr,
    ids_ptr,
    out_ptr,
    expert_base,
    num_local_experts,
    width,
    stride_rm,
    stride_om,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """out[t] = rows[t * TOP_K] + rows[t * TOP_K + 1] + ... in FP32, over local slots only.

    The slots add in order, one FP32 rounding each, and a remote slot adds nothing. So the sum
    is the one of the op's reference and needs no zeroed output.
    """
    token = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < width
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for slot in tl.static_range(TOP_K):
        pair = token * TOP_K + slot
        local = tl.load(ids_ptr + pair).to(tl.int32) - expert_base
        keep = (local >= 0) & (local < num_local_experts)
        row = tl.load(rows_ptr + pair * stride_rm + offs, mask=mask & keep, other=0.0)
        acc += row.to(tl.float32)
    tl.store(out_ptr + token * stride_om + offs, acc, mask=mask)


def moe_topk_sum(
    rows: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_base: int,
    num_local: int,
    out: torch.Tensor,
) -> None:
    """Write out[T, W] FP32 = the sum over each token's local slots of its [T * top_k, W] BF16 rows.

    Args:
        rows: [T * top_k, W] BF16 FC2 outputs, one per pair; rows of remote pairs are not read.
        expert_ids: [T, top_k] slot ids of the pairs.
        expert_base: First slot of this rank.
        num_local: Expert slots of this rank.
        out: [T, W] FP32 output; the kernel writes every element.
    """
    tokens, top_k = expert_ids.shape
    width = out.shape[1]
    _moe_topk_sum_kernel[(tokens, triton.cdiv(width, _TOPK_SUM_BLOCK))](
        rows,
        expert_ids.reshape(-1),
        out,
        expert_base,
        num_local,
        width,
        rows.stride(0),
        out.stride(0),
        TOP_K=top_k,
        BLOCK=_TOPK_SUM_BLOCK,
        num_warps=4,
    )
