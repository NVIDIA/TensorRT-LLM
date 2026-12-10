# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Vendored from vLLM (Apache-2.0):
# https://github.com/vllm-project/vllm/blob/6f91edf96d3f3272945809c04702380053bff4de/vllm/models/minimax_m3/common/ops/sparse_attn.py
"""Triton block-sparse GQA decode attention for MiniMax-M3.

Flash-decoding over the blocks the indexer selected: one CTA per (query token,
top-k chunk, KV head) accumulates a partial output plus its log-sum-exp, and a
second kernel merges the chunks by LSE weight. That beats running the
context-schedule FMHA kernel at decode, where a single query token leaves most
of a 128-row Q tile idle.

GB300/SM103 tuning targets GQA group 16, top-k 16 and four-token Eagle3
verification. Split-K, query pairing and launch tables require four KV heads;
the linear-softmax policy also covers one and two KV heads. Other hardware
and shapes retain the default policies, including supported SM100 NVFP4.

Vendored from the vLLM source linked in the file header (v0.26.1rc0-77-g6f91edf96).
Differences from upstream:

* K and V are separate HND paged views ([num_pages, num_kv_heads, page_size,
  head_dim]) with independent strides rather than one cache fused along the
  last dim, because that is how the M3 KV pool is laid out here.
* Only the scalar KV-scale mode is kept; M3 stores unscaled E4M3 K/V.
* A packed NVFP4 cache is read in place, dequantized in-register from its E2M1
  nibbles and E4M3 block scales.
* Partial-output and LSE scratch come from the persistent buffer arena so their
  addresses survive CUDA graph replay.
* A single top-k chunk writes the final output directly, avoiding scratch and
  the otherwise redundant LSE merge.
* The merge kernel zeroes rows whose chunks are all empty instead of letting
  them produce NaN, since CUDA-graph padding rows flow on into the rest of the
  network here.
* The producers do not specialize on the sequence-length and block-table
  pointers or the token count, so a mixed step's context-row offset compiles no
  new variant, and prewarm_sparse_attn_decode compiles every launch policy a
  request count can select ahead of serving.
"""

from __future__ import annotations

import functools
import os
import time
from typing import Any, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.kernel_builder import (
    BuildConfig,
    BuildStrategy,
    BuildTask,
    DynamicSpec,
    KernelBuilder,
    triton_cache_scope,
)
from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

from .msa_utils import check_decode_span_shape

# One sparse block is exactly one KV page.
SPARSE_BLOCK_SIZE = 128

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

_TL_DTYPES = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}

# Total CTAs the split-K partitioning aims for before it stops splitting.
_TARGET_GRID = 256

# NVFP4 quantizes in groups of 16 cache elements along head_dim, one E4M3 scale
# byte each; see the fp4_quantize call in msa_scatter.fused_write_layer_caches_nvfp4.
NVFP4_SF_VEC_SIZE = 16


def _pdl_enabled() -> bool:
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"


@triton.jit
def _e2m1x2_to_f16x2(packed):
    """Convert one packed E2M1 byte into its low/high FP16 values."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b8 src;
        .reg .b32 pair;
        mov.b32 {src, _, _, _}, $2;
        cvt.rn.f16x2.e2m1x2 pair, src;
        mov.b32 {$0, $1}, pair;
        }""",
        constraints="=h,=h,r",
        args=(packed,),
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dequant_nvfp4_rows(
    packed,  # [BLOCK_N, D // 2] uint8, two E2M1 nibbles per byte
    scale_bytes,  # [BLOCK_N, SCALE_COLS] uint8, one E4M3 scale per 16 elements
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
    SCALE_COLS: tl.constexpr,
    SF_VEC: tl.constexpr,
):
    """Dequantize one packed NVFP4 [BLOCK_N, D] tile to fp16.

    The caller gathers the block scales in whichever layout its role stores
    them, so this handles only the value math and the scale broadcast. The
    per-tensor scale is applied by the caller.
    """
    # Blackwell converts both E2M1 nibbles with one instruction. Joining the
    # low/high results along a new innermost axis and flattening it rebuilds
    # the original element order without scalar exponent/sign reconstruction.
    value_lo, value_hi = _e2m1x2_to_f16x2(packed)
    values = tl.reshape(tl.join(value_lo, value_hi), (BLOCK_N, D))

    scales = scale_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    scales = tl.reshape(
        tl.broadcast_to(scales[:, :, None], (BLOCK_N, SCALE_COLS, SF_VEC)), (BLOCK_N, D)
    )
    return values * scales


@triton.heuristics(
    {
        "BLOCK_SIZE_H": lambda args: max(16, triton.next_power_of_2(args["gqa_group_size"])),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
    }
)
# A mixed (context + generation) step passes seq_lens and block_table from its
# first generation row, past the context rows, and total_q is its generation
# token count. The kernel reads both tables one scalar at a time and uses
# total_q only to split the program id: none of them feeds a vectorized
# access, so specializing on their alignment, divisibility or == 1 gains
# nothing and would compile a new variant for each step composition.
@triton.jit(
    do_not_specialize=["decode_query_len", "total_q"],
    do_not_specialize_on_alignment=["block_table_ptr", "seq_lens"],
)
def _gqa_sparse_decode_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    k_ptr,  # paged K: [num_pages, num_kv_heads, page_size, head_dim (or /2 packed)]
    v_ptr,  # paged V: same layout as K
    kv_scale_ptr,  # scalar dequant scale, or a dummy when USE_SCALE is False
    k_sc_ptr,  # paged K block scales: [num_pages, num_kv_heads, page_size, D/16]
    v_sc_ptr,  # paged V block scales: same shape, 4x4 token-quad order
    k_gs_ptr,  # NVFP4 per-tensor K dequant scale, one fp32
    v_gs_ptr,  # NVFP4 per-tensor V dequant scale, one fp32
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # partial out, or final [total_q, num_heads, head_dim] when DIRECT_OUTPUT
    lse_ptr,  # partial lse (log2), unused when DIRECT_OUTPUT
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [num_reqs]
    total_q,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_k_blk,
    stride_k_h,
    stride_k_pos,
    stride_k_d,
    stride_v_blk,
    stride_v_h,
    stride_v_pos,
    stride_v_d,
    stride_ksc_blk,
    stride_ksc_h,
    stride_vsc_blk,
    stride_vsc_h,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    USE_SCALE: tl.constexpr,  # apply the scalar dequant scale to an fp8 cache
    WIDEN_Q: tl.constexpr,  # q arrives FP8 and is widened in-register
    COMPUTE_DTYPE: tl.constexpr,  # dtype q is widened to; drives the QK/PV math
    USE_PDL: tl.constexpr,
    KV_NVFP4: tl.constexpr,  # cache holds packed E2M1 plus E4M3 block scales
    USE_LINEAR_SOFTMAX: tl.constexpr,  # measured NVFP4 online-softmax recurrence
    SCALE_COLS: tl.constexpr,  # head_dim // NVFP4_SF_VEC_SIZE, NVFP4 only
    DIRECT_OUTPUT: tl.constexpr,  # one chunk needs neither FP32 scratch nor a merge
):
    sm_scale_log2e = sm_scale * 1.4426950409
    if KV_NVFP4:
        # Both per-tensor dequant scales factor out of the inner loop: QK is
        # linear in K, and V's scale commutes with the softmax weights. Reading
        # them from device memory keeps the launch free of a host sync, so
        # CUDA-graph capture stays unconstrained.
        sm_scale_log2e = sm_scale_log2e * tl.load(k_gs_ptr)
        v_global_scale = tl.load(v_gs_ptr)
    # Split-K over the topk dimension: pid(0) folds (query token, chunk).
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    pid_b = pid_bc % total_q
    pid_c = pid_bc // total_q
    req_id = pid_b // decode_query_len
    q_offset = pid_b - req_id * decode_query_len
    pid_h = pid_kh * gqa_group_size
    chunk_size_topk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
    chunk_start = pid_c * chunk_size_topk

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    seq_len = tl.load(seq_lens + req_id)
    query_pos = seq_len - decode_query_len + q_offset
    # Full-CG padding uses zero-length request rows. Clamp to an empty
    # attention range instead of letting padded rows produce negative lengths.
    kv_len = tl.maximum(query_pos + 1, 0)

    # Bound the walk by the token's own valid block count rather than a
    # sentinel: the selector emits ascending ids and only pads with -1 past
    # min(topk, cdiv(kv_len, blk)) entries, so those are never dereferenced.
    num_blocks = (kv_len + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    real_topk = tl.minimum(max_topk, num_blocks)
    chunk_end = tl.minimum(chunk_start + chunk_size_topk, real_topk)

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    off_h = tl.arange(0, BLOCK_SIZE_H)
    if KV_NVFP4:
        # Packed byte column and block-scale column. The NVFP4 path runs only at
        # head_dim == BLOCK_SIZE_D (128), so neither needs a tail mask.
        off_dp = tl.arange(0, BLOCK_SIZE_D // 2)
        off_s = tl.arange(0, SCALE_COLS)
    d_mask = off_d < head_dim
    h_mask = off_h < gqa_group_size
    hd_mask = h_mask[:, None] & d_mask[None, :]
    bt_row = block_table_ptr + req_id * stride_bt_b

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    if USE_LINEAR_SOFTMAX:
        # Keep the linear softmax denominator and reuse the producer's alpha.
        # This removes one exp2 plus one log2 from every visited KV page; only
        # the final LSE written for split-K merging still needs a logarithm.
        l_i = tl.zeros((BLOCK_SIZE_H,), dtype=tl.float32)
    else:
        lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    q = tl.load(
        q_ptr
        + pid_b * stride_qn
        + (pid_h + off_h[:, None]) * stride_qh
        + off_d[None, :] * stride_qd,
        mask=hd_mask,
        other=0.0,
    )
    # Widen before anything reads q.dtype: K, V and p are all cast to it below,
    # so leaving q narrow would silently run the whole attention in FP8 and
    # quantize the softmax probabilities. E4M3 -> BF16 is exact, so the result
    # matches a caller that widened q itself before the call.
    if WIDEN_Q:
        q = q.to(COMPUTE_DTYPE)
    kv_scale = tl.load(kv_scale_ptr) if USE_SCALE else 1.0

    cur_idx_ptr = t_ptr + pid_kh * stride_th + pid_b * stride_tn + chunk_start * stride_tk
    for _ in tl.range(chunk_start, chunk_end):
        blk = tl.load(cur_idx_ptr)
        cur_idx_ptr = cur_idx_ptr + stride_tk
        # int64 page offsets: a large cache overflows int32 well before the
        # per-page block offsets do.
        page = tl.load(bt_row + blk).to(tl.int64)
        pos_mask = blk * BLOCK_SIZE_K + off_n < kv_len
        if KV_NVFP4:
            # K block scales are token-major linear within the page-head region;
            # see _fused_nvfp4_paged_scatter_kernel in msa_scatter.
            k_deq = _dequant_nvfp4_rows(
                tl.load(
                    k_ptr
                    + page * stride_k_blk
                    + pid_kh * stride_k_h
                    + off_n[:, None] * stride_k_pos
                    + off_dp[None, :] * stride_k_d,
                    mask=pos_mask[:, None],
                    other=0,
                ),
                tl.load(
                    k_sc_ptr
                    + page * stride_ksc_blk
                    + pid_kh * stride_ksc_h
                    + off_n[:, None] * SCALE_COLS
                    + off_s[None, :],
                    mask=pos_mask[:, None],
                    other=0,
                ),
                BLOCK_N=BLOCK_SIZE_K,
                D=BLOCK_SIZE_D,
                SCALE_COLS=SCALE_COLS,
                SF_VEC=BLOCK_SIZE_D // SCALE_COLS,
            )
            k = tl.trans(k_deq).to(q.dtype)
        else:
            k = tl.load(
                k_ptr
                + page * stride_k_blk
                + pid_kh * stride_k_h
                + off_n[None, :] * stride_k_pos
                + off_d[:, None] * stride_k_d,
                mask=d_mask[:, None] & pos_mask[None, :],
                other=0.0,
            ).to(q.dtype)
            if USE_SCALE:
                k = (k * kv_scale).to(q.dtype)
        qk = tl.where(pos_mask[None, :], 0.0, float("-inf"))
        qk += tl.dot(q, k) * sm_scale_log2e
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        if USE_LINEAR_SOFTMAX:
            alpha = tl.exp2(m_i - m_ij)
            acc_o = acc_o * alpha[:, None]
        else:
            acc_o = acc_o * tl.exp2(m_i - m_ij)[:, None]
        if KV_NVFP4:
            # V block scales use vLLM's 4x4 token-quad order rather than K's
            # linear one: [token // 4, scale_col, token % 4].
            v = _dequant_nvfp4_rows(
                tl.load(
                    v_ptr
                    + page * stride_v_blk
                    + pid_kh * stride_v_h
                    + off_n[:, None] * stride_v_pos
                    + off_dp[None, :] * stride_v_d,
                    mask=pos_mask[:, None],
                    other=0,
                ),
                tl.load(
                    v_sc_ptr
                    + page * stride_vsc_blk
                    + pid_kh * stride_vsc_h
                    + (off_n[:, None] // 4) * (4 * SCALE_COLS)
                    + 4 * off_s[None, :]
                    + (off_n[:, None] % 4),
                    mask=pos_mask[:, None],
                    other=0,
                ),
                BLOCK_N=BLOCK_SIZE_K,
                D=BLOCK_SIZE_D,
                SCALE_COLS=SCALE_COLS,
                SF_VEC=BLOCK_SIZE_D // SCALE_COLS,
            ).to(q.dtype)
        else:
            v = tl.load(
                v_ptr
                + page * stride_v_blk
                + pid_kh * stride_v_h
                + off_n[:, None] * stride_v_pos
                + off_d[None, :] * stride_v_d,
                mask=pos_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(q.dtype)
            if USE_SCALE:
                v = (v * kv_scale).to(q.dtype)
        acc_o += tl.dot(p.to(v.dtype), v)
        if USE_LINEAR_SOFTMAX:
            l_i = l_i * alpha + l_ij
        else:
            lse_i = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
        m_i = m_ij

    # An empty chunk of an active row must store zero, or the merge hits 0 * NaN.
    if USE_LINEAR_SOFTMAX:
        scale = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))
    else:
        scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), 0.0)
        lse_out = lse_i
    if KV_NVFP4:
        # Applying V's scale per partial is exact: the merge is a weighted
        # average whose weights sum to one, so a constant survives it.
        scale = scale * v_global_scale
    acc_o = acc_o * scale[:, None]
    o_base = o_ptr + pid_c * stride_o_c + pid_b * stride_o_b + pid_h * stride_o_h
    tl.store(
        o_base + off_h[:, None] * stride_o_h + off_d[None, :] * stride_o_d,
        acc_o.to(o_ptr.dtype.element_ty),
        mask=hd_mask,
    )
    if not DIRECT_OUTPUT:
        lse_base = lse_ptr + pid_c * stride_l_c + pid_b * stride_l_b + pid_h * stride_l_h
        tl.store(lse_base + off_h * stride_l_h, lse_out, mask=h_mask)

    # After the stores, never before: this releases either the merge grid or,
    # for direct output, the next PDL-enabled consumer of the final tensor.
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.heuristics(
    {
        "BLOCK_SIZE_H": lambda args: max(
            16,
            triton.next_power_of_2(args["gqa_group_size"] * args["QUERY_GROUP_SIZE"]),
        ),
        "BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"]),
    }
)
# Not specialized on these, for the reason given at _gqa_sparse_decode_kernel.
@triton.jit(
    do_not_specialize=["decode_query_len", "total_q"],
    do_not_specialize_on_alignment=["block_table_ptr", "seq_lens"],
)
def _gqa_sparse_decode_pair_kernel(
    q_ptr,  # [total_q, num_heads, head_dim]
    k_ptr,  # paged K: [num_pages, num_kv_heads, page_size, head_dim (or /2 packed)]
    v_ptr,  # paged V: same layout as K
    kv_scale_ptr,  # scalar dequant scale, or a dummy when USE_SCALE is False
    k_sc_ptr,  # paged K block scales: [num_pages, num_kv_heads, page_size, D/16]
    v_sc_ptr,  # paged V block scales: same shape, 4x4 token-quad order
    k_gs_ptr,  # NVFP4 per-tensor K dequant scale, one fp32
    v_gs_ptr,  # NVFP4 per-tensor V dequant scale, one fp32
    t_ptr,  # topk_idx: [num_kv_heads, total_q, topk]
    o_ptr,  # partial out, or final [total_q, num_heads, head_dim] when DIRECT_OUTPUT
    lse_ptr,  # partial lse (log2), unused when DIRECT_OUTPUT
    block_table_ptr,  # [num_reqs, max_blocks]
    seq_lens,  # [num_reqs]
    total_q,
    gqa_group_size,
    head_dim,
    max_topk,
    sm_scale,
    decode_query_len,
    stride_qn,
    stride_qh,
    stride_qd,
    stride_k_blk,
    stride_k_h,
    stride_k_pos,
    stride_k_d,
    stride_v_blk,
    stride_v_h,
    stride_v_pos,
    stride_v_d,
    stride_ksc_blk,
    stride_ksc_h,
    stride_vsc_blk,
    stride_vsc_h,
    stride_th,
    stride_tn,
    stride_tk,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_bt_b,
    BLOCK_SIZE_K: tl.constexpr,  # == SPARSE_BLOCK_SIZE (128)
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_H: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    USE_SCALE: tl.constexpr,  # apply the scalar dequant scale to an fp8 cache
    WIDEN_Q: tl.constexpr,  # q arrives FP8 and is widened in-register
    COMPUTE_DTYPE: tl.constexpr,  # dtype q is widened to; drives the QK/PV math
    USE_PDL: tl.constexpr,
    KV_NVFP4: tl.constexpr,  # cache holds packed E2M1 plus E4M3 block scales
    USE_LINEAR_SOFTMAX: tl.constexpr,  # measured NVFP4 online-softmax recurrence
    QUERY_GROUP_SIZE: tl.constexpr,  # consecutive Eagle queries sharing one block set
    MAX_TOPK: tl.constexpr,
    SCALE_COLS: tl.constexpr,  # head_dim // NVFP4_SF_VEC_SIZE, NVFP4 only
    DIRECT_OUTPUT: tl.constexpr,  # one chunk needs neither FP32 scratch nor a merge
):
    sm_scale_log2e = sm_scale * 1.4426950409
    if KV_NVFP4:
        # Both per-tensor dequant scales factor out of the inner loop: QK is
        # linear in K, and V's scale commutes with the softmax weights. Reading
        # them from device memory keeps the launch free of a host sync, so
        # CUDA-graph capture stays unconstrained.
        sm_scale_log2e = sm_scale_log2e * tl.load(k_gs_ptr)
        v_global_scale = tl.load(v_gs_ptr)
    # Split-K over the topk dimension: pid(0) folds (query group, chunk).
    pid_bc, pid_kh = tl.program_id(0), tl.program_id(1)
    num_query_groups = total_q // QUERY_GROUP_SIZE
    pid_g = pid_bc % num_query_groups
    pid_c = pid_bc // num_query_groups
    groups_per_req = decode_query_len // QUERY_GROUP_SIZE
    req_id = pid_g // groups_per_req
    q_group_offset = (pid_g - req_id * groups_per_req) * QUERY_GROUP_SIZE
    pid_b = req_id * decode_query_len + q_group_offset
    pid_h = pid_kh * gqa_group_size
    chunk_size_topk = (max_topk + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
    chunk_start = pid_c * chunk_size_topk

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    seq_len = tl.load(seq_lens + req_id)
    # Query rows are flattened as [query-in-group, GQA head].
    off_h = tl.arange(0, BLOCK_SIZE_H)
    q_lane = off_h // gqa_group_size
    h_lane = off_h - q_lane * gqa_group_size
    h_mask = off_h < gqa_group_size * QUERY_GROUP_SIZE
    q_token = pid_b + q_lane
    query_pos = seq_len - decode_query_len + q_group_offset + q_lane
    # Full-CG padding uses zero-length request rows. Clamp to an empty
    # attention range instead of letting padded rows produce negative lengths.
    kv_len = tl.maximum(query_pos + 1, 0)
    kv_len_max = tl.max(tl.where(h_mask, kv_len, 0), axis=0)

    # Each query can have a different valid-block count at a page boundary.
    # The selector puts those valid entries first and pads only the tail.
    kv_len_0 = tl.maximum(seq_len - decode_query_len + q_group_offset + 1, 0)
    num_blocks_0 = (kv_len_0 + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
    real_topk_0 = tl.minimum(max_topk, num_blocks_0)
    chunk_end_0 = tl.minimum(chunk_start + chunk_size_topk, real_topk_0)
    if QUERY_GROUP_SIZE == 2:
        kv_len_1 = tl.maximum(seq_len - decode_query_len + q_group_offset + 2, 0)
        num_blocks_1 = (kv_len_1 + BLOCK_SIZE_K - 1) // BLOCK_SIZE_K
        real_topk_1 = tl.minimum(max_topk, num_blocks_1)
        chunk_end_1 = tl.minimum(chunk_start + chunk_size_topk, real_topk_1)

    off_n = tl.arange(0, BLOCK_SIZE_K)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    if KV_NVFP4:
        # Packed byte column and block-scale column. The NVFP4 path runs only at
        # head_dim == BLOCK_SIZE_D (128), so neither needs a tail mask.
        off_dp = tl.arange(0, BLOCK_SIZE_D // 2)
        off_s = tl.arange(0, SCALE_COLS)
    d_mask = off_d < head_dim
    hd_mask = h_mask[:, None] & d_mask[None, :]
    bt_row = block_table_ptr + req_id * stride_bt_b

    m_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    if USE_LINEAR_SOFTMAX:
        # Keep the linear softmax denominator and reuse the producer's alpha.
        # This removes one exp2 plus one log2 from every visited KV page; only
        # the final LSE written for split-K merging still needs a logarithm.
        l_i = tl.zeros((BLOCK_SIZE_H,), dtype=tl.float32)
    else:
        lse_i = tl.full((BLOCK_SIZE_H,), float("-inf"), dtype=tl.float32)
    acc_o = tl.zeros((BLOCK_SIZE_H, BLOCK_SIZE_D), dtype=tl.float32)
    q = tl.load(
        q_ptr
        + q_token[:, None] * stride_qn
        + (pid_h + h_lane[:, None]) * stride_qh
        + off_d[None, :] * stride_qd,
        mask=hd_mask,
        other=0.0,
    )
    # Widen before anything reads q.dtype: K, V and p are all cast to it below,
    # so leaving q narrow would silently run the whole attention in FP8 and
    # quantize the softmax probabilities. E4M3 -> BF16 is exact, so this
    # reproduces the values the caller's standalone widening kernel produced.
    if WIDEN_Q:
        q = q.to(COMPUTE_DTYPE)
    kv_scale = tl.load(kv_scale_ptr) if USE_SCALE else 1.0

    idx_ptr_0 = t_ptr + pid_kh * stride_th + pid_b * stride_tn + chunk_start * stride_tk
    if QUERY_GROUP_SIZE == 2:
        idx_ptr_1 = idx_ptr_0 + stride_tn
        idx_0 = chunk_start
        idx_1 = chunk_start
        count_0 = chunk_end_0 - chunk_start
        count_1 = chunk_end_1 - chunk_start
        chunk_capacity: tl.constexpr = (MAX_TOPK + NUM_TOPK_CHUNKS - 1) // NUM_TOPK_CHUNKS
        chunk_offsets = tl.arange(0, chunk_capacity)
        sentinel = 2147483647
        blocks_0 = tl.load(
            idx_ptr_0 + chunk_offsets * stride_tk,
            mask=chunk_offsets < count_0,
            other=sentinel,
        )
        blocks_1 = tl.load(
            idx_ptr_1 + chunk_offsets * stride_tk,
            mask=chunk_offsets < count_1,
            other=sentinel,
        )
        chunk_equal = tl.sum(blocks_0 != blocks_1, axis=0) == 0
        # Equal chunks take the measured shared-page loop. A divergent chunk
        # walks the sorted union, bounded by the sum of both row lengths.
        num_candidates = tl.where(chunk_equal, count_0, count_0 + count_1)
    else:
        num_candidates = chunk_end_0 - chunk_start

    for _ in tl.range(0, num_candidates):
        if QUERY_GROUP_SIZE == 2:
            if chunk_equal:
                has_block = True
                blk = tl.load(idx_ptr_0)
                idx_ptr_0 += stride_tk
                query_active = h_mask
            else:
                valid_0 = idx_0 < chunk_end_0
                valid_1 = idx_1 < chunk_end_1
                blk_0 = tl.load(idx_ptr_0, mask=valid_0, other=sentinel)
                blk_1 = tl.load(idx_ptr_1, mask=valid_1, other=sentinel)
                use_0 = valid_0 & (blk_0 <= blk_1)
                use_1 = valid_1 & (blk_1 <= blk_0)
                has_block = use_0 | use_1
                blk = tl.minimum(blk_0, blk_1)
                idx_0 += use_0.to(tl.int32)
                idx_1 += use_1.to(tl.int32)
                idx_ptr_0 += use_0.to(tl.int64) * stride_tk
                idx_ptr_1 += use_1.to(tl.int64) * stride_tk
                query_active = h_mask & (((q_lane == 0) & use_0) | ((q_lane == 1) & use_1))
        else:
            has_block = True
            blk = tl.load(idx_ptr_0)
            idx_ptr_0 += stride_tk
            query_active = h_mask

        if has_block:
            # int64 page offsets: a large cache overflows int32 well before the
            # per-page block offsets do.
            page = tl.load(bt_row + blk).to(tl.int64)
            pos_mask = blk * BLOCK_SIZE_K + off_n < kv_len_max
            q_pos_mask = blk * BLOCK_SIZE_K + off_n[None, :] < kv_len[:, None]
            if KV_NVFP4:
                # K scales are token-major linear within the page-head region;
                # see _fused_nvfp4_paged_scatter_kernel in msa_scatter.
                k_deq = _dequant_nvfp4_rows(
                    tl.load(
                        k_ptr
                        + page * stride_k_blk
                        + pid_kh * stride_k_h
                        + off_n[:, None] * stride_k_pos
                        + off_dp[None, :] * stride_k_d,
                        mask=pos_mask[:, None],
                        other=0,
                    ),
                    tl.load(
                        k_sc_ptr
                        + page * stride_ksc_blk
                        + pid_kh * stride_ksc_h
                        + off_n[:, None] * SCALE_COLS
                        + off_s[None, :],
                        mask=pos_mask[:, None],
                        other=0,
                    ),
                    BLOCK_N=BLOCK_SIZE_K,
                    D=BLOCK_SIZE_D,
                    SCALE_COLS=SCALE_COLS,
                    SF_VEC=BLOCK_SIZE_D // SCALE_COLS,
                )
                k = tl.trans(k_deq).to(q.dtype)
            else:
                k = tl.load(
                    k_ptr
                    + page * stride_k_blk
                    + pid_kh * stride_k_h
                    + off_n[None, :] * stride_k_pos
                    + off_d[:, None] * stride_k_d,
                    mask=d_mask[:, None] & pos_mask[None, :],
                    other=0.0,
                ).to(q.dtype)
                if USE_SCALE:
                    k = (k * kv_scale).to(q.dtype)
            active_pos = query_active[:, None] & q_pos_mask
            qk = tl.where(active_pos, 0.0, float("-inf"))
            qk += tl.dot(q, k) * sm_scale_log2e
            m_ij = tl.where(query_active, tl.maximum(m_i, tl.max(qk, axis=1)), m_i)
            p = tl.where(active_pos, tl.exp2(qk - m_ij[:, None]), 0.0)
            l_ij = tl.sum(p, axis=1)
            alpha = tl.where(query_active, tl.exp2(m_i - m_ij), 1.0)
            acc_o = acc_o * alpha[:, None]
            if KV_NVFP4:
                # V scales use vLLM's 4x4 token-quad order rather than K's
                # linear one: [token // 4, scale_col, token % 4].
                v = _dequant_nvfp4_rows(
                    tl.load(
                        v_ptr
                        + page * stride_v_blk
                        + pid_kh * stride_v_h
                        + off_n[:, None] * stride_v_pos
                        + off_dp[None, :] * stride_v_d,
                        mask=pos_mask[:, None],
                        other=0,
                    ),
                    tl.load(
                        v_sc_ptr
                        + page * stride_vsc_blk
                        + pid_kh * stride_vsc_h
                        + (off_n[:, None] // 4) * (4 * SCALE_COLS)
                        + 4 * off_s[None, :]
                        + (off_n[:, None] % 4),
                        mask=pos_mask[:, None],
                        other=0,
                    ),
                    BLOCK_N=BLOCK_SIZE_K,
                    D=BLOCK_SIZE_D,
                    SCALE_COLS=SCALE_COLS,
                    SF_VEC=BLOCK_SIZE_D // SCALE_COLS,
                ).to(q.dtype)
            else:
                v = tl.load(
                    v_ptr
                    + page * stride_v_blk
                    + pid_kh * stride_v_h
                    + off_n[:, None] * stride_v_pos
                    + off_d[None, :] * stride_v_d,
                    mask=pos_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(q.dtype)
                if USE_SCALE:
                    v = (v * kv_scale).to(q.dtype)
            acc_o += tl.dot(p.to(v.dtype), v)
            if USE_LINEAR_SOFTMAX:
                l_i = tl.where(query_active, l_i * alpha + l_ij, l_i)
            else:
                lse_ij = m_ij + tl.log2(tl.exp2(lse_i - m_ij) + l_ij)
                lse_i = tl.where(query_active, lse_ij, lse_i)
            m_i = m_ij

    # An empty chunk of an active row must store zero, or the merge hits 0 * NaN.
    if USE_LINEAR_SOFTMAX:
        scale = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse_out = tl.where(l_i > 0.0, m_i + tl.log2(l_i), float("-inf"))
    else:
        scale = tl.where(lse_i > float("-inf"), tl.exp2(m_i - lse_i), 0.0)
        lse_out = lse_i
    if KV_NVFP4:
        # Applying V's scale per partial is exact: the merge is a weighted
        # average whose weights sum to one, so a constant survives it.
        scale = scale * v_global_scale
    acc_o = acc_o * scale[:, None]
    tl.store(
        o_ptr
        + pid_c * stride_o_c
        + q_token[:, None] * stride_o_b
        + (pid_h + h_lane[:, None]) * stride_o_h
        + off_d[None, :] * stride_o_d,
        acc_o.to(o_ptr.dtype.element_ty),
        mask=hd_mask,
    )
    if not DIRECT_OUTPUT:
        tl.store(
            lse_ptr + pid_c * stride_l_c + q_token * stride_l_b + (pid_h + h_lane) * stride_l_h,
            lse_out,
            mask=h_mask,
        )

    # After the stores, never before: this releases either the merge grid or,
    # for direct output, the next PDL-enabled consumer of the final tensor.
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.heuristics({"BLOCK_SIZE_D": lambda args: triton.next_power_of_2(args["head_dim"])})
@triton.jit
def _merge_topk_attn_out_kernel(
    o_ptr,  # partials: [NUM_TOPK_CHUNKS, total_q, num_heads, head_dim]
    lse_ptr,  # partials (log2): [NUM_TOPK_CHUNKS, total_q, num_heads]
    out_ptr,  # merged out: [total_q, num_heads, head_dim]
    head_dim,
    stride_o_c,
    stride_o_b,
    stride_o_h,
    stride_o_d,
    stride_l_c,
    stride_l_b,
    stride_l_h,
    stride_out_n,
    stride_out_h,
    stride_out_d,
    NUM_TOPK_CHUNKS: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    pid_b, pid_h = tl.program_id(0), tl.program_id(1)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    off_c = tl.arange(0, NUM_TOPK_CHUNKS)
    off_d = tl.arange(0, BLOCK_SIZE_D)
    o = tl.load(
        o_ptr
        + pid_b * stride_o_b
        + pid_h * stride_o_h
        + off_c[:, None] * stride_o_c
        + off_d[None, :] * stride_o_d,
        mask=off_d[None, :] < head_dim,
        other=0.0,
    ).to(tl.float32)
    # Empty chunks contribute -inf, hence weight 0.
    lse = tl.load(lse_ptr + pid_b * stride_l_b + pid_h * stride_l_h + off_c * stride_l_c)
    lse_max = tl.max(lse, axis=0)
    # A row whose every chunk is empty (a CUDA-graph padding row) would give
    # -inf - -inf here. Zero it instead: the padded output is discarded, but a
    # NaN would survive into the residual stream and the all-reduce.
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    weights = tl.exp2(lse - lse_max)
    denom = tl.sum(weights, axis=0)
    weights = weights / tl.where(denom > 0, denom, 1.0)
    o_merged = tl.sum(o * weights[:, None], axis=0)
    out_ptrs = out_ptr + pid_b * stride_out_n + pid_h * stride_out_h + off_d * stride_out_d
    tl.store(out_ptrs, o_merged.to(out_ptr.dtype.element_ty), mask=off_d < head_dim)

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def resolve_num_topk_chunks(total_q: int, num_kv_heads: int, max_topk: int) -> int:
    """Split-K factor over the top-k blocks, as a power of two.

    Depends only on shapes that are fixed for a captured batch size, so the
    launch geometry is frozen inside a CUDA graph.
    """
    target = max(1, min(max_topk, _TARGET_GRID // max(1, total_q * num_kv_heads)))
    return 1 << (target.bit_length() - 1)


# NVFP4 instructions are supported on the datacenter Blackwell and Rubin targets.
_SM100F_CAPABILITIES = ((10, 0), (10, 3), (10, 7))
# Shape-specific tuning was measured on GB300 only. SM100 uses the defaults.
_NVFP4_TUNED_CAPABILITIES = ((10, 3),)


def _sm100f_nvfp4_num_topk_chunks(
    *,
    total_q: int,
    num_kv_heads: int,
    gqa_group_size: int,
    max_topk: int,
    decode_query_len: int,
    capability: tuple[int, int],
) -> Optional[int]:
    """Select GB300-measured split-K factors for M3's SM100-family decode shape."""
    if (
        capability not in _NVFP4_TUNED_CAPABILITIES
        or num_kv_heads != 4
        or gqa_group_size != 16
        or max_topk != 16
        or decode_query_len != 4
        or total_q % decode_query_len != 0
    ):
        return None
    local_batch = total_q // decode_query_len
    return {
        2: 8,
        3: 8,
        4: 8,
        5: 16,
        6: 4,
        7: 4,
        8: 2,
        9: 2,
        10: 8,
        11: 4,
        12: 2,
        13: 2,
        14: 2,
    }.get(local_batch)


def _sm100f_nvfp4_use_linear_softmax(
    *,
    total_q: int,
    num_kv_heads: int,
    gqa_group_size: int,
    max_topk: int,
    decode_query_len: int,
    capability: tuple[int, int],
) -> bool:
    """Use the GB300-measured lower-register recurrence on validated M3 shapes."""
    if (
        capability not in _NVFP4_TUNED_CAPABILITIES
        or num_kv_heads not in (1, 2, 4)
        or gqa_group_size != 16
        or max_topk != 16
        or decode_query_len != 4
        or total_q % decode_query_len != 0
    ):
        return False
    local_batch = total_q // decode_query_len
    # The TP4/DEP32 single-request graph is 8.9% faster with the original
    # log-domain recurrence; every other measured DEP8/16/32 bucket is neutral
    # or faster with the linear denominator.
    return not (num_kv_heads == 1 and local_batch == 1)


def _sm100f_nvfp4_query_group_size(
    *,
    total_q: int,
    num_kv_heads: int,
    gqa_group_size: int,
    max_topk: int,
    decode_query_len: int,
    capability: tuple[int, int],
) -> int:
    """Group Eagle queries using the GB300-measured shared-page policy."""
    if (
        capability not in _NVFP4_TUNED_CAPABILITIES
        or num_kv_heads != 4
        or gqa_group_size != 16
        or max_topk != 16
        or decode_query_len != 4
        or total_q % decode_query_len != 0
    ):
        return 1
    # The sorted-union kernel is 6.5%, 1.6%, and 24.2% faster at local batches
    # 11, 12, and 14 with split-K 8. Other measured buckets are neutral or
    # slower and retain the single-query producer.
    return 2 if total_q // decode_query_len in (11, 12, 14) else 1


def _sm100f_nvfp4_launch_options(
    *,
    total_q: int,
    num_kv_heads: int,
    gqa_group_size: int,
    max_topk: int,
    decode_query_len: int,
    capability: tuple[int, int],
) -> dict[str, int]:
    """Select native-NVFP4 launch geometry for the SM100 family.

    The FP16 QK/PV path is register-sensitive. GB300 dense replay shows four
    warps/two stages wins through local batch 28, while two warps/one stage
    avoids the next residency cliff at local batches 29--32. Leave every
    unmeasured architecture, model geometry, and larger batch on Triton's
    established defaults.
    """
    if (
        capability not in _NVFP4_TUNED_CAPABILITIES
        or num_kv_heads != 4
        or gqa_group_size != 16
        or max_topk != 16
        or decode_query_len != 4
    ):
        return {}
    local_batch = total_q // decode_query_len
    if local_batch == 1 or local_batch in (2, 3, 5, 6, 7, 10, 11, 12):
        return {"num_warps": 4, "num_stages": 1}
    if local_batch == 4:
        return {"num_warps": 2, "num_stages": 1}
    if 8 <= local_batch <= 28:
        return {"num_warps": 4, "num_stages": 2}
    if 29 <= local_batch <= 32:
        return {"num_warps": 2, "num_stages": 1}
    return {}


def _sm100f_nvfp4_merge_launch_options(
    *,
    total_q: int,
    num_kv_heads: int,
    gqa_group_size: int,
    max_topk: int,
    decode_query_len: int,
    capability: tuple[int, int],
) -> dict[str, int]:
    """Select GB300-measured one-warp merges for M3's SM100-family graphs."""
    if (
        capability in _NVFP4_TUNED_CAPABILITIES
        and num_kv_heads == 4
        and gqa_group_size == 16
        and max_topk == 16
        and decode_query_len == 4
        and total_q % decode_query_len == 0
        and total_q // decode_query_len in (2, 4, 5, 6, 7, 10, 11)
    ):
        return {"num_warps": 1}
    return {}


def _check_nvfp4_inputs(
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    nvfp4_args: tuple[Optional[torch.Tensor], ...],
    *,
    head_dim: int,
    scale_cols: int,
) -> None:
    """Validate the packed-NVFP4 cache against what the kernel assumes.

    The kernel indexes block scales by a flat within-page offset and reshapes a
    [., SCALE_COLS] scale tile up to head_dim, so it needs contiguous scale rows
    and head_dim exactly BLOCK_SIZE_D. Both hold for MiniMax-M3; check them
    rather than let a mismatch read neighboring pages.
    """
    k_block_scale, v_block_scale, k_global_scale, v_global_scale = nvfp4_args
    if any(arg is None for arg in nvfp4_args):
        raise ValueError(
            "MiniMax-M3 NVFP4 sparse decode needs all four of k_block_scale, "
            "v_block_scale, k_global_scale and v_global_scale."
        )
    if head_dim != triton.next_power_of_2(head_dim):
        raise ValueError(f"NVFP4 sparse decode requires a power-of-two head_dim; got {head_dim}.")
    for name, data in (("k_paged", k_paged), ("v_paged", v_paged)):
        if int(data.shape[3]) * 2 != head_dim:
            raise ValueError(
                f"NVFP4 {name} must pack two elements per byte: expected "
                f"head_dim/2 ({head_dim // 2}) columns, got {int(data.shape[3])}."
            )
    for name, scale in (("k_block_scale", k_block_scale), ("v_block_scale", v_block_scale)):
        if tuple(scale.shape) != tuple(k_paged.shape[:3]) + (scale_cols,):
            raise ValueError(
                f"NVFP4 {name} must be [num_pages, num_kv_heads, page_size, "
                f"{scale_cols}] to match the cache; got {tuple(scale.shape)}."
            )
        if scale.stride(3) != 1 or scale.stride(2) != scale_cols:
            raise ValueError(
                f"NVFP4 {name} needs contiguous per-page scale bytes; got strides "
                f"{tuple(scale.stride())}."
            )
    for name, gs in (("k_global_scale", k_global_scale), ("v_global_scale", v_global_scale)):
        if gs.dtype != torch.float32 or gs.numel() != 1:
            raise ValueError(
                f"NVFP4 {name} must be a single-element FP32 tensor; got "
                f"{gs.numel()} element(s) of {gs.dtype}."
            )


# The op's name in KernelBuilder, and its kernels' names in a build and its key.
_BUILD_OP = "m3_sparse_decode"
_KERNEL_NAMES = {
    _gqa_sparse_decode_kernel: "decode",
    _gqa_sparse_decode_pair_kernel: "pair_decode",
    _merge_topk_attn_out_kernel: "merge",
}
_KERNELS = {name: kernel for kernel, name in _KERNEL_NAMES.items()}


class _Operand(NamedTuple):
    """A tensor argument of the kernels and the strides passed for it. In a build, the
    value is the tensor's dtype, which Triton compiles for as a 16-byte-aligned tensor."""

    value: Any
    strides: tuple


class _Plan(NamedTuple):
    """The launch geometry the op chooses for one batch."""

    query_group_size: int
    num_topk_chunks: int
    use_linear_softmax: bool
    launch_options: dict
    merge_launch_options: dict


class _DecodeCall(NamedTuple):
    """A call's arguments but the top-k table and the batch they depend on."""

    num_heads: int
    num_kv_heads: int
    gqa_group_size: int
    head_dim: int
    max_topk: int
    decode_query_len: int
    sm_scale: float
    use_scale: bool
    widen_q: bool
    compute_dtype: Any
    use_pdl: bool
    kv_nvfp4: bool
    scale_cols: int
    capability: Optional[tuple[int, int]]
    q: _Operand
    k: _Operand
    v: _Operand
    kv_scale: _Operand
    k_sc: _Operand
    v_sc: _Operand
    k_gs: _Operand
    v_gs: _Operand
    block_table: _Operand
    seq_lens: _Operand
    output: _Operand


_TENSOR_FIELDS = (
    "q",
    "k",
    "v",
    "kv_scale",
    "k_sc",
    "v_sc",
    "k_gs",
    "v_gs",
    "block_table",
    "seq_lens",
    "output",
)
# The tensors whose alignment the producers do not specialize on (do_not_specialize_on_alignment):
# a step's rows of them may start anywhere.
_ALIGNMENT_FREE_FIELDS = ("block_table", "seq_lens")
# Every other field but sm_scale, which Triton does not specialize on.
_SCALAR_FIELDS = tuple(
    name for name in _DecodeCall._fields if name not in _TENSOR_FIELDS and name != "sm_scale"
)


def _plan(call: _DecodeCall, total_q: int, num_topk_chunks: Optional[int] = None) -> _Plan:
    shape = dict(
        total_q=total_q,
        num_kv_heads=call.num_kv_heads,
        gqa_group_size=call.gqa_group_size,
        max_topk=call.max_topk,
        decode_query_len=call.decode_query_len,
        capability=call.capability,
    )
    query_group_size = _sm100f_nvfp4_query_group_size(**shape) if call.kv_nvfp4 else 1
    if num_topk_chunks is None:
        if query_group_size == 2:
            measured_chunks = 8
        else:
            measured_chunks = _sm100f_nvfp4_num_topk_chunks(**shape) if call.kv_nvfp4 else None
        num_topk_chunks = (
            measured_chunks
            if measured_chunks is not None
            else resolve_num_topk_chunks(total_q, call.num_kv_heads, call.max_topk)
        )
    elif num_topk_chunks & (num_topk_chunks - 1):
        raise ValueError(f"num_topk_chunks must be a power of two; got {num_topk_chunks}.")
    use_linear_softmax = call.kv_nvfp4 and _sm100f_nvfp4_use_linear_softmax(**shape)
    if query_group_size == 2:
        launch_options = {"num_warps": 4, "num_stages": 1}
    else:
        launch_options = _sm100f_nvfp4_launch_options(**shape) if call.kv_nvfp4 else {}
    merge_launch_options = _sm100f_nvfp4_merge_launch_options(**shape) if call.kv_nvfp4 else {}
    return _Plan(
        query_group_size, num_topk_chunks, use_linear_softmax, launch_options, merge_launch_options
    )


def _launches(
    call: _DecodeCall, plan: _Plan, total_q: int, topk: _Operand, o: _Operand, lse: _Operand
) -> list:
    """The kernels the op launches for ``plan``, as ``(kernel, grid, args, kwargs)``: the
    producer, then the split-K merge unless one chunk writes the output directly."""
    pair = plan.query_group_size == 2
    producer = _gqa_sparse_decode_pair_kernel if pair else _gqa_sparse_decode_kernel
    # The pair path merges the two sorted selector rows on device. Equal blocks
    # share one K/V dequantization; divergent blocks update only their owning
    # query, so the optimization does not rely on runtime selection equality.
    pair_kernel_options = (
        {"QUERY_GROUP_SIZE": plan.query_group_size, "MAX_TOPK": call.max_topk} if pair else {}
    )
    pdl_launch = {"launch_pdl": True} if call.use_pdl else {}
    launches = [
        (
            producer,
            ((total_q // plan.query_group_size) * plan.num_topk_chunks, call.num_kv_heads),
            (
                call.q.value,
                call.k.value,
                call.v.value,
                call.kv_scale.value,
                call.k_sc.value,
                call.v_sc.value,
                call.k_gs.value,
                call.v_gs.value,
                topk.value,
                o.value,
                lse.value,
                call.block_table.value,
                call.seq_lens.value,
                total_q,
                call.gqa_group_size,
                call.head_dim,
                call.max_topk,
                call.sm_scale,
                call.decode_query_len,
                *call.q.strides[:3],
                *call.k.strides[:4],
                *call.v.strides[:4],
                *call.k_sc.strides[:2],
                *call.v_sc.strides[:2],
                *topk.strides[:3],
                *o.strides,
                *lse.strides,
                call.block_table.strides[0],
            ),
            dict(
                BLOCK_SIZE_K=SPARSE_BLOCK_SIZE,
                NUM_TOPK_CHUNKS=plan.num_topk_chunks,
                USE_SCALE=call.use_scale,
                WIDEN_Q=call.widen_q,
                COMPUTE_DTYPE=call.compute_dtype,
                USE_PDL=call.use_pdl,
                KV_NVFP4=call.kv_nvfp4,
                USE_LINEAR_SOFTMAX=plan.use_linear_softmax,
                SCALE_COLS=call.scale_cols,
                DIRECT_OUTPUT=plan.num_topk_chunks == 1,
                **pair_kernel_options,
                **pdl_launch,
                **plan.launch_options,
            ),
        )
    ]
    if plan.num_topk_chunks != 1:
        launches.append(
            (
                _merge_topk_attn_out_kernel,
                (total_q, call.num_heads),
                (
                    o.value,
                    lse.value,
                    call.output.value,
                    call.head_dim,
                    *o.strides,
                    *lse.strides,
                    *call.output.strides[:3],
                ),
                dict(
                    NUM_TOPK_CHUNKS=plan.num_topk_chunks,
                    USE_PDL=call.use_pdl,
                    **pdl_launch,
                    **plan.merge_launch_options,
                ),
            )
        )
    return launches


def _specialization(value: Any) -> Any:
    """What Triton compiles a runtime argument for: a tensor's dtype, an integer's
    equality to one and divisibility by 16, a float's kind."""
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return (value == 1, value % 16 == 0, value >= 2**31)
    if isinstance(value, float):
        return "float"
    return str(value)


def _batch_operands(call: _DecodeCall, topk: _Operand, total_q: int, local_total_q: int):
    """The top-k table, partial output and LSE of a batch of ``local_total_q`` query
    tokens, as dtypes, for a call that has ``total_q``."""
    strides = topk.strides
    # The selector's head-major table spans the step's query tokens; another layout
    # does not depend on them.
    if strides[0] == total_q * strides[1]:
        strides = (local_total_q * strides[1], *strides[1:])
    heads, head_dim = call.num_heads, call.head_dim
    o = _Operand(torch.float32, (local_total_q * heads * head_dim, heads * head_dim, head_dim, 1))
    lse = _Operand(torch.float32, (local_total_q * heads, heads, 1))
    return _Operand(topk.value.dtype, strides), o, lse


def _list_builds(call: _DecodeCall, topk: _Operand, total_q: int, shapes) -> list:
    """One build per distinct kernel compile of the batches in ``shapes``, as the
    ``(key, BuildTask)`` pairs ``KernelBuilder.prebuild`` takes."""
    operands = [
        getattr(call, name) for name in _TENSOR_FIELDS if name not in _ALIGNMENT_FREE_FIELDS
    ] + [topk]
    if any(op.value.data_ptr() % 16 for op in operands):
        # A build compiles for aligned tensors; this call would not use its kernels.
        return []
    device = torch.cuda.current_device()
    for kernel in _KERNEL_NAMES:
        # Triton makes a kernel's per-device cache at its first call on the device. Make
        # it on this thread: the build threads' first compiles would otherwise each make
        # one, and the kernels of all but the last would be lost.
        caches = getattr(getattr(kernel, "fn", None), "device_caches", None)
        if caches is not None:
            _ = caches[device]
    as_dtypes = call._replace(
        **{
            name: _Operand(getattr(call, name).value.dtype, getattr(call, name).strides)
            for name in _TENSOR_FIELDS
        }
    )
    builds = {}
    for shape in shapes:
        local_total_q = shape["local_batch"] * call.decode_query_len
        plan = _plan(as_dtypes, local_total_q)
        if local_total_q % plan.query_group_size or call.decode_query_len % plan.query_group_size:
            continue
        batch_topk, o, lse = _batch_operands(as_dtypes, topk, total_q, local_total_q)
        if plan.num_topk_chunks == 1:
            out = as_dtypes.output
            o, lse = _Operand(out.value, (0, *out.strides[:3])), _Operand(out.value, (0, 0, 0))
        for kernel, grid, args, kwargs in _launches(
            as_dtypes, plan, local_total_q, batch_topk, o, lse
        ):
            name = _KERNEL_NAMES[kernel]
            # The runtime arguments as Triton specializes them, those it does not as None
            # (two batches whose only difference is one of them launch the same kernel);
            # the constexprs and launch options by value.
            params = getattr(getattr(kernel, "fn", None), "params", ())
            key = (
                name,
                tuple(
                    None
                    if i < len(params) and getattr(params[i], "do_not_specialize", False)
                    else _specialization(arg)
                    for i, arg in enumerate(args)
                ),
                tuple(sorted((option, str(value)) for option, value in kwargs.items())),
            )
            if key not in builds:
                builds[key] = BuildTask(f"{__name__}:_compile", (name, grid, args, kwargs))
    return list(builds.items())


def _compile(name: str, grid: tuple, args: tuple, kwargs: dict) -> bool:
    """Compile the kernel ``name`` for one launch without running it; True when that took a
    compile."""
    t0 = time.perf_counter()
    _KERNELS[name].warmup(*args, grid=grid, **kwargs)
    # A kernel this process or Triton's cache already holds loads in milliseconds.
    return time.perf_counter() - t0 >= 0.05


def _queue_builds(
    call: _DecodeCall, topk: _Operand, total_q: int, max_num_requests: Optional[int]
) -> None:
    """Have KernelBuilder build the compiles that later calls with this call's other
    arguments launch, for every batch of up to ``max_num_requests``."""
    local_batch = total_q // call.decode_query_len
    largest = max(local_batch, max_num_requests or local_batch)
    # The batch-dependent top-k stride is left out, and so is the batch itself.
    operands = [(name, getattr(call, name)) for name in _TENSOR_FIELDS]
    operands.append(("topk", _Operand(topk.value, topk.strides[1:])))
    signature = (
        tuple(
            (
                op.value.dtype,
                name in _ALIGNMENT_FREE_FIELDS or op.value.data_ptr() % 16 == 0,
                tuple(map(_specialization, op.strides)),
            )
            for name, op in operands
        ),
        tuple(str(getattr(call, name)) for name in _SCALAR_FIELDS),
    )
    KernelBuilder.get().prebuild(
        _BUILD_OP,
        signature,
        BuildConfig(
            (DynamicSpec("local_batch", tuple(range(1, largest + 1))),),
            # The launch policy follows the request count, so a step with a count no warmup
            # forward had would compile while serving: the memory-profiling warmup's first call
            # builds the kernels of every count, the ranks that share Triton's cache splitting
            # them. A compile takes seconds, allocates no GPU memory and may run beside others on
            # threads of this process: in a rehearsal they run on the pass's build threads.
            strategy=BuildStrategy.SHARED,
            share_scope=triton_cache_scope,
            use_build_pool_in_warmup=True,
            use_build_pool_in_rehearsal=True,
            thread_safe=True,
        ),
        {"local_batch": local_batch},
        functools.partial(_list_builds, call, topk, total_q),
    )


@torch.no_grad()
def minimax_m3_sparse_attn_decode(
    q: torch.Tensor,  # [total_q, num_heads, head_dim]
    k_paged: torch.Tensor,  # [num_pages, num_kv_heads, page_size, head_dim]
    v_paged: torch.Tensor,  # same layout as k_paged
    topk_idx: torch.Tensor,  # [num_kv_heads, total_q, topk]
    block_table: torch.Tensor,  # [num_reqs, max_blocks]
    seq_lens: torch.Tensor,  # [num_reqs] int32
    *,
    sm_scale: float,
    output: torch.Tensor,  # [total_q, num_heads, head_dim]
    decode_query_len: int,
    kv_scale: Optional[torch.Tensor] = None,
    k_block_scale: Optional[torch.Tensor] = None,
    v_block_scale: Optional[torch.Tensor] = None,
    k_global_scale: Optional[torch.Tensor] = None,
    v_global_scale: Optional[torch.Tensor] = None,
    num_topk_chunks: Optional[int] = None,
    max_num_requests: Optional[int] = None,
) -> None:
    """Block-sparse GQA decode attention, written into output in place.

    q may be FP8, as a fused QK-norm/RoPE producer emits it. The kernel widens
    it to output.dtype in-register rather than making the caller materialize a
    widened copy, which would cost a standalone kernel on every sparse layer.
    The attention math is unchanged either way, since E4M3 widens exactly.

    kv_scale is an optional scalar dequantization factor for an FP8 cache;
    MiniMax-M3 stores unscaled E4M3, so it is normally None.

    Passing the four NVFP4 scale tensors selects the packed-NVFP4 cache instead:
    k_paged/v_paged then hold two E2M1 elements per byte, the block scales are
    paged E4M3 bytes in the layouts msa_scatter writes, and the two per-tensor
    dequant scales are single-element FP32 device tensors.

    num_topk_chunks overrides the split-K factor and exists for tests: the
    merged result must not depend on it.

    With KernelBuilder active, the first call with a set of other arguments has
    the kernels that calls with those arguments launch built, for every batch of
    up to max_num_requests requests (only its own without it): in a rehearsal on
    the pass's build threads, after which it leaves output zero and launches
    nothing; in a warmup's build pass on the build pool's worker processes,
    before it launches its own.
    """
    total_q, num_heads, head_dim = q.shape
    num_kv_heads = int(k_paged.shape[1])
    check_decode_span_shape(
        "MiniMax-M3 Triton sparse decode", total_q, int(seq_lens.shape[0]), decode_query_len
    )
    if int(k_paged.shape[2]) != SPARSE_BLOCK_SIZE:
        raise ValueError(
            f"MiniMax-M3 sparse decode requires page_size={SPARSE_BLOCK_SIZE}; "
            f"got {int(k_paged.shape[2])}."
        )
    if num_heads % num_kv_heads:
        # The kernel covers heads pid_kh * gqa_group_size + [0, group), so a
        # head count that is not a whole number of groups leaves the tail heads
        # unwritten and the merge kernel reads uninitialized partials.
        raise ValueError(
            f"MiniMax-M3 sparse decode requires num_heads ({num_heads}) to be a "
            f"multiple of num_kv_heads ({num_kv_heads})."
        )
    nvfp4_args = (k_block_scale, v_block_scale, k_global_scale, v_global_scale)
    kv_nvfp4 = any(arg is not None for arg in nvfp4_args)
    scale_cols = head_dim // NVFP4_SF_VEC_SIZE
    capability: Optional[tuple[int, int]] = None
    if kv_nvfp4:
        capability = torch.cuda.get_device_capability(q.device)
        if capability not in _SM100F_CAPABILITIES:
            raise NotImplementedError(
                "MiniMax-M3 NVFP4 sparse decode requires SM100/SM103/SM107; "
                f"got SM{capability[0] * 10 + capability[1]}."
            )
        _check_nvfp4_inputs(k_paged, v_paged, nvfp4_args, head_dim=head_dim, scale_cols=scale_cols)
        # Two E2M1 elements per byte; Triton must see them unsigned so that the
        # high-nibble shift does not sign-extend.
        k_paged, v_paged = k_paged.view(torch.uint8), v_paged.view(torch.uint8)
        k_block_scale, v_block_scale = (
            k_block_scale.view(torch.uint8),
            v_block_scale.view(torch.uint8),
        )
    max_topk = int(topk_idx.shape[-1])
    gqa_group_size = num_heads // num_kv_heads
    use_scale = k_paged.dtype in _FP8_DTYPES and kv_scale is not None
    # Triton needs a real pointer even for the unused arguments.
    scale_arg = kv_scale if use_scale else output
    k_sc_arg, v_sc_arg = (k_block_scale, v_block_scale) if kv_nvfp4 else (output, output)
    k_gs_arg, v_gs_arg = (k_global_scale, v_global_scale) if kv_nvfp4 else (output, output)

    widen_q = q.dtype in _FP8_DTYPES
    if widen_q and output.dtype not in _TL_DTYPES:
        raise ValueError(
            f"MiniMax-M3 sparse decode cannot widen FP8 q into {output.dtype}; "
            f"supported compute dtypes are {sorted(d.__str__() for d in _TL_DTYPES)}."
        )
    # Packed NVFP4 dequantizes to FP16. The production producer supplies FP8
    # q, which widens exactly to FP16, so keep both dot operands there instead
    # of converting every K/V tile to BF16. Accumulation remains FP32.
    if widen_q:
        compute_dtype = tl.float16 if kv_nvfp4 else _TL_DTYPES[output.dtype]
    else:
        compute_dtype = tl.float32

    def operand(tensor: torch.Tensor) -> _Operand:
        return _Operand(tensor, tuple(tensor.stride()))

    call = _DecodeCall(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        gqa_group_size=gqa_group_size,
        head_dim=head_dim,
        max_topk=max_topk,
        decode_query_len=decode_query_len,
        sm_scale=sm_scale,
        use_scale=use_scale,
        widen_q=widen_q,
        compute_dtype=compute_dtype,
        use_pdl=_pdl_enabled(),
        kv_nvfp4=kv_nvfp4,
        scale_cols=scale_cols,
        capability=capability,
        q=operand(q),
        k=operand(k_paged),
        v=operand(v_paged),
        kv_scale=operand(scale_arg),
        k_sc=operand(k_sc_arg),
        v_sc=operand(v_sc_arg),
        k_gs=operand(k_gs_arg),
        v_gs=operand(v_gs_arg),
        block_table=operand(block_table),
        seq_lens=operand(seq_lens),
        output=operand(output),
    )
    topk = operand(topk_idx)
    builder = KernelBuilder.get()
    if (
        num_topk_chunks is None
        and builder.active()
        and not torch.cuda.is_current_stream_capturing()
    ):
        _queue_builds(call, topk, total_q, max_num_requests)
    if builder.rehearsing():
        # A rehearsal's outputs are discarded, and its kernels compile on the pass's build
        # threads.
        output.zero_()
        return

    plan = _plan(call, total_q, num_topk_chunks)
    if total_q % plan.query_group_size or decode_query_len % plan.query_group_size:
        raise ValueError(
            f"query group {plan.query_group_size} must divide total_q={total_q} and "
            f"decode_query_len={decode_query_len}."
        )
    if plan.num_topk_chunks == 1:
        # With one chunk, acc_o is already normalized and final. Point the
        # producer at the caller's output and compile away the LSE store.
        # Keeping a real dummy pointer preserves Triton's pointer contract.
        o = _Operand(output, (0, output.stride(0), output.stride(1), output.stride(2)))
        lse = _Operand(output, (0, 0, 0))
    else:
        # Persistent arena rather than torch.empty, so the partials keep one
        # address across CUDA graph replays. FP32 keeps the split-K factor from
        # perturbing the merged result.
        reserve = torch.cuda.is_current_stream_capturing()
        o = operand(
            get_memory_buffers().get_buffer(
                [plan.num_topk_chunks, total_q, num_heads, head_dim],
                torch.float32,
                buffer_name="m3_sparse_decode_o_partial",
                reserve_buffer=reserve,
            )
        )
        lse = operand(
            get_memory_buffers().get_buffer(
                [plan.num_topk_chunks, total_q, num_heads],
                torch.float32,
                buffer_name="m3_sparse_decode_lse_partial",
                reserve_buffer=reserve,
            )
        )
    for kernel, grid, args, kwargs in _launches(call, plan, total_q, topk, o, lse):
        kernel[grid](*args, **kwargs)


# Argument layouts prewarm_sparse_attn_decode has run every request count for,
# in this process.
_PREWARMED_LAYOUTS: set[tuple] = set()


def _layout_key(tensor: torch.Tensor) -> tuple:
    """What of a tensor argument can reach a compile key or the launch policy."""
    return (
        tensor.dtype,
        tuple(tensor.shape[1:]),
        tuple(tensor.stride()),
        tensor.data_ptr() % 16 == 0,
    )


def _zeroed_rows(like: torch.Tensor, rows: int) -> torch.Tensor:
    """Zeros with `like`'s dtype, strides and trailing dims, and `rows` rows."""
    sizes = (rows, *like.shape[1:])
    span = 1 + sum((size - 1) * stride for size, stride in zip(sizes, like.stride()))
    raw = torch.zeros(span * like.element_size(), dtype=torch.uint8, device=like.device)
    return raw.view(like.dtype).as_strided(sizes, like.stride())


@torch.no_grad()
def prewarm_sparse_attn_decode(
    q: torch.Tensor,
    k_paged: torch.Tensor,
    v_paged: torch.Tensor,
    topk_idx: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    sm_scale: float,
    output: torch.Tensor,
    decode_query_len: int,
    max_num_requests: int,
    kv_scale: Optional[torch.Tensor] = None,
    k_block_scale: Optional[torch.Tensor] = None,
    v_block_scale: Optional[torch.Tensor] = None,
    k_global_scale: Optional[torch.Tensor] = None,
    v_global_scale: Optional[torch.Tensor] = None,
) -> int:
    """Compile minimax_m3_sparse_attn_decode for 1..max_num_requests requests.

    Takes the arguments of one minimax_m3_sparse_attn_decode call. The launch
    policy (split-K factor, query pairing, softmax recurrence, warps, stages)
    follows the request count, and each policy is its own producer and merge
    kernel, so this calls the function once per request count: on zeroed q,
    output and head-major top-k tensors with the given dtypes, strides and
    trailing dims, a zeroed block table with the given row stride, and zero
    sequence lengths. Zero lengths take the CUDA-graph padding path, which
    reads no K/V page, block scale, top-k or block-table entry, so the given
    K/V and scales only contribute their dtype, strides and alignment. Only
    the scratch output and the split-K scratch arena, which every call writes
    before reading, are written.

    The scratch tensors are 16-byte aligned, as a step's q, output and top-k
    slices are when their rows are multiples of 16 bytes (MiniMax-M3's are).
    Every call passes max_num_requests: with KernelBuilder active, the first
    has every request count's kernels built at once and the others find them
    built. Runs once per argument layout in a process, never under CUDA-graph
    capture; returns the number of calls made.
    """
    if torch.cuda.is_current_stream_capturing():
        return 0
    scales = {
        name: tensor
        for name, tensor in (
            ("kv_scale", kv_scale),
            ("k_block_scale", k_block_scale),
            ("v_block_scale", v_block_scale),
            ("k_global_scale", k_global_scale),
            ("v_global_scale", v_global_scale),
        )
        if tensor is not None
    }
    num_kv_heads, _, max_topk = (int(size) for size in topk_idx.shape)
    row_stride, width = int(block_table.stride(0)), int(block_table.shape[1])
    layout = (
        _layout_key(q),
        _layout_key(output),
        _layout_key(k_paged),
        _layout_key(v_paged),
        tuple((name, _layout_key(tensor)) for name, tensor in scales.items()),
        topk_idx.dtype,
        num_kv_heads,
        max_topk,
        block_table.dtype,
        row_stride,
        width,
        seq_lens.dtype,
        decode_query_len,
        max_num_requests,
        q.device,
    )
    if layout in _PREWARMED_LAYOUTS:
        return 0
    for num_requests in range(1, max_num_requests + 1):
        total_q = num_requests * decode_query_len
        minimax_m3_sparse_attn_decode(
            _zeroed_rows(q, total_q),
            k_paged,
            v_paged,
            torch.zeros((num_kv_heads, total_q, max_topk), dtype=topk_idx.dtype, device=q.device),
            torch.zeros((num_requests, row_stride), dtype=block_table.dtype, device=q.device)[
                :, :width
            ],
            torch.zeros((num_requests,), dtype=seq_lens.dtype, device=q.device),
            sm_scale=sm_scale,
            output=_zeroed_rows(output, total_q),
            decode_query_len=decode_query_len,
            max_num_requests=max_num_requests,
            **scales,
        )
    _PREWARMED_LAYOUTS.add(layout)
    return max_num_requests


__all__ = [
    "NVFP4_SF_VEC_SIZE",
    "SPARSE_BLOCK_SIZE",
    "_sm100f_nvfp4_merge_launch_options",
    "_sm100f_nvfp4_num_topk_chunks",
    "_sm100f_nvfp4_query_group_size",
    "_sm100f_nvfp4_use_linear_softmax",
    "minimax_m3_sparse_attn_decode",
    "prewarm_sparse_attn_decode",
    "resolve_num_topk_chunks",
]
