# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_scaled_dot_kkt.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/chunk_scaled_dot_kkt.py
# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/chunk_delta_h.py
# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_o.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/chunk_o.py
"""The chunked (WY) form of the GDP prefill recurrence over packed substeps.

`chunk_prefill` computes what `fused_recurrent_gated_delta_rule_update` computes for the same
arguments, in chunks of 64 substep rows. Three kernels here are copies of the pointer forms in
the shared FLA package: `chunk_scaled_dot_kkt_fwd_kernel` (`modules/fla/chunk_scaled_dot_kkt.py`),
`chunk_gated_delta_rule_fwd_kernel_h_blockdim64` (`modules/fla/chunk_delta_h.py`) and
`chunk_fwd_kernel_o` (`modules/fla/chunk_o.py`). GDN models use the shared files, so the copies
carry the changes GDP needs:

- The decay weight between two substeps of a chunk is `exp(min(g_i - g_j, 0))`. FLA's
  `safe_exp` returns 0 for a positive exponent. The later substeps of a GDP token have a zero
  log gate, so their chunk-local cumulative sums are equal in exact arithmetic, but the parallel
  scan can leave them one ulp apart, and `safe_exp` then zeroes a weight that is 1.
- A chunk program reads its (sequence, chunk) pair from a table that `chunk_tables` builds on
  the device. The table has a row for every chunk the step can hold, and a program whose row
  names a chunk past its sequence returns. FLA builds exact tables on the host from sequence
  lengths that it reads back from the device.
- Each launch covers one packed batch of variable-length sequences, with one key head per value
  head, log gates and a state that is indexed and updated in place.
- Each launch has a fixed block shape, warp count and stage count. The shared state and output
  kernels autotune; the shared triangular-factor kernel has a fixed configuration of its own.
  A tuned launch picks its configuration on its first call in a process, and the configuration
  sets the rounding of the Tensor Core sums, so the result could change between processes. The
  first call would also benchmark the state kernel, which updates the state in place.

The chunk-local cumulative sum, the inverse of the triangular factor and the WY factors run the
shared kernels unchanged, launched with the same tables and with fixed configurations.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.cumsum import chunk_local_cumsum_scalar_kernel
from tensorrt_llm._torch.modules.fla.l2norm import l2norm_fwd
from tensorrt_llm._torch.modules.fla.solve_tril import (
    merge_16x16_to_64x64_inverse_kernel,
    solve_tril_16x16_kernel,
)
from tensorrt_llm._torch.modules.fla.wy_fast import recompute_w_u_fwd_kernel

#: Substep rows per chunk.
CHUNK = 64
#: Rows per block of the triangular solve.
BLOCK = 16
#: The state kernel's value columns per program, warps and pipeline stages, from the space the
#: shared copy autotunes over. Its programs run the chunks of one sequence in order, so 32
#: columns give two programs per sequence and head for the 64 value columns of a GDP head. Four
#: warps are one warpgroup, which issues the SM90 `wgmma`. Two stages load the next chunk's
#: inputs during the current chunk.
STATE_BV, STATE_WARPS, STATE_STAGES = 32, 4, 2
#: The output kernel's key and value columns per program, warps and pipeline stages, from the
#: space the shared copy autotunes over: one block holds the 128 key columns and the 64 value
#: columns of a GDP head, so each chunk takes one pass and no masked columns.
OUTPUT_BK, OUTPUT_BV, OUTPUT_WARPS, OUTPUT_STAGES = 128, 64, 4, 2
#: The triangular factor's key columns per step of its two-step key loop, warps and pipeline
#: stages. One stage loads each key block before its two `wgmma`, so no copy is in flight while
#: they read it. Pipelined, the SM90 compiler keeps the loop's two key blocks in a two-slot
#: ring, leaves the second `wgmma` of a step pending, and issues the step's prefetch, masked
#: off past the loop's end, into the slot that `wgmma` reads; the masked copy writes zeros
#: there, so some programs lose part of a key block and a rerun on the same inputs writes other
#: bits. The key blocks, `wgmma` shapes and the order of the sums are those of the pipelined
#: launch.
KKT_BK, KKT_WARPS, KKT_STAGES = 64, 8, 1


@triton.jit(do_not_specialize=["N", "NT", "NB", "PAST_END"])
def chunk_tables(
    cu_seqlens,
    table,
    blocks,
    offsets,
    N,
    NT,
    NB,
    PAST_END,
    LANES: tl.constexpr,
):
    """Program `n < N` writes `(n, c)` for chunk `c` of sequence `n` at row `offsets[n] + c` of
    `table` (64-row chunks) and likewise into `blocks` (16-row blocks). Program `N` writes the
    end offset and fills the rows past the last sequence's chunks with `(N - 1, PAST_END)`, a
    chunk past that sequence's end."""
    n = tl.program_id(0)
    lanes = tl.arange(0, LANES)
    before = 0
    before_blocks = 0
    for start in range(0, n, LANES):
        idx = start + lanes
        live = idx < n
        bos = tl.load(cu_seqlens + idx, mask=live, other=0).to(tl.int32)
        eos = tl.load(cu_seqlens + idx + 1, mask=live, other=0).to(tl.int32)
        before += tl.sum((eos - bos + 63) // 64, axis=0)
        before_blocks += tl.sum((eos - bos + 15) // 16, axis=0)
    if n < N:
        bos = tl.load(cu_seqlens + n).to(tl.int32)
        eos = tl.load(cu_seqlens + n + 1).to(tl.int32)
        tl.store(offsets + n, before)
        count = (eos - bos + 63) // 64
        for start in range(0, count, LANES):
            chunk = start + lanes
            live = chunk < count
            row = (before + chunk).to(tl.int64) * 2
            tl.store(table + row, n + 0 * chunk, mask=live)
            tl.store(table + row + 1, chunk, mask=live)
        count = (eos - bos + 15) // 16
        for start in range(0, count, LANES):
            chunk = start + lanes
            live = chunk < count
            row = (before_blocks + chunk).to(tl.int64) * 2
            tl.store(blocks + row, n + 0 * chunk, mask=live)
            tl.store(blocks + row + 1, chunk, mask=live)
    else:
        tl.store(offsets + N, before)
        for start in range(before, NT, LANES):
            pad = start + lanes
            live = pad < NT
            tl.store(table + pad.to(tl.int64) * 2, N - 1 + 0 * pad, mask=live)
            tl.store(table + pad.to(tl.int64) * 2 + 1, PAST_END + 0 * pad, mask=live)
        for start in range(before_blocks, NB, LANES):
            pad = start + lanes
            live = pad < NB
            tl.store(blocks + pad.to(tl.int64) * 2, N - 1 + 0 * pad, mask=live)
            tl.store(blocks + pad.to(tl.int64) * 2 + 1, PAST_END + 0 * pad, mask=live)


@triton.jit(do_not_specialize=["T"])
def chunk_scaled_dot_kkt_fwd_kernel(
    k,
    beta,
    g_cumsum,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    i_t, i_h = tl.program_id(0), tl.program_id(1)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
    )
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    if i_t * BT >= T:
        return
    o_t = tl.arange(0, BT)

    p_beta_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_beta = (beta + bos * H + i_h) + p_beta_offsets_0.to(tl.int64) * (H)
    p_beta_mask_0 = (p_beta_offsets_0 >= 0) & (p_beta_offsets_0 < (T))
    b_beta = tl.load(p_beta, mask=p_beta_mask_0, other=0)

    b_A = tl.zeros([BT, BT], dtype=tl.float32)
    for i_k in range(tl.cdiv(K, BK)):
        p_k_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_k_offsets_1 = (i_k * BK) + tl.arange(0, BK)
        p_k = (
            (k + (bos * H + i_h) * K)
            + p_k_offsets_0[:, None].to(tl.int64) * (H * K)
            + p_k_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (T))
        p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (K))
        b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
        b_kb = b_k * b_beta[:, None]
        b_A += tl.dot(b_kb.to(b_k.dtype), tl.trans(b_k))

    p_g_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_g = (g_cumsum + bos * H + i_h) + p_g_offsets_0.to(tl.int64) * (H)
    p_g_mask_0 = (p_g_offsets_0 >= 0) & (p_g_offsets_0 < (T))
    b_g = tl.load(p_g, mask=p_g_mask_0, other=0)
    # A later substep has decayed at least as much; clamping the noise of equal sums keeps 1.
    b_A = b_A * tl.exp(tl.minimum(b_g[:, None] - b_g[None, :], 0.0))

    b_A = tl.where(o_t[:, None] > o_t[None, :], b_A, 0)
    p_A_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_A_offsets_1 = (0) + tl.arange(0, BT)
    p_A = (
        (A + (bos * H + i_h) * BT)
        + p_A_offsets_0[:, None].to(tl.int64) * (BT * H)
        + p_A_offsets_1[None, :].to(tl.int64) * (1)
    )
    p_A_mask_0 = (p_A_offsets_0 >= 0) & (p_A_offsets_0 < (T))
    p_A_mask_1 = (p_A_offsets_1 >= 0) & (p_A_offsets_1 < (BT))
    tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=p_A_mask_0[:, None] & p_A_mask_1[None, :])


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    h0_i,
    cu_seqlens,
    chunk_offsets,
    T,
    stride_h0,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Store each chunk's starting state in `h`, the chunk's new values in `v_new` and the
    sequence's final state back into its row of `h0`."""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    # [BK, BV]
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    h += (boh * H + i_h).to(tl.int64) * K * V
    v += (bos * H + i_h) * V
    k += (bos * H + i_h) * K
    w += (bos * H + i_h) * K
    v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * K * V
    stride_k = H * K
    stride_w = H * K
    state_index = tl.load(h0_i + i_n).to(tl.int64)
    h0 = h0 + state_index * stride_h0 + i_h * K * V
    ht = h0

    # load initial state
    # Pool layout [slots, HV, V, K], K innermost: logical block (K, V) but K has
    # stride 1 and V has stride K.
    p_h0_1_offsets_0 = (0) + tl.arange(0, 64)
    p_h0_1_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_h0_1 = (
        (h0)
        + p_h0_1_offsets_0[:, None].to(tl.int64) * (1)
        + p_h0_1_offsets_1[None, :].to(tl.int64) * (K)
    )
    p_h0_1_mask_0 = (p_h0_1_offsets_0 >= 0) & (p_h0_1_offsets_0 < (K))
    p_h0_1_mask_1 = (p_h0_1_offsets_1 >= 0) & (p_h0_1_offsets_1 < (V))
    b_h1 += tl.load(p_h0_1, mask=p_h0_1_mask_0[:, None] & p_h0_1_mask_1[None, :], other=0).to(
        tl.float32
    )
    if K > 64:
        p_h0_2_offsets_0 = (64) + tl.arange(0, 64)
        p_h0_2_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h0_2 = (
            (h0)
            + p_h0_2_offsets_0[:, None].to(tl.int64) * (1)
            + p_h0_2_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_h0_2_mask_0 = (p_h0_2_offsets_0 >= 0) & (p_h0_2_offsets_0 < (K))
        p_h0_2_mask_1 = (p_h0_2_offsets_1 >= 0) & (p_h0_2_offsets_1 < (V))
        b_h2 += tl.load(p_h0_2, mask=p_h0_2_mask_0[:, None] & p_h0_2_mask_1[None, :], other=0).to(
            tl.float32
        )
    if K > 128:
        p_h0_3_offsets_0 = (128) + tl.arange(0, 64)
        p_h0_3_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h0_3 = (
            (h0)
            + p_h0_3_offsets_0[:, None].to(tl.int64) * (1)
            + p_h0_3_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_h0_3_mask_0 = (p_h0_3_offsets_0 >= 0) & (p_h0_3_offsets_0 < (K))
        p_h0_3_mask_1 = (p_h0_3_offsets_1 >= 0) & (p_h0_3_offsets_1 < (V))
        b_h3 += tl.load(p_h0_3, mask=p_h0_3_mask_0[:, None] & p_h0_3_mask_1[None, :], other=0).to(
            tl.float32
        )
    if K > 192:
        p_h0_4_offsets_0 = (192) + tl.arange(0, 64)
        p_h0_4_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h0_4 = (
            (h0)
            + p_h0_4_offsets_0[:, None].to(tl.int64) * (1)
            + p_h0_4_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_h0_4_mask_0 = (p_h0_4_offsets_0 >= 0) & (p_h0_4_offsets_0 < (K))
        p_h0_4_mask_1 = (p_h0_4_offsets_1 >= 0) & (p_h0_4_offsets_1 < (V))
        b_h4 += tl.load(p_h0_4, mask=p_h0_4_mask_0[:, None] & p_h0_4_mask_1[None, :], other=0).to(
            tl.float32
        )

    # main recurrence
    for i_t in range(NT):
        p_h1_offsets_0 = (0) + tl.arange(0, 64)
        p_h1_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h1 = (
            (h + i_t * stride_h)
            + p_h1_offsets_0[:, None].to(tl.int64) * (V)
            + p_h1_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_h1_mask_0 = (p_h1_offsets_0 >= 0) & (p_h1_offsets_0 < (K))
        p_h1_mask_1 = (p_h1_offsets_1 >= 0) & (p_h1_offsets_1 < (V))
        tl.store(
            p_h1, b_h1.to(p_h1.dtype.element_ty), mask=p_h1_mask_0[:, None] & p_h1_mask_1[None, :]
        )
        if K > 64:
            p_h2_offsets_0 = (64) + tl.arange(0, 64)
            p_h2_offsets_1 = (i_v * BV) + tl.arange(0, BV)
            p_h2 = (
                (h + i_t * stride_h)
                + p_h2_offsets_0[:, None].to(tl.int64) * (V)
                + p_h2_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_h2_mask_0 = (p_h2_offsets_0 >= 0) & (p_h2_offsets_0 < (K))
            p_h2_mask_1 = (p_h2_offsets_1 >= 0) & (p_h2_offsets_1 < (V))
            tl.store(
                p_h2,
                b_h2.to(p_h2.dtype.element_ty),
                mask=p_h2_mask_0[:, None] & p_h2_mask_1[None, :],
            )
        if K > 128:
            p_h3_offsets_0 = (128) + tl.arange(0, 64)
            p_h3_offsets_1 = (i_v * BV) + tl.arange(0, BV)
            p_h3 = (
                (h + i_t * stride_h)
                + p_h3_offsets_0[:, None].to(tl.int64) * (V)
                + p_h3_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_h3_mask_0 = (p_h3_offsets_0 >= 0) & (p_h3_offsets_0 < (K))
            p_h3_mask_1 = (p_h3_offsets_1 >= 0) & (p_h3_offsets_1 < (V))
            tl.store(
                p_h3,
                b_h3.to(p_h3.dtype.element_ty),
                mask=p_h3_mask_0[:, None] & p_h3_mask_1[None, :],
            )
        if K > 192:
            p_h4_offsets_0 = (192) + tl.arange(0, 64)
            p_h4_offsets_1 = (i_v * BV) + tl.arange(0, BV)
            p_h4 = (
                (h + i_t * stride_h)
                + p_h4_offsets_0[:, None].to(tl.int64) * (V)
                + p_h4_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_h4_mask_0 = (p_h4_offsets_0 >= 0) & (p_h4_offsets_0 < (K))
            p_h4_mask_1 = (p_h4_offsets_1 >= 0) & (p_h4_offsets_1 < (V))
            tl.store(
                p_h4,
                b_h4.to(p_h4.dtype.element_ty),
                mask=p_h4_mask_0[:, None] & p_h4_mask_1[None, :],
            )

        p_v_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_v_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_v = (
            (v)
            + p_v_offsets_0[:, None].to(tl.int64) * (stride_v)
            + p_v_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_v_mask_0 = (p_v_offsets_0 >= 0) & (p_v_offsets_0 < (T))
        p_v_mask_1 = (p_v_offsets_1 >= 0) & (p_v_offsets_1 < (V))
        b_v_new = tl.zeros([BT, BV], dtype=tl.float32)
        p_w_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_w_offsets_1 = (0) + tl.arange(0, 64)
        p_w = (
            (w)
            + p_w_offsets_0[:, None].to(tl.int64) * (stride_w)
            + p_w_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_w_mask_0 = (p_w_offsets_0 >= 0) & (p_w_offsets_0 < (T))
        p_w_mask_1 = (p_w_offsets_1 >= 0) & (p_w_offsets_1 < (K))
        b_w = tl.load(p_w, mask=p_w_mask_0[:, None] & p_w_mask_1[None, :], other=0)
        b_v_new += tl.dot(b_w, b_h1.to(b_w.dtype))
        if K > 64:
            p_w_offsets_0 = (i_t * BT) + tl.arange(0, BT)
            p_w_offsets_1 = (64) + tl.arange(0, 64)
            p_w = (
                (w)
                + p_w_offsets_0[:, None].to(tl.int64) * (stride_w)
                + p_w_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_w_mask_0 = (p_w_offsets_0 >= 0) & (p_w_offsets_0 < (T))
            p_w_mask_1 = (p_w_offsets_1 >= 0) & (p_w_offsets_1 < (K))
            b_w = tl.load(p_w, mask=p_w_mask_0[:, None] & p_w_mask_1[None, :], other=0)
            b_v_new += tl.dot(b_w, b_h2.to(b_w.dtype))
        if K > 128:
            p_w_offsets_0 = (i_t * BT) + tl.arange(0, BT)
            p_w_offsets_1 = (128) + tl.arange(0, 64)
            p_w = (
                (w)
                + p_w_offsets_0[:, None].to(tl.int64) * (stride_w)
                + p_w_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_w_mask_0 = (p_w_offsets_0 >= 0) & (p_w_offsets_0 < (T))
            p_w_mask_1 = (p_w_offsets_1 >= 0) & (p_w_offsets_1 < (K))
            b_w = tl.load(p_w, mask=p_w_mask_0[:, None] & p_w_mask_1[None, :], other=0)
            b_v_new += tl.dot(b_w, b_h3.to(b_w.dtype))
        if K > 192:
            p_w_offsets_0 = (i_t * BT) + tl.arange(0, BT)
            p_w_offsets_1 = (192) + tl.arange(0, 64)
            p_w = (
                (w)
                + p_w_offsets_0[:, None].to(tl.int64) * (stride_w)
                + p_w_offsets_1[None, :].to(tl.int64) * (1)
            )
            p_w_mask_0 = (p_w_offsets_0 >= 0) & (p_w_offsets_0 < (T))
            p_w_mask_1 = (p_w_offsets_1 >= 0) & (p_w_offsets_1 < (K))
            b_w = tl.load(p_w, mask=p_w_mask_0[:, None] & p_w_mask_1[None, :], other=0)
            b_v_new += tl.dot(b_w, b_h4.to(b_w.dtype))
        b_v_new = -b_v_new + tl.load(p_v, mask=p_v_mask_0[:, None] & p_v_mask_1[None, :], other=0)

        p_v_new_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_v_new_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_v_new = (
            (v_new)
            + p_v_new_offsets_0[:, None].to(tl.int64) * (stride_v)
            + p_v_new_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_v_new_mask_0 = (p_v_new_offsets_0 >= 0) & (p_v_new_offsets_0 < (T))
        p_v_new_mask_1 = (p_v_new_offsets_1 >= 0) & (p_v_new_offsets_1 < (V))
        tl.store(
            p_v_new,
            b_v_new.to(p_v_new.dtype.element_ty),
            mask=p_v_new_mask_0[:, None] & p_v_new_mask_1[None, :],
        )

        last_idx = min((i_t + 1) * BT, T) - 1
        b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
        p_g_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_g = (g + bos * H + i_h) + p_g_offsets_0.to(tl.int64) * (H)
        p_g_mask_0 = (p_g_offsets_0 >= 0) & (p_g_offsets_0 < (T))
        b_g = tl.load(p_g, mask=p_g_mask_0, other=0)
        # The chunk's last substep has decayed at least as much as each of its substeps.
        b_v_new = b_v_new * tl.exp(tl.minimum(b_g_last - b_g, 0.0))[:, None]
        b_g_last = tl.exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        if K > 64:
            b_h2 = b_h2 * b_g_last
        if K > 128:
            b_h3 = b_h3 * b_g_last
        if K > 192:
            b_h4 = b_h4 * b_g_last
        b_v_new = b_v_new.to(k.dtype.element_ty)
        p_k_offsets_0 = (0) + tl.arange(0, 64)
        p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
        p_k = (
            (k)
            + p_k_offsets_0[:, None].to(tl.int64) * (1)
            + p_k_offsets_1[None, :].to(tl.int64) * (stride_k)
        )
        p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
        p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
        b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
        b_h1 += tl.dot(b_k, b_v_new)
        if K > 64:
            p_k_offsets_0 = (64) + tl.arange(0, 64)
            p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
            p_k = (
                (k)
                + p_k_offsets_0[:, None].to(tl.int64) * (1)
                + p_k_offsets_1[None, :].to(tl.int64) * (stride_k)
            )
            p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
            p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
            b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
            b_h2 += tl.dot(b_k, b_v_new)
        if K > 128:
            p_k_offsets_0 = (128) + tl.arange(0, 64)
            p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
            p_k = (
                (k)
                + p_k_offsets_0[:, None].to(tl.int64) * (1)
                + p_k_offsets_1[None, :].to(tl.int64) * (stride_k)
            )
            p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
            p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
            b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
            b_h3 += tl.dot(b_k, b_v_new)
        if K > 192:
            p_k_offsets_0 = (192) + tl.arange(0, 64)
            p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
            p_k = (
                (k)
                + p_k_offsets_0[:, None].to(tl.int64) * (1)
                + p_k_offsets_1[None, :].to(tl.int64) * (stride_k)
            )
            p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
            p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
            b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
            b_h4 += tl.dot(b_k, b_v_new)

    # epilogue: the final state goes back to its row, in the pool dtype, rounded once.
    p_ht_offsets_0 = (0) + tl.arange(0, 64)
    p_ht_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_ht = (
        (ht)
        + p_ht_offsets_0[:, None].to(tl.int64) * (1)
        + p_ht_offsets_1[None, :].to(tl.int64) * (K)
    )
    p_ht_mask_0 = (p_ht_offsets_0 >= 0) & (p_ht_offsets_0 < (K))
    p_ht_mask_1 = (p_ht_offsets_1 >= 0) & (p_ht_offsets_1 < (V))
    tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=p_ht_mask_0[:, None] & p_ht_mask_1[None, :])
    if K > 64:
        p_ht_offsets_0 = (64) + tl.arange(0, 64)
        p_ht_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_ht = (
            (ht)
            + p_ht_offsets_0[:, None].to(tl.int64) * (1)
            + p_ht_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_ht_mask_0 = (p_ht_offsets_0 >= 0) & (p_ht_offsets_0 < (K))
        p_ht_mask_1 = (p_ht_offsets_1 >= 0) & (p_ht_offsets_1 < (V))
        tl.store(
            p_ht, b_h2.to(p_ht.dtype.element_ty), mask=p_ht_mask_0[:, None] & p_ht_mask_1[None, :]
        )
    if K > 128:
        p_ht_offsets_0 = (128) + tl.arange(0, 64)
        p_ht_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_ht = (
            (ht)
            + p_ht_offsets_0[:, None].to(tl.int64) * (1)
            + p_ht_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_ht_mask_0 = (p_ht_offsets_0 >= 0) & (p_ht_offsets_0 < (K))
        p_ht_mask_1 = (p_ht_offsets_1 >= 0) & (p_ht_offsets_1 < (V))
        tl.store(
            p_ht, b_h3.to(p_ht.dtype.element_ty), mask=p_ht_mask_0[:, None] & p_ht_mask_1[None, :]
        )
    if K > 192:
        p_ht_offsets_0 = (192) + tl.arange(0, 64)
        p_ht_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_ht = (
            (ht)
            + p_ht_offsets_0[:, None].to(tl.int64) * (1)
            + p_ht_offsets_1[None, :].to(tl.int64) * (K)
        )
        p_ht_mask_0 = (p_ht_offsets_0 >= 0) & (p_ht_offsets_0 < (K))
        p_ht_mask_1 = (p_ht_offsets_1 >= 0) & (p_ht_offsets_1 < (V))
        tl.store(
            p_ht, b_h4.to(p_ht.dtype.element_ty), mask=p_ht_mask_0[:, None] & p_ht_mask_1[None, :]
        )


@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_t, i_h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_tg = i_t
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
    )
    bos, eos = tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T = eos - bos
    if i_t * BT >= T:
        return

    # offset calculation
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_q_offsets_1 = (i_k * BK) + tl.arange(0, BK)
        p_q = (
            (q)
            + p_q_offsets_0[:, None].to(tl.int64) * (H * K)
            + p_q_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_q_mask_0 = (p_q_offsets_0 >= 0) & (p_q_offsets_0 < (T))
        p_q_mask_1 = (p_q_offsets_1 >= 0) & (p_q_offsets_1 < (K))
        p_k_offsets_0 = (i_k * BK) + tl.arange(0, BK)
        p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
        p_k = (
            (k)
            + p_k_offsets_0[:, None].to(tl.int64) * (1)
            + p_k_offsets_1[None, :].to(tl.int64) * (H * K)
        )
        p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
        p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
        p_h_offsets_0 = (i_k * BK) + tl.arange(0, BK)
        p_h_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h = (
            (h)
            + p_h_offsets_0[:, None].to(tl.int64) * (V)
            + p_h_offsets_1[None, :].to(tl.int64) * (1)
        )
        p_h_mask_0 = (p_h_offsets_0 >= 0) & (p_h_offsets_0 < (K))
        p_h_mask_1 = (p_h_offsets_1 >= 0) & (p_h_offsets_1 < (V))
        # [BT, BK]
        b_q = tl.load(p_q, mask=p_q_mask_0[:, None] & p_q_mask_1[None, :], other=0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=p_k_mask_0[:, None] & p_k_mask_1[None, :], other=0)
        # [BK, BV]
        b_h = tl.load(p_h, mask=p_h_mask_0[:, None] & p_h_mask_1[None, :], other=0)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    g += bos * H + i_h
    p_g_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_g = (g) + p_g_offsets_0.to(tl.int64) * (H)
    p_g_mask_0 = (p_g_offsets_0 >= 0) & (p_g_offsets_0 < (T))
    b_g = tl.load(p_g, mask=p_g_mask_0, other=0)
    b_o = b_o * tl.exp(b_g)[:, None]
    # A substep has decayed at least as much as each earlier one in its chunk.
    b_A = b_A * tl.exp(tl.minimum(b_g[:, None] - b_g[None, :], 0.0))

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_A = tl.where(m_A, b_A, 0)

    p_v_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_v_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_v = (
        (v)
        + p_v_offsets_0[:, None].to(tl.int64) * (H * V)
        + p_v_offsets_1[None, :].to(tl.int64) * (1)
    )
    p_v_mask_0 = (p_v_offsets_0 >= 0) & (p_v_offsets_0 < (T))
    p_v_mask_1 = (p_v_offsets_1 >= 0) & (p_v_offsets_1 < (V))
    p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_o_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_o = (
        (o)
        + p_o_offsets_0[:, None].to(tl.int64) * (H * V)
        + p_o_offsets_1[None, :].to(tl.int64) * (1)
    )
    p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
    p_o_mask_1 = (p_o_offsets_1 >= 0) & (p_o_offsets_1 < (V))
    b_v = tl.load(p_v, mask=p_v_mask_0[:, None] & p_v_mask_1[None, :], other=0)

    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=p_o_mask_0[:, None] & p_o_mask_1[None, :])


def chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    state: torch.Tensor,
    slots: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Run the chunked recurrence; the arguments and result are those of the recurrent op.

    Each table has `cdiv(rows, size) + requests` rows, at least the chunks of any split of the
    rows into that many sequences, so every size here comes from a shape and nothing is read
    back to the host.
    """
    _, rows, heads, dk = k.shape
    dv = v.shape[-1]
    requests = cu_seqlens.shape[0] - 1
    chunks = triton.cdiv(rows, CHUNK) + requests
    blocks = triton.cdiv(rows, BLOCK) + requests
    chunk_table = torch.empty(chunks, 2, dtype=torch.int32, device=q.device)
    block_table = torch.empty(blocks, 2, dtype=torch.int32, device=q.device)
    chunk_offsets = torch.empty(requests + 1, dtype=torch.int32, device=q.device)
    chunk_tables[(requests + 1,)](
        cu_seqlens,
        chunk_table,
        block_table,
        chunk_offsets,
        requests,
        chunks,
        blocks,
        triton.cdiv(rows, BLOCK),
        LANES=256,
        num_warps=4,
        num_stages=3,
    )
    q = l2norm_fwd(q)
    k = l2norm_fwd(k)
    g = g.float()
    g_cumsum = torch.empty_like(g)
    chunk_local_cumsum_scalar_kernel[(chunks, heads)](
        s=g,
        o=g_cumsum,
        scale=None,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_table,
        T=rows,
        B=1,
        H=heads,
        BT=CHUNK,
        HEAD_FIRST=False,
        REVERSE=False,
        num_warps=8,
        num_stages=3,
    )
    A = torch.empty(1, rows, heads, CHUNK, device=q.device, dtype=torch.float32)
    chunk_scaled_dot_kkt_fwd_kernel[(chunks, heads)](
        k,
        beta,
        g_cumsum,
        A,
        cu_seqlens,
        chunk_table,
        rows,
        H=heads,
        K=dk,
        BT=CHUNK,
        BK=KKT_BK,
        num_warps=KKT_WARPS,
        num_stages=KKT_STAGES,
    )
    Ad = torch.empty(1, rows, heads, BLOCK, device=q.device, dtype=torch.float32)
    solve_tril_16x16_kernel[(blocks, heads)](
        A=A,
        Ad=Ad,
        cu_seqlens=cu_seqlens,
        chunk_indices=block_table,
        T=rows,
        H=heads,
        BT=CHUNK,
        num_warps=1,
        num_stages=4,
    )
    Ai = torch.empty(1, rows, heads, CHUNK, device=q.device, dtype=k.dtype)
    merge_16x16_to_64x64_inverse_kernel[(chunks, heads)](
        A=A,
        Ad=Ad,
        Ai=Ai,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_table,
        T=rows,
        H=heads,
        BT=CHUNK,
        num_warps=4,
        num_stages=3,
    )
    del A, Ad
    w = k.new_empty(1, rows, heads, dk)
    u = torch.empty_like(v)
    recompute_w_u_fwd_kernel[(chunks, heads)](
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=Ai,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_table,
        T=rows,
        H=heads,
        Hg=heads,
        K=dk,
        V=dv,
        BT=CHUNK,
        BK=64,
        BV=64,
        num_warps=4,
        num_stages=3,
    )
    h = k.new_empty(1, chunks, heads, dk, dv)
    v_new = torch.empty_like(u)
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[(triton.cdiv(dv, STATE_BV), requests * heads)](
        k,
        u,
        w,
        v_new,
        g_cumsum,
        h,
        state,
        slots,
        cu_seqlens,
        chunk_offsets,
        rows,
        state.stride(0),
        H=heads,
        K=dk,
        V=dv,
        BT=CHUNK,
        BV=STATE_BV,
        num_warps=STATE_WARPS,
        num_stages=STATE_STAGES,
    )
    del w, u
    o = torch.empty_like(v)
    chunk_fwd_kernel_o[(triton.cdiv(dv, OUTPUT_BV), chunks, heads)](
        q,
        k,
        v_new,
        h,
        g_cumsum,
        o,
        cu_seqlens,
        chunk_table,
        scale,
        rows,
        H=heads,
        K=dk,
        V=dv,
        BT=CHUNK,
        BK=OUTPUT_BK,
        BV=OUTPUT_BV,
        num_warps=OUTPUT_WARPS,
        num_stages=OUTPUT_STAGES,
    )
    return o
