# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Causal SM103 context attention with BF16 operands and FP32 split outputs and normalizers."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _context_partials(
    Q_ptr,  # bf16 [T, H_Q, D] (non-contiguous row stride allowed)
    k_desc,
    v_desc,
    TileMeta_ptr,  # int32 [N_TILES, 6]: (q0, q_len, kv_len, k_base, q_glob, q_compact)
    PartO_ptr,  # fp32 [Q_COMPACT_TOT, H_Q, NUM_SPLITS, D]
    PartLSE_ptr,  # fp32 [Q_COMPACT_TOT, H_Q, NUM_SPLITS]
    q_stride_m,
    q_stride_h,
    po_stride_q,
    po_stride_h,
    po_stride_s,
    pl_stride_q,
    pl_stride_h,
    sm_scale,
    NUM_SPLITS: tl.constexpr,
    H_Q: tl.constexpr,
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WARP_SPEC: tl.constexpr = False,
):
    pid_t = tl.program_id(0)
    pid_s = tl.program_id(1)

    meta_base = pid_t * 6
    q0 = tl.load(TileMeta_ptr + meta_base + 0)
    q_len = tl.load(TileMeta_ptr + meta_base + 1)
    kv_len = tl.load(TileMeta_ptr + meta_base + 2)
    k_base = tl.load(TileMeta_ptr + meta_base + 3)
    q_glob = tl.load(TileMeta_ptr + meta_base + 4)
    q_compact = tl.load(TileMeta_ptr + meta_base + 5)

    kv_start_q = kv_len - q_len
    max_kv_for_block = kv_start_q + tl.minimum(q0 + BLOCK_Q, q_len)

    total_blocks = tl.cdiv(max_kv_for_block, BLOCK_N)
    blocks_per_split = tl.cdiv(total_blocks, NUM_SPLITS)
    b_start = pid_s * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, total_blocks)

    M: tl.constexpr = BLOCK_Q * H_Q
    offs_m = tl.arange(0, M)
    offs_q_rel = offs_m // H_Q
    offs_h = offs_m % H_Q
    offs_q_local = q0 + offs_q_rel
    q_mask = offs_q_local < q_len
    offs_d = tl.arange(0, D)

    q_row_idx = (q_glob + offs_q_local).to(tl.int64)
    q_ptrs = (
        Q_ptr
        + q_row_idx[:, None] * q_stride_m
        + offs_h[:, None].to(tl.int64) * q_stride_h
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    m_i = tl.full([M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([M], dtype=tl.float32)
    acc = tl.zeros([M, D], dtype=tl.float32)

    q_kv_pos = kv_start_q + offs_q_local
    scale_log2 = sm_scale * 1.4426950408889634
    offs_n = tl.arange(0, BLOCK_N)

    full_unmasked_end = tl.minimum(b_end, (kv_start_q + q0 + 1) // BLOCK_N)

    if WARP_SPEC:
        for b in tl.range(b_start, full_unmasked_end, warp_specialize=True):
            kv_off = b * BLOCK_N
            k = k_desc.load([k_base + kv_off, 0])
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1) * scale_log2)
            p = tl.math.exp2(qk * scale_log2 - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]
            v = v_desc.load([k_base + kv_off, 0])
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_ij

        tail_start = tl.maximum(b_start, full_unmasked_end)
        if tail_start < b_end:
            m_t = tl.full([M], -float("inf"), dtype=tl.float32)
            l_t = tl.zeros([M], dtype=tl.float32)
            acc_t = tl.zeros([M, D], dtype=tl.float32)
            for b in range(tail_start, b_end):
                kv_off = b * BLOCK_N
                k = k_desc.load([k_base + kv_off, 0])
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
                kv_pos = kv_off + offs_n
                in_kv = kv_pos < kv_len
                valid = (kv_pos[None, :] <= q_kv_pos[:, None]) & in_kv[None, :]
                qk = tl.where(valid, qk, -float("inf"))
                m_ij = tl.maximum(m_t, tl.max(qk, axis=1))
                alpha = tl.where(m_ij == -float("inf"), 0.0, tl.math.exp2(m_t - m_ij))
                p = tl.where(m_ij[:, None] == -float("inf"), 0.0, tl.math.exp2(qk - m_ij[:, None]))
                l_t = l_t * alpha + tl.sum(p, axis=1)
                v = v_desc.load([k_base + kv_off, 0])
                v = tl.where(in_kv[:, None], v, 0.0)
                acc_t = acc_t * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
                m_t = m_ij
            m_new = tl.maximum(m_i, m_t)
            a1 = tl.where(m_i > -float("inf"), tl.math.exp2(m_i - m_new), 0.0)
            a2 = tl.where(m_t > -float("inf"), tl.math.exp2(m_t - m_new), 0.0)
            acc = acc * a1[:, None] + acc_t * a2[:, None]
            l_i = l_i * a1 + l_t * a2
            m_i = m_new
    else:
        for b in range(b_start, full_unmasked_end):
            kv_off = b * BLOCK_N
            k = k_desc.load([k_base + kv_off, 0])
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([k_base + kv_off, 0])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

        tail_start = tl.maximum(b_start, full_unmasked_end)
        for b in range(tail_start, b_end):
            kv_off = b * BLOCK_N
            k = k_desc.load([k_base + kv_off, 0])
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale_log2
            kv_pos = kv_off + offs_n
            in_kv = kv_pos < kv_len
            valid = (kv_pos[None, :] <= q_kv_pos[:, None]) & in_kv[None, :]
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.where(m_ij == -float("inf"), 0.0, tl.math.exp2(m_i - m_ij))
            p = tl.where(m_ij[:, None] == -float("inf"), 0.0, tl.math.exp2(qk - m_ij[:, None]))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = v_desc.load([k_base + kv_off, 0])
            v = tl.where(in_kv[:, None], v, 0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_fp32 = acc * inv_l[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))

    compact_row = (q_compact + offs_q_local).to(tl.int64)
    po_ptrs = (
        PartO_ptr
        + compact_row[:, None] * po_stride_q
        + offs_h[:, None].to(tl.int64) * po_stride_h
        + pid_s * po_stride_s
        + offs_d[None, :]
    )
    pl_ptrs = PartLSE_ptr + compact_row * pl_stride_q + offs_h.to(tl.int64) * pl_stride_h + pid_s
    tl.store(po_ptrs, out_fp32, mask=q_mask[:, None])
    tl.store(pl_ptrs, lse, mask=q_mask)


@triton.jit
def _merge_context(
    PartO_ptr,  # fp32 [Q_COMPACT_TOT, H_Q, NUM_SPLITS, D]
    PartLSE_ptr,  # fp32 [Q_COMPACT_TOT, H_Q, NUM_SPLITS]
    ReduceRow_ptr,  # int32 [Q_COMPACT_TOT]: destination global row in Out
    Out_ptr,  # bf16 [T, H_Q, D]
    po_stride_q,
    po_stride_h,
    po_stride_s,
    pl_stride_q,
    pl_stride_h,
    o_stride_q,
    o_stride_h,
    NUM_SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    D: tl.constexpr,
):
    qid = tl.program_id(0)
    hid = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS_POW2)
    s_mask = offs_s < NUM_SPLITS
    lse = tl.load(
        PartLSE_ptr + qid.to(tl.int64) * pl_stride_q + hid.to(tl.int64) * pl_stride_h + offs_s,
        mask=s_mask,
        other=-float("inf"),
    )
    m_max = tl.max(lse, axis=0)
    w = tl.where(s_mask & (lse > -float("inf")), tl.math.exp2(lse - m_max), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)
    offs_d = tl.arange(0, D)
    po_ptrs = (
        PartO_ptr
        + qid.to(tl.int64) * po_stride_q
        + hid.to(tl.int64) * po_stride_h
        + offs_s[:, None].to(tl.int64) * po_stride_s
        + offs_d[None, :]
    )
    po = tl.load(po_ptrs, mask=s_mask[:, None], other=0.0)
    out = tl.sum(po * w_norm[:, None], axis=0)
    dst_row = tl.load(ReduceRow_ptr + qid).to(tl.int64)
    tl.store(
        Out_ptr + dst_row * o_stride_q + hid.to(tl.int64) * o_stride_h + offs_d, out.to(tl.bfloat16)
    )


def split_context(
    q,
    key: TensorDescriptor,
    value: TensorDescriptor,
    tiles,
    rows,
    out,
    part,
    lse,
    splits: int,
    block_q: int,
):
    n = rows.numel()
    heads = q.size(1)
    dim = q.size(2)
    po = part[: n * splits].view(n, heads, splits, dim)
    pl = lse[: n * splits].view(n, heads, splits)
    warp_specialize = block_q * heads >= 128
    _context_partials[(tiles.size(0), splits)](
        q,
        key,
        value,
        tiles,
        po,
        pl,
        q.stride(0),
        q.stride(1),
        *po.stride()[:3],
        *pl.stride()[:2],
        dim**-0.5,
        NUM_SPLITS=splits,
        H_Q=heads,
        D=dim,
        BLOCK_Q=block_q,
        BLOCK_N=128,
        WARP_SPEC=warp_specialize,
        num_warps=8 if block_q * heads >= 64 else 4,
        num_stages=2 if warp_specialize else 3,
    )
    _merge_context[(n, heads)](
        po,
        pl,
        rows,
        out,
        *po.stride()[:3],
        *pl.stride()[:2],
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=splits,
        SPLITS_POW2=max(2, triton.next_power_of_2(splits)),
        D=dim,
        num_warps=4,
    )
    return out
