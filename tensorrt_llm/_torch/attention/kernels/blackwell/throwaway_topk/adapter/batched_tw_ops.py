# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Triton pack, validate, clamp, and unpad kernels for batched ThrowawayPrefillTopK.

Supports MXFP4 D=128 inputs. Each request is aligned to an 8-row Q boundary
(matching K1 block_q=8 and K2/K4 block_q=4 for H32, or two K1/K2/K4 blocks for
H64) and a 256-key K boundary (matching K2 SPLIT_KV=256 and UTCCP 128-key scale
atoms), preventing cross-request Q-tile straddling. K1..K4 execute in global
K-stage index space and unpad_out converts valid indices back to request-local
coordinates.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_UE8M0_BYTE = tl.constexpr(159)
_MIN_VALID_WEIGHT_ABS = tl.constexpr(2.0**-125)


@triton.jit
def _has_bad_ue8m0(packed_scales):
    """Return True where any of the 4 packed UE8M0 scale bytes exceeds 159."""
    return (
        ((packed_scales & 0xFF) > _MAX_UE8M0_BYTE)
        | (((packed_scales >> 8) & 0xFF) > _MAX_UE8M0_BYTE)
        | (((packed_scales >> 16) & 0xFF) > _MAX_UE8M0_BYTE)
        | (((packed_scales >> 24) & 0xFF) > _MAX_UE8M0_BYTE)
    )


@triton.jit(do_not_specialize=["num_qblocks"])
def _pack_q_meta_validate_kernel(
    q_src_ptr,  # [total_q, NUM_HEADS, 64] uint8 -> viewed as int32 [total_q, NUM_HEADS * 16]
    qsf_src_ptr,  # [total_q, NUM_HEADS] int32
    w_src_ptr,  # [total_q, NUM_HEADS] fp32
    q_dst_ptr,  # [max_chunk, NUM_HEADS, 64] uint8 -> viewed as int32 [max_chunk, NUM_HEADS * 16]
    qsf_dst_ptr,  # [max_chunk, NUM_HEADS] int32
    w_dst_ptr,  # [max_chunk, NUM_HEADS] fp32
    starts_ptr,  # [max_chunk] int32
    ends_ptr,  # [max_chunk] int32
    score_ends_ptr,  # [max_chunk] int32
    qb_meta_ptr,  # [num_qblocks, 6] int32: (q_src_base, valid_rows, qs_base, pw, k_dst, vis_last)
    bad_flag_ptr,  # [1] int32
    num_qblocks,
    NUM_HEADS: tl.constexpr,
    CR: tl.constexpr,
    TOP_K: tl.constexpr,
):
    qb = tl.program_id(0)
    if qb >= num_qblocks:
        return
    base = qb * 6
    q_src_base = tl.load(qb_meta_ptr + base + 0)
    valid_rows = tl.load(qb_meta_ptr + base + 1)
    qs_base = tl.load(qb_meta_ptr + base + 2)
    pw = tl.load(qb_meta_ptr + base + 3)
    k_dst = tl.load(qb_meta_ptr + base + 4)
    vis_last = tl.load(qb_meta_ptr + base + 5)

    dst_base = qb * 8
    r_offs = tl.arange(0, 8)
    is_real = r_offs < valid_rows

    # Compute causal bounds for the 8 rows in this Q-block.
    # For padded rows inside an active 4-row sub-block (K2/K4 block_q=4), set
    # start=end=score_end=k_dst+vis_last so K2/K4 see the sub-block's true upper
    # bound on the trailing row while padded rows stay empty (no candidates or recovery).
    # An entirely padded second sub-block (r >= 4 when valid_rows <= 4) uses [k_dst, k_dst)
    # so K2/K4 skip it with zero work.
    vis = tl.minimum(pw, (qs_base + r_offs + 1) // CR)
    vis = tl.maximum(vis, 0)
    sub_active = (r_offs < 4) | (valid_rows > 4)
    pad_bound = tl.where(sub_active & (vis_last > TOP_K), k_dst + vis_last, k_dst)
    row_starts = tl.where(is_real, k_dst, pad_bound)
    row_ends = tl.where(is_real, k_dst + vis, pad_bound)
    sc_real = tl.where(vis > TOP_K, k_dst + vis, k_dst)
    row_score_ends = tl.where(is_real, sc_real, pad_bound)

    tl.store(starts_ptr + dst_base + r_offs, row_starts)
    tl.store(ends_ptr + dst_base + r_offs, row_ends)
    tl.store(score_ends_ptr + dst_base + r_offs, row_score_ends)

    # Copy and validate q_scale [8, NUM_HEADS] int32 and weights [8, NUM_HEADS] fp32.
    h_offs = tl.arange(0, NUM_HEADS)
    src_h = (q_src_base + r_offs[:, None]).to(tl.int64) * NUM_HEADS + h_offs[None, :]
    dst_h = (dst_base + r_offs[:, None]).to(tl.int64) * NUM_HEADS + h_offs[None, :]
    real_2d = is_real[:, None]

    qsf_val = tl.load(qsf_src_ptr + src_h, mask=real_2d, other=0x7F7F7F7F)
    tl.store(qsf_dst_ptr + dst_h, qsf_val)

    w_val = tl.load(w_src_ptr + src_h, mask=real_2d, other=0.0)
    tl.store(w_dst_ptr + dst_h, w_val)

    # Fast-path numerical validation (matches SelectivePrefillMetadata):
    # each UE8M0 scale byte <= 159, and |w| == 0 or (2^-125 <= |w| < inf).
    qsf_bad = _has_bad_ue8m0(qsf_val) & real_2d

    w_abs = tl.abs(w_val)
    w_good = ((w_abs == 0.0) | (w_abs >= _MIN_VALID_WEIGHT_ABS)) & (w_abs < float("inf"))
    w_bad = (~w_good) & real_2d

    any_bad = tl.sum((qsf_bad | w_bad).to(tl.int32))
    if any_bad != 0:
        tl.atomic_or(bad_flag_ptr, 1)

    # Copy Q data: 8 rows x (NUM_HEADS * 16) int32 (64 bytes per head for MXFP4 D=128).
    row_i32: tl.constexpr = NUM_HEADS * 16
    c_offs = tl.arange(0, row_i32)
    for r in tl.static_range(8):
        dst_r = dst_base + r
        if r < valid_rows:
            src_r = q_src_base + r
            q_row = tl.load(q_src_ptr + src_r.to(tl.int64) * row_i32 + c_offs)
            tl.store(q_dst_ptr + dst_r.to(tl.int64) * row_i32 + c_offs, q_row)
        else:
            tl.store(
                q_dst_ptr + dst_r.to(tl.int64) * row_i32 + c_offs,
                tl.zeros([row_i32], dtype=tl.int32),
            )


@triton.jit(do_not_specialize=["num_kblocks"])
def _pack_k_validate_kernel(
    k_src_ptr,  # [total_k_in, 64] uint8 -> int32 [total_k_in, 16]
    ksf_src_ptr,  # [total_k_in] int32
    k_dst_ptr,  # [num_keys, 64] uint8 -> int32 [num_keys, 16]
    ksf_dst_ptr,  # [num_keys] int32
    kb_meta_ptr,  # [num_kblocks, 2] int32: (k_src_base, valid_keys in 0..256)
    bad_flag_ptr,  # [1] int32
    num_kblocks,
):
    kb = tl.program_id(0)
    if kb >= num_kblocks:
        return
    k_src_base = tl.load(kb_meta_ptr + kb * 2 + 0)
    valid_keys = tl.load(kb_meta_ptr + kb * 2 + 1)
    dst_base = kb * 256

    # Copy and validate 256 scales (int32).
    k_offs = tl.arange(0, 256)
    in_k = k_offs < valid_keys
    ksf_val = tl.load(ksf_src_ptr + (k_src_base + k_offs).to(tl.int64), mask=in_k, other=0)
    tl.store(ksf_dst_ptr + (dst_base + k_offs).to(tl.int64), ksf_val)

    any_bad = tl.sum((_has_bad_ue8m0(ksf_val) & in_k).to(tl.int32))
    if any_bad != 0:
        tl.atomic_or(bad_flag_ptr, 1)

    # Copy 256 keys x 16 int32 (16 KB) in 4 chunks of 64 keys x 16 int32.
    w_offs = tl.arange(0, 16)
    sub_offs = tl.arange(0, 64)
    for chunk in tl.static_range(4):
        r = chunk * 64 + sub_offs
        rmask = (r < valid_keys)[:, None]
        src_idx = (k_src_base + r).to(tl.int64)[:, None] * 16 + w_offs[None, :]
        dst_idx = (dst_base + r).to(tl.int64)[:, None] * 16 + w_offs[None, :]
        k_val = tl.load(k_src_ptr + src_idx, mask=rmask, other=0)
        tl.store(k_dst_ptr + dst_idx, k_val)


@triton.jit(do_not_specialize=["k_base", "k_len"])
def _validate_k_range_kernel(
    ksf_ptr,  # [num_keys] int32
    bad_flag_ptr,  # [1] int32
    k_base,
    k_len,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < k_len
    ksf_val = tl.load(ksf_ptr + (k_base + offs).to(tl.int64), mask=mask, other=0)
    any_bad = tl.sum((_has_bad_ue8m0(ksf_val) & mask).to(tl.int32))
    if any_bad != 0:
        tl.atomic_or(bad_flag_ptr, 1)


@triton.jit(do_not_specialize=["num_ranges"])
def _validate_k_ranges_kernel(
    ksf_ptr,  # [num_keys] int32
    ranges_ptr,  # [num_ranges, 2] int32: (k_base, k_len)
    bad_flag_ptr,  # [1] int32
    num_ranges,
    BLOCK: tl.constexpr,
):
    r_idx = tl.program_id(1)
    if r_idx >= num_ranges:
        return
    r_base = tl.load(ranges_ptr + r_idx * 2 + 0)
    r_len = tl.load(ranges_ptr + r_idx * 2 + 1)
    blk_start = tl.program_id(0).to(tl.int64) * BLOCK
    if blk_start >= r_len:
        return
    offs = blk_start + tl.arange(0, BLOCK)
    mask = offs < r_len
    ksf_val = tl.load(ksf_ptr + (r_base + offs).to(tl.int64), mask=mask, other=0)
    any_bad = tl.sum((_has_bad_ue8m0(ksf_val) & mask).to(tl.int32))
    if any_bad != 0:
        tl.atomic_or(bad_flag_ptr, 1)


@triton.jit(do_not_specialize=["m_pad"])
def _fail_closed_clamp_kernel(
    starts_ptr,
    ends_ptr,
    score_ends_ptr,
    bad_flag_ptr,
    repair_err_ptr,
    m_pad,
    BLOCK: tl.constexpr,
):
    bad = tl.load(bad_flag_ptr)
    if bad == 0:
        return
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < m_pad
    z = tl.zeros([BLOCK], dtype=tl.int32)
    tl.store(starts_ptr + offs, z, mask=mask)
    tl.store(ends_ptr + offs, z, mask=mask)
    tl.store(score_ends_ptr + offs, z, mask=mask)
    if tl.program_id(0) == 0:
        tl.atomic_or(repair_err_ptr, 16)


@triton.jit(do_not_specialize=["num_qblocks"])
def _unpad_out_kernel(
    sel_ptr,  # [m_pad, TOP_K] int32 (global K-stage indices or -1)
    out_ptr,  # [total_q, TOP_K] int32 (request-local indices or -1)
    qb_meta_ptr,  # [num_qblocks, 6] int32
    num_qblocks,
    TOP_K: tl.constexpr,
):
    qb = tl.program_id(0)
    if qb >= num_qblocks:
        return
    base = qb * 6
    q_src_base = tl.load(qb_meta_ptr + base + 0)
    valid_rows = tl.load(qb_meta_ptr + base + 1)
    k_dst = tl.load(qb_meta_ptr + base + 4)
    src_base = qb * 8
    c_offs = tl.arange(0, TOP_K)
    for r in tl.static_range(8):
        if r < valid_rows:
            vals = tl.load(sel_ptr + (src_base + r).to(tl.int64) * TOP_K + c_offs)
            local_vals = tl.where(vals >= 0, vals - k_dst, vals)
            tl.store(out_ptr + (q_src_base + r).to(tl.int64) * TOP_K + c_offs, local_vals)


def pack_q_meta_and_validate(
    q_src: torch.Tensor,
    qsf_src: torch.Tensor,
    w_src: torch.Tensor,
    q_dst: torch.Tensor,
    qsf_dst: torch.Tensor,
    w_dst: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    score_ends: torch.Tensor,
    qb_meta: torch.Tensor,
    bad_flag: torch.Tensor,
    num_qblocks: int,
    *,
    cr: int,
    top_k: int,
) -> None:
    """Pack queries, scales, weights, and per-row bounds into 8-row aligned staging buffers.

    Args:
        q_src: Contiguous ``[total_q, num_heads, 64]`` uint8 packed MXFP4 queries.
        qsf_src: Contiguous ``[total_q, num_heads]`` int32 packed UE8M0 query scales.
        w_src: Contiguous ``[total_q, num_heads]`` float32 per-head weights.
        q_dst: Contiguous ``[max_chunk, num_heads, 64]`` uint8 staging buffer.
        qsf_dst: Contiguous ``[max_chunk, num_heads]`` int32 staging buffer.
        w_dst: Contiguous ``[max_chunk, num_heads]`` float32 staging buffer.
        starts: ``[max_chunk]`` int32 per-row key start bounds output.
        ends: ``[max_chunk]`` int32 per-row key end bounds output.
        score_ends: ``[max_chunk]`` int32 per-row scoring upper bounds output.
        qb_meta: ``[num_qblocks, 6]`` int32 block descriptors
            ``(q_src_base, valid_rows, qs_base, pw, k_dst, vis_last)``.
        bad_flag: ``[1]`` int32 device flag OR'd with 1 on scale/weight violations.
        num_qblocks: Number of 8-row query blocks to pack.
        cr: KV compression ratio.
        top_k: Target top-k count (512, 1024, or 2048).
    """
    num_heads = int(q_src.shape[1])
    if num_heads not in (32, 64) or q_src.shape[2] != 64:
        raise ValueError(f"batched_tw_ops requires MXFP4 H32/H64 D128, got {tuple(q_src.shape)}")
    if not (q_src.is_contiguous() and qsf_src.is_contiguous() and w_src.is_contiguous()):
        raise ValueError("pack_q_meta_and_validate requires contiguous q, q_scale, and weights")
    if q_src.data_ptr() & 3:
        q_src = q_src.clone()
    _pack_q_meta_validate_kernel[(num_qblocks,)](
        q_src.view(torch.int32),
        qsf_src,
        w_src,
        q_dst.view(torch.int32),
        qsf_dst,
        w_dst,
        starts,
        ends,
        score_ends,
        qb_meta,
        bad_flag,
        num_qblocks,
        NUM_HEADS=num_heads,
        CR=cr,
        TOP_K=top_k,
        num_warps=4,
    )


def pack_k_and_validate(
    k_src: torch.Tensor,
    ksf_src: torch.Tensor,
    k_dst: torch.Tensor,
    ksf_dst: torch.Tensor,
    kb_meta: torch.Tensor,
    bad_flag: torch.Tensor,
    num_kblocks: int,
) -> None:
    """Pack keys and UE8M0 scales into 256-key aligned staging tiles and validate scales.

    Args:
        k_src: Contiguous ``[N_src, 64]`` uint8 packed MXFP4 keys.
        ksf_src: Contiguous ``[N_src]`` int32 (or ``[N_src, 4]`` uint8) UE8M0 key scales.
        k_dst: Contiguous ``[num_keys, 64]`` uint8 staging keys.
        ksf_dst: Contiguous ``[num_keys, 4]`` uint8 staging key scales.
        kb_meta: ``[num_kblocks, 2]`` int32 tile descriptors ``(k_src_base, valid_keys)``.
        bad_flag: ``[1]`` int32 device flag OR'd with 1 on scale violations.
        num_kblocks: Number of 256-key tiles to pack.
    """
    if not (k_src.is_contiguous() and ksf_src.is_contiguous()):
        raise ValueError("pack_k_and_validate requires contiguous k and k_scale")
    if k_src.data_ptr() & 3:
        k_src = k_src.clone()
    _pack_k_validate_kernel[(num_kblocks,)](
        k_src.view(torch.int32),
        ksf_src.view(torch.int32),
        k_dst.view(torch.int32),
        ksf_dst.view(torch.int32),
        kb_meta,
        bad_flag,
        num_kblocks,
        num_warps=4,
    )


def validate_k_only(
    ksf_stage: torch.Tensor,
    bad_flag: torch.Tensor,
    *,
    kb_meta: torch.Tensor | None = None,
    num_ranges: int = 0,
    max_range_len: int = 0,
    k_base: int = 0,
    k_len: int = 0,
) -> None:
    """Validate live pre-aligned key-scale ranges already resident in staging storage.

    Args:
        ksf_stage: Contiguous ``[num_keys, 4]`` uint8 staging key scales.
        bad_flag: ``[1]`` int32 device flag OR'd with 1 on scale violations.
        kb_meta: Optional ``[num_ranges, 2]`` int32 ``(k_base, k_len)`` intervals when
            live keys span multiple disjoint ranges; ``None`` validates ``[k_base, k_base + k_len)``.
        num_ranges: Number of disjoint intervals in ``kb_meta``.
        max_range_len: Maximum interval length across ``kb_meta`` entries.
        k_base: Start key offset for single-range validation.
        k_len: Key count for single-range validation.
    """
    block = 1024
    if kb_meta is None:
        if k_len <= 0:
            return
        _validate_k_range_kernel[(triton.cdiv(k_len, block),)](
            ksf_stage.view(torch.int32),
            bad_flag,
            k_base,
            k_len,
            BLOCK=block,
            num_warps=4,
        )
        return
    if num_ranges <= 0 or max_range_len <= 0:
        return
    _validate_k_ranges_kernel[(triton.cdiv(max_range_len, block), num_ranges)](
        ksf_stage.view(torch.int32),
        kb_meta,
        bad_flag,
        num_ranges,
        BLOCK=block,
        num_warps=4,
    )


def fail_closed_clamp(
    starts: torch.Tensor,
    ends: torch.Tensor,
    score_ends: torch.Tensor,
    bad_flag: torch.Tensor,
    repair_err: torch.Tensor,
    m_pad: int,
) -> None:
    """Clamp all ``[0, m_pad)`` row intervals to empty and set ``repair_err`` bit 16 on failure.

    Args:
        starts: ``[max_chunk]`` int32 start bounds.
        ends: ``[max_chunk]`` int32 end bounds.
        score_ends: ``[max_chunk]`` int32 scoring end bounds.
        bad_flag: ``[1]`` int32 validation flag from Q/K kernels.
        repair_err: ``[1]`` int32 shared status tensor OR'd with 16 when ``bad_flag != 0``.
        m_pad: Number of padded rows in the active sub-batch.
    """
    block = 256
    grid = (triton.cdiv(m_pad, block),)
    _fail_closed_clamp_kernel[grid](
        starts,
        ends,
        score_ends,
        bad_flag,
        repair_err,
        m_pad,
        BLOCK=block,
        num_warps=4,
    )


def unpad_out(
    sel_buf: torch.Tensor,
    out: torch.Tensor,
    qb_meta: torch.Tensor,
    num_qblocks: int,
) -> None:
    """Scatter padded selection rows back to caller order and convert to request-local indices.

    Args:
        sel_buf: Contiguous ``[max_chunk, top_k]`` int32 global-index selections.
        out: Contiguous ``[total_q, top_k]`` int32 caller output buffer.
        qb_meta: ``[num_qblocks, 6]`` int32 block descriptors.
        num_qblocks: Number of 8-row query blocks in the sub-batch.
    """
    top_k = int(out.shape[1])
    if top_k not in (512, 1024, 2048):
        raise ValueError(f"batched_tw_ops requires top_k in (512, 1024, 2048), got {top_k}")
    _unpad_out_kernel[(num_qblocks,)](
        sel_buf,
        out,
        qb_meta,
        num_qblocks,
        TOP_K=top_k,
        num_warps=4,
    )
