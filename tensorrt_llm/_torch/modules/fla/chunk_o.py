# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_o.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/chunk_o.py
# -*- coding: utf-8 -*-

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.index import prepare_chunk_indices
from tensorrt_llm._torch.modules.fla.op import exp, safe_exp
from tensorrt_llm._torch.modules.fla.utils import (check_shared_mem,
                                                   is_nvidia_hopper)

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8]


@triton.heuristics({
    "USE_G": lambda args: args["g"] is not None,
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({
            "BK": BK,
            "BV": BV
        }, num_warps=nw, num_stages=ns) for BK in BKV_LIST for BV in BKV_LIST
        for nw in NUM_WARPS for ns in [2, 3, 4]
    ],
    key=["H", "K", "V", "BT"],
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
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_v, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(
            tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(
            tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b.to(tl.int64) * T, i_b.to(tl.int64) * T + T
    # The offsets below can pass 2**31 elements in long batches.
    bos = bos.to(tl.int64)

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_q_offsets_1 = (i_k * BK) + tl.arange(0, BK)
        p_q = (q) + p_q_offsets_0[:, None].to(
            tl.int64) * (Hg * K) + p_q_offsets_1[None, :].to(tl.int64) * (1)
        p_q_mask_0 = (p_q_offsets_0 >= 0) & (p_q_offsets_0 < (T))
        p_q_mask_1 = (p_q_offsets_1 >= 0) & (p_q_offsets_1 < (K))
        p_k_offsets_0 = (i_k * BK) + tl.arange(0, BK)
        p_k_offsets_1 = (i_t * BT) + tl.arange(0, BT)
        p_k = (k) + p_k_offsets_0[:, None].to(
            tl.int64) * (1) + p_k_offsets_1[None, :].to(tl.int64) * (Hg * K)
        p_k_mask_0 = (p_k_offsets_0 >= 0) & (p_k_offsets_0 < (K))
        p_k_mask_1 = (p_k_offsets_1 >= 0) & (p_k_offsets_1 < (T))
        p_h_offsets_0 = (i_k * BK) + tl.arange(0, BK)
        p_h_offsets_1 = (i_v * BV) + tl.arange(0, BV)
        p_h = (h) + p_h_offsets_0[:, None].to(
            tl.int64) * (V) + p_h_offsets_1[None, :].to(tl.int64) * (1)
        p_h_mask_0 = (p_h_offsets_0 >= 0) & (p_h_offsets_0 < (K))
        p_h_mask_1 = (p_h_offsets_1 >= 0) & (p_h_offsets_1 < (V))
        # [BT, BK]
        b_q = tl.load(p_q,
                      mask=p_q_mask_0[:, None] & p_q_mask_1[None, :],
                      other=0)
        # [BK, BT]
        b_k = tl.load(p_k,
                      mask=p_k_mask_0[:, None] & p_k_mask_1[None, :],
                      other=0)
        # [BK, BV]
        b_h = tl.load(p_h,
                      mask=p_h_mask_0[:, None] & p_h_mask_1[None, :],
                      other=0)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_g = (g) + p_g_offsets_0.to(tl.int64) * (H)
        p_g_mask_0 = (p_g_offsets_0 >= 0) & (p_g_offsets_0 < (T))
        b_g = tl.load(p_g, mask=p_g_mask_0, other=0)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * safe_exp(b_g[:, None] - b_g[None, :])

    o_i = tl.arange(0, BT)
    m_A = o_i[:, None] >= o_i[None, :]
    b_A = tl.where(m_A, b_A, 0)

    p_v_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_v_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_v = (v) + p_v_offsets_0[:, None].to(
        tl.int64) * (H * V) + p_v_offsets_1[None, :].to(tl.int64) * (1)
    p_v_mask_0 = (p_v_offsets_0 >= 0) & (p_v_offsets_0 < (T))
    p_v_mask_1 = (p_v_offsets_1 >= 0) & (p_v_offsets_1 < (V))
    p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
    p_o_offsets_1 = (i_v * BV) + tl.arange(0, BV)
    p_o = (o) + p_o_offsets_0[:, None].to(
        tl.int64) * (H * V) + p_o_offsets_1[None, :].to(tl.int64) * (1)
    p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
    p_o_mask_1 = (p_o_offsets_1 >= 0) & (p_o_offsets_1 < (V))
    b_v = tl.load(p_v, mask=p_v_mask_0[:, None] & p_v_mask_1[None, :], other=0)

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot((b_A * scale).to(b_v.dtype), b_v)
    tl.store(p_o,
             b_o.to(p_o.dtype.element_ty),
             mask=p_o_mask_0[:, None] & p_o_mask_1[None, :])


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: Optional[torch.Tensor] = None,  # cumsum of log decay
    scale: Optional[float] = None,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_size: int = 64,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = (prepare_chunk_indices(cu_seqlens, BT)
                     if cu_seqlens is not None else None)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1]**-0.5

    o = output if output is not None else torch.empty_like(v)

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
    )
    return o
