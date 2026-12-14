# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/utils/cumsum.py
# Adapted from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/cumsum.py
# -*- coding: utf-8 -*-

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modules.fla.index import prepare_chunk_indices
from tensorrt_llm._torch.modules.fla.utils import check_shared_mem, input_guard

BS_LIST = [32, 64] if check_shared_mem() else [16, 32]


@triton.heuristics({
    "HAS_SCALE": lambda args: args["scale"] is not None,
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
})
# @triton.autotune(
#     configs=[triton.Config({}, num_warps=num_warps) for num_warps in [1, 2, 4, 8]],
#     key=["B", "H", "BT", "IS_VARLEN", "REVERSE"],
# )
@triton.jit(do_not_specialize=["T"])
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(
            tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(
            tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b.to(tl.int64) * T, i_b.to(tl.int64) * T + T
    # The offsets below can pass 2**31 elements in long batches.
    bos, i_h = bos.to(tl.int64), i_h.to(tl.int64)

    if HEAD_FIRST:
        p_s_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_s = (s + bos * H + i_h * T) + p_s_offsets_0.to(tl.int64) * (1)
        p_s_mask_0 = (p_s_offsets_0 >= 0) & (p_s_offsets_0 < (T))
        p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_o = (o + bos * H + i_h * T) + p_o_offsets_0.to(tl.int64) * (1)
        p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
    else:
        p_s_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_s = (s + bos * H + i_h) + p_s_offsets_0.to(tl.int64) * (H)
        p_s_mask_0 = (p_s_offsets_0 >= 0) & (p_s_offsets_0 < (T))
        p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_o = (o + bos * H + i_h) + p_o_offsets_0.to(tl.int64) * (H)
        p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
    # [BT]
    b_s = tl.load(p_s, mask=p_s_mask_0, other=0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    if REVERSE:
        b_z = tl.sum(b_s, axis=0)
        b_o = -b_o + b_z[None] + b_s
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=p_o_mask_0)


@triton.heuristics({
    "HAS_SCALE": lambda args: args["scale"] is not None,
    "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({"BS": BS}, num_warps=num_warps) for BS in BS_LIST
        for num_warps in [2, 4, 8]
    ],
    key=["B", "H", "S", "BT", "IS_VARLEN", "REVERSE"],
)
@triton.jit(do_not_specialize=["T"])
def chunk_local_cumsum_vector_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    i_s, i_t, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = tl.load(chunk_indices + i_t * 2).to(
            tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
        bos, eos = tl.load(cu_seqlens + i_n).to(
            tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32)
        T = eos - bos
    else:
        bos, eos = i_b.to(tl.int64) * T, i_b.to(tl.int64) * T + T
    # The offsets below can pass 2**31 elements in long batches.
    bos, i_h = bos.to(tl.int64), i_h.to(tl.int64)

    o_i = tl.arange(0, BT)
    if REVERSE:
        m_s = tl.where(o_i[:, None] <= o_i[None, :], 1.0, 0.0)
    else:
        m_s = tl.where(o_i[:, None] >= o_i[None, :], 1.0, 0.0)

    if HEAD_FIRST:
        p_s_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_s_offsets_1 = (i_s * BS) + tl.arange(0, BS)
        p_s = (s + (bos * H + i_h * T) * S) + p_s_offsets_0[:, None].to(
            tl.int64) * (S) + p_s_offsets_1[None, :].to(tl.int64) * (1)
        p_s_mask_0 = (p_s_offsets_0 >= 0) & (p_s_offsets_0 < (T))
        p_s_mask_1 = (p_s_offsets_1 >= 0) & (p_s_offsets_1 < (S))
        p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_o_offsets_1 = (i_s * BS) + tl.arange(0, BS)
        p_o = (o + (bos * H + i_h * T) * S) + p_o_offsets_0[:, None].to(
            tl.int64) * (S) + p_o_offsets_1[None, :].to(tl.int64) * (1)
        p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
        p_o_mask_1 = (p_o_offsets_1 >= 0) & (p_o_offsets_1 < (S))
    else:
        p_s_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_s_offsets_1 = (i_s * BS) + tl.arange(0, BS)
        p_s = (s + (bos * H + i_h) * S) + p_s_offsets_0[:, None].to(
            tl.int64) * (H * S) + p_s_offsets_1[None, :].to(tl.int64) * (1)
        p_s_mask_0 = (p_s_offsets_0 >= 0) & (p_s_offsets_0 < (T))
        p_s_mask_1 = (p_s_offsets_1 >= 0) & (p_s_offsets_1 < (S))
        p_o_offsets_0 = (i_t * BT) + tl.arange(0, BT)
        p_o_offsets_1 = (i_s * BS) + tl.arange(0, BS)
        p_o = (o + (bos * H + i_h) * S) + p_o_offsets_0[:, None].to(
            tl.int64) * (H * S) + p_o_offsets_1[None, :].to(tl.int64) * (1)
        p_o_mask_0 = (p_o_offsets_0 >= 0) & (p_o_offsets_0 < (T))
        p_o_mask_1 = (p_o_offsets_1 >= 0) & (p_o_offsets_1 < (S))
    # [BT, BS]
    b_s = tl.load(p_s, mask=p_s_mask_0[:, None] & p_s_mask_1[None, :],
                  other=0).to(tl.float32)
    b_o = tl.dot(m_s, b_s, allow_tf32=False)
    if HAS_SCALE:
        b_o *= scale
    tl.store(p_o,
             b_o.to(p_o.dtype.element_ty),
             mask=p_o_mask_0[:, None] & p_o_mask_1[None, :])


def chunk_local_cumsum_scalar(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    output_dtype: Optional[torch.dtype] = torch.float,
) -> torch.Tensor:
    if head_first:
        B, H, T = g.shape
    else:
        B, T, H = g.shape
    assert chunk_size == 2**(chunk_size.bit_length() -
                             1), "chunk_size must be a power of 2"
    BT = chunk_size
    chunk_indices = (prepare_chunk_indices(cu_seqlens, BT)
                     if cu_seqlens is not None else None)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    g_org, g = g, torch.empty_like(g, dtype=output_dtype or g.dtype)
    grid = (NT, B * H)
    chunk_local_cumsum_scalar_kernel[grid](
        s=g_org,
        o=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        BT=BT,
        HEAD_FIRST=head_first,
        REVERSE=reverse,
        num_warps=8,
        num_stages=3,
    )
    return g


def chunk_local_cumsum_vector(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    output_dtype: Optional[torch.dtype] = torch.float,
) -> torch.Tensor:
    if head_first:
        B, H, T, S = g.shape
    else:
        B, T, H, S = g.shape
    BT = chunk_size
    chunk_indices = (prepare_chunk_indices(cu_seqlens, chunk_size)
                     if cu_seqlens is not None else None)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    assert chunk_size == 2**(chunk_size.bit_length() -
                             1), "chunk_size must be a power of 2"

    g_org, g = g, torch.empty_like(g, dtype=output_dtype or g.dtype)

    def grid(meta):
        return (triton.cdiv(meta["S"], meta["BS"]), NT, B * H)

    # keep cumulative normalizer in fp32
    # this kernel is equivalent to
    # g = g.view(B, H, NT, BT, -1).cumsum(-2).view(B, H, T, -1)
    chunk_local_cumsum_vector_kernel[grid](
        s=g_org,
        o=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H,
        S=S,
        BT=BT,
        HEAD_FIRST=head_first,
        REVERSE=reverse,
    )
    return g


@input_guard
def chunk_local_cumsum(
    g: torch.Tensor,
    chunk_size: int,
    reverse: bool = False,
    scale: float = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = False,
    output_dtype: Optional[torch.dtype] = torch.float,
    **kwargs,
) -> torch.Tensor:
    if cu_seqlens is not None:
        assert (g.shape[0] == 1
                ), "Only batch size 1 is supported when cu_seqlens are provided"
    if len(g.shape) == 3:
        return chunk_local_cumsum_scalar(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            output_dtype=output_dtype,
        )
    elif len(g.shape) == 4:
        return chunk_local_cumsum_vector(
            g=g,
            chunk_size=chunk_size,
            reverse=reverse,
            scale=scale,
            cu_seqlens=cu_seqlens,
            head_first=head_first,
            output_dtype=output_dtype,
        )
    else:
        raise ValueError(f"Unsupported input shape {g.shape}, "
                         f"which should be (B, T, H, D) if `head_first=False` "
                         f"or (B, H, T, D) otherwise")
