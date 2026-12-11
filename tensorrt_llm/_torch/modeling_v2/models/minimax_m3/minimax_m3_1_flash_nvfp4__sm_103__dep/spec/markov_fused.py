# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSpark greedy Markov chain with fused glue, bit for bit the stock chain.

The stock chain, per block position k: emb = markov_w1[prev] (an out-of-range anchor gives 0), bias =
F.linear(emb, markov_w2), step = base[:, k] + bias, prev = argmax(step), and the corrected logits are returned. Here the
bias GEMM is the same F.linear call (so the bias is identical); one Triton kernel adds it to the base logits as torch
does (bias cast to the logits dtype, the add in fp32 rounded to the logits dtype), writes the step into the [B, K,
vocab] output and reduces each chunk to (max, first index) with torch.argmax's NaN rule (the first NaN wins); a second
one-CTA-per-row kernel finishes the argmax in chunk order and gathers the next embedding row. Two launches and the
bias GEMM per position. This is the drafter's chain when the fused draft argmax (tail.py) declines a step.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BLOCK = 2048


@triton.jit
def _add_argmax_kernel(
    base_ptr,
    sb_b,
    sb_k,
    bias_ptr,
    s_bias,
    out_ptr,
    so_b,
    so_k,
    pmax_ptr,
    pidx_ptr,
    pnan_ptr,
    k,
    vocab,
    nchunks,
    OUT_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    cols = c * BLOCK + tl.arange(0, BLOCK)
    m = cols < vocab
    base = tl.load(base_ptr + b * sb_b + k * sb_k + cols, mask=m, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + b * s_bias + cols, mask=m, other=0.0)
    if OUT_BF16:
        # bias.to(bf16) first (a no-op for a bf16 bias); bf16 + bf16 computes in fp32 and rounds to bf16.
        step = (base + bias.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(out_ptr + b * so_b + k * so_k + cols, step, mask=m)
        v = step.to(tl.float32)
    else:
        v = base + bias.to(tl.float32)
        tl.store(out_ptr + b * so_b + k * so_k + cols, v, mask=m)
    isnan = (v != v) & m
    big = 2147483647
    first_nan = tl.min(tl.where(isnan, cols, big), 0)
    vv = tl.where(m & (v == v), v, float("-inf"))
    mx = tl.max(vv, 0)
    first_max = tl.min(tl.where((vv == mx) & m & (v == v), cols, big), 0)
    tl.store(pmax_ptr + b * nchunks + c, mx)
    tl.store(pidx_ptr + b * nchunks + c, first_max)
    tl.store(pnan_ptr + b * nchunks + c, first_nan)


@triton.jit
def _pick_gather_kernel(
    pmax_ptr,
    pidx_ptr,
    pnan_ptr,
    prev_ptr,
    w1_ptr,
    s_w1,
    emb_ptr,
    s_emb,
    vocab,
    rank,
    nchunks,
    FROM_PARTIALS: tl.constexpr,
    CHUNKS: tl.constexpr,
    RANK: tl.constexpr,
):
    b = tl.program_id(0)
    if FROM_PARTIALS:
        ch = tl.arange(0, CHUNKS)
        cm = ch < nchunks
        pm = tl.load(pmax_ptr + b * nchunks + ch, mask=cm, other=float("-inf"))
        pi = tl.load(pidx_ptr + b * nchunks + ch, mask=cm, other=2147483647)
        pn = tl.load(pnan_ptr + b * nchunks + ch, mask=cm, other=2147483647)
        any_nan = tl.min(pn, 0)
        mx = tl.max(pm, 0)
        # chunks hold disjoint ascending column ranges, so the smallest index among the maximal chunks is the first max
        idx = tl.min(tl.where(pm == mx, pi, 2147483647), 0)
        # all -inf (or empty) rows: torch.argmax returns 0 when every value is -inf -> first index of -inf = 0
        idx = tl.where(any_nan < 2147483647, any_nan, idx)
        tok = idx.to(tl.int64)
        tl.store(prev_ptr + b, tok)
    else:
        tok = tl.load(prev_ptr + b).to(tl.int64)
    valid = (tok >= 0) & (tok < vocab)
    r = tl.arange(0, RANK)
    rm = r < rank
    row = tl.where(valid, tok, 0)
    e = tl.load(w1_ptr + row * s_w1 + r, mask=rm & valid, other=0.0)
    tl.store(emb_ptr + b * s_emb + r, e, mask=rm)


def fused_markov_chain_logits(
    base_logits: torch.Tensor,
    first_prev_tokens: torch.Tensor,
    markov_w1: torch.Tensor,
    markov_w2: torch.Tensor,
) -> torch.Tensor:
    """The stock greedy Markov chain over `base_logits` [B, K, V] (the corrected logits), two launches a position."""
    B, K, V = base_logits.shape
    rank = markov_w1.shape[1]
    assert markov_w2.shape[0] == V and markov_w1.shape[0] >= 1 and base_logits.stride(-1) == 1
    dev = base_logits.device
    out = torch.empty((B, K, V), dtype=base_logits.dtype, device=dev)
    nchunks = triton.cdiv(V, _BLOCK)
    pmax = torch.empty((B, nchunks), dtype=torch.float32, device=dev)
    pidx = torch.empty((B, nchunks), dtype=torch.int32, device=dev)
    pnan = torch.empty((B, nchunks), dtype=torch.int32, device=dev)
    prev = first_prev_tokens.reshape(B).to(torch.int64).clone()
    emb = torch.empty((B, rank), dtype=markov_w1.dtype, device=dev)
    w1 = markov_w1 if markov_w1.stride(1) == 1 else markov_w1.contiguous()
    chunks_p2 = triton.next_power_of_2(nchunks)
    rank_p2 = triton.next_power_of_2(rank)
    out_bf16 = base_logits.dtype == torch.bfloat16
    assert base_logits.dtype in (torch.float32, torch.bfloat16)
    for k in range(K):
        _pick_gather_kernel[(B,)](
            pmax,
            pidx,
            pnan,
            prev,
            w1,
            w1.stride(0),
            emb,
            emb.stride(0),
            w1.shape[0],
            rank,
            nchunks,
            FROM_PARTIALS=k > 0,
            CHUNKS=chunks_p2,
            RANK=rank_p2,
        )
        bias = F.linear(emb, markov_w2)
        _add_argmax_kernel[(B, nchunks)](
            base_logits,
            base_logits.stride(0),
            base_logits.stride(1),
            bias,
            bias.stride(0),
            out,
            out.stride(0),
            out.stride(1),
            pmax,
            pidx,
            pnan,
            k,
            V,
            nchunks,
            OUT_BF16=out_bf16,
            BLOCK=_BLOCK,
        )
    return out
