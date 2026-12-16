# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-vocabulary DSpark sampling with a shared zero input row for padding requests."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from tensorrt_llm._torch.speculative.vocab_parallel import (
    _LOCAL_BLOCK_V,
    _MAX_VOCAB,
    GREEDY_TEMPERATURE_THRESHOLD,
    _markov_reduce_embed_kernel,
    _markov_sample_local_kernel,
    _markov_sample_normalize_kernel,
    _markov_sample_reduce_kernel,
    _PairExchange,
)


@triton.jit
def _masked_markov_local(
    base,
    row_stride,
    bias,
    bias_stride,
    out,
    out_stride,
    slots,
    vocab,
    chunk,
    temperatures,
    seed,
    offset,
    threshold,
    stats,
    stats_stride,
    zero_row,
    dummy_slot,
    BLOCK: tl.constexpr,
    FIXED_CHUNK: tl.constexpr,
):
    req = tl.program_id(0)
    pad = tl.load(slots + req) == dummy_slot
    _markov_sample_local_kernel(
        tl.where(pad, zero_row, base),
        tl.where(pad, 0, row_stride),
        bias,
        bias_stride,
        out,
        out_stride,
        slots,
        vocab,
        FIXED_CHUNK if FIXED_CHUNK else chunk,
        temperatures,
        seed,
        offset,
        threshold,
        stats,
        stats_stride,
        HAS_SLOTS=True,
        BLOCK_V=BLOCK,
    )


def masked_markov_chain(
    logits, anchors, w1, w2, temperatures, seeds, offsets, probs, slots, dummy_slot
):
    batch, steps, vocab = logits.shape
    if w1.shape[0] != vocab or w2.shape != w1.shape:
        raise ValueError("Markov weights must have one row per logit and a common rank")
    device = logits.device
    tokens = torch.empty((batch, steps), device=device, dtype=torch.int32)
    if batch == 0 or steps == 0:
        return tokens
    assert vocab < _MAX_VOCAB and logits.stride(-1) == 1
    assert w1.is_contiguous() and probs.dtype == torch.float32
    assert probs.stride(-1) == 1 and probs.shape[1] >= steps and probs.shape[-1] >= vocab
    assert offsets.shape == (steps, batch) and (batch == 1 or offsets.stride(1) == 1)
    assert slots.shape == (batch,) and (batch == 1 or slots.stride(0) == 1)
    rank = w1.shape[1]
    # Preserve the full-vocabulary sampler's split boundaries and FP32 reduction tree.
    layout = _PairExchange(None, 1, 0).layout(batch, vocab, device)
    splits, chunk = layout.splits, layout.chunk
    # The full k5 batch has eight equal splits. A static loop stride keeps the
    # running Gumbel winners and softmax statistics in registers.
    fixed_chunk = (
        chunk
        if (batch, steps, vocab) == (32, 5, 163840)
        and slots.dtype == torch.int64
        and w2.dtype == torch.bfloat16
        and rank == 512
        and w2.is_contiguous()
        and not w2.requires_grad
        else 0
    )
    zero_row = logits.new_zeros(vocab)
    embedding = w1.new_empty((batch, rank))
    stats = logits.new_empty((batch, 4 * splits))
    norm = logits.new_empty((batch, 2 * steps))
    block_rank = triton.next_power_of_2(rank)
    _markov_reduce_embed_kernel[(batch,)](
        anchors,
        0,
        1,
        anchors,
        w1,
        embedding,
        tokens,
        steps,
        vocab,
        0,
        RANK=rank,
        FROM_ANCHOR=True,
        BLOCK_SLOTS=1,
        BLOCK_R=block_rank,
        num_warps=4,
    )
    for step in range(steps):
        if fixed_chunk:
            # Group 128 adjacent vocabulary rows per GEMM and share the embedding.
            groups = vocab // 128
            bias = w2.new_empty((batch, vocab))
            torch.bmm(
                embedding.expand(groups, -1, -1),
                w2.view(groups, 128, rank).transpose(1, 2),
                out=bias.view(batch, groups, 128).transpose(0, 1),
            )
        else:
            bias = F.linear(embedding, w2)
        base = logits[:, step]
        proposal = probs[:, step]
        _masked_markov_local[(batch, splits)](
            base,
            base.stride(0),
            bias,
            bias.stride(0),
            proposal,
            proposal.stride(0),
            slots,
            vocab,
            chunk,
            temperatures,
            seeds,
            offsets[step],
            GREEDY_TEMPERATURE_THRESHOLD,
            stats,
            stats.stride(0),
            zero_row,
            dummy_slot,
            BLOCK=_LOCAL_BLOCK_V,
            num_warps=8,
            FIXED_CHUNK=fixed_chunk,
            maxnreg=128 if fixed_chunk else 80,
        )
        _markov_sample_reduce_kernel[(batch,)](
            stats,
            stats.stride(0),
            splits,
            w1,
            embedding,
            tokens,
            steps,
            norm,
            norm.stride(0),
            step,
            RANK=rank,
            BLOCK_SLOTS=triton.next_power_of_2(splits),
            BLOCK_R=block_rank,
            num_warps=4,
        )
    _markov_sample_normalize_kernel[(batch * steps, splits)](
        probs,
        probs.stride(0),
        probs.stride(1),
        slots,
        vocab,
        chunk,
        steps,
        temperatures,
        GREEDY_TEMPERATURE_THRESHOLD,
        norm,
        norm.stride(0),
        tokens,
        steps,
        HAS_SLOTS=True,
        BLOCK_V=_LOCAL_BLOCK_V,
        num_warps=8,
    )
    return tokens
