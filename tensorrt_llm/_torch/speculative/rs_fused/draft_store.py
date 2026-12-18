# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DFlash 2 drafter's proposal rows for rejection sampling written in one launch.

``TRTLLM_DFLASH_PROPOSAL_STORE_FUSED=1`` (default off). ``DFlashWorker._dflash2_draft_tokens_rejection`` stores the
distribution each draft position was drawn from into the slot-indexed ``draft_probs`` buffer as two indexed
assignments::

    draft_probs[slots, :num_steps, :full_vocab] = 0  # 29 x 7 x 202,048 FP32
    draft_probs[slots[:, None, None], steps[:, None], candidate_ids] = (
        proposal  # 29 x 7 x 16 values
    )

Two PyTorch index_put launches of ~59 us each on GB300 (CUDA-graph replay, 29 requests), on the main stream of the
drafter tail. ``store_proposals`` is one launch: every chunk of a touched row is zeroed and, after a CTA barrier, its
candidates' values stored by the same CTA -- the same final bytes in every row of a real request (its candidates are
distinct: a top-k): 123 -> 23 us. Rows of the shared CUDA-graph padding slot are written by several padding requests,
in an unspecified order, by both paths. Power-of-two top_k only (DFlash 2: 16); others keep the assignments.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENV = "TRTLLM_DFLASH_PROPOSAL_STORE_FUSED"
BLOCK = 4096


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ("1", "true", "yes", "on")


@triton.jit
def _store_kernel(
    buf_ptr,
    stride0,
    stride1,
    slots_ptr,
    ids_ptr,
    prop_ptr,
    num_steps,
    vocab,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)  # (request, step)
    c = tl.program_id(1)  # vocabulary chunk
    g = r // num_steps
    s = r - g * num_steps
    slot = tl.load(slots_ptr + g).to(tl.int64)
    row = buf_ptr + slot * stride0 + s.to(tl.int64) * stride1
    offs = c * BLOCK + tl.arange(0, BLOCK)
    tl.store(row + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=offs < vocab)
    # The chunk's zeros are stored by this CTA's threads before any of them stores a proposal value over one.
    tl.debug_barrier()
    j = tl.arange(0, TOPK)
    cid = tl.load(ids_ptr + r.to(tl.int64) * TOPK + j)
    p = tl.load(prop_ptr + r.to(tl.int64) * TOPK + j)
    tl.store(row + cid, p, mask=(cid >= c * BLOCK) & (cid < (c + 1) * BLOCK) & (cid < vocab))


def usable(
    buffer: torch.Tensor,
    slots: torch.Tensor,
    candidate_ids: torch.Tensor,
    proposal: torch.Tensor,
    full_vocab: int,
) -> bool:
    """Whether the fused store takes this call (host-side checks only: capture safe)."""
    return (
        enabled()
        and buffer.is_cuda
        and buffer.dtype == torch.float32
        and buffer.dim() == 3
        and buffer.stride(2) == 1
        and 0 < int(full_vocab) <= int(buffer.shape[2])
        and proposal.dtype == torch.float32
        and candidate_ids.dim() == 3
        and tuple(proposal.shape) == tuple(candidate_ids.shape)
        and int(candidate_ids.shape[1]) <= int(buffer.shape[1])
        and int(candidate_ids.shape[2]) > 0
        and (int(candidate_ids.shape[2]) & (int(candidate_ids.shape[2]) - 1)) == 0
        and slots.dim() == 1
        and int(slots.shape[0]) == int(candidate_ids.shape[0])
    )


def store_proposals(
    buffer: torch.Tensor,
    slots: torch.Tensor,
    candidate_ids: torch.Tensor,
    proposal: torch.Tensor,
    full_vocab: int,
) -> None:
    """``buffer[slots, :S, :full_vocab] = 0; buffer[slots[:, None, None], arange(S)[:, None], candidate_ids] =
    proposal`` in one launch (``candidate_ids`` / ``proposal`` [G, S, top_k])."""
    g, s, k = (int(x) for x in candidate_ids.shape)
    if g == 0 or s == 0:
        return
    ids = candidate_ids.to(torch.int64).contiguous()
    prop = proposal.contiguous()
    slots64 = slots.to(torch.int64).contiguous()
    grid = (g * s, triton.cdiv(int(full_vocab), BLOCK))
    _store_kernel[grid](
        buffer,
        buffer.stride(0),
        buffer.stride(1),
        slots64,
        ids,
        prop,
        s,
        int(full_vocab),
        TOPK=k,
        BLOCK=BLOCK,
        num_warps=8,
    )
