# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The zeroing of the drafted ``draft_probs`` rows, as contiguous row stores.

Before a sampled draft step writes its distributions, the built-in method zeroes the rows the
walk writes: ``draft_probs[slots, :K, :vocab] = 0`` (``DFlashWorker._sample_dflash2_block``).
That statement is an advanced-indexing ``index_put`` whose kernel computes every element's
address from the index tensors; on GB300 it stores about 1.4 TB/s (65 us for 16 requests of
K = 7 rows of 202048 FP32 entries).

``draft_probs_zero`` stores the same zeros (+0.0) to the same elements: one program per
(request, position, block of ``BLOCK`` columns), each loading its request's slot id once and
storing a contiguous run of the row. Every other element of the buffer is untouched.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch._experimental.modeling_v2.catalog._op import Arch, OpWrapper

#: Columns per program, and its warps (16 FP32 stores per thread).
BLOCK = 4096
NUM_WARPS = 8


@triton.jit
def _draft_probs_zero_kernel(
    probs_ptr, slots_ptr, slot_stride, step_stride, vocab, BLOCK: tl.constexpr
):
    request = tl.program_id(0)
    step = tl.program_id(1)
    block = tl.program_id(2)
    slot = tl.load(slots_ptr + request).to(tl.int64)
    row = probs_ptr + slot * slot_stride + step.to(tl.int64) * step_stride
    cols = block * BLOCK + tl.arange(0, BLOCK)
    tl.store(row + cols, tl.zeros([BLOCK], dtype=tl.float32), mask=cols < vocab)


class DraftProbsZero(OpWrapper):
    """``draft_probs[slots[:requests], :steps, :vocab] = 0`` in place.

    draft_probs  [slots, >= steps, >= vocab] FP32, unit stride in the last dimension
    slots        [>= requests] int64 slot ids (distinct)
    """

    ARCHS = frozenset({Arch.SM_103})

    note = """
    Metadata consumed: none. One launch: grid requests x steps x ceil(vocab / 4096), 8 warps.
    Call site: ``ShardedDraftHeadDFlashWorker._sample_dflash2_block`` under ``draft_head_sampled``,
    in place of the built-in zeroing statement.

    Numerics: stores +0.0, as ``draft_probs.new_zeros(())`` does, to exactly the elements the
    built-in statement writes; the buffer is bitwise the built-in's afterwards (test).

    Not certified: torch.compile.
    """

    def __call__(
        self, draft_probs: torch.Tensor, slots: torch.Tensor, requests: int, steps: int, vocab: int
    ) -> None:
        if requests == 0 or steps == 0 or vocab == 0:
            return
        _draft_probs_zero_kernel[(requests, steps, triton.cdiv(vocab, BLOCK))](
            draft_probs,
            slots,
            draft_probs.stride(0),
            draft_probs.stride(1),
            vocab,
            BLOCK=BLOCK,
            num_warps=NUM_WARPS,
        )

    def reference(
        self, draft_probs: torch.Tensor, slots: torch.Tensor, requests: int, steps: int, vocab: int
    ) -> None:
        """The built-in statement."""
        draft_probs[slots[:requests], :steps, :vocab] = draft_probs.new_zeros(())

    def is_valid(
        self, draft_probs: torch.Tensor, slots: torch.Tensor, requests: int, steps: int, vocab: int
    ) -> None:
        if draft_probs.dim() != 3 or draft_probs.dtype != torch.float32:
            raise ValueError("draft_probs must be FP32 [slots, steps, vocab]")
        if draft_probs.stride(2) != 1:
            raise ValueError("draft_probs must have unit stride in the last dimension")
        if draft_probs.shape[1] < steps or draft_probs.shape[2] < vocab:
            raise ValueError("draft_probs is narrower than [.., steps, vocab]")
        if slots.dtype != torch.int64 or slots.dim() != 1 or slots.numel() < requests:
            raise ValueError("slots must be int64 [>= requests]")


draft_probs_zero = DraftProbsZero()
