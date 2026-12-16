# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Row bookkeeping of the one-model MTP draft loop in one launch each (Triton), integer arithmetic only, so each op's
result equals the torch expression it replaces element for element:

* ``step0_rows``: the first draft step's row of each request (the worker's ``_step0_gather_ids``): a context request's
  last prompt row, a generation request's last accepted row;
* ``next_new_tokens``: the next step's input tokens of each request (the worker's ``_prepare_next_new_tokens``): its
  last accepted token, then its draft tokens.

Both take every per-step count as a runtime argument and the requests in one program of ``BLOCK`` lanes, a power of two
fixed per engine (at least its request capacity), so a new batch shape compiles nothing.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


def lanes(max_requests: int) -> int:
    """The ``BLOCK`` of an engine that holds ``max_requests`` requests."""
    return max(16, triton.next_power_of_2(max_requests))


@triton.jit(
    do_not_specialize=["num_contexts", "num_gens", "width", "num_ctx_tokens"],
    do_not_specialize_on_alignment=["seq_lens", "num_accepted", "batch_indices"],
)
def _step0_rows_kernel(
    seq_lens,  # [>= num_contexts] int32
    num_accepted,  # [>= num_contexts + num_gens] int32
    batch_indices,  # [>= num_gens] int32
    out,  # [num_contexts + num_gens] int64
    num_contexts,
    num_gens,
    width,
    num_ctx_tokens,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    is_ctx = i < num_contexts
    last = tl.cumsum(tl.load(seq_lens + i, mask=is_ctx, other=0).to(tl.int64), axis=0) - 1
    g = i - num_contexts
    is_gen = (g >= 0) & (g < num_gens)
    start = tl.load(batch_indices + g, mask=is_gen, other=0).to(tl.int64) * width
    accepted = tl.load(num_accepted + i, mask=is_gen, other=0).to(tl.int64)
    gen = start + accepted - 1 + num_ctx_tokens
    tl.store(out + i, tl.where(is_ctx, last, gen), mask=i < num_contexts + num_gens)


@triton.jit(
    do_not_specialize=["batch", "num_draft", "accepted_stride", "drafts_stride"],
    do_not_specialize_on_alignment=["accepted", "batch_indices", "num_accepted", "drafts"],
)
def _next_new_tokens_kernel(
    accepted,  # [>= batch, accepted_stride] int32
    batch_indices,  # [>= batch] int32
    num_accepted,  # [>= batch] int32
    drafts,  # [batch, drafts_stride] int32
    out,  # [batch, num_draft + 1] int32
    batch,
    num_draft,
    accepted_stride,
    drafts_stride,
    BLOCK: tl.constexpr,
    COLS: tl.constexpr,
):
    b = tl.arange(0, BLOCK)
    live = b < batch
    row = tl.load(batch_indices + b, mask=live, other=0).to(tl.int64)
    last = tl.load(num_accepted + b, mask=live, other=1).to(tl.int64) - 1
    first = tl.load(accepted + row * accepted_stride + last, mask=live, other=0)
    j = tl.arange(0, COLS)[None, :]
    rows = b[:, None]
    tail = tl.load(
        drafts + rows.to(tl.int64) * drafts_stride + (j - 1),
        mask=live[:, None] & (j >= 1) & (j <= num_draft),
        other=0,
    )
    values = tl.where(j == 0, first[:, None], tail)
    tl.store(out + rows * (num_draft + 1) + j, values, mask=live[:, None] & (j <= num_draft))


class Step0Rows(OpWrapper):
    """``cat([cumsum(seq_lens[:num_contexts]) - 1, batch_indices[:num_gens] * width + num_accepted[num_contexts:
    num_contexts + num_gens] - 1 + num_ctx_tokens])`` as int64: the first draft step's row of every request."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="a decode step of 28 requests at MTP-3",
            spec=dict(num_contexts=0, num_gens=28, width=4, num_ctx_tokens=0, block=128),
        ),
        Cell(
            why="a mixed step: 3 context chunks, then 5 generation requests",
            spec=dict(num_contexts=3, num_gens=5, width=4, num_ctx_tokens=2900, block=128),
        ),
        Cell(
            why="context requests only",
            spec=dict(num_contexts=7, num_gens=0, width=4, num_ctx_tokens=700, block=16),
        ),
    )

    def __call__(
        self,
        seq_lens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        num_contexts: int,
        num_gens: int,
        width: int,
        num_ctx_tokens: int,
        block: int,
    ) -> torch.Tensor:
        out = torch.empty(num_contexts + num_gens, dtype=torch.int64, device=num_accepted.device)
        if out.numel():
            _step0_rows_kernel[(1,)](
                seq_lens,
                num_accepted,
                batch_indices,
                out,
                num_contexts,
                num_gens,
                width,
                num_ctx_tokens,
                BLOCK=block,
                num_warps=4,
            )
        return out

    def reference(
        self,
        seq_lens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        num_contexts: int,
        num_gens: int,
        width: int,
        num_ctx_tokens: int,
        block: int,
    ) -> torch.Tensor:
        """The worker's torch expression; ``block`` is ignored."""
        last = torch.cumsum(seq_lens[:num_contexts], dim=0, dtype=torch.long) - 1
        start = (batch_indices[:num_gens] * width).long()
        gen = start + num_accepted[num_contexts : num_contexts + num_gens] - 1 + num_ctx_tokens
        return torch.cat([last, gen])

    def is_valid(
        self,
        seq_lens: torch.Tensor,
        num_accepted: torch.Tensor,
        batch_indices: torch.Tensor,
        num_contexts: int,
        num_gens: int,
        width: int,
        num_ctx_tokens: int,
        block: int,
    ) -> None:
        assert num_contexts + num_gens <= block, "one program holds every request"
        for t in (seq_lens, num_accepted, batch_indices):
            assert t.dtype == torch.int32 and t.is_contiguous()


class NextNewTokens(OpWrapper):
    """``cat([accepted[batch_indices[:batch], num_accepted[:batch] - 1, None], drafts], 1)`` as int32: each request's
    last accepted token followed by its ``num_draft`` draft tokens."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS: tuple[Cell, ...] = (
        Cell(
            why="28 requests at MTP-3, the drafts a stacked [batch, 3] tensor",
            spec=dict(batch=28, num_draft=3, width=4, block=128),
        ),
        Cell(
            why="one request at MTP-4, accepted-token rows wider than the window",
            spec=dict(batch=1, num_draft=4, width=6, block=16),
        ),
    )

    def __call__(
        self,
        accepted: torch.Tensor,
        drafts: torch.Tensor,
        batch_indices: torch.Tensor,
        batch: int,
        num_accepted: torch.Tensor,
        block: int,
    ) -> torch.Tensor:
        num_draft = drafts.shape[1]
        out = torch.empty((batch, num_draft + 1), dtype=torch.int32, device=accepted.device)
        if batch:
            _next_new_tokens_kernel[(1,)](
                accepted,
                batch_indices,
                num_accepted,
                drafts,
                out,
                batch,
                num_draft,
                accepted.stride(0),
                drafts.stride(0),
                BLOCK=block,
                COLS=triton.next_power_of_2(num_draft + 1),
                num_warps=4,
            )
        return out

    def reference(
        self,
        accepted: torch.Tensor,
        drafts: torch.Tensor,
        batch_indices: torch.Tensor,
        batch: int,
        num_accepted: torch.Tensor,
        block: int,
    ) -> torch.Tensor:
        """The worker's torch expression; ``block`` is ignored."""
        first = accepted[batch_indices[:batch], num_accepted - 1].unsqueeze(1)
        return torch.concat([first, drafts], dim=1)

    def is_valid(
        self,
        accepted: torch.Tensor,
        drafts: torch.Tensor,
        batch_indices: torch.Tensor,
        batch: int,
        num_accepted: torch.Tensor,
        block: int,
    ) -> None:
        assert batch <= block, "one program holds every request"
        assert accepted.dtype == drafts.dtype == torch.int32
        assert accepted.stride(1) == 1 and drafts.stride(1) == 1 and drafts.shape[0] == batch
        assert batch_indices.dtype == num_accepted.dtype == torch.int32
        assert num_accepted.shape[0] == batch


step0_rows = Step0Rows()
next_new_tokens = NextNewTokens()
