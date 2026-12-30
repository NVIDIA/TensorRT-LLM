# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The family's BF16 routed experts with their glue in three launches.

The MTP block of this ModelCore keeps its routed experts in BF16. A decode step runs them with
``moe.grouped_experts`` in each of its MTP drafts. ``grouped_bf16_experts_sm90`` keeps the two
grouped GEMM calls and the slot sum of that function. Three kernels (``kernels/experts_bf16.py``)
fuse the rest. They sort the slots stably by local expert and gather the rows, apply the weighted
clamped relu2, and mask, unpermute and widen the slots. Every GEMM operand, its row order
included, and the tensor the sum reduces are the family's, so the result has the family's bits.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import triton
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..moe import grouped_experts, grouped_experts_reference
from .kernels.experts_bf16 import (
    _bf16_experts_act_kernel,
    _bf16_experts_permute_kernel,
    _bf16_experts_unpermute_kernel,
)
from .relu2 import check_table

__all__ = ["GroupedBf16ExpertsSm90", "grouped_bf16_experts_sm90"]

#: The fused glue serves calls of up to this many slots (tokens x top-k). It covers every decode
#: graph of this ModelCore, whose first draft has 7 rows per request. A slot's program scans all
#: slots for its rank, so a larger call, a long prefill, runs the family code (an O(slots) sort).
MAX_SLOTS = 8192
_CHUNK = 128
_EXPERT_BLOCK = 16
_ROW_BLOCK = 512
_ELEMENTWISE_BLOCK = 1024


class GroupedBf16ExpertsSm90(OpWrapper):
    """``moe.grouped_experts`` on BF16 expert banks, its glue in three kernels.

    ``x`` is the [tokens, latent] BF16 expert input. ``expert_ids`` and ``scores`` are the
    [tokens, topk] integer expert IDs and FP32 routing weights. ``up`` and ``down`` are the BF16
    [experts, inter, latent] and [experts, latent, inter] banks of EP rank ``ep_rank``. ``table``
    is ``relu2.relu2_table`` for ``clamp``. Returns the [tokens, latent] FP32 slot sum, bit for bit
    ``grouped_experts(..., mm_fn=mm_fn, act_rows=act_rows)``. Calls of over ``MAX_SLOTS`` slots run
    that function, the only path that reads ``act_rows``. The reference is the plain PyTorch
    ``moe.grouped_experts_reference`` and ignores ``table``, ``mm_fn`` and ``act_rows``.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="first MTP draft at TP4 and concurrency 1: seven candidate rows, top-10 of 512 "
            "local experts (MoE TP4 x EP1), latent 1536 and expert width 1792",
            spec=dict(tokens=(7,), topk=10, experts=512, latent=1536, inter=1792),
        ),
        Cell(
            why="MTP drafts two to six at TP4 and concurrency 1: one row of ten slots",
            spec=dict(tokens=(1,), topk=10, experts=512, latent=1536, inter=1792),
        ),
        Cell(
            why="first drafts of 2, 3 and 16 requests (140, 210 and 1120 slots): the rank and "
            "expert counts of each program span two to nine 128-slot chunks",
            spec=dict(tokens=(14, 21, 112), topk=10, experts=512, latent=1536, inter=1792),
        ),
        Cell(
            why="EP rank 1 of two: remote slots sort after the last local group into rows no "
            "GEMM computes, and sum as +0",
            spec=dict(
                tokens=(7, 1), topk=10, experts=256, ep=2, ep_rank=1, latent=1536, inter=1792
            ),
        ),
        Cell(
            why="no local slot on EP rank 1 of two: every end is zero, the GEMMs compute no row "
            "and the sum is +0",
            spec=dict(
                tokens=(3,),
                topk=10,
                experts=256,
                ep=2,
                ep_rank=1,
                latent=256,
                inter=256,
                remote_only=True,
            ),
        ),
        Cell(
            why="tied keys: every request routes to the same ten experts in rotated slot "
            "orders, and one row repeats an expert in all its slots; ties keep slot order",
            spec=dict(tokens=(16,), topk=10, experts=512, latent=1536, inter=1792, ties=True),
        ),
        Cell(
            why="one-hot projections that carry saturated (|h| >= 64), subnormal, signed-zero, "
            "infinite and NaN activations, and zero, subnormal and huge routing weights",
            spec=dict(tokens=(7,), topk=4, experts=16, latent=256, inter=256, extreme=True),
        ),
        Cell(
            why="strided operands: the latent rows a column window of a wider tensor, the IDs "
            "and weights transposed views, as an attention-DP gather may hand them over",
            spec=dict(tokens=(7,), topk=10, experts=512, latent=1536, inter=1792, strided=True),
        ),
        Cell(
            why="widths that are not multiples of the kernels' blocks, three slots per row and "
            "fewer experts than one expert block",
            spec=dict(tokens=(5,), topk=3, experts=6, latent=136, inter=200),
        ),
        Cell(
            why="8192 slots, the last call of the fused glue, and 8200 slots, the first that "
            "runs the family code",
            spec=dict(tokens=(1024, 1025), topk=8, experts=64, latent=256, inter=128),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        table: torch.Tensor,
        mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
        act_rows: int | None = None,
    ) -> torch.Tensor:
        tokens, latent = x.shape
        topk = expert_ids.shape[1]
        slots = tokens * topk
        if tokens == 0 or slots > MAX_SLOTS:
            return grouped_experts(
                x, expert_ids, scores, up, down, ep_rank, clamp, mm_fn=mm_fn, act_rows=act_rows
            )
        num_local = up.shape[0]
        device = x.device
        rows = torch.empty((slots + 1, latent), dtype=x.dtype, device=device)
        ends = torch.empty((num_local,), dtype=torch.int32, device=device)
        scale = torch.empty((slots + 1,), dtype=torch.float32, device=device)
        dest = torch.empty((slots,), dtype=torch.int32, device=device)
        _bf16_experts_permute_kernel[(max(slots + 1, triton.cdiv(num_local, _EXPERT_BLOCK)),)](
            x,
            x.stride(0),
            x.stride(1),
            expert_ids,
            expert_ids.stride(0),
            expert_ids.stride(1),
            scores,
            scores.stride(0),
            scores.stride(1),
            rows,
            ends,
            scale,
            dest,
            slots,
            ep_rank * num_local,
            num_local,
            TOPK=topk,
            LATENT=latent,
            ROW_BLOCK=_ROW_BLOCK,
            CHUNK=_CHUNK,
            EXPERT_BLOCK=_EXPERT_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
        # The family's GEMM calls, on operands with the family's bits and row order.
        hidden = mm_fn(rows, up.transpose(1, 2), offs=ends)
        del rows
        numel = hidden.numel()
        _bf16_experts_act_kernel[(triton.cdiv(numel, _ELEMENTWISE_BLOCK),)](
            hidden,
            table,
            scale,
            numel,
            INTER=hidden.shape[1],
            BLOCK=_ELEMENTWISE_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
        result = mm_fn(hidden, down.transpose(1, 2), offs=ends)
        del hidden
        widened = torch.empty((tokens, topk, latent), dtype=torch.float32, device=device)
        numel = widened.numel()
        _bf16_experts_unpermute_kernel[(triton.cdiv(numel, _ELEMENTWISE_BLOCK),)](
            result,
            result.stride(0),
            dest,
            widened,
            numel,
            LATENT=latent,
            BLOCK=_ELEMENTWISE_BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return widened.sum(1)

    def reference(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        table: torch.Tensor,
        mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
        act_rows: int | None = None,
    ) -> torch.Tensor:
        return grouped_experts_reference(x, expert_ids, scores, up, down, ep_rank, clamp)

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        ep_rank: int,
        clamp: float,
        *,
        table: torch.Tensor,
        mm_fn: Callable[..., torch.Tensor] = F.grouped_mm,
        act_rows: int | None = None,
    ) -> None:
        assert x.dtype == up.dtype == down.dtype == torch.bfloat16, (
            "the activation looks up the BF16 codes of the up projection"
        )
        assert x.dim() == expert_ids.dim() == 2 and expert_ids.shape[0] == x.shape[0], (
            "one row of expert IDs per latent row"
        )
        assert scores.dtype == torch.float32 and scores.shape == expert_ids.shape, (
            "one FP32 routing weight per slot; a wider weight promotes the family's product"
        )
        assert down.dim() == 3 and down.shape[1] == x.shape[1], (
            "the down projection returns rows of the latent width"
        )
        check_table(table, clamp)


grouped_bf16_experts_sm90 = GroupedBf16ExpertsSm90()
