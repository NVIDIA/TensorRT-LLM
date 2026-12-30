# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed BF16 experts on Hopper (SM90), with GEMV kernels for small batches."""

from __future__ import annotations

import torch
import triton

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ....moe import grouped_experts, grouped_experts_reference
from ...kernels.moe.moe_gemv import moe_down_gemv_kernel, moe_slot_sum_kernel, moe_up_gemv_kernel

__all__ = ["SMALL_BATCH_MAX_TOKENS", "bf16_small_batch_experts"]

#: Largest token count that runs the expert GEMV kernels when every rank holds a column
#: slice of every expert (expert parallelism of 1). Larger batches use the grouped GEMM.
SMALL_BATCH_MAX_TOKENS = 32

_UP_BLOCK_K = 256
_UP_BLOCK_N = 32
_DOWN_BLOCK_H = 32
_DOWN_MIN_BLOCK_N = 128
_SUM_BLOCK_H = 512


class Bf16SmallBatchExperts(OpWrapper):
    """Ungated routed BF16 experts, with kernels chosen by the number of tokens.

    The op computes what `moe.grouped_experts` computes. Each slot rounds its up
    projection, activation, weighted activation and down projection to BF16, and
    the slots of a token add in FP32. The result is FP32 `[tokens, hidden]`.

    * At most `max_tokens` tokens whose widths fit the GEMV tiling run three GEMV
      kernels. These kernels compute the up projection with the fused activation, the
      down projection per slot, and the slot sum.
    * All other inputs run `moe.grouped_experts`. With `act_rows`, it computes the
      activation in blocks of that many expert rows, which bounds its temporary memory.

    The kernels of the op do not synchronize with the host. In `moe.grouped_experts`, the
    first eager call for a clamp value can synchronize with the host once, when the family
    activation tests its kernel. During CUDA graph capture, the family does not run this
    test. The op keeps no state between calls.
    """

    ARCHS = frozenset({Arch.SM_90})
    CELLS = (
        Cell(
            why="one decode token whose slots all route to local experts (EP size 1)",
            spec=dict(tokens=1, topk=2, local=8, ep_size=1, ep_rank=0, hidden=256, inter=128),
        ),
        Cell(
            why="EP rank 1 of 2, where half of the slots route to remote experts and add zeros",
            spec=dict(tokens=5, topk=4, local=8, ep_size=2, ep_rank=1, hidden=512, inter=256),
        ),
        Cell(
            why="largest GEMV batch with top-10 routing and experts shared between tokens",
            spec=dict(tokens=32, topk=10, local=16, ep_size=1, ep_rank=0, hidden=256, inter=384),
        ),
        Cell(
            why="one token above the GEMV bound, so the grouped GEMM serves the batch",
            spec=dict(tokens=33, topk=2, local=8, ep_size=1, ep_rank=0, hidden=256, inter=128),
        ),
        Cell(
            why="intermediate width outside the GEMV tiling, so the grouped GEMM serves it",
            spec=dict(tokens=2, topk=2, local=4, ep_size=1, ep_rank=0, hidden=256, inter=96),
        ),
        Cell(
            why="activations beyond the clamp, which saturate to the clamp value",
            spec=dict(
                tokens=3, topk=2, local=4, ep_size=1, ep_rank=0, hidden=256, inter=128, clamp=0.125
            ),
        ),
        Cell(
            why="padding rows whose expert ids are -1, which add zeros like remote slots",
            spec=dict(
                tokens=4,
                topk=2,
                local=8,
                ep_size=1,
                ep_rank=0,
                hidden=256,
                inter=128,
                padding_rows=2,
            ),
        ),
        Cell(
            why="a NaN in a local expert reaches the tokens that route to it. Remote and padding "
            "slots still add zeros, also for a NaN input row",
            spec=dict(
                tokens=4,
                topk=2,
                local=8,
                ep_size=2,
                ep_rank=1,
                hidden=256,
                inter=128,
                padding_rows=1,
                nan=True,
            ),
        ),
        # The bound of the activation rows that `act_rows` gives `moe.grouped_experts`.
        Cell(
            why="largest GEMV batch with an activation bound, which the GEMV kernels do not use",
            spec=dict(
                tokens=32, topk=2, local=8, ep_size=1, ep_rank=0, hidden=256, inter=128, act_rows=16
            ),
        ),
        Cell(
            why="one token above the GEMV bound with remote slots and padding. The grouped GEMM "
            "computes the activation in blocks of act_rows expert rows, the last block partial",
            spec=dict(
                tokens=33,
                topk=2,
                local=8,
                ep_size=2,
                ep_rank=1,
                hidden=256,
                inter=128,
                padding_rows=2,
                act_rows=16,
            ),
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
        max_tokens: int = SMALL_BATCH_MAX_TOKENS,
        act_rows: int | None = None,
    ) -> torch.Tensor:
        """Apply the routed experts of this rank.

        Args:
            x: `[tokens, hidden]` BF16 expert inputs.
            expert_ids: `[tokens, topk]` global expert (or EPLB slot) ids.
            scores: `[tokens, topk]` routing weights.
            up: `[local, inter, hidden]` BF16 up projections of this rank.
            down: `[local, hidden, inter]` BF16 down projections of this rank.
            ep_rank: Expert-parallel rank; its experts start at `ep_rank * local`.
            clamp: Activation clamp value.
            max_tokens: Largest token count that runs the GEMV kernels.
            act_rows: Expert rows per activation block of `moe.grouped_experts`; None
                computes the activation of all rows at once.
        """
        tokens, hidden = x.shape
        if tokens == 0:
            return x.float()
        local, inter, _ = up.shape
        topk = expert_ids.shape[1]
        ids = expert_ids.contiguous().view(-1)
        weights = scores.contiguous().view(-1)
        activations = x if x.stride(-1) == 1 else x.contiguous()
        ep_offset = ep_rank * local
        if tokens <= max_tokens and hidden % _UP_BLOCK_K == 0 and inter % _DOWN_MIN_BLOCK_N == 0:
            return _gemv(activations, ids, weights, up, down, ep_offset, clamp, topk)
        return grouped_experts(x, expert_ids, scores, up, down, ep_rank, clamp, act_rows=act_rows)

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
        max_tokens: int = SMALL_BATCH_MAX_TOKENS,
        act_rows: int | None = None,
    ) -> torch.Tensor:
        """Per-slot FP32 reference.

        `max_tokens` selects the kernels and `act_rows` bounds memory. Neither changes the result,
        so the reference ignores them.
        """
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
        max_tokens: int = SMALL_BATCH_MAX_TOKENS,
        act_rows: int | None = None,
    ) -> None:
        # The kernels read each weight row as one contiguous run and size their
        # loads from `x` and `up`; other layouts read the wrong elements.
        if x.dtype != torch.bfloat16 or up.dtype != x.dtype or down.dtype != x.dtype:
            raise ValueError("x, up and down must be BF16")
        if up.stride(-1) != 1 or down.stride(-1) != 1:
            raise ValueError("up and down must be contiguous in their last dimension")
        local, inter, hidden = up.shape
        if x.shape[1] != hidden or tuple(down.shape) != (local, hidden, inter):
            raise ValueError(
                f"x {tuple(x.shape)}, up {tuple(up.shape)} and down {tuple(down.shape)} disagree"
            )
        # The kernels flatten the routing and read `tokens * expert_ids.shape[1]` slots,
        # so routing with more or fewer dimensions gives tokens the slots of other tokens.
        if (
            expert_ids.ndim != 2
            or expert_ids.shape != scores.shape
            or expert_ids.shape[0] != x.shape[0]
        ):
            raise ValueError("expert_ids and scores must both be [tokens, topk]")


def _gemv(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ep_offset: int,
    clamp: float,
    topk: int,
) -> torch.Tensor:
    tokens, hidden = x.shape
    local, inter, _ = up.shape
    rows = tokens * topk
    hidden_rows = torch.empty((rows, inter), dtype=x.dtype, device=x.device)
    moe_up_gemv_kernel[(rows, triton.cdiv(inter, _UP_BLOCK_N))](
        x,
        x.stride(0),
        ids,
        weights,
        up,
        up.stride(0),
        up.stride(1),
        hidden_rows,
        ep_offset,
        clamp,
        E_LOCAL=local,
        K_TOP=topk,
        H=hidden,
        N=inter,
        BN=_UP_BLOCK_N,
        BK=_UP_BLOCK_K,
        num_warps=4,
    )
    slot_out = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    moe_down_gemv_kernel[(rows, triton.cdiv(hidden, _DOWN_BLOCK_H))](
        hidden_rows,
        ids,
        down,
        down.stride(0),
        down.stride(1),
        slot_out,
        ep_offset,
        E_LOCAL=local,
        H=hidden,
        N=inter,
        BH=_DOWN_BLOCK_H,
        BN=256 if inter % 256 == 0 else _DOWN_MIN_BLOCK_N,
        num_warps=4,
    )
    out = torch.empty((tokens, hidden), dtype=torch.float32, device=x.device)
    moe_slot_sum_kernel[(tokens, triton.cdiv(hidden, _SUM_BLOCK_H))](
        slot_out, out, K_TOP=topk, H=hidden, BLOCK_H=_SUM_BLOCK_H, num_warps=4
    )
    return out


bf16_small_batch_experts = Bf16SmallBatchExperts()
