# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short decode joins on two or four GB300 trays. All ranks consume the same token rows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ..moe.ergo_mxfp4_experts import combine_routes, ergo_mxfp4_experts
from ..residual.ergo_gated_residual import (
    ergo_feed_forward_join,
    ergo_gated_residual,
    ergo_gated_residual_for_experts,
)
from .ergo_mnnvl_sum import ergo_mnnvl_sum

if TYPE_CHECKING:
    from ...kernels.collective_residual_plan import CollectiveResidualPlan
    from ...kernels.routed_experts import DecodeExpertPlan


class ExpertShard(NamedTuple):
    fc1_w: torch.Tensor
    fc1_s: torch.Tensor
    fc2_w: torch.Tensor
    fc2_s: torch.Tensor
    norm: torch.Tensor


def _operand(
    t: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    alignment: int = 16,
) -> None:
    assert t.device == device and t.shape == shape and t.dtype == dtype
    assert t.is_contiguous() and t.data_ptr() % alignment == 0


def _join_operands(
    plan: CollectiveResidualPlan,
    residual: torch.Tensor,
    norm: torch.Tensor,
    branch: torch.Tensor,
    residual_coeff: torch.Tensor,
    next_weight: torch.Tensor,
) -> None:
    t, h = residual.shape
    dev = plan.device
    assert dev.type == "cuda" and h == 8192 and 0 < t <= plan.max_tokens
    _operand(residual, (t, h), torch.float32, dev)
    for w in (norm, branch, residual_coeff, next_weight):
        _operand(w, (h,), torch.float32, dev)


def _l2_hints(plan: CollectiveResidualPlan, tensors: tuple[torch.Tensor, ...]) -> None:
    """At most `_PREFETCH_RANGES` dense 2D tensors on the plan's device, only hinted into L2."""
    from ...kernels.collective_residual_plan import _PREFETCH_RANGES

    assert len(tensors) <= _PREFETCH_RANGES
    for t in tensors:
        assert t.device == plan.device and t.dim() == 2
        assert t.is_contiguous() or t.t().is_contiguous()
        assert t.data_ptr() % 16 == 0 and t.numel() * t.element_size() % 16 == 0


class ErgoCollectiveJoin(OpWrapper):
    """Sum BF16 partial projections in rank order, join the FP32 residual and emit the next BF16 input."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one speculative block; next layer is dense", spec=dict(tokens=9, quant=False)),
        Cell(
            why="one speculative block entering the routed experts", spec=dict(tokens=9, quant=True)
        ),
        Cell(why="two-shot projection feeding a dense layer", spec=dict(tokens=10, quant=False)),
        Cell(
            why="largest clustered join feeding the routed experts",
            spec=dict(tokens=36, quant=True),
        ),
        Cell(why="TP8 whole-row join with MXFP8 output", spec=dict(tokens=45, quant=True)),
        Cell(why="TP8 whole-row join of ten verification blocks", spec=dict(tokens=90, quant=True)),
        Cell(
            why="largest TP8 whole-row join with reducing CTAs", spec=dict(tokens=135, quant=True)
        ),
        Cell(
            why="TP8 whole-row join reduced by the token owners", spec=dict(tokens=144, quant=True)
        ),
    )

    def __call__(
        self,
        plan: CollectiveResidualPlan,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        quant: bool = False,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        return plan.attn(
            partial,
            residual,
            norm,
            branch,
            residual_coeff,
            next_weight,
            quant=quant,
            l2_prefetch=l2_prefetch,
        )

    def is_valid(
        self,
        plan: CollectiveResidualPlan,
        partial: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        quant: bool = False,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> None:
        _join_operands(plan, residual, norm, branch, residual_coeff, next_weight)
        _operand(partial, residual.shape, torch.bfloat16, residual.device)
        _l2_hints(plan, l2_prefetch)

    def reference(
        self,
        plan: CollectiveResidualPlan,
        partials_by_rank: Sequence[torch.Tensor],
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        quant: bool = False,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        """The collective reference takes all partials in TP rank order; L2 hints change no value."""
        assert len(partials_by_rank) == plan.ranks
        total = ergo_mnnvl_sum.reference(partials_by_rank)
        operands = (total, residual, norm, branch, residual_coeff, next_weight, plan.eps)
        if quant:
            return ergo_gated_residual_for_experts.reference(*operands, prefill_sms=0)
        return ergo_gated_residual.reference(*operands, torch.bfloat16)


class ErgoCollectiveExperts(OpWrapper):
    """Compute this rank's MXFP4/MXFP8 experts and join their sum and the shared projection."""

    ARCHS = frozenset({Arch.SM_103})
    CELLS = (
        Cell(why="one speculative block using replica slots", spec=dict(tokens=9, replicas=True)),
        Cell(why="four rows of owner-routed partials", spec=dict(tokens=4, replicas=False)),
        Cell(
            why="one speculative block over each rank's own experts",
            spec=dict(tokens=9, replicas=False),
        ),
        Cell(
            why="the shared expert runs on a second stream during TEP8 route reduction",
            spec=dict(tokens=36, replicas=False),
        ),
        Cell(
            why="two-shot exchange with the eight route norms folded into the join",
            spec=dict(tokens=27, replicas=True),
        ),
        Cell(
            why="separate route reduction before the last two-shot exchange",
            spec=dict(tokens=28, replicas=True),
        ),
        Cell(
            why="TP8 whole-row join folds the expert routes of five verification blocks",
            spec=dict(tokens=45, replicas=True),
        ),
        Cell(why="TP8 whole-row join at capacity", spec=dict(tokens=90, replicas=True)),
        Cell(
            why="largest TP8 whole-row expert join with reducing CTAs",
            spec=dict(tokens=117, replicas=True),
        ),
        Cell(
            why="TP8 whole-row expert join reduced by the token owners",
            spec=dict(tokens=144, replicas=True),
        ),
        Cell(
            why="one verification block over TP8 online replica slots",
            spec=dict(tokens=9, replicas=True, online=True),
        ),
        Cell(
            why="TP8 online replicas hold 16 of the left neighbor's experts",
            spec=dict(tokens=36, replicas=True, online=True),
        ),
        Cell(
            why="TP8 whole-row join of five verification blocks over online replica slots",
            spec=dict(tokens=45, replicas=True, online=True),
        ),
        Cell(
            why="TP8 whole-row join over online replica slots",
            spec=dict(tokens=90, replicas=True, online=True),
        ),
        Cell(
            why="TP8 whole-row join of sixteen verification blocks over online replica slots",
            spec=dict(tokens=144, replicas=True, online=True),
        ),
    )

    def __call__(
        self,
        plan: CollectiveResidualPlan,
        experts: DecodeExpertPlan,
        xq: tuple[torch.Tensor, torch.Tensor],
        ids: torch.Tensor,
        weights: torch.Tensor,
        shard: ExpertShard,
        shared: torch.Tensor,
        shared_norm: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        shared_stream: torch.cuda.Stream | None = None,
        prefetch: Callable[[], None] | None = None,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        tokens, hidden = residual.shape
        rows, permutation = experts.routed_rows(*xq, ids, *shard[:4], plan.local_offset)
        if tokens <= plan.fold_limit:
            routed = None
            fold = (rows, permutation, ids, weights, shard.norm)
        else:
            routed = combine_routes(
                rows,
                permutation,
                ids,
                weights,
                shard.norm,
                plan.eps,
                num_tokens=tokens,
                hidden=hidden,
                local_expert_offset=plan.local_offset,
                out_dtype=torch.bfloat16,
                append=None,
            )
            fold = None
        # Issue the next layer's prefetch before the main stream waits for the shared expert.
        if prefetch is not None:
            prefetch()
        if shared_stream is not None:
            torch.cuda.current_stream(shared.device).wait_stream(shared_stream)
        return plan.moe(
            routed,
            shared,
            shared_norm,
            residual,
            norm,
            branch,
            residual_coeff,
            next_weight,
            fold=fold,
            l2_prefetch=l2_prefetch,
        )

    def is_valid(
        self,
        plan: CollectiveResidualPlan,
        experts: DecodeExpertPlan,
        xq: tuple[torch.Tensor, torch.Tensor],
        ids: torch.Tensor,
        weights: torch.Tensor,
        shard: ExpertShard,
        shared: torch.Tensor,
        shared_norm: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        shared_stream: torch.cuda.Stream | None = None,
        prefetch: Callable[[], None] | None = None,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> None:
        _join_operands(plan, residual, norm, branch, residual_coeff, next_weight)
        t, h = residual.shape
        dev = residual.device
        assert prefetch is None or callable(prefetch)
        _l2_hints(plan, l2_prefetch)
        if shared_stream is not None:
            assert shared_stream.device == dev
        e = experts.local_experts
        local = 256 // plan.ranks
        assert e == plan.local_experts and local <= e <= 2 * local
        assert plan.local_offset == (0 if e > local else plan.rank * e)
        data, scales = xq
        _operand(shared, (t, h), torch.bfloat16, dev)
        _operand(shared_norm, (h,), torch.float32, dev)
        _operand(data, (t, h), torch.float8_e4m3fn, dev)
        _operand(scales, (t * h // 32,), torch.uint8, dev)
        _operand(ids, (t, 8), torch.int32, dev, 4)
        _operand(weights, (t, 8), torch.float32, dev, 4)
        for w, size in zip(
            shard[:4], ((e, 4096, h // 2), (e, 4096, h // 32), (e, h, 2048), (e, h, 128))
        ):
            _operand(w, size, torch.uint8, dev, 32)
        _operand(shard.norm, (e, h), torch.float32, dev)

    def reference(
        self,
        plan: CollectiveResidualPlan,
        experts: DecodeExpertPlan,
        xq: tuple[torch.Tensor, torch.Tensor],
        ids: torch.Tensor,
        weights: torch.Tensor,
        shard: ExpertShard,
        shared: torch.Tensor,
        shared_norm: torch.Tensor,
        residual: torch.Tensor,
        norm: torch.Tensor,
        branch: torch.Tensor,
        residual_coeff: torch.Tensor,
        next_weight: torch.Tensor,
        *,
        shared_stream: torch.cuda.Stream | None = None,
        prefetch: Callable[[], None] | None = None,
        l2_prefetch: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...]:
        """Use each rank's checkpoint-layout weights; gather its two BF16 partials before summing."""
        import torch.distributed as dist

        assert dist.get_world_size() == plan.ranks and dist.get_rank() == plan.rank
        partial = ergo_mxfp4_experts.reference(
            xq,
            ids,
            weights,
            *shard[:4],
            None,
            shard.norm,
            256,
            8,
            4096,
            plan.local_offset,
            plan.local_experts,
            plan.eps,
            torch.bfloat16,
            append=None,
            enable_pdl=False,
        )
        if shared_stream is not None:
            torch.cuda.current_stream(shared.device).wait_stream(shared_stream)
        local = torch.stack((partial, shared))
        all_ranks = [torch.empty_like(local) for _ in range(plan.ranks)]
        dist.all_gather(all_ranks, local)
        routed, shared = ergo_mnnvl_sum.reference(all_ranks).unbind(0)
        return ergo_feed_forward_join.reference(
            routed,
            shared,
            shared_norm,
            residual,
            norm,
            branch,
            residual_coeff,
            next_weight,
            plan.eps,
        )


ergo_collective_join = ErgoCollectiveJoin()
ergo_collective_experts = ErgoCollectiveExperts()
