# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The built-in TP all-reduce, fused with the residual add and the next RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.distributed import AllReduce, AllReduceParams
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper


class M3AllReduce(OpWrapper):
    """``comm(x, all_reduce_params=params)``: the runtime's ``AllReduce`` over the TP group. ``params`` None: the
    plain sum over the ranks (the drafter's o_proj and down projection). With ``RESIDUAL_RMS_NORM`` params:
    ``updated = residual + sum_ranks(x)``, ``normed = rmsnorm(updated) * norm_weight``;
    returns (normed, updated). The strategy (``AllReduceStrategy.AUTO``: one-shot / two-shot Lamport, NCCL) is the
    communicator's per call.

    The layer boundaries the multicast all-reduce does not take run it: prefill and mixed steps, and generation steps
    beyond the multicast kernel's rows.
    """

    ARCHS = frozenset({Arch.SM_107})

    # The tp8 cells name no world size: the result does not depend on it, and the certifying matrix runs at every
    # world size one node can form (the tp8 target's two-tray group of 8 cannot be formed on one node).
    # The cells each Rubin target runs, by tensor-parallel size; ``CELLS`` is their union.
    CELLS_BY_TP: dict[int, tuple[Cell, ...]] = {
        2: (
            Cell(why="tp4, a prefill chunk", spec=dict(world=4, m=2048, hidden=6144)),
            Cell(why="tp4, a 64-row generation step", spec=dict(world=4, m=64, hidden=6144)),
            Cell(
                why="tp4, plain sum of eight drafter rows",
                spec=dict(world=4, m=8, hidden=6144, plain=True),
            ),
        ),
        4: (
            Cell(why="tp4, a prefill chunk", spec=dict(world=4, m=2048, hidden=6144)),
            Cell(why="tp4, a 64-row generation step", spec=dict(world=4, m=64, hidden=6144)),
            Cell(
                why="tp4, plain sum of eight drafter rows",
                spec=dict(world=4, m=8, hidden=6144, plain=True),
            ),
        ),
        8: (
            Cell(why="a prefill chunk", spec=dict(m=2048, hidden=6144)),
            Cell(why="a 64-row generation step", spec=dict(m=64, hidden=6144)),
            Cell(why="plain sum of eight drafter rows", spec=dict(m=8, hidden=6144, plain=True)),
        ),
    }
    CELLS: tuple[Cell, ...] = tuple(cell for cells in CELLS_BY_TP.values() for cell in cells)

    note = """
    The reduction order across ranks is the strategy's; `reference` sums the ranks' rows in fp32 in rank order, then
    adds the residual and normalizes (one bf16 rounding of the sum and one of the norm). A strategy may round the sum
    to bf16 before the residual add, so the residual sum agrees within one bf16 ulp of its operands' magnitude.
    """

    def __call__(self, x: torch.Tensor, comm: AllReduce, params: Optional[AllReduceParams]):
        return comm(x, all_reduce_params=params)

    def is_valid(self, x: torch.Tensor, comm: AllReduce, params: Optional[AllReduceParams]) -> None:
        """The fused residual add + RMSNorm reads ``params.residual`` and ``params.norm_weight`` as packed memory of
        ``x``'s dtype through raw pointers (only ``x`` is made contiguous; the Lamport / NCCL paths check neither dtype
        nor shape nor stride, ``thop/allreduceOp.cpp``): another dtype, shape or stride is read as other memory."""
        if params is None:
            return
        residual, norm_weight = (
            getattr(params, "residual", None),
            getattr(params, "norm_weight", None),
        )
        if residual is not None:
            assert (
                residual.dtype == x.dtype and residual.shape == x.shape and residual.is_contiguous()
            ), (
                f"residual must be a contiguous {x.dtype} {tuple(x.shape)}, got {residual.dtype} "
                f"{tuple(residual.shape)} contiguous={residual.is_contiguous()}"
            )
        if norm_weight is not None:
            assert (
                norm_weight.dtype == x.dtype
                and norm_weight.is_contiguous()
                and norm_weight.numel() == x.shape[-1]
            ), (
                f"norm_weight must be {x.shape[-1]} contiguous {x.dtype} elements, got {norm_weight.dtype} "
                f"{tuple(norm_weight.shape)} contiguous={norm_weight.is_contiguous()}"
            )

    def reference(self, xs, comm: AllReduce, params: Optional[AllReduceParams]):
        """``xs``: every rank's ``x`` in rank order (a collective's reference takes the group's inputs)."""
        total = torch.stack([x.float() for x in xs]).sum(0)
        if params is None:
            return total.to(xs[0].dtype)
        updated = (params.residual.float() + total).to(xs[0].dtype)
        h = updated.float()
        normed = (
            h
            * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + params.eps)
            * params.norm_weight.float()
        )
        return normed.to(xs[0].dtype), updated


m3_allreduce = M3AllReduce()
