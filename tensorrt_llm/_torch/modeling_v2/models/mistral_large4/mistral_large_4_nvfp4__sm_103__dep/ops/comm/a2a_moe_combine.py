# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/comm/a2a_moe_combine.py (ARCHS=SM_103 and DEP8 cell);
# sm_103 and sm_107 are tuned separately and sm_107 is not modified here, so the two copies are kept apart.
"""Return the attention-DP expert partials to the ranks that own the rows and sum them there,
through the MNNVL one-sided alltoall."""

from __future__ import annotations

from collections.abc import Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._moe_workspace import MoeAlltoAllWorkspace

_ML4_DEP4 = dict(world_size=4, hidden=6144, num_experts=128, top_k=4, max_rows=16384)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, num_experts=128, top_k=4, max_rows=16384)


def a2a_moe_combine_payload(
    counts: Sequence[int], hidden: int, a2a: MoeAlltoAllWorkspace
) -> torch.Tensor:
    """The combine's input in ``a2a``'s workspace, bf16 ``[world * max(counts), hidden]``, the
    layout of the dispatch it follows: the expert runner writes its partial here, and
    ``a2a_moe_combine`` reads it in place. Valid between a dispatch and its combine."""
    return a2a.get_combine_payload_tensor_in_workspace(max(counts), hidden, torch.bfloat16)


class A2aMoeCombine(OpWrapper):
    """This rank's own rows' sum of the partials the ranks computed for them, freshly allocated
    bf16 ``[counts[rank], hidden]``.

    ``partial`` is ``a2a_moe_combine_payload`` after the runner wrote into it: row ``j`` of block
    ``r`` is this rank's expert window's output for the row rank ``r`` sent to slot ``j`` of the
    dispatch this combine follows. Each rank's row comes back from every rank it went to and those
    partials are summed in fp32 and rounded once; a rank it did not go to adds nothing.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 prefill step at max_num_tokens on every rank (uniform routing)",
            spec=dict(_ML4_DEP4, counts=(16384,) * 4, routing="uniform"),
        ),
        Cell(
            why="dep4 ragged counts spanning both sides of the one-shot workspace threshold",
            spec=dict(_ML4_DEP4, counts=(16384, 9001, 513, 2), routing="uniform"),
        ),
        Cell(
            why="dep4 every row on an expert of every rank: four partials summed per row",
            spec=dict(_ML4_DEP4, counts=(8192,) * 4, routing="spread"),
        ),
        Cell(
            why="dep4 hotspot routing: every partial returned from rank 0 only",
            spec=dict(_ML4_DEP4, counts=(4096,) * 4, routing="hotspot"),
        ),
        Cell(
            why="dep8 two-node prefill step at max_num_tokens on every rank (uniform routing)",
            spec=dict(_ML4_DEP8, counts=(16384,) * 8, routing="uniform"),
        ),
        Cell(
            why="dep8 two-node ragged counts spanning both sides of the one-shot workspace threshold",
            spec=dict(_ML4_DEP8, counts=(16384, 9001, 513, 2, 4096, 128, 36, 1), routing="uniform"),
        ),
        Cell(
            why="dep8 two-node every row on four distinct ranks: four partials summed per row",
            spec=dict(_ML4_DEP8, counts=(4096,) * 8, routing="spread"),
        ),
        Cell(
            why="dep8 two-node hotspot routing: every partial returned from rank 0 only",
            spec=dict(_ML4_DEP8, counts=(2048,) * 8, routing="hotspot"),
        ),
    )

    note = """
    ``MoeAlltoAllWorkspace.combine`` (``torch.ops.trtllm.moe_a2a_combine`` with
    ``payload_in_workspace=True``): each rank returns each row's partial to the owning rank, which
    accumulates up to ``world`` partials in fp32 and rounds once to bf16. Summation order is
    kernel-defined, so floating-point sums may differ by at most 1 ULP on random inputs while
    small-integer test partials match ``reference`` bitwise.

    Preconditions: collective; every rank calls it once after each ``a2a_moe_dispatch``.
    """

    def __call__(self, partial: torch.Tensor, a2a: MoeAlltoAllWorkspace) -> torch.Tensor:
        return a2a.combine(partial)

    def reference(
        self,
        partials: Sequence[torch.Tensor],
        hits: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """``partials[p]`` is what rank ``p``'s window gives this rank's rows (bf16
        ``[counts[rank], hidden]``) and ``hits[p]`` which of the rows went to ``p``: their fp32
        sum in rank order over the ranks each row went to, rounded once (the collective exception
        to mirroring ``__call__``)."""
        acc = torch.zeros_like(partials[0], dtype=torch.float32)
        for p, hit in zip(partials, hits):
            acc += p.float() * hit[:, None]
        return acc.to(partials[0].dtype)

    def is_valid(self, partial: torch.Tensor, a2a: MoeAlltoAllWorkspace) -> None:
        assert a2a is not None, "the engine built no alltoall"
        assert partial.dtype == torch.bfloat16 and partial.dim() == 2, (
            f"partial must be bf16 [world * max(counts), hidden], got {partial.dtype} "
            f"{tuple(partial.shape)}"
        )
        assert partial.is_contiguous() and partial.shape[0] % a2a.ep_size == 0, (
            "partial must be the combine payload (`a2a_moe_combine_payload`)"
        )


a2a_moe_combine = A2aMoeCombine()
