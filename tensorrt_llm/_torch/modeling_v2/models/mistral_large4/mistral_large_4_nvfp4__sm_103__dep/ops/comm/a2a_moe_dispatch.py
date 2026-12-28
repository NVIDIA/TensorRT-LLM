# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(kernel): same code as
# ../../mistral_large_4_nvfp4__sm_107__dep/ops/comm/a2a_moe_dispatch.py (ARCHS=SM_103 and DEP8 cell);
# sm_103 and sm_107 are tuned separately and sm_107 is not modified here, so the two copies are kept apart.
"""Send each attention-DP rank's routed-expert inputs only to the ranks holding their experts,
through the MNNVL one-sided alltoall."""

from __future__ import annotations

from collections.abc import Sequence

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ._moe_workspace import MoeAlltoAllWorkspace
from ._moe_workspace import build_moe_alltoall as build_moe_alltoall

_ML4_DEP4 = dict(world_size=4, hidden=6144, num_experts=128, top_k=4, max_rows=16384)
_ML4_DEP8 = dict(world_size=8, nodes=2, hidden=6144, num_experts=128, top_k=4, max_rows=16384)


class A2aMoeDispatch(OpWrapper):
    """The rows every rank sent this rank: ``(codes, scales, ids, weights)``, each
    ``[world * max(counts), width]``, row block ``r`` holding rank ``r``'s rows that have one of
    their experts in this rank's window, in arrival order, then rows whose ids are all -1. Codes,
    scales and weights arrive bit for bit, and ids as the global expert ids they were sent with.

    ``codes`` is uint8 ``[counts[rank], hidden // 2]``, ``scales`` uint8
    ``[counts[rank], hidden // 16]``, ``ids`` int32 and ``weights`` bf16 ``[counts[rank], top_k]``,
    this rank's own rows. The results are views of ``a2a``'s workspace, valid until its combine
    (``a2a_moe_combine``), which must follow before the next dispatch. Every rank calls with the
    same ``counts``.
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
            why="dep4 worst-case cross-rank traffic: every row routed to all four ranks",
            spec=dict(_ML4_DEP4, counts=(8192,) * 4, routing="spread"),
        ),
        Cell(
            why="dep4 hotspot routing: every row targets rank 0's experts only",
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
            why="dep8 two-node worst-case cross-rank traffic: every row routed to four distinct ranks",
            spec=dict(_ML4_DEP8, counts=(4096,) * 8, routing="spread"),
        ),
        Cell(
            why="dep8 two-node hotspot routing: every row targets rank 0's experts only",
            spec=dict(_ML4_DEP8, counts=(2048,) * 8, routing="hotspot"),
        ),
    )

    note = """
    ``MoeAlltoAllWorkspace.dispatch`` (``torch.ops.trtllm.moe_a2a_dispatch`` followed by
    ``torch.ops.trtllm.moe_a2a_sanitize_expert_ids``) over MNNVL memory, on the workspace
    ``build_moe_alltoall`` constructs. Each rank writes each of its rows once into the receive
    region of every rank holding one of the row's experts; unrouted receive slots carry expert
    id -1, which the MoE runner skips.

    Preconditions: collective; every rank calls with the same ``counts``, no entry exceeds
    ``a2a.max_num_tokens_per_rank``, and each dispatch must be paired with one ``a2a_moe_combine``
    before the next dispatch.
    """

    def __call__(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        a2a: MoeAlltoAllWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return a2a.dispatch(codes, scales, ids, weights, list(counts))

    def reference(
        self,
        per_rank_inputs: Sequence[Sequence[torch.Tensor]],
        rank: int,
        num_experts: int,
    ) -> list[tuple[torch.Tensor, ...]]:
        """Per source rank, its rows with an expert in ``rank``'s window, in the source's row
        order: what that source's block holds, up to row order and the -1 rows (the collective
        exception to mirroring ``__call__``)."""
        per = num_experts // len(per_rank_inputs)
        lo, hi = rank * per, (rank + 1) * per
        out = []
        for codes, scales, ids, weights in per_rank_inputs:
            hit = ((ids >= lo) & (ids < hi)).any(dim=1)
            out.append((codes[hit], scales[hit], ids[hit], weights[hit]))
        return out

    def is_valid(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        counts: Sequence[int],
        a2a: MoeAlltoAllWorkspace,
    ) -> None:
        assert a2a is not None, "the engine built no alltoall"
        assert len(counts) == a2a.ep_size, (len(counts), a2a.ep_size)
        assert max(counts) <= a2a.max_num_tokens_per_rank, (
            f"counts {tuple(counts)} pass the alltoall's {a2a.max_num_tokens_per_rank} rows"
        )
        n = counts[a2a.ep_rank]
        for name, t, dtype, width in (
            ("codes", codes, torch.uint8, None),
            ("scales", scales, torch.uint8, None),
            ("ids", ids, torch.int32, a2a.top_k),
            ("weights", weights, torch.bfloat16, a2a.top_k),
        ):
            assert t.dim() == 2 and t.shape[0] == n and t.is_contiguous(), (
                f"{name} {tuple(t.shape)} must be this rank's {n} rows, packed 2-D"
            )
            assert t.dtype == dtype and (width is None or t.shape[1] == width), (name, t.dtype)


a2a_moe_dispatch = A2aMoeDispatch()
