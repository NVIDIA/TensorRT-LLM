# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE FC2 with the finalize fused (``kernels/moe/fc2.py`` + ``kernels/moe/finalize.py``)."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper

from ...kernels.moe import fc2 as _fc2
from ...kernels.moe.plan import ExpertWeights, RoutingPlan

#: Local experts per rank at EP16 (896 / 16).
LOCAL_EXPERTS = 56


def _cell(ranks: int, tokens: int, lamport: bool, why: str) -> Cell:
    return Cell(why=why, spec=dict(rows=ranks * tokens, local=LOCAL_EXPERTS, lamport=lamport))


class K3MoeFc2Finalize(OpWrapper):
    """``out[r] = bf16(sum over k = 0..15 in order, FP32, of topk_w[r, k] * y[e2p[r * 16 + k]])`` for every received
    row ``r`` (zero without a local pair), with ``y[p] = bf16(dequant(act[p]) @ dequant(W2[e])^T)`` for every valid
    permuted row ``p`` of local expert ``e``: ``act`` E4M3 ``[P, 3072]`` with linear ``act_sf [P, 96]``, ``W2`` the
    TRTLLM-Gen layout read in place, ``topk_w`` BF16 ``[R, 16]``, ``out`` BF16 ``[R, 3584]`` (the combine payload).
    A row with one local pair is written straight from the FC2 accumulator; the pairs of a row with several are
    staged in ``y`` (``[P, 3584]`` BF16 workspace) and summed, and rows without a pair zeroed, by the finalize kernel
    launched behind FC2. Returns ``out``.

    ``rows_used`` (the int32 word of the FC1 -> FC2 slot pair): the Lamport consumer build. ``act`` / ``act_sf`` are
    the slots FC1 writes by TMA without counters; every act chunk comes by a TMA load that checks its 16-byte pieces
    against 0x80 and the scale words are checked against 0xFF, an invalid stage is reloaded after the FC1 grid, and
    CTA 0 stores the plan's padded rows into ``rows_used`` (the rows the next FC1 re-arms)."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _cell(16, 1, False, "DEP16, one token per rank: tile 8"),
        _cell(16, 32, False, "DEP16, 32 tokens per rank: the last R of tile 8"),
        _cell(16, 64, False, "DEP16, 64 tokens per rank: tile 16"),
        _cell(16, 128, False, "DEP16, 128 tokens per rank: tile 32"),
        _cell(16, 1, True, "fc1_fc2 consumer build, one token per rank"),
        _cell(16, 128, True, "fc1_fc2 consumer build at the window's last count"),
    )
    note = """
    Each output element comes from one CTA's fixed-order K loop, so the result is deterministic and does not depend on
    the grid. The finalize sums in k order in FP32 and rounds once, as the TRTLLM-Gen finalize, so the fused and the
    two-kernel forms are bitwise equal. One graph serves any routing: which rows FC2 writes follows from the plan on
    the device.
    """

    def __call__(
        self,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        weights: ExpertWeights,
        plan: RoutingPlan,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        rows_used: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        _fc2.run_v2(act, act_sf, weights, plan, topk_w, out, rows_used=rows_used, y=y)
        return out

    def reference(
        self,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        weights: ExpertWeights,
        plan: RoutingPlan,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        y: torch.Tensor,
        rows_used: Optional[torch.Tensor] = None,
    ):
        raise NotImplementedError(
            "the test builds the fp32 reference from the dequantized checkpoint-layout MXFP4 weights"
        )


k3_moe_fc2_finalize = K3MoeFc2Finalize()
