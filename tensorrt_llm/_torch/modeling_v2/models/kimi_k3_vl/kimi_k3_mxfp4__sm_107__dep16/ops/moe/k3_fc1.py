# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE FC1 (``kernels/moe/fc1.py``): gathered MXFP8 rows x MXFP4 gate/up weights, SiTU-GLU, MXFP8."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.moe import fc1 as _fc1
from ...kernels.moe.plan import TOP_K, ExpertWeights, RoutingPlan
from .k3_latent_down import dequantize_mxfp8, mxfp8_quantize_reference
from .mxfp4_expert_pack import CheckpointExperts

#: Local experts per rank at EP16 (896 / 16).
LOCAL_EXPERTS = 56


def _cell(ranks: int, tokens: int, lamport: bool, why: str) -> Cell:
    return Cell(
        why=why,
        spec=dict(rows=ranks * tokens, local=LOCAL_EXPERTS, lamport=lamport),
    )


class K3MoeFc1(OpWrapper):
    """``act[p], act_sf[p] = MXFP8(SiTU-GLU(x[p2e[p] // 16] @ W31[e]^T))`` for every valid permuted row ``p`` of local
    expert ``e`` of ``plan``: ``x`` E4M3 ``[R, 3584]`` with linear UE8M0 ``x_sf [R, 112]``, the weights in the
    TRTLLM-Gen W4A8_MXFP4_MXFP8 layout read in place (``ExpertWeights``), ``act`` E4M3 ``[P, 3072]`` and ``act_sf``
    UE8M0 ``[P, 96]`` (linear). Rows past each tile's ``tile_idx_to_mn_limit`` are not written. SiTU-GLU:
    ``gate_cap * tanh(g / gate_cap) * sigmoid(g) * linear_cap * tanh(u / linear_cap)`` in FP32; per 32 channels the
    scale is ``2^ceil(log2(amax / 448))`` (byte 0 for amax 0) and the elements are rounded to E4M3 (nearest,
    saturating).

    ``lamport``: the FC1 -> FC2 producer build. ``act`` / ``act_sf`` are slots armed with 0x80 / 0xFF; FC1 never
    writes those bytes (E4M3 -0 is stored as +0, a scale byte is at most 253), stores each act tile by TMA (the
    padding rows of an expert's last tile as zeros) and releases FC2 when its scheduler starts. ``rearm_prev``
    ``(act, act_sf, rows)``: the previous MoE layer's slot pair and its int32 rows word, whose first ``rows`` rows
    this FC1 re-arms."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _cell(16, 1, False, "DEP16, one token per rank: tile 8"),
        _cell(16, 32, False, "DEP16, 32 tokens per rank: the last R of tile 8"),
        _cell(16, 64, False, "DEP16, 64 tokens per rank: tile 16"),
        _cell(16, 128, False, "DEP16, 128 tokens per rank: tile 32"),
        _cell(16, 1, True, "fc1_fc2 producer build, one token per rank"),
        _cell(16, 128, True, "fc1_fc2 producer build at the window's last count"),
    )
    note = """
    Each output row depends only on its own activation row, so the result does not depend on the permutation, the
    tile composition or the grid. tanh and sigmoid are accurate to about 2^-22 relative, so an element can round to
    the neighbouring E4M3 value of the FP32 reference. One launch, no allocation, no host synchronization.
    """

    def __call__(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: ExpertWeights,
        plan: RoutingPlan,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        lamport: bool = False,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _fc1.run(x, x_sf, weights, plan, act, act_sf, lamport=lamport, rearm_prev=rearm_prev)
        return act, act_sf

    def reference(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: CheckpointExperts,
        plan: RoutingPlan,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        lamport: bool = False,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """FP32 (TF32 off), rounded once to MXFP8; the rows of ``act`` / ``act_sf`` that hold no pair are zero.
        ``weights`` are the checkpoint-layout experts, so the comparison covers the packing. ``lamport`` and
        ``rearm_prev`` are not read."""
        x_fp32 = dequantize_mxfp8(x, x_sf)
        y = torch.zeros(act.shape, device=act.device)
        first_rows, counts = plan.expert_offsets.tolist(), plan.expert_counts.tolist()
        with true_fp32_matmul():
            for e, count in enumerate(counts):
                rows = slice(first_rows[e], first_rows[e] + count)
                h = x_fp32[plan.permuted_idx_to_expanded_idx[rows].long() // TOP_K]
                g, u = h @ weights.dense(e, "w1").t(), h @ weights.dense(e, "w3").t()
                gate = weights.gate_cap * torch.tanh(g / weights.gate_cap) * torch.sigmoid(g)
                y[rows] = gate * weights.linear_cap * torch.tanh(u / weights.linear_cap)
        return mxfp8_quantize_reference(y)

    def is_valid(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: ExpertWeights,
        plan: RoutingPlan,
        act: torch.Tensor,
        act_sf: torch.Tensor,
        lamport: bool = False,
        rearm_prev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        """The re-arm is part of the Lamport build only."""
        assert rearm_prev is None or lamport, "rearm_prev needs the lamport build"


k3_moe_fc1 = K3MoeFc1()
