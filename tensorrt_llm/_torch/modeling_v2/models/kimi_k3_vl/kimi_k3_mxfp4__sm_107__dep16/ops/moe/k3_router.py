# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 decode MoE router (``kernels/moe/router.py``): the FP32 gate GEMM and the noaux_tc top-16 in one launch."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul

from ...kernels.moe import router as _router

HIDDEN = _router.HIDDEN
NUM_EXPERTS = _router.NUM_EXPERTS
TOP_K = _router.TOP_K


def _rows(rows: int, why: str) -> Cell:
    return Cell(why=why, spec=dict(rows=rows))


class K3MoeRouter(OpWrapper):
    """``(ids int32 [T, 16], weights bf16 [T, 16])`` of BF16 ``x [T, 7168]``: the top-16 experts of
    ``sigmoid(x @ weight^T) + bias`` (``weight`` FP32 ``[896, 7168]``, ``bias`` FP32 ``[896]``) in descending order,
    ties to the lower expert, and their weights ``score * routed_scaling_factor / sum of the 16 scores`` (``score``
    the sigmoid without the bias). Written into ``ids`` / ``weights`` and returned."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS: tuple[Cell, ...] = (
        _rows(1, "DEP16 decode, one token: 7 K slices of 1024, MMA N 16"),
        _rows(2, "first count whose logits are bitwise the cuBLASLt split-K GEMM's"),
        _rows(16, "last count with 7 K slices and MMA N 16"),
        _rows(17, "first count with 8 K slices of 896, MMA N 32"),
        _rows(32, "last count of MMA N 32"),
        _rows(64, "last count of MMA N 64"),
        _rows(65, "first count of MMA N 128"),
        _rows(128, "ROUTER_MAX_ROWS: MMA N 128, the largest decode batch the router serves"),
    )
    note = """
    The logits are a TF32 GEMM: x is exact in TF32, the weight is rounded to TF32 on load, FP32 accumulation per K
    slice, the slices summed in order. The top-16 and the weights then follow noaux_tc bit for bit (key order, the
    warp butterfly normalizer, FP64 division, one rounding to BF16). Rows whose 16th and 17th keys are closer than
    the logits' TF32 error can select another expert than the FP32 reference. Launched with PDL; the per-token merge
    counters return to zero in every launch, so a captured graph replays it as is.
    """

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _router.run(x, weight, bias, ids, weights, routed_scaling_factor=routed_scaling_factor)
        return ids, weights

    def reference(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """FP32 logits (TF32 off), noaux_tc's top-16 by the FP32 ``sigmoid + bias`` (stable descending sort), the
        weights in FP64 rounded once to BF16 (``ids`` / ``weights`` are not read)."""
        with true_fp32_matmul():
            logits = x.float() @ weight.float().t()
        score = torch.sigmoid(logits.double())
        key = torch.sigmoid(logits) + bias.float()
        top = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :TOP_K]
        chosen = torch.gather(score, 1, top)
        w = chosen * routed_scaling_factor / (chosen.sum(-1, keepdim=True) + 1e-20)
        return top.to(torch.int32), w.float().to(torch.bfloat16)

    def is_valid(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        routed_scaling_factor: float,
    ) -> None:
        """The kernel reads the bias through a raw pointer: a strided view is read as if dense."""
        assert bias.is_contiguous(), "bias must be contiguous"


k3_moe_router = K3MoeRouter()
