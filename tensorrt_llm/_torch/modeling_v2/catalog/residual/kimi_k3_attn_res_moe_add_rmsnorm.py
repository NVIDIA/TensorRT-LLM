# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL MoE residual add + attention-residual mix + RMSNorm (``trtllm::kimi_k3_attn_res_moe_add_rmsnorm``)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.kernels.blackwell import kimi_k3_attn_res as _k3_ar

from .._op import Arch, Cell, OpWrapper
from .kimi_k3_attn_res_rmsnorm import _attn_res_ref


class KimiK3AttnResMoeAddRmsnorm(OpWrapper):
    """Compute ``prefix = bf16(residual + bf16(routed + shared))``, then attention-residual mix + RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode MoE layer, N=4 candidates, H=7168",
            spec=dict(m=1, n=4, h=7168, eps=1e-6),
        ),
        Cell(
            why="M=32 decode batch MoE layer, N=8 candidates, H=4096",
            spec=dict(m=32, n=8, h=4096, eps=1e-6),
        ),
        Cell(
            why="M=64 max decode rows MoE layer, N=12 candidates, H=7168",
            spec=dict(m=64, n=12, h=7168, eps=1e-5),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.kimi_k3_attn_res_moe_add_rmsnorm``. Returns ``(prefix, output)`` where
    ``prefix = bf16(residual + bf16(routed + shared))`` is bit-identical to those two BF16 adds.
    """

    def __call__(
        self,
        residual: torch.Tensor,
        routed: torch.Tensor,
        shared: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.kimi_k3_attn_res_moe_add_rmsnorm(
            residual, routed, shared, block, res_weight, rms_weight, out_weight, rms_eps, out_eps
        )

    def reference(
        self,
        residual: torch.Tensor,
        routed: torch.Tensor,
        shared: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        moe_sum = (routed.float() + shared.float()).bfloat16()
        prefix = (residual.float() + moe_sum.float()).bfloat16()
        out = _attn_res_ref(prefix, block, res_weight, rms_weight, out_weight, rms_eps, out_eps)
        return prefix, out

    def is_valid(
        self,
        residual: torch.Tensor,
        routed: torch.Tensor,
        shared: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> None:
        del rms_eps, out_eps
        assert _k3_ar.can_run(
            residual, (routed, shared), block, res_weight, rms_weight, out_weight
        ), f"kimi_k3_attn_res_moe_add_rmsnorm unsupported inputs: residual={tuple(residual.shape)}"


kimi_k3_attn_res_moe_add_rmsnorm = KimiK3AttnResMoeAddRmsnorm()
