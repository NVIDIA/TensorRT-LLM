# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL decode residual add + attention-residual mix + RMSNorm (``trtllm::kimi_k3_attn_res_add_rmsnorm``)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.kernels.blackwell import kimi_k3_attn_res as _k3_ar

from .._op import Arch, Cell, OpWrapper
from .kimi_k3_attn_res_rmsnorm import _attn_res_ref


class KimiK3AttnResAddRmsnorm(OpWrapper):
    """Compute ``updated = bf16(prefix + addend)``, then attention-residual mix + RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 decode, N=4 candidates, H=7168", spec=dict(m=1, n=4, h=7168, eps=1e-6)),
        Cell(
            why="M=32 decode batch, N=6 candidates, H=4096", spec=dict(m=32, n=6, h=4096, eps=1e-6)
        ),
        Cell(
            why="M=64 max decode rows, N=12 candidates, H=7168",
            spec=dict(m=64, n=12, h=7168, eps=1e-5),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.kimi_k3_attn_res_add_rmsnorm``. Returns ``(updated, output)`` where
    ``updated = bf16(prefix + addend)`` is bit-identical to BF16 addition.
    """

    def __call__(
        self,
        prefix: torch.Tensor,
        addend: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.kimi_k3_attn_res_add_rmsnorm(
            prefix, addend, block, res_weight, rms_weight, out_weight, rms_eps, out_eps
        )

    def reference(
        self,
        prefix: torch.Tensor,
        addend: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        updated = (prefix.float() + addend.float()).bfloat16()
        out = _attn_res_ref(updated, block, res_weight, rms_weight, out_weight, rms_eps, out_eps)
        return updated, out

    def is_valid(
        self,
        prefix: torch.Tensor,
        addend: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
    ) -> None:
        del rms_eps, out_eps
        assert _k3_ar.can_run(prefix, (addend,), block, res_weight, rms_weight, out_weight), (
            f"kimi_k3_attn_res_add_rmsnorm unsupported inputs: prefix={tuple(prefix.shape)} "
            f"addend={tuple(addend.shape)}"
        )


kimi_k3_attn_res_add_rmsnorm = KimiK3AttnResAddRmsnorm()
