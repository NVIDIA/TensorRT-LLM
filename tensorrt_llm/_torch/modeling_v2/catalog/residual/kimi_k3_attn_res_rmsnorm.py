# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL decode attention-residual mix + trailing RMSNorm (``trtllm::kimi_k3_attn_res_rmsnorm``)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.kernels.blackwell import kimi_k3_attn_res as _k3_ar

from .._op import Arch, Cell, OpWrapper


def _attn_res_ref(
    layer: torch.Tensor,
    block: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    out_weight: torch.Tensor,
    rms_eps: float,
    out_eps: float,
) -> torch.Tensor:
    values = torch.cat((block, layer.unsqueeze(0)), dim=0).float()
    rs = torch.rsqrt(values.square().mean(dim=-1) + rms_eps)
    logits = (values * rs.unsqueeze(-1) * (rms_weight.float() * res_weight.float())).sum(dim=-1)
    probs = torch.softmax(logits, dim=0)
    mixed = (probs.unsqueeze(-1) * values).sum(dim=0).bfloat16().float()
    normed = mixed * torch.rsqrt(mixed.square().mean(dim=-1, keepdim=True) + out_eps)
    return (normed * out_weight.float()).bfloat16()


class KimiK3AttnResRmsnorm(OpWrapper):
    """Attention-residual mix of ``block [N - 1, M, H]`` and ``layer [M, H]``, then RMSNorm."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(why="M=1 decode, N=4 candidates, H=7168", spec=dict(m=1, n=4, h=7168, eps=1e-6)),
        Cell(why="M=16 MTP batch, N=8 candidates, H=4096", spec=dict(m=16, n=8, h=4096, eps=1e-6)),
        Cell(
            why="M=64 decode ceiling, N=12 max candidates, H=7168",
            spec=dict(m=64, n=12, h=7168, eps=1e-5),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.kimi_k3_attn_res_rmsnorm``. Serves ``1 <= M <= 64``,
    ``2 <= N <= 12``, ``kimi_k3_attn_res.supports_hidden_size(H)``, contiguous 16-byte-aligned
    BF16 CUDA inputs.
    """

    def __call__(
        self,
        layer: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
        snapshots_after_wait: bool = False,
    ) -> torch.Tensor:
        return torch.ops.trtllm.kimi_k3_attn_res_rmsnorm(
            layer, block, res_weight, rms_weight, out_weight, rms_eps, out_eps, snapshots_after_wait
        )

    def reference(
        self,
        layer: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
        snapshots_after_wait: bool = False,
    ) -> torch.Tensor:
        del snapshots_after_wait
        return _attn_res_ref(layer, block, res_weight, rms_weight, out_weight, rms_eps, out_eps)

    def is_valid(
        self,
        layer: torch.Tensor,
        block: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_weight: torch.Tensor,
        rms_eps: float,
        out_eps: float,
        snapshots_after_wait: bool = False,
    ) -> None:
        del rms_eps, out_eps, snapshots_after_wait
        assert _k3_ar.can_run(layer, (), block, res_weight, rms_weight, out_weight), (
            f"kimi_k3_attn_res_rmsnorm unsupported inputs: layer={tuple(layer.shape)} block={tuple(block.shape)}"
        )


kimi_k3_attn_res_rmsnorm = KimiK3AttnResRmsnorm()
