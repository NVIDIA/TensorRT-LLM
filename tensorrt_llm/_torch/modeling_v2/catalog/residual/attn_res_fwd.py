# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""C++ attention-residual softmax mixture over snapshot bank (``trtllm::attn_res_fwd``)."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*

from .._op import Arch, Cell, OpWrapper


class AttnResFwd(OpWrapper):
    """Per-token softmax mixture over ``block_residual [K, T, 1, H]`` and ``layer_residual [T, 1, H]``.

    Returns ``(output [T, 1, H] bf16, rsigma [N, T, 1] fp32, probs [N, T, 1] fp32, logits [N, T, 1] fp32)``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="T=1 decode, N=4 snapshots+layer, H=7168",
            spec=dict(tokens=1, candidates=4, hidden=7168, eps=1e-6),
        ),
        Cell(
            why="T=8 verify batch, N=8, H=7168",
            spec=dict(tokens=8, candidates=8, hidden=7168, eps=1e-6),
        ),
        Cell(
            why="T=300 online prefill kernel, N=9, H=7168",
            spec=dict(tokens=300, candidates=9, hidden=7168, eps=1e-5),
        ),
    )

    note = """
    Wraps ``torch.ops.trtllm.attn_res_fwd``. Requires contiguous CUDA BF16 ``layer_residual
    [T, 1, H]``, ``block_residual [N - 1, T, 1, H]``, ``res_weight [H]``, and ``rms_weight [H]``.
    """

    def __call__(
        self,
        layer_residual: torch.Tensor,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        rms_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.trtllm.attn_res_fwd(
            layer_residual, block_residual, res_weight, rms_weight, rms_eps
        )

    def reference(
        self,
        layer_residual: torch.Tensor,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        rms_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        values = torch.cat((block_residual, layer_residual.unsqueeze(0)), dim=0).float()
        rsigma = torch.rsqrt(values.square().mean(dim=-1) + rms_eps)
        score_weight = rms_weight.float().reshape(-1) * res_weight.float().reshape(-1)
        logits = (values * rsigma.unsqueeze(-1) * score_weight).sum(dim=-1)
        probs = torch.softmax(logits, dim=0)
        output = (probs.unsqueeze(-1) * values).sum(dim=0).bfloat16()
        return output, rsigma, probs, logits

    def is_valid(
        self,
        layer_residual: torch.Tensor,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        rms_eps: float,
    ) -> None:
        assert rms_eps > 0.0, f"rms_eps must be positive, got {rms_eps}"
        assert layer_residual.dim() == 3 and layer_residual.shape[1] == 1
        t, _, h = layer_residual.shape
        assert block_residual.dim() == 4 and tuple(block_residual.shape[1:]) == (t, 1, h), (
            f"block_residual must be [K, {t}, 1, {h}], got {tuple(block_residual.shape)}"
        )
        assert res_weight.numel() == h and rms_weight.numel() == h
        assert all(
            x.is_cuda and x.is_contiguous() and x.dtype == torch.bfloat16
            for x in (layer_residual, block_residual, res_weight, rms_weight)
        )


attn_res_fwd = AttnResFwd()
