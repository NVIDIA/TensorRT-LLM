# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fused sqrt-softplus MoE routing + NVFP4 activation quantization (`dsv4_route_nvfp4_quant`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant import (
    dsv4_route_nvfp4_quant as _dsv4_route_nvfp4_quant,
)

from .._op import Arch, Cell, OpWrapper
from ..quantization.fp4_quantize import fp4_quantize

_SF_VEC = 16


class Dsv4RouteNvfp4Quant(OpWrapper):
    """Fused DeepSeek-V4 ``sqrt(softplus)`` routing + linear NVFP4 quantization in one launch.

    Returns ``(topk_ids int32 [n, top_k], topk_weights bf16/fp32 [n, top_k],
    x_fp4 uint8 [n, H/2], x_sf uint8 [n, H/16])``.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="M=1 decode token, 384 experts top-6",
            spec=dict(n=1, hidden=5120, experts=384, top_k=6, scale=1.5),
        ),
        Cell(
            why="M=300 CTA-scoring regime, 384 experts top-6",
            spec=dict(n=300, hidden=5120, experts=384, top_k=6, scale=1.5),
        ),
        Cell(
            why="M=2048 warp-scoring regime, 256 experts top-8",
            spec=dict(n=2048, hidden=2048, experts=256, top_k=8, scale=2.0),
        ),
    )

    note = """
    Wraps ``tensorrt_llm._torch.moe.kernels.blackwell.dsv4_route_quant.dsv4_route_nvfp4_quant``.
    ``logits`` may be a dense FP32 ``[n, E]`` tensor or ``RouterLogitPartials``. Tied scores may
    order selected experts differently from ``torch.topk``; tests compare sets per token.
    """

    def __call__(
        self,
        logits,
        selection_bias: torch.Tensor,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        weights_dtype: torch.dtype = torch.bfloat16,
        staged=None,
        slot_of_expert=None,
        replicas: bool = False,
        mxfp8=None,
        counters=None,
    ) -> tuple:
        return _dsv4_route_nvfp4_quant(
            logits,
            selection_bias,
            x,
            global_scale,
            top_k,
            routed_scaling_factor,
            weights_dtype,
            staged=staged,
            slot_of_expert=slot_of_expert,
            replicas=replicas,
            mxfp8=mxfp8,
            counters=counters,
        )[:4]

    def reference(
        self,
        logits,
        selection_bias: torch.Tensor,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        weights_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple:
        if hasattr(logits, "parts"):
            parts = logits.parts
            total = parts[0].clone()
            for s in range(1, parts.shape[0]):
                total += parts[s]
            logits = total
        scores = torch.sqrt(F.softplus(logits.float()))
        ids = torch.topk(scores + selection_bias, top_k, dim=-1)[1]
        w = torch.gather(scores, 1, ids)
        w = w / (torch.sum(w, dim=-1, keepdim=True) + 1e-20)
        xq, sf = fp4_quantize.reference(x, global_scale, _SF_VEC, False, False)
        return (
            ids.to(torch.int32),
            (w * routed_scaling_factor).to(weights_dtype),
            xq,
            sf.view(x.shape[0], -1),
        )

    def is_valid(
        self,
        logits,
        selection_bias: torch.Tensor,
        x: torch.Tensor,
        global_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        weights_dtype: torch.dtype = torch.bfloat16,
        staged=None,
        slot_of_expert=None,
        replicas: bool = False,
        mxfp8=None,
        counters=None,
    ) -> None:
        del routed_scaling_factor, staged, mxfp8
        assert weights_dtype in (torch.bfloat16, torch.float32)
        if counters is not None:
            hist, flag, bound, mask, _ = counters
            assert hist.dtype == flag.dtype == bound.dtype == torch.int32 and hist.is_contiguous()
            assert hist.shape == (selection_bias.shape[0],) and flag.numel() == bound.numel() == 1
            assert mask is None or mask.dtype == torch.int8
        assert not replicas or slot_of_expert is not None, "a replica table requires slot_of_expert"
        if hasattr(logits, "parts"):
            assert (
                logits.parts.dtype == torch.float32
                and logits.parts.dim() == 3
                and logits.parts.stride(2) == 1
            )
            logits = logits.parts[0]
        assert logits.dtype == torch.float32 and logits.dim() == 2 and logits.shape[0] == x.shape[0]
        assert selection_bias.dtype == torch.float32 and selection_bias.shape == (logits.shape[1],)
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] % _SF_VEC == 0
        assert global_scale.dtype == torch.float32 and global_scale.numel() == 1
        assert 0 < top_k <= logits.shape[1]


dsv4_route_nvfp4_quant = Dsv4RouteNvfp4Quant()
