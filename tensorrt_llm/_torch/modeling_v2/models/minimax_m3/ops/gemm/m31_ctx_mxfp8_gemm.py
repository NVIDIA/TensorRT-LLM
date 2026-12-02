# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CUTLASS MXFP8 GEMM of the M3.1 context ModelCores' projections (dep2ctx, tp2ctx) on an activation a boundary
already quantized. The two ModelCores' copies differed only in their cells; each cell names its ModelCore."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.gemm.m31_mxfp8_linear import (
    mxfp8_reference,
)

__all__ = ["m31_ctx_mxfp8_gemm"]


class M31CtxMxfp8Gemm(OpWrapper):
    """``alpha * act @ weight^T`` for an MXFP8 activation (E4M3 [M, K] + 128x4-swizzled UE8M0 scales) and an MXFP8
    weight [N, K] (swizzled scales), ``out_dtype`` out, on the CUTLASS block-scaled GEMM: through the native autotuner
    while the engine's linear method still tunes it (``autotuned``, ``trtllm::mxfp8_mxfp8_gemm_autotuned``), else
    ``trtllm::mxfp8_mxfp8_gemm`` on the cached tactic.

    The DEP2CTX_NORMQ consumers (``_NormqMXFP8LinearMethod``) run it on the MXFP8 pair a boundary published for their
    input rows (the boundary norm, the SWIGLU_MXFP8 activation, the sparse combine), where the pinned cuBLASLt GEMM
    does not take the shape: the five-way QKV projection (N 9856, K 6144) and the shared expert's down projection
    below 4096 rows (N 6144, K 3072).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why=(
                "dep2ctx (attention DP): the five-way QKV projection at the NORMQ boundary's 1024-row floor (A1 "
                "takes larger)"
            ),
            spec=dict(m=1024, n=9856, k=6144, autotuned=False),
        ),
        Cell(
            why="dep2ctx (attention DP): the five-way QKV projection of a 4096-row breakable-capture bucket",
            spec=dict(m=4096, n=9856, k=6144, autotuned=False),
        ),
        Cell(
            why="dep2ctx (attention DP): the shared expert's down projection below its pinned band (2048 rows)",
            spec=dict(m=2048, n=6144, k=3072, autotuned=False),
        ),
        Cell(
            why="dep2ctx (attention DP): the autotuned entry while the linear method still tunes (QKV, 1024 rows)",
            spec=dict(m=1024, n=9856, k=6144, autotuned=True),
        ),
        Cell(
            why="tp2ctx (TP2): the five-way QKV projection at the NORMQ boundary's 1024-row floor (A1 takes larger)",
            spec=dict(m=1024, n=4992, k=6144, autotuned=False),
        ),
        Cell(
            why="tp2ctx (TP2): the five-way QKV projection of an 8192-row breakable-capture bucket",
            spec=dict(m=8192, n=4992, k=6144, autotuned=False),
        ),
        Cell(
            why="tp2ctx (TP2): o_proj when its pinned band declined (4096 rows)",
            spec=dict(m=4096, n=6144, k=4096, autotuned=False),
        ),
        Cell(
            why="tp2ctx (TP2): the autotuned entry while the linear method still tunes (QKV, 1024 rows)",
            spec=dict(m=1024, n=4992, k=6144, autotuned=True),
        ),
    )

    note = """
    The MXFP8 product with fp32 accumulation and one rounding to the output dtype: `reference` dequantizes both
    operands and multiplies in fp32 (true fp32), times `alpha`; the test's band covers the accumulation order.
    """

    def __call__(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype,
        autotuned: bool,
    ) -> torch.Tensor:
        gemm = (
            torch.ops.trtllm.mxfp8_mxfp8_gemm_autotuned
            if autotuned
            else torch.ops.trtllm.mxfp8_mxfp8_gemm
        )
        return gemm(act, act_scale, weight, weight_scale, alpha, out_dtype)

    def reference(
        self,
        act: torch.Tensor,
        act_scale: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype,
        autotuned: bool,
    ) -> torch.Tensor:
        """The dequantized fp32 product times ``alpha``; ``autotuned`` (the tactic) does not change it."""
        return (mxfp8_reference(act, act_scale, weight, weight_scale) * alpha.float()).to(out_dtype)


m31_ctx_mxfp8_gemm = M31CtxMxfp8Gemm()
