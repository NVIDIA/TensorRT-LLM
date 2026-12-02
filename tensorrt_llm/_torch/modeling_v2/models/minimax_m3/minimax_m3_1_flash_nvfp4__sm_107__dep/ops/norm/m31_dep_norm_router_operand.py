# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_ROUTER_OPERAND + DEP_SHARED_MXFP8: a MoE layer's post-attention add + RMSNorm that also writes its gate's
replicated BF16 operand and its shared expert gate_up_proj's MXFP8 rows (``router_operand``, ``shared_mxfp8``)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.add_rmsnorm import (
    add_rmsnorm_replicated_mxfp8,
)

from .m31_dep_norm_mxfp8 import scale_bytes, takes_rows

__all__ = ["m31_dep_norm_router_operand"]


class M31DepNormRouterOperand(OpWrapper):
    """``residual += x; x = rmsnorm(residual) * weight`` in place, returning ``(x, residual, operand, handoff)``.

    Up to ``replicas.shape[0]`` rows (the buffers' rows, 448) of contiguous 16-byte-aligned BF16: the family
    ``add_rmsnorm_replicated_mxfp8`` (the CUDA C++ add + RMSNorm, bitwise FlashInfer's fused add + RMSNorm) also writes
    ``operand``, the normalized rows ``replicas.shape[1] // H`` times side by side (bitwise
    ``torch.cat([x] * terms, -1)``: the router GEMM's operand on the BF16-split weight), and ``handoff``, the rows'
    MXFP8 form (E4M3 rows + 128x4-swizzled UE8M0 scales, bitwise ``trtllm::mxfp8_quantize(x, True)``: the shared
    gate_up_proj's activation), into the leading views of the buffers. More rows, or rows the kernel does not take:
    FlashInfer's fused add + RMSNorm, ``operand`` and ``handoff`` None (the router replicates and the gate_up_proj
    quantizes itself). The row count picks the kernel; the rows bound is the buffers'.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one row: a one-request DEP decode step without the drafter",
            spec=dict(rows=1, hidden=6144, terms=3),
        ),
        Cell(
            why="64 rows: eight DSpark verifies of 8 rows on a rank",
            spec=dict(rows=64, hidden=6144, terms=3),
        ),
        Cell(
            why="448 rows: the buffers' widest step",
            spec=dict(rows=448, hidden=6144, terms=3),
        ),
        Cell(
            why="449 rows: one past the buffers, FlashInfer's fused add + RMSNorm and no operand / hand-off",
            spec=dict(rows=449, hidden=6144, terms=3),
        ),
        Cell(
            why="4096 rows: a prefill chunk, FlashInfer's path",
            spec=dict(rows=4096, hidden=6144, terms=3),
        ),
    )

    note = """
    The operand is a copy (no arithmetic) of the BF16 rows the op returns and the MXFP8 form their exact quantize;
    `reference` derives both from its own rows.
    """

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        replicas: torch.Tensor,
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        rows = x.shape[0]
        if 0 < rows <= replicas.shape[0] and takes_rows(x, residual):
            operand = replicas[:rows]
            handoff = (q8[:rows], sf[: scale_bytes(rows, x.shape[1])])
            add_rmsnorm_replicated_mxfp8(
                x, residual, weight, eps, operand, *handoff, enable_pdl=enable_pdl
            )
            return x, residual, operand, handoff
        torch.ops.trtllm.flashinfer_fused_add_rmsnorm(x, residual, weight, eps)
        return x, residual, None, None

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        replicas: torch.Tensor,
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """(x_out, residual_out, operand, handoff) without writing the inputs: the fp32 sum rounded once for the
        residual, the normalization of the fp32 sum times the weight rounded once for x_out and, where the op writes
        them (at most ``replicas.shape[0]`` rows), x_out ``replicas.shape[1] // H`` times side by side and its MXFP8
        quantize (``Mxfp8Quantize.reference``, swizzled scales). ``enable_pdl`` changes no value."""
        h = x.float() + residual.float()
        normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (normed * weight.float()).to(x.dtype)
        if not 0 < x.shape[0] <= replicas.shape[0]:
            return out, h.to(residual.dtype), None, None
        terms = replicas.shape[1] // x.shape[1]
        operand = torch.cat([out] * terms, dim=-1)
        return out, h.to(residual.dtype), operand, Mxfp8Quantize().reference(out, True, 32)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        replicas: torch.Tensor,
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> None:
        # Buffers narrower than the rows, an operand row that is not whole copies, or scale bytes short of the
        # swizzled tiles would be written past their end or read as the wrong operand by the router GEMM.
        width = x.shape[-1]
        assert replicas.dtype == torch.bfloat16 and replicas.dim() == 2, (
            f"replicas must be BF16 [rows, terms * {width}]; got {replicas.dtype} {tuple(replicas.shape)}"
        )
        assert replicas.shape[1] % width == 0 and replicas.is_contiguous(), (
            f"replicas rows must be whole contiguous copies of {width}; got {tuple(replicas.shape)}"
        )
        assert q8.dtype == torch.float8_e4m3fn and tuple(q8.shape) == (
            replicas.shape[0],
            width,
        ), f"q8 must be E4M3 [{replicas.shape[0]}, {width}]; got {q8.dtype} {tuple(q8.shape)}"
        assert sf.dtype == torch.uint8 and sf.numel() >= scale_bytes(q8.shape[0], width), (
            f"sf holds {sf.numel()} bytes, the swizzled scales of {q8.shape[0]} rows need "
            f"{scale_bytes(q8.shape[0], width)}"
        )
        assert width % 128 == 0, (
            f"the hand-off needs a width that is a multiple of 128; got {width}"
        )


m31_dep_norm_router_operand = M31DepNormRouterOperand()
