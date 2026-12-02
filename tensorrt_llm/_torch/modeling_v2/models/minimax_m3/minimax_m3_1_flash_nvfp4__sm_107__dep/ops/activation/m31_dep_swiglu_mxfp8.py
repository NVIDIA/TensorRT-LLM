# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_SHARED_MXFP8: the MoE shared expert's SwiGLU-OAI that also writes its down_proj's MXFP8 rows
(``shared_mxfp8``)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize

from ..norm.m31_dep_norm_mxfp8 import scale_bytes, takes_rows

__all__ = ["m31_dep_swiglu_mxfp8", "swiglu_constants"]


def swiglu_constants(
    swiglu_alpha: Optional[float], swiglu_beta: Optional[float], swiglu_limit: Optional[float]
) -> Tuple[float, float, Optional[float]]:
    """(alpha, beta, limit) as ``torch.ops.trtllm.silu_and_mul`` applies a GatedMLP's SwiGLU settings: alpha 1 and
    beta 0 when unset, no clamp unless the limit is above 0."""
    alpha = 1.0 if swiglu_alpha is None else float(swiglu_alpha)
    beta = 0.0 if swiglu_beta is None else float(swiglu_beta)
    limit = float(swiglu_limit) if swiglu_limit is not None and swiglu_limit > 0.0 else None
    return alpha, beta, limit


def _kernel():
    """``kernels.megamoe.swiglu_mxfp8`` (CuTe DSL), imported on first use."""
    from tensorrt_llm._torch.modeling_v2.models.minimax_m3.kernels.megamoe.swiglu_mxfp8 import (
        swiglu_mxfp8,
    )

    return swiglu_mxfp8


class M31DepSwigluMxfp8(OpWrapper):
    """``h = silu_and_mul(x)`` with the SwiGLU-OAI settings (``a = min(gate, limit)``, ``b = clamp(up, -limit,
    limit)``, ``h = a * sigmoid(alpha * a) * (b + beta)``) for BF16 rows ``x = [gate | up]`` [M, 2 * I], returning
    ``(h, handoff)``.

    Up to ``q8.shape[0]`` rows (the hand-off buffers' rows, 448) of contiguous 16-byte-aligned BF16: the family
    ``swiglu_mxfp8`` (one CuTe DSL launch, bitwise ``torch.ops.trtllm.silu_and_mul``) also writes h's MXFP8 form (E4M3
    rows + 128x4-swizzled UE8M0 scales, bitwise ``trtllm::mxfp8_quantize(h, True)``: the shared down_proj's
    activation) into the leading views of ``q8`` / ``sf`` and returns them as ``handoff``. More rows, or rows the
    kernel does not take: ``torch.ops.trtllm.silu_and_mul`` (the GatedMLP's own activation) and ``handoff`` None. The
    row count picks the kernel; the rows bound is the buffers'. The settings are the GatedMLP's raw values (None when
    unset), as the stock activation takes them.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one row: a one-request DEP decode step (the M3.1 shared expert, I 3072, alpha 1.702, limit 7)",
            spec=dict(rows=1, width=3072, alpha=1.702, beta=1.0, limit=7.0),
        ),
        Cell(
            why="64 rows: eight DSpark verifies of 8 rows on a rank",
            spec=dict(rows=64, width=3072, alpha=1.702, beta=1.0, limit=7.0),
        ),
        Cell(
            why="448 rows: the hand-off buffers' widest step",
            spec=dict(rows=448, width=3072, alpha=1.702, beta=1.0, limit=7.0),
        ),
        Cell(
            why="449 rows: one past the hand-off buffers, silu_and_mul and no hand-off",
            spec=dict(rows=449, width=3072, alpha=1.702, beta=1.0, limit=7.0),
        ),
        Cell(
            why="4096 rows: a prefill chunk, silu_and_mul and no hand-off",
            spec=dict(rows=4096, width=3072, alpha=1.702, beta=1.0, limit=7.0),
        ),
    )

    note = """
    The kernel and silu_and_mul take the sigmoid from `ex2.approx` and an approximate reciprocal, `reference` from
    torch's fp32 sigmoid, so h differs from the reference by a few BF16 ulps where the sigmoid's slope is large; the
    MXFP8 form is the exact quantize of the BF16 h the op returns, which `reference` derives from its own h.
    """

    def __call__(
        self,
        x: torch.Tensor,
        swiglu_alpha: Optional[float],
        swiglu_beta: Optional[float],
        swiglu_limit: Optional[float],
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        rows, width = x.shape[0], x.shape[-1] // 2
        if 0 < rows <= q8.shape[0] and x.shape[-1] % 2 == 0 and takes_rows(x):
            alpha, beta, limit = swiglu_constants(swiglu_alpha, swiglu_beta, swiglu_limit)
            h = torch.empty((rows, width), dtype=x.dtype, device=x.device)
            handoff = (q8[:rows], sf[: scale_bytes(rows, width)])
            _kernel()(x, h, *handoff, alpha=alpha, beta=beta, limit=limit, enable_pdl=enable_pdl)
            return h, handoff
        h = torch.ops.trtllm.silu_and_mul(
            x, swiglu_limit=swiglu_limit, swiglu_alpha=swiglu_alpha, swiglu_beta=swiglu_beta
        )
        return h, None

    def reference(
        self,
        x: torch.Tensor,
        swiglu_alpha: Optional[float],
        swiglu_beta: Optional[float],
        swiglu_limit: Optional[float],
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """(h, handoff): the SwiGLU-OAI in fp32 rounded once to BF16 and, where the op writes the hand-off (at most
        ``q8.shape[0]`` rows), its MXFP8 quantize (``Mxfp8Quantize.reference``, swizzled scales). ``enable_pdl``
        changes no value."""
        alpha, beta, limit = swiglu_constants(swiglu_alpha, swiglu_beta, swiglu_limit)
        gate, up = x.float().chunk(2, dim=-1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        h = (gate * torch.sigmoid(alpha * gate) * (up + beta)).to(x.dtype)
        if not 0 < x.shape[0] <= q8.shape[0]:
            return h, None
        return h, Mxfp8Quantize().reference(h, True, 32)

    def is_valid(
        self,
        x: torch.Tensor,
        swiglu_alpha: Optional[float],
        swiglu_beta: Optional[float],
        swiglu_limit: Optional[float],
        q8: torch.Tensor,
        sf: torch.Tensor,
        enable_pdl: bool,
    ) -> None:
        # Buffers narrower than h or scale bytes short of the swizzled tiles would be written past their end; a width
        # that is not whole warps of 8-element vectors leaves the tail unwritten by the kernel.
        width = x.shape[-1] // 2
        assert x.shape[-1] % 2 == 0, f"x must be [M, 2 * I]; got {tuple(x.shape)}"
        assert width % 256 == 0, f"I must be a multiple of 256; got {width}"
        assert q8.dtype == torch.float8_e4m3fn and q8.dim() == 2 and q8.shape[1] == width, (
            f"q8 must be E4M3 [rows, {width}]; got {q8.dtype} {tuple(q8.shape)}"
        )
        assert sf.dtype == torch.uint8 and sf.numel() >= scale_bytes(q8.shape[0], width), (
            f"sf holds {sf.numel()} bytes, the swizzled scales of {q8.shape[0]} rows need "
            f"{scale_bytes(q8.shape[0], width)}"
        )


m31_dep_swiglu_mxfp8 = M31DepSwigluMxfp8()
