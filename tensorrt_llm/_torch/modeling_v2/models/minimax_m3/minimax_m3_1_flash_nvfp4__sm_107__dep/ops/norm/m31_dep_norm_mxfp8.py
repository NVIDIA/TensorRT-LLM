# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DEP_NORM_MXFP8: the boundary add + RMSNorm into a decoder layer that also writes the normalized rows' MXFP8 form for
that layer's qkv_proj (``norm_mxfp8``)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.ops.add_rmsnorm import (
    add_rmsnorm_mxfp8,
    l2pf_ranges,
)
from tensorrt_llm._torch.utils import is_torch_compiling

__all__ = ["m31_dep_norm_mxfp8", "scale_bytes", "takes_rows"]


def scale_bytes(rows: int, width: int) -> int:
    """The 128x4-swizzled UE8M0 scales of ``rows`` rows of ``width``: whole 128-row tiles of whole 4-scale columns."""
    return (rows + 127) // 128 * 128 * ((width // 32 + 3) // 4 * 4)


def takes_rows(*rows: torch.Tensor) -> bool:
    """Whether the hand-off kernels take these row tensors: 2-D contiguous 16-byte-aligned BF16 of one shape, outside
    a compiled trace."""
    if is_torch_compiling():
        return False
    first = rows[0]
    return all(
        t.dim() == 2
        and t.shape == first.shape
        and t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in rows
    )


class M31DepNormMxfp8(OpWrapper):
    """``residual += x; x = rmsnorm(residual) * weight`` in place, returning ``(x, residual, handoff)``.

    Up to ``q8.shape[0]`` rows (the hand-off buffers' rows, 448) of contiguous 16-byte-aligned BF16: the family
    ``add_rmsnorm_mxfp8`` (the CUDA C++ add + RMSNorm, bitwise FlashInfer's fused add + RMSNorm) also writes the
    normalized rows' MXFP8 form (E4M3 rows + 128x4-swizzled UE8M0 scales, bitwise ``trtllm::mxfp8_quantize(x, True)``)
    into the leading views of ``q8`` / ``sf`` and returns them as ``handoff``; at 65..128 rows its CTAs also pull the
    first quarter of ``prefetch_weight`` / ``prefetch_scale`` (the consumer qkv_proj's weight) into L2 (NORM_L2PF; no
    output changes). More rows, or rows the kernel does not take: FlashInfer's fused add + RMSNorm and ``handoff``
    None (the consumer quantizes itself). The row count picks the kernel; the rows bound is the buffers'.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one row: a one-request DEP decode step without the drafter (hand-off kernel, no prefetch)",
            spec=dict(rows=1, hidden=6144, prefetch=True),
        ),
        Cell(
            why="64 rows: eight DSpark verifies of 8 rows on a rank, the top of the band without prefetch",
            spec=dict(rows=64, hidden=6144, prefetch=True),
        ),
        Cell(
            why="128 rows: the top of the NORM_L2PF band (65..128 rows prefetch the qkv weight into L2)",
            spec=dict(rows=128, hidden=6144, prefetch=True),
        ),
        Cell(
            why="448 rows: the hand-off buffers' widest step",
            spec=dict(rows=448, hidden=6144, prefetch=True),
        ),
        Cell(
            why="449 rows: one past the buffers, FlashInfer's fused add + RMSNorm and no hand-off",
            spec=dict(rows=449, hidden=6144, prefetch=True),
        ),
        Cell(
            why="4096 rows: a prefill chunk, FlashInfer's path",
            spec=dict(rows=4096, hidden=6144, prefetch=True),
        ),
    )

    note = """
    The MXFP8 form is the exact quantize of the BF16 rows the op returns (one scale per 32 elements, the smallest power
    of two at or above amax / 448); `reference` derives it from its own rows, so the test also checks it against the
    quantize of the op's own output, which is the contract the qkv_proj relies on.
    """

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        q8: torch.Tensor,
        sf: torch.Tensor,
        prefetch_weight: Optional[torch.Tensor],
        prefetch_scale: Optional[torch.Tensor],
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        rows = x.shape[0]
        if 0 < rows <= q8.shape[0] and takes_rows(x, residual):
            handoff = (q8[:rows], sf[: scale_bytes(rows, x.shape[1])])
            prefetch = (
                None
                if prefetch_weight is None
                else l2pf_ranges(rows, prefetch_weight, prefetch_scale)
            )
            add_rmsnorm_mxfp8(
                x, residual, weight, eps, *handoff, enable_pdl=enable_pdl, prefetch=prefetch
            )
            return x, residual, handoff
        torch.ops.trtllm.flashinfer_fused_add_rmsnorm(x, residual, weight, eps)
        return x, residual, None

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        q8: torch.Tensor,
        sf: torch.Tensor,
        prefetch_weight: Optional[torch.Tensor],
        prefetch_scale: Optional[torch.Tensor],
        enable_pdl: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """(x_out, residual_out, handoff) without writing the inputs: the fp32 sum rounded once for the residual, the
        normalization of the fp32 sum times the weight rounded once for x_out, and, where the op writes the hand-off
        (at most ``q8.shape[0]`` rows), the MXFP8 quantize of x_out (``Mxfp8Quantize.reference``, swizzled scales).
        The prefetch arguments and ``enable_pdl`` change no value."""
        h = x.float() + residual.float()
        normed = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        out = (normed * weight.float()).to(x.dtype)
        handoff = None
        if 0 < x.shape[0] <= q8.shape[0]:
            handoff = Mxfp8Quantize().reference(out, True, 32)
        return out, h.to(residual.dtype), handoff

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        q8: torch.Tensor,
        sf: torch.Tensor,
        prefetch_weight: Optional[torch.Tensor],
        prefetch_scale: Optional[torch.Tensor],
        enable_pdl: bool,
    ) -> None:
        # Buffers narrower than the rows or scale bytes short of the swizzled tiles would be written past their end
        # (the kernel takes the views as given); a prefetch range without its scale range is not what the op prefetches.
        width = x.shape[-1]
        assert q8.dtype == torch.float8_e4m3fn and q8.dim() == 2 and q8.shape[1] == width, (
            f"q8 must be E4M3 [rows, {width}]; got {q8.dtype} {tuple(q8.shape)}"
        )
        assert sf.dtype == torch.uint8 and sf.numel() >= scale_bytes(q8.shape[0], width), (
            f"sf holds {sf.numel()} bytes, the swizzled scales of {q8.shape[0]} rows need "
            f"{scale_bytes(q8.shape[0], width)}"
        )
        assert width % 128 == 0, (
            f"the hand-off needs a width that is a multiple of 128; got {width}"
        )
        assert (prefetch_weight is None) == (prefetch_scale is None), (
            "prefetch_weight and prefetch_scale come together"
        )


m31_dep_norm_mxfp8 = M31DepNormMxfp8()
