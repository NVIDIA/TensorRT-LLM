# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The residual add + RMSNorm at a layer boundary of this target, with its kernel choice by rows and execution mode."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional, Tuple

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import Mxfp8Quantize
from tensorrt_llm._torch.modeling_v2.models.minimax_m3.minimax_m3_1_flash_nvfp4__sm_107__dep2ctx import (
    native_ops,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling

from ... import ctx_boundary_plan as _cbplan

__all__ = ["CBNQ_CHOICE", "MIN_ROWS", "BoundaryNormOut", "m31_dep2ctx_boundary_norm"]

#: DEP2CTX_NORMQ (#20629 NORM_MXFP8, N1): the smallest boundary the fused pass takes (eager or breakable-capture
#: steps). Fixed: below it the extra MXFP8 epilogue costs more than the next linear's quantize saves.
MIN_ROWS = 1024

#: The ring kernel's launch choice, passed to every ``minimax_m31_ctx_boundary_normq*`` call (each form writes the
#: same bits): CBNQ_P2, the two-chunk kernel at two CTAs per SM on sm_107; CBNQ_2CTA, the one-chunk ring at the
#: requested depth. Ring depths: ctx_boundary_plan's defaults.
CBNQ_CHOICE = dict(
    p2=True,
    two_cta=True,
    stages=_cbplan.L6_STAGES,
    p2_stages=_cbplan.P2_STAGES,
)

# Resolved once at import; a build without them declines the target at import (modeling._NativeOps, NoTarget).
_NORMQ = getattr(native_ops, "minimax_m31_ctx_boundary_normq", None)
_NORMQ_OUT = getattr(native_ops, "minimax_m31_ctx_boundary_normq_out", None)


class BoundaryNormOut(NamedTuple):
    """What a boundary wrote. ``normed`` / ``residual``: the RMSNorm and the updated residual (BF16; on the staged
    form with ``stage.drop_norm`` the norm's buffer is left unwritten). The copies are None where the plain boundary
    ran or the caller did not ask for them: ``mxfp8`` (E4M3 rows, 128x4-swizzled UE8M0 scales over the 128-row padded
    tail) for the next MXFP8 linear, ``f32`` (bit for bit ``normed.float()``) for the TF32 router, ``fp4`` (NVFP4 rows,
    linear E4M3 scales: bit for bit ``fp4_quantize(normed, fp4_scale, 16, False, False)``) for the routed experts,
    ``stage`` the MegaMoE stage the boundary wrote the experts' NVFP4 input and padded tail into."""

    normed: torch.Tensor
    residual: torch.Tensor
    mxfp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    f32: Optional[torch.Tensor] = None
    fp4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    stage: Optional[Any] = None


def _takes_normq(x: torch.Tensor) -> bool:
    """Whether the fused NORMQ pass takes ``x``: 2-D contiguous BF16 rows, at least ``MIN_ROWS`` of them, on an eager
    step or inside a breakable prefill capture (the copies' Python hand-off is produced and consumed in the same
    captured segment). A compiled trace and any other capture take the plain boundary."""
    return (
        x.dim() == 2
        and x.is_contiguous()
        and x.shape[0] >= MIN_ROWS
        and x.dtype == torch.bfloat16
        and not (is_torch_compiling() or torch.compiler.is_compiling())
        and not (torch.cuda.is_current_stream_capturing() and not is_in_breakable_cuda_graph())
    )


class M31Dep2ctxBoundaryNorm(OpWrapper):
    """The residual add + RMSNorm between two blocks of a layer (attention DP: this rank's own rows, nothing reduced),
    one op over three kernels chosen by rows and execution mode:

    - plain (fewer than ``MIN_ROWS`` rows, a compiled trace, a capture other than a breakable prefill capture):
      FlashInfer's fused add + RMSNorm in place (``x`` ends holding the norm, ``residual`` the updated residual), the
      kernel the engine's ``RMSNorm(x, residual)`` runs for this target's boundary norms (plain, no quant scale; the
      ModelCore checks that at load);
    - DEP2CTX_NORMQ_V2 (``minimax_m31_ctx_boundary_normq``): the same add + RMSNorm that also writes the MXFP8 copy of
      the normed rows (the next MXFP8 linear skips its quantize) and, where ``operands`` asks for them, the FP32 copy
      for the TF32 router and the routed experts' NVFP4 input; ``x`` ends holding the updated residual;
    - DEP2CTX_NORMQ_STAGE (``minimax_m31_ctx_boundary_normq_out``): where ``operands`` returns a MegaMoE stage, the same
      pass writes the experts' NVFP4 input and the stage's padded tail (ids -1, weights 0) straight into the stage's
      buffers.

    ``operands`` (a pre-MoE boundary) is called only when the fused pass takes the step, so the MoE's stage buffers
    are acquired only then: it returns ``(write_f32, fp4_scale, stage)``. Without it only the MXFP8 copy is written.
    Each form writes bit for bit what the plain add + RMSNorm and the separate quantizes write
    (``test_modeling_v2_m31_dep2ctx_normq_v2_gpu.py`` against the served ops).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="below the fused pass's floor (1023 rows): the plain fused add + RMSNorm",
            spec=dict(rows=1023, write_f32=False, fp4=False, stage=None),
        ),
        Cell(
            why="the fused pass's first row count (1024): the next layer's input boundary, MXFP8 copy only",
            spec=dict(rows=1024, write_f32=False, fp4=False, stage=None),
        ),
        Cell(
            why="a pre-MoE boundary with the TF32 router (DEP2CTX_ROUTER_BF16S off): MXFP8 + FP32 copies",
            spec=dict(rows=4096, write_f32=True, fp4=False, stage=None),
        ),
        Cell(
            why="a pre-MoE boundary with the BF16 router and NVFP4 experts: MXFP8 + the experts' NVFP4 input",
            spec=dict(rows=2048, write_f32=False, fp4=True, stage=None),
        ),
        Cell(
            why="a staged MegaMoE pre-MoE boundary (1920 live rows in a 2048-row bucket): stage rows and padded tail",
            spec=dict(rows=1920, write_f32=False, fp4=False, stage=2048),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        operands: Optional[Callable[[], Tuple[bool, Optional[torch.Tensor], Optional[Any]]]] = None,
    ) -> BoundaryNormOut:
        if not _takes_normq(x):
            # The engine RMSNorm(x, residual)'s kernel (FlashInfer's fused add + RMSNorm custom op), in place.
            torch.ops.trtllm.flashinfer_fused_add_rmsnorm(x, residual, weight, eps)
            return BoundaryNormOut(x, residual)
        write_f32, fp4_scale, stage = (False, None, None) if operands is None else operands()
        if stage is not None:
            rows = x.shape[0]
            normed = torch.empty_like(x)
            xq = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
            xsf = torch.empty(
                (_cbplan.num_quads(rows) * 4 * (x.shape[1] // 32),),
                dtype=torch.uint8,
                device=x.device,
            )
            f32 = torch.empty(x.shape, dtype=torch.float32, device=x.device) if write_f32 else None
            _NORMQ_OUT(
                x,
                residual.contiguous(),
                weight,
                eps,
                None if stage.drop_norm else normed,
                xq,
                xsf,
                f32,
                stage.scale,
                stage.act,
                stage.act_sf,
                stage.ids,
                stage.weights,
                stage.top_k,
                **CBNQ_CHOICE,
            )
            return BoundaryNormOut(normed, x, (xq, xsf), f32, None, stage)
        outs = _NORMQ(
            x, residual.contiguous(), weight, eps, True, write_f32, fp4_scale, **CBNQ_CHOICE
        )
        return BoundaryNormOut(
            outs[0],
            x,
            (outs[1], outs[2]),
            outs[5] if write_f32 else None,
            (outs[3], outs[4]) if fp4_scale is not None else None,
        )

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        operands: Optional[Callable[[], Tuple[bool, Optional[torch.Tensor], Optional[Any]]]] = None,
    ) -> BoundaryNormOut:
        """The add + RMSNorm as the kernel the op picks computes it, accumulated in fp32 and rounded once: the updated
        residual is the BF16 rounding of the sum on both paths; the plain path (FlashInfer's fused add + RMSNorm keeps
        the sum in fp32) normalizes the fp32 sum, the fused NORMQ pass (``cbnqAdd128b`` adds in BF16, then the sum of
        squares and ``(v * rsqrt) * w`` read the rounded sum) normalizes the BF16 residual. The MXFP8 copy is the
        catalog ``mxfp8_quantize`` reference of the norm and the FP32 copy the norm in fp32, on the rows the fused
        pass takes; ``x`` and ``residual`` are not modified. The NVFP4 copy and the stage have no plain-torch form
        here: the test checks them against the experts' own quantize (bit identity is their contract), so
        ``operands`` is read only for ``write_f32``."""
        summed = x.float() + residual.float()
        fused = _takes_normq(x)
        basis = summed.to(x.dtype).float() if fused else summed
        normed = basis * torch.rsqrt(basis.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        out = BoundaryNormOut(normed.to(x.dtype), summed.to(x.dtype))
        if not fused:
            return out
        write_f32 = False if operands is None else bool(operands()[0])
        mxfp8 = Mxfp8Quantize().reference(out.normed, True, 32)
        return out._replace(mxfp8=mxfp8, f32=out.normed.float() if write_f32 else None)

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        operands: Optional[Callable[[], Tuple[bool, Optional[torch.Tensor], Optional[Any]]]] = None,
    ) -> None:
        """Both kernels update ``residual`` / ``x`` in place over ``x``'s rows and read one weight per column: a
        residual of another shape or dtype, or a weight of another width, is read out of bounds or misaligned rather
        than rejected."""
        assert residual.shape == x.shape and residual.dtype == x.dtype, (residual.shape, x.shape)
        assert weight.dim() == 1 and weight.numel() == x.shape[-1], (weight.shape, x.shape)


m31_dep2ctx_boundary_norm = M31Dep2ctxBoundaryNorm()
