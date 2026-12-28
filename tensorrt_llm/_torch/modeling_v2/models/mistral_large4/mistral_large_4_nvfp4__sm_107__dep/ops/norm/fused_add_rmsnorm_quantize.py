# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# MV2-EXCEPTION(op): SM107 Rubin R128c4 uint8 UE8M0 + 212-SM launch-tuned variant of fused
# residual-add + RMSNorm + FP8/NVFP4 ops (distinct from SM103's MN-major int32 layout).
"""Fused residual-add + RMSNorm + SM107 R128c4 FP8 UE8M0 (+ NVFP4 E2M1/E4M3) prologue/epilogue ops.

Replaces unfused ``flashinfer_fused_add_rmsnorm`` + ``fp8_quantize_1x128_packed_ue8m0(..., True)``
(+ ``fp4_quantize`` on the 71 MoE layers) post-attention prologues and unfused
``torch.add(routed, shared)`` + ``flashinfer_fused_add_rmsnorm`` +
``fp8_quantize_1x128_packed_ue8m0(..., True)`` post-MoE epilogues in ``PrefillTarget``.
"""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.norm.flashinfer_fused_add_rmsnorm import (
    flashinfer_fused_add_rmsnorm,
)
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    E4M3_MAX,
    UE8M0_BIAS,
    block_exponents,
)

from ...kernels.norm._fused_add_rmsnorm_fp8_fp4_kernel import (
    add2_rmsnorm_quantize_launch,
    fused_add_rmsnorm_quantize_launch,
)
from ..activation.silu_and_mul_fp8_quantize import _pack_r128c4_reference

_NVFP4_SF_VEC = 16


def _fp8_quantize_r128c4_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference 1x128 FP8 E4M3 quantization into SM107 R128c4 uint8 UE8M0 scales."""
    _, k = x.shape
    e = block_exponents(x)
    s = torch.ldexp(torch.ones_like(e, dtype=torch.float64), e)
    q = (x.double() / s.repeat_interleave(128, dim=1)[:, :k]).float()
    codes = q.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    scale = _pack_r128c4_reference((e + UE8M0_BIAS).to(torch.uint8))
    return codes, scale


def _validate_common(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    if x.dim() != 2 or residual.dim() != 2 or x.shape != residual.shape:
        raise ValueError(
            f"x and residual must be matching 2-D tensors, got {tuple(x.shape)} and "
            f"{tuple(residual.shape)}"
        )
    if x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16:
        raise ValueError(f"x and residual must be bf16, got {x.dtype} and {residual.dtype}")
    if x.stride(1) != 1 or residual.stride(1) != 1 or weight.stride(0) != 1:
        raise ValueError("x, residual, and weight must have unit last stride")
    if x.data_ptr() == residual.data_ptr():
        raise ValueError("x and residual must be distinct buffers; residual is updated in place")
    if weight.dim() != 1 or weight.shape[0] != x.shape[1] or weight.dtype != torch.bfloat16:
        raise ValueError(
            f"weight must be 1-D bf16 [{x.shape[1]}], got {weight.dtype} {tuple(weight.shape)}"
        )
    if x.shape[1] % 128 != 0:
        raise ValueError(f"hidden dim must be a multiple of 128, got {x.shape[1]}")
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}")


class FusedAddRmsnormFp8Fp4Quantize(OpWrapper):
    """Triple-output fused ``residual += x; o = rmsnorm(residual) * weight`` emitting:
    - ``o_bf16``: ``[M, N]`` bf16 (router input),
    - ``o_fp8`` / ``o_fp8_scale``: SM107 R128c4 1x128 FP8 E4M3 + flat ``uint8`` UE8M0,
    - ``o_fp4`` / ``o_fp4_scale``: linear NVFP4 packed E2M1 ``[M, N // 2]`` + ``[M * N // 16]`` u8,
    - ``residual``: updated in place.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep8 decode MoE prologue (M=16, N=6144), captured",
            spec=dict(rows=16, hidden=6144, eps=1e-5, graph=True),
        ),
        Cell(
            why="dep8 decode MoE prologue (M=48, N=6144), captured",
            spec=dict(rows=48, hidden=6144, eps=1e-5, graph=True),
        ),
        Cell(
            why="dep8 decode MoE prologue (M=96, N=6144), captured",
            spec=dict(rows=96, hidden=6144, eps=1e-5, graph=True),
        ),
        Cell(
            why="dep8 decode MoE prologue (M=128, N=6144) and tiled path (M=256, N=6144)",
            spec=dict(rows=256, hidden=6144, eps=1e-5, graph=False),
        ),
        Cell(
            why="non-aligned rows (M=13, N=6144) exercising R128c4 tile padding zeroing",
            spec=dict(rows=13, hidden=6144, eps=1e-5, graph=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o_bf16, fp8_codes, fp8_scale, fp4_codes, fp4_scales, residual = (
            fused_add_rmsnorm_quantize_launch(
                x,
                residual,
                weight,
                eps,
                gscale=gscale,
                write_bf16=True,
                write_fp4=True,
                use_pdl=use_pdl,
            )
        )
        assert o_bf16 is not None and fp4_codes is not None and fp4_scales is not None
        return o_bf16, fp8_codes, fp8_scale, fp4_codes, fp4_scales, residual

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del use_pdl
        o_bf16, new_res = flashinfer_fused_add_rmsnorm.reference(x, residual, weight, eps)
        fp8_codes, fp8_scale = _fp8_quantize_r128c4_reference(o_bf16)
        fp4_codes, fp4_scales = fp4_quantize.reference(o_bf16, gscale, _NVFP4_SF_VEC, False, False)
        return o_bf16, fp8_codes, fp8_scale, fp4_codes, fp4_scales, new_res

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        gscale: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        _validate_common(x, residual, weight, eps)
        if gscale.dtype != torch.float32 or gscale.numel() != 1:
            raise ValueError(
                f"gscale must be a 1-element fp32 tensor, got {gscale.dtype} {tuple(gscale.shape)}"
            )


class FusedAddRmsnormFp8Quantize(OpWrapper):
    """Dual-output fused ``residual += x; o_fp8 = fp8_1x128_r128c4(rmsnorm(residual) * weight)``
    updating ``residual`` in place (dense layer 0 post-attention prologue).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep8 decode dense0 prologue (M=16, N=6144), captured",
            spec=dict(rows=16, hidden=6144, eps=1e-5, graph=True),
        ),
        Cell(
            why="dep8 decode dense0 prologue (M=64, N=6144), captured",
            spec=dict(rows=64, hidden=6144, eps=1e-5, graph=True),
        ),
        Cell(
            why="dep8 decode dense0 prologue tiled path (M=256, N=6144)",
            spec=dict(rows=256, hidden=6144, eps=1e-5, graph=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, fp8_codes, fp8_scale, _, _, residual = fused_add_rmsnorm_quantize_launch(
            x,
            residual,
            weight,
            eps,
            gscale=None,
            write_bf16=False,
            write_fp4=False,
            use_pdl=use_pdl,
        )
        return fp8_codes, fp8_scale, residual

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del use_pdl
        o_bf16, new_res = flashinfer_fused_add_rmsnorm.reference(x, residual, weight, eps)
        fp8_codes, fp8_scale = _fp8_quantize_r128c4_reference(o_bf16)
        return fp8_codes, fp8_scale, new_res

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        _validate_common(x, residual, weight, eps)


class FusedAddRmsnormBf16Fp8Quantize(OpWrapper):
    """Dual-output fused ``residual += x; o = rmsnorm(residual) * weight`` emitting both BF16
    ``o_bf16`` and SM107 R128c4 1x128 FP8 UE8M0 ``(o_fp8, o_fp8_scale)`` (layer-0 post-dense
    epilogue feeding layer-1 indexer/latent BF16 and ``wq`` FP8).
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 prefill dense0 epilogue one-pass (M=64, N=6144)",
            spec=dict(rows=64, hidden=6144, eps=1e-5, graph=False),
        ),
        Cell(
            why="dep4 prefill dense0 epilogue tiled (M=1924, N=6144)",
            spec=dict(rows=1924, hidden=6144, eps=1e-5, graph=False),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o_bf16, fp8_codes, fp8_scale, _, _, residual = fused_add_rmsnorm_quantize_launch(
            x,
            residual,
            weight,
            eps,
            gscale=None,
            write_bf16=True,
            write_fp4=False,
            use_pdl=use_pdl,
        )
        assert o_bf16 is not None
        return o_bf16, fp8_codes, fp8_scale, residual

    def reference(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del use_pdl
        o_bf16, new_res = flashinfer_fused_add_rmsnorm.reference(x, residual, weight, eps)
        fp8_codes, fp8_scale = _fp8_quantize_r128c4_reference(o_bf16)
        return o_bf16, fp8_codes, fp8_scale, new_res

    def is_valid(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        _validate_common(x, residual, weight, eps)


class Add2RmsnormFp8Quantize(OpWrapper):
    """Fused MoE A2A/NCCL epilogue: ``residual = bf16(residual + bf16(routed + shared))``,
    ``o_bf16 = rmsnorm(residual) * weight``, and optional SM107 R128c4 1x128 FP8 UE8M0
    ``(o_fp8, o_fp8_scale)`` feeding the next layer's ``wq``.
    """

    ARCHS = frozenset({Arch.SM_107})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4 prefill A2A epilogue one-pass boundary (M=212, N=6144)",
            spec=dict(rows=212, hidden=6144, eps=1e-5, emit_fp8=True),
        ),
        Cell(
            why="dep4 prefill A2A epilogue tiled boundary (M=213, N=6144)",
            spec=dict(rows=213, hidden=6144, eps=1e-5, emit_fp8=True),
        ),
        Cell(
            why="dep4 prefill A2A epilogue tiled mid-chunk (M=5755, N=6144)",
            spec=dict(rows=5755, hidden=6144, eps=1e-5, emit_fp8=True),
        ),
        Cell(
            why="dep4 prefill A2A epilogue tiled full chunk (M=16384, N=6144)",
            spec=dict(rows=16384, hidden=6144, eps=1e-5, emit_fp8=True),
        ),
        Cell(
            why="dep4 prefill A2A final-layer epilogue without FP8 (M=1924, N=6144)",
            spec=dict(rows=1924, hidden=6144, eps=1e-5, emit_fp8=False),
        ),
    )

    def __call__(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        emit_fp8: bool = True,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        return add2_rmsnorm_quantize_launch(
            routed,
            shared,
            residual,
            weight,
            eps,
            emit_fp8=emit_fp8,
            use_pdl=use_pdl,
        )

    def reference(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        emit_fp8: bool = True,
        use_pdl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        del use_pdl
        mlp = (routed.float() + shared.float()).to(torch.bfloat16)
        new_res = (residual.float() + mlp.float()).to(torch.bfloat16)
        x = new_res.double()
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        o_bf16 = (x * inv * weight.double()).to(torch.bfloat16)
        if not emit_fp8:
            return o_bf16, None, None, new_res
        fp8_codes, fp8_scale = _fp8_quantize_r128c4_reference(o_bf16)
        return o_bf16, fp8_codes, fp8_scale, new_res

    def is_valid(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        emit_fp8: bool = True,
        use_pdl: bool | None = None,
    ) -> None:
        del emit_fp8, use_pdl
        _validate_common(routed, residual, weight, eps)
        _validate_common(shared, residual, weight, eps)


fused_add_rmsnorm_fp8_fp4_quantize = FusedAddRmsnormFp8Fp4Quantize()
fused_add_rmsnorm_fp8_quantize = FusedAddRmsnormFp8Quantize()
fused_add_rmsnorm_bf16_fp8_quantize = FusedAddRmsnormBf16Fp8Quantize()
add2_rmsnorm_fp8_quantize = Add2RmsnormFp8Quantize()
