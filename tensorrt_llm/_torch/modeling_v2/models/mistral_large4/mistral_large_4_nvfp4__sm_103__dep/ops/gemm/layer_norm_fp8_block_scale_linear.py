# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 LayerNorm into a K128 FP8 linear: the norm and the activation's 1x128 quantization in
one Triton launch emitting DeepGEMM's MN-major packed int32 UE8M0 scales, then
``fp8_prequantized_swap_ab_gemm``."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.norm.layer_norm import layer_norm
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_dg_prologues import (  # noqa: E501
    layer_norm_fp8_quantize_dg,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

#: The call site's widths: the Mistral Large 4 DSA indexer's q_input_norm over hidden 6144,
#: feeding its wq_b, 32 heads x 128.
HIDDEN = 6144
WQ_B = 4096


def layer_norm_fp8_quantize(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    *,
    use_pdl: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quantize_1x128_packed_ue8m0(layer_norm(x, ...))`` in one Triton launch.

    Returns ``(codes, scale)`` where ``codes`` is e4m3 ``[rows, N]`` contiguous and ``scale`` is
    int32 ``[rows, ceil(N / 512)]`` with strides ``(1, align(rows, 4))`` (DeepGEMM MN-major
    packed UE8M0, padding rows zeroed).
    """
    return layer_norm_fp8_quantize_dg(x, norm_weight, norm_bias, eps, use_pdl=use_pdl)


class LayerNormFp8BlockScaleLinear(OpWrapper):
    """Fused LayerNorm + dynamic 1x128 FP8 quantization + DeepGEMM ``fp8_prequantized_swap_ab_gemm``.

    Computes LayerNorm over the last dim (biased variance, fp32 inside, rounded once to bf16),
    quantizes each 1x128 block to e4m3 under a power-of-two UE8M0 scale packed four-to-an-int32
    in DeepGEMM's MN-major layout, and runs the FP8 linear against ``(weight, weight_scale)``.

    ``x`` is bf16 ``[rows, N]`` with unit stride over N (any row stride); ``norm_weight`` and
    ``norm_bias`` contiguous ``[N]``; ``weight`` e4m3 ``[N_out, N]`` and ``weight_scale`` int32
    ``[N_out, ceil(N / 512)]`` with stride 1 along ``N_out`` (MN-major). Nothing is mutated.

    Fusion boundary: LayerNorm and activation quantization share one launch; the GEMM is
    ``fp8_prequantized_swap_ab_gemm``. The normalized bf16 row is never materialized in HBM.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode graphs, rows 1/16/32/48/64/128: indexer q_input_norm into wq_b, captured",
            spec=dict(
                rows=128, n=HIDDEN, n_out=WQ_B, eps=1e-6, graph_rows=(1, 16, 32, 48, 64, 128)
            ),
        ),
        Cell(
            why="dep eager rows across 4-row scale alignment and prefill sizes (1..129, 153, 256, 1023, 1024)",
            spec=dict(
                rows=1024,
                n=HIDDEN,
                n_out=WQ_B,
                eps=1e-6,
                sweep_rows=(1, 129),
                extra_rows=(153, 256, 1023, 1024),
            ),
        ),
    )

    note = """
    Bits: the quantized codes and MN-major packed int32 UE8M0 scale words follow the 1x128
    UE8M0 rule on the bf16-rounded LayerNorm output (single-pass at rows <= 152, 2048-wide
    tiled at rows > 152 for N divisible by 2048), and the GEMM output sits within the FP8
    linear ULP band of ``reference``.

    Grid: ``align(rows, 4)`` programs (padding programs zero their scale words).
    Not certified: widths other than 6144, or NaN/infinite inputs.
    """

    def __call__(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        codes, scale = layer_norm_fp8_quantize(x, norm_weight, norm_bias, eps, use_pdl=use_pdl)
        return fp8_prequantized_swap_ab_gemm(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def reference(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        """fp64 LayerNorm rounded to bf16, exact 1x128 UE8M0 quantization, and fp32 GEMM."""
        del use_pdl
        normed = layer_norm.reference(x, norm_weight, norm_bias, eps)
        codes, scale = fp8_quantize_1x128_packed_ue8m0.reference(normed)
        return fp8_prequantized_swap_ab_gemm.reference(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def is_valid(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        eps: float,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.stride(-1) != 1:
            raise ValueError(
                f"x must be 2-D bf16 with unit stride over its last dim; got {x.dtype}, "
                f"{tuple(x.shape)}, strides {tuple(x.stride())}"
            )
        if x.shape[1] % 128 != 0 or weight.shape[1] != x.shape[1]:
            raise ValueError(
                f"width must be whole 128-column blocks matching weight K; got x "
                f"{tuple(x.shape)}, weight {tuple(weight.shape)}"
            )
        if not (norm_weight.is_contiguous() and norm_bias.is_contiguous()):
            raise ValueError("norm_weight and norm_bias must be contiguous [N] vectors")
        if (
            weight_scale.dtype != torch.int32
            or weight_scale.dim() != 2
            or weight_scale.stride(0) != 1
        ):
            raise ValueError(
                f"weight_scale must be MN-major int32 2-D; got {weight_scale.dtype}, "
                f"{tuple(weight_scale.shape)}, strides {tuple(weight_scale.stride())}"
            )


layer_norm_fp8_block_scale_linear = LayerNormFp8BlockScaleLinear()
