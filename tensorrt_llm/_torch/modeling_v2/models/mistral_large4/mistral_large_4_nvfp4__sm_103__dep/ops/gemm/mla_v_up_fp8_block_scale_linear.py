# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM103 absorbed-MLA output projection: per-head V up-projection fused with 1x128 FP8
quantization emitting DeepGEMM's MN-major packed int32 UE8M0 scales, then
``fp8_prequantized_swap_ab_gemm`` of ``wo``. Each head's 128 values form one 1x128 block and
four adjacent heads pack into one ``int32`` scale word."""

from __future__ import annotations

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 -- registers torch.ops.trtllm.*
from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.gemm.fp8_prequantized_swap_ab_gemm import (  # noqa: E501
    fp8_prequantized_swap_ab_gemm,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_dg_prologues import (  # noqa: E501
    v_up_fp8_quantize_dg,
    v_up_fp8_quantize_into,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.ops.quantization.fp8_quantize_1x128_packed_ue8m0 import (  # noqa: E501
    fp8_quantize_1x128_packed_ue8m0,
)

#: Mistral Large 4 at dep: 64 heads, 512-wide latent, v_head_dim 128, wo [6144, 8192].
HEADS = 64
KV_LORA = 512
V_DIM = 128
HIDDEN = 6144

__all__ = [
    "HEADS",
    "HIDDEN",
    "KV_LORA",
    "V_DIM",
    "MlaVUpFp8BlockScaleLinear",
    "mla_v_up_fp8_block_scale_linear",
    "v_up_fp8_quantize",
    "v_up_fp8_quantize_into",
]


def v_up_fp8_quantize(
    lat: torch.Tensor, v_b_t: torch.Tensor, *, use_pdl: bool | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quantize_1x128_packed_ue8m0(bmm(lat, v_b_t) as [rows, heads * V])`` in one launch.

    Returns ``(codes, scale)`` where ``codes`` is e4m3 ``[rows, heads * V]`` contiguous and
    ``scale`` is int32 ``[rows, heads // 4]`` with strides ``(1, align(rows, 4))`` (DeepGEMM
    MN-major packed UE8M0, padding rows zeroed). ``lat`` is bf16 ``[rows, heads, KV]`` (unit
    stride over KV), ``v_b_t`` bf16 ``[heads, KV, V]``.
    """
    return v_up_fp8_quantize_dg(lat, v_b_t, use_pdl=use_pdl)


class MlaVUpFp8BlockScaleLinear(OpWrapper):
    """Fused per-head MLA V up-projection + 1x128 FP8 quantization + DeepGEMM ``wo`` linear.

    Computes ``attn[t, h * V:(h + 1) * V] = lat[t, h] @ v_b_t[h]`` (fp32 accumulation, rounded
    once to bf16), quantizes each head's 128-wide block to e4m3 under a power-of-two UE8M0
    scale packed four adjacent heads per ``int32`` word in DeepGEMM's MN-major layout, and
    runs ``fp8_prequantized_swap_ab_gemm`` against ``(weight, weight_scale)``.

    ``lat`` is bf16 ``[rows, heads, KV]`` with unit stride over KV; ``v_b_t`` bf16
    ``[heads, KV, V]``; ``weight`` e4m3 ``[N_out, heads * V]`` and ``weight_scale`` int32
    ``[N_out, heads // 4]`` MN-major (stride 1 along ``N_out``). Nothing is mutated.

    Fusion boundary: V up-projection and activation quantization share one launch; the GEMM is
    ``fp8_prequantized_swap_ab_gemm``. The bf16 attention output is never materialized in HBM.
    """

    ARCHS = frozenset({Arch.SM_103})

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep decode graphs, rows 1/16/32/40/48/64/128: all three launch configs captured",
            spec=dict(rows=128, graph_rows=(1, 16, 32, 40, 48, 64, 128)),
        ),
        Cell(
            why="dep eager rows across 4-row scale alignment and prefill sizes (1..129, 256, 1023, 1024)",
            spec=dict(rows=1024, sweep_rows=(1, 129), extra_rows=(256, 1023, 1024)),
        ),
    )

    note = """
    Bits: the quantization follows the 1x128 UE8M0 rule on the bf16-rounded per-head product.
    Because accumulation order differs from cuBLAS batched GEMM, elements near a bf16 rounding
    boundary may differ by one e4m3 step while the GEMM output stays within the FP8 linear ULP
    band of ``reference``.

    Not certified: ``heads % 4 != 0``, ``V != 128``, or NaN/infinite inputs.
    """

    def __call__(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        codes, scale = v_up_fp8_quantize(lat, v_b_t, use_pdl=use_pdl)
        return fp8_prequantized_swap_ab_gemm(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def reference(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> torch.Tensor:
        """Per-head fp32 product rounded once to bf16, exact 1x128 UE8M0 quantize, fp32 GEMM."""
        del use_pdl
        with true_fp32_matmul():
            attn = torch.bmm(lat.transpose(0, 1).float(), v_b_t.float()).transpose(0, 1)
        attn = attn.to(torch.bfloat16).reshape(lat.shape[0], -1)
        codes, scale = fp8_quantize_1x128_packed_ue8m0.reference(attn)
        return fp8_prequantized_swap_ab_gemm.reference(
            codes, scale, weight, weight_scale, torch.bfloat16, True
        )

    def is_valid(
        self,
        lat: torch.Tensor,
        v_b_t: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        *,
        use_pdl: bool | None = None,
    ) -> None:
        del use_pdl
        if lat.dtype != torch.bfloat16 or lat.dim() != 3 or lat.stride(-1) != 1:
            raise ValueError(
                f"lat must be 3-D bf16 with unit stride over the latent; got {lat.dtype}, "
                f"{tuple(lat.shape)}, strides {tuple(lat.stride())}"
            )
        if v_b_t.dtype != torch.bfloat16 or v_b_t.shape[:2] != lat.shape[1:]:
            raise ValueError(
                f"v_b_t must be bf16 [heads, KV, V] matching lat; got {v_b_t.dtype}, "
                f"{tuple(v_b_t.shape)} against lat {tuple(lat.shape)}"
            )
        if lat.shape[1] % 4 != 0 or v_b_t.shape[2] != 128 or weight.shape[1] != lat.shape[1] * 128:
            raise ValueError(
                "heads must be a multiple of 4 and each head's output one 128-wide block of "
                f"weight K; got heads {lat.shape[1]}, V {v_b_t.shape[2]}, weight "
                f"{tuple(weight.shape)}"
            )
        if (
            weight_scale.dtype != torch.int32
            or weight_scale.dim() != 2
            or weight_scale.stride(0) != 1
        ):
            raise ValueError(
                f"weight_scale must be MN-major int32 2-D; got {weight_scale.dtype}, "
                f"{tuple(weight_scale.shape)}, strides {tuple(weight_scale.stride())}"
            )


mla_v_up_fp8_block_scale_linear = MlaVUpFp8BlockScaleLinear()
