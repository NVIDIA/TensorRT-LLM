# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for FP8 and NVFP4 projections; numeric contracts live in family ops."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ..moe import grouped_quantized_experts
from ..ops.gemm.fp8 import fp8_projection
from ..ops.gemm.nvfp4 import nvfp4_masked_gemm
from ..ops.moe.nvfp4_fused_moe import nvfp4_fused_moe

__all__ = ["Fp8Projection", "Nvfp4Projection", "fused_nvfp4_experts", "grouped_quantized_experts"]


@dataclass
class Fp8Projection:
    weight: torch.Tensor
    input_scale: torch.Tensor
    weight_scale: torch.Tensor

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.weight.shape[0]))
        return fp8_projection(x, self.weight, self.input_scale, self.weight_scale)


@dataclass
class Nvfp4Projection:
    weight: torch.Tensor
    block_scales: torch.Tensor
    inverse_input_scale: torch.Tensor
    alpha: torch.Tensor
    out_features: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        packed, scales = fp4_quantize(x.contiguous(), self.inverse_input_scale, 16)
        out = nvfp4_gemm(packed, self.weight, scales, self.block_scales, self.alpha, x.dtype)
        return out[:, : self.out_features]

    def apply_experts(
        self, x: torch.Tensor, counts: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        out = nvfp4_masked_gemm(
            x,
            counts,
            self.weight[start:end],
            self.block_scales[start:end],
            self.inverse_input_scale[start:end],
            self.alpha[start:end],
        )
        return out[..., : self.out_features]


def fused_nvfp4_experts(
    x: torch.Tensor | None,
    expert_ids: torch.Tensor,
    scores: torch.Tensor,
    up: Nvfp4Projection,
    down: Nvfp4Projection,
    ep_rank: int,
    clamp: float,
    *,
    num_slots: int,
    batch_invariant: bool = False,
    x_fp4: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    return nvfp4_fused_moe(
        x,
        expert_ids,
        scores,
        up.weight,
        up.block_scales,
        up.inverse_input_scale[:1],
        up.alpha,
        down.weight,
        down.block_scales,
        down.inverse_input_scale[:1],
        down.alpha,
        down.out_features,
        num_slots,
        ep_rank,
        clamp,
        batch_invariant,
        x_fp4=x_fp4,
    )
