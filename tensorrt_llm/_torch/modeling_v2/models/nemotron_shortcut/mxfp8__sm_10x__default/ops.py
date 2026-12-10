# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Weight views for E4M3 projections with dynamic MXFP8 activations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tensorrt_llm._torch.modeling_v2.catalog.quantization.mxfp8_quantize import mxfp8_quantize

from ..ops.gemm.mxfp8 import mxfp8_gemm, mxfp8_masked_gemm


@dataclass
class Mxfp8Projection:
    """E4M3 weights and UE8M0 scales in the native 128x4 swizzle."""

    weight: torch.Tensor
    block_scales: torch.Tensor
    out_features: int

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, self.out_features))
        act, act_scales = mxfp8_quantize(x.contiguous(), swizzled_layout=True, alignment=128)
        out = mxfp8_gemm(act, act_scales, self.weight, self.block_scales, x.dtype)
        return out[:, : self.out_features]

    def apply_experts(
        self, x: torch.Tensor, counts: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        out = mxfp8_masked_gemm(x, counts, self.weight[start:end], self.block_scales[start:end])
        return out[..., : self.out_features]
