# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routing reference and input quantization for DeepSeek V4.1 tests."""

import sys

import cloudpickle
import torch
import torch.nn.functional as F

from tensorrt_llm._torch.moe.fused_moe import BaseMoeRoutingMethod
from tensorrt_llm._torch.utils import Fp4QuantizedTensor

_NUM_EXPERTS = 384
_TOP_K = 6
_HIDDEN_SIZE = 5120
_INTERMEDIATE_SIZE = 2304
_CLAMP = 10.0
_ROUTED_SCALE = 1.5

cloudpickle.register_pickle_by_value(sys.modules[__name__])


class _ReferenceRouting(BaseMoeRoutingMethod):
    def __init__(self, bias: torch.Tensor) -> None:
        super().__init__()
        self.bias = bias
        self.top_k = _TOP_K

    def apply(
        self, router_logits: torch.Tensor, input_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.softplus(router_logits.float()).sqrt()
        indices = (scores + self.bias).topk(_TOP_K, dim=-1).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * _ROUTED_SCALE
        return indices.to(torch.int32), weights


def _nvfp4_input(x: torch.Tensor, scale: torch.Tensor) -> Fp4QuantizedTensor:
    """The rows as the FFN boundary's NVFP4 pass hands them to the routed experts."""
    from tensorrt_llm._torch.kernels.blackwell.mhc import mhc_boundary

    return Fp4QuantizedTensor(*mhc_boundary.nvfp4_quantize(x, scale.view(1)), is_sf_swizzled=False)
