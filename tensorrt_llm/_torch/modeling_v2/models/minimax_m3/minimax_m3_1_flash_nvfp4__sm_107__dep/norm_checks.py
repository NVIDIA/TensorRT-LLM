# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Check where MiniMax DEP kernels can replace FlashInfer's fused add + RMSNorm."""

from __future__ import annotations

import functools

import torch

from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE
from tensorrt_llm._torch.modules.rms_norm import RMSNorm


@functools.cache
def _matches_flashinfer(device: torch.device, hidden_size: int) -> bool:
    from ..kernels.megamoe.megamoe_topk_reduce_tail import (
        megamoe_topk_reduce_add_rmsnorm_matches_flashinfer,
    )

    return megamoe_topk_reduce_add_rmsnorm_matches_flashinfer(device, hidden_size)


def boundary_norm_decline_reason(layer: torch.nn.Module) -> str | None:
    """Return why DEP cannot replace the norm at this layer boundary, or None if it can."""
    norm = getattr(layer, "next_layer_layernorm", None)
    if norm is None:
        return "no next-layer norm"
    if layer.post_feed_forward_fusion:
        return "the boundary norm is fused with an AllReduce"
    return flashinfer_norm_decline_reason(norm)


def flashinfer_norm_decline_reason(norm: torch.nn.Module | None) -> str | None:
    """Return why the norm does not match the BF16 FlashInfer kernel DEP reproduces, or None."""
    if type(norm) is not RMSNorm:
        return f"norm {type(norm).__name__}"
    if norm.is_nvfp4 and norm.nvfp4_scale is not None:
        return "the norm is fused with an NVFP4 quantize"
    if norm.return_hp_output or norm.use_cuda_tile or norm.use_gemma:
        return "the norm is not FlashInfer's fused add + RMSNorm"
    if not IS_FLASHINFER_AVAILABLE:
        return "FlashInfer is not available"
    weight = norm.weight
    if (
        weight.dtype != torch.bfloat16
        or not weight.is_cuda
        or not weight.is_contiguous()
        or weight.data_ptr() % 16
    ):
        return "the norm weight is not a contiguous 16-byte-aligned BF16 CUDA tensor"
    if not _matches_flashinfer(weight.device, weight.numel()):
        return "FlashInfer's fused add + RMSNorm does not match the DEP kernel"
    return None
