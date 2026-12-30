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
"""DeepGEMM MXFP8-by-MXFP4 fused expert-parallel MoE."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from tensorrt_llm.deep_gemm.mega import MegaMoEDispatchOptions, SymmBuffer


def _ue8m0_uint8_to_fp32(sf_uint8: torch.Tensor) -> torch.Tensor:
    """Convert UE8M0 stored as uint8 to fp32 with matching numeric value.

    Shifting left by 23 places each uint8 scale into the IEEE-754 fp32
    exponent field; the final view reinterprets those bits as fp32.
    """
    assert sf_uint8.dtype == torch.uint8
    return (sf_uint8.to(torch.int32) << 23).contiguous().view(torch.float32)


def pack_deepgemm_megamoe_weights(
    fc1: torch.Tensor,
    fc1_sf: torch.Tensor,
    fc2: torch.Tensor,
    fc2_sf: torch.Tensor,
    *,
    hidden: int,
    intermediate: int,
    deep_gemm: ModuleType,
    device: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Build DeepGEMM's local L1/L2 operands from loaded MXFP4 bytes and UE8M0 scales."""

    def pack_projection(weight, scale, rows, cols):
        weight = weight.to(device=device, non_blocking=True).contiguous()
        scale = scale.to(device=device, non_blocking=True).contiguous()
        packed_scale = deep_gemm.transform_sf_into_required_layout(
            _ue8m0_uint8_to_fp32(scale),
            mn=rows,
            k=cols,
            recipe=(1, 1, 32),
            num_groups=weight.shape[0],
            is_sfa=False,
        )
        return weight.view(torch.int8), packed_scale

    return deep_gemm.transform_weights_for_mega_moe(
        pack_projection(fc1, fc1_sf, 2 * intermediate, hidden),
        pack_projection(fc2, fc2_sf, hidden, intermediate),
    )


class DeepGemmMegaMoeInputs(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor | None
    expert_ids: torch.Tensor
    expert_weights: torch.Tensor


def run_deepgemm_mega_moe(
    inputs: DeepGemmMegaMoeInputs | None,
    output: torch.Tensor,
    *,
    workspace: SymmBuffer,
    fc1: tuple[torch.Tensor, torch.Tensor],
    fc2: tuple[torch.Tensor, torch.Tensor],
    activation: str,
    activation_clamp: float | None,
    fast_math: bool,
    situ_beta: float | None,
    situ_linear_beta: float | None,
    deep_gemm: ModuleType,
    dispatch_options: MegaMoEDispatchOptions | None = None,
) -> None:
    """Stage local rows and launch DeepGEMM's EP collective on every rank.

    The caller supplies an already rendezvoused SymmBuffer, DG-transformed
    (weight, scale) pairs, and a BF16 output. All ranks participate even if
    their local output has zero rows. Warmup can omit inputs to launch on a
    workspace it has already filled with masked routes.
    A dispatch_options value of None omits the keyword for older DeepGEMM builds.
    """
    rows = output.shape[0]
    if inputs is not None and rows:
        x, x_sf, expert_ids, expert_weights = inputs
        if x_sf is None:
            prepare = getattr(torch.ops.trtllm, "megamoe_prepare", None)
            if prepare is None:
                raise ValueError("MegaMoEDeepGemm requires x_sf from quantize_input")
            prepare(
                x.to(torch.bfloat16).contiguous(),
                expert_ids.contiguous(),
                expert_weights.contiguous(),
                workspace.x,
                workspace.x_sf,
                workspace.topk_idx,
                workspace.topk_weights,
            )
        else:
            workspace.x[:rows].copy_(x)
            workspace.x_sf[:rows].copy_(x_sf)
            workspace.topk_idx[:rows].copy_(expert_ids.to(torch.int64))
            workspace.topk_weights[:rows].copy_(expert_weights.to(torch.float32))

    deep_gemm.fp8_fp4_mega_moe(
        output,
        fc1,
        fc2,
        workspace,
        activation=activation,
        activation_clamp=activation_clamp,
        fast_math=fast_math,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        **({"dispatch_options": dispatch_options} if dispatch_options is not None else {}),
    )
