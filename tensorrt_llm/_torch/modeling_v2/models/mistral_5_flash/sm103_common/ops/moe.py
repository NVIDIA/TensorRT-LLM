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
"""Local stateless OpWrapper for SM103 W4A8 clamped-ReLU² MoE with shape dispatch."""

from __future__ import annotations

from typing import Any, Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper

from ...archs import SM_103
from ...ops.moe.mxfp4_clamped_relu2 import PackedMxfp4Experts, mxfp4_clamped_relu2_moe
from ..kernels.moe.router_and_sort import NUM_EXPERTS as _SM103_MOE_MAX_EXPERTS
from ..kernels.moe.router_and_sort import TOP_K_PAD as _SM103_MOE_TOP_K_PAD
from ..kernels.moe.runner import run_sm103_w4a8_clamped_relu2_moe


class Sm103W4a8ClampedRelu2Moe(OpWrapper):
    """Stateless SM103 W4A8 clamped-ReLU² MoE op handling shape dispatch inside the op.

    Device and kernel availability are resolved once at load by the ModelCore and passed in via
    ``use_cutedsl_kernel`` and ``fallback_backend``. Geometry eligibility (``top_k <= 12``,
    ``num_experts <= 512``, prefill vs. decode token threshold, and tile sizing) is resolved inside
    this op without Target-level MoE kernel branching.
    """

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="SM103 low-M decode (M=4, latent=1536, inter=768, E=16, topk=4)",
            spec=dict(num_tokens=4, hidden=1536, inter=768, num_experts=16, topk=4, ep_size=1),
        ),
        Cell(
            why="SM103 EP-sharded decode (M=8, latent=1536, inter=768, E=32, ep_size=4, topk=4)",
            spec=dict(num_tokens=8, hidden=1536, inter=768, num_experts=32, topk=4, ep_size=4),
        ),
        Cell(
            why="small non-1536 fallback geometry handled cleanly within the op",
            spec=dict(num_tokens=6, hidden=64, inter=128, num_experts=8, topk=2, ep_size=1),
        ),
    )

    def __call__(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        use_cutedsl_kernel: bool = True,
        fallback_backend: str | Exception = "ref",
        use_streamk: Optional[bool] = None,
        prequant_x_fp8: Optional[torch.Tensor] = None,
        prequant_x_sf: Optional[torch.Tensor] = None,
        lamport_tail_push: Optional[dict[str, Any]] = None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | None:
        top_k = token_selected_experts.shape[1] if token_selected_experts.ndim == 2 else 0
        shape_supported = (
            use_cutedsl_kernel
            and hidden_states_latent.is_cuda
            and 1 <= top_k <= _SM103_MOE_TOP_K_PAD
            and packed_experts.num_local_experts * ep_size <= _SM103_MOE_MAX_EXPERTS
        )
        if shape_supported:
            return run_sm103_w4a8_clamped_relu2_moe(
                hidden_states_latent,
                packed_experts,
                token_selected_experts,
                token_final_scales,
                clamp_value=clamp_value,
                ep_rank=ep_rank,
                ep_size=ep_size,
                tp_rank=tp_rank,
                tp_size=tp_size,
                use_streamk=use_streamk,
                fallback_on_unsupported=True,
                prequant_x_fp8=prequant_x_fp8,
                prequant_x_sf=prequant_x_sf,
                lamport_tail_push=lamport_tail_push,
                output=output,
            )
        if isinstance(fallback_backend, Exception):
            raise fallback_backend
        out = mxfp4_clamped_relu2_moe(
            hidden_states_latent,
            packed_experts,
            token_selected_experts,
            token_final_scales,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            mapping=None,
            backend=fallback_backend,
        )
        if output is not None:
            output.copy_(out.to(output.dtype))
            return output
        return out

    def reference(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        use_cutedsl_kernel: bool = True,
        fallback_backend: str | Exception = "ref",
        use_streamk: Optional[bool] = None,
        prequant_x_fp8: Optional[torch.Tensor] = None,
        prequant_x_sf: Optional[torch.Tensor] = None,
        lamport_tail_push: Optional[dict[str, Any]] = None,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del (
            use_cutedsl_kernel,
            fallback_backend,
            use_streamk,
            prequant_x_fp8,
            prequant_x_sf,
            lamport_tail_push,
        )
        ref = mxfp4_clamped_relu2_moe.reference(
            hidden_states_latent,
            packed_experts,
            token_selected_experts,
            token_final_scales,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            mapping=None,
            backend="ref",
        )
        if output is not None:
            output.copy_(ref.to(output.dtype))
            return output
        return ref

    def is_valid(
        self,
        hidden_states_latent: torch.Tensor,
        packed_experts: PackedMxfp4Experts,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        *,
        clamp_value: float,
        ep_rank: int = 0,
        ep_size: int = 1,
        tp_rank: int = 0,
        tp_size: int = 1,
        use_cutedsl_kernel: bool = True,
        fallback_backend: str | Exception = "ref",
        use_streamk: Optional[bool] = None,
        prequant_x_fp8: Optional[torch.Tensor] = None,
        prequant_x_sf: Optional[torch.Tensor] = None,
        lamport_tail_push: Optional[dict[str, Any]] = None,
        output: Optional[torch.Tensor] = None,
    ) -> None:
        del (
            use_cutedsl_kernel,
            fallback_backend,
            use_streamk,
            prequant_x_fp8,
            prequant_x_sf,
            lamport_tail_push,
            output,
        )
        mxfp4_clamped_relu2_moe.is_valid(
            hidden_states_latent,
            packed_experts,
            token_selected_experts,
            token_final_scales,
            clamp_value=clamp_value,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
            mapping=None,
            backend="ref",
        )


sm103_w4a8_clamped_relu2_moe = Sm103W4a8ClampedRelu2Moe()

__all__ = [
    "Sm103W4a8ClampedRelu2Moe",
    "sm103_w4a8_clamped_relu2_moe",
]
