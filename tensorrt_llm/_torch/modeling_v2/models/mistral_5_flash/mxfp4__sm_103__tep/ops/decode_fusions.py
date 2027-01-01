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
"""Local stateless OpWrappers for SM103 TEP fused decode activations and routing."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper

from ...archs import SM_103
from ...sm103_common.layer_views import clamped_relu2 as _ref_clamped_relu2
from ...sm103_common.layer_views import sigmoid_logit_bias_routing as _ref_routing
from ..kernels.decode_fusions import (
    ML5_LATENT_SIZE,
    ML5_NUM_EXPERTS,
    ML5_TOP_K,
    ML5_TOP_K_PAD,
    TEP_ROUTER_QUANT_MAX_ROWS,
    mxfp8_quantize_linear_ue8m0_ref,
    tep_fused_clamped_relu2,
    tep_fused_router_and_latent_mxfp8,
    tep_fused_router_top10_pad12,
)


class TepClampedRelu2(OpWrapper):
    """Single-launch SM103 TEP BF16 clamped-ReLU² activation for dense MLP and shared experts."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="low-M TEP4/TP4 decode dense MLP width (inter/tp=5632)",
            spec=dict(rows=4, cols=5632, clamp_value=7.0),
        ),
        Cell(
            why="MTP verify width on shared expert up-projection (shared_inter/tp=1408)",
            spec=dict(rows=16, cols=1408, clamp_value=7.0),
        ),
        Cell(
            why="empty batch boundary (0 rows)",
            spec=dict(rows=0, cols=5632, clamp_value=7.0),
        ),
    )

    def __call__(
        self,
        x: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return tep_fused_clamped_relu2(x, clamp_value=clamp_value, out=out)

    def reference(
        self,
        x: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        res = _ref_clamped_relu2(x, clamp_value=clamp_value)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def is_valid(
        self,
        x: torch.Tensor,
        *,
        clamp_value: float = 16.0,
        out: Optional[torch.Tensor] = None,
    ) -> None:
        assert clamp_value > 0.0, f"clamp_value must be positive, got {clamp_value}"
        if out is not None:
            assert out.shape == x.shape and out.dtype == x.dtype, (
                f"out mismatch: expected {(tuple(x.shape), x.dtype)}, got {(tuple(out.shape), out.dtype)}"
            )


class TepRouterTop10Pad12(OpWrapper):
    """Single-launch SM103 TEP 512->top-10 sigmoid+bias router returning padded [M, 12] or [M, 10]."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="decode padded [M, 12] logit-space routing for SM103 CuTe-DSL MoE",
            spec=dict(
                rows=4,
                num_experts=ML5_NUM_EXPERTS,
                topk=ML5_TOP_K,
                bias_space="logit",
                pad_to_12=True,
            ),
        ),
        Cell(
            why="contiguous [M, 10] logit-space routing for prefill / fallback consumers",
            spec=dict(
                rows=16,
                num_experts=ML5_NUM_EXPERTS,
                topk=ML5_TOP_K,
                bias_space="logit",
                pad_to_12=False,
            ),
        ),
        Cell(
            why="score-space bias routing with padded [M, 12] output",
            spec=dict(
                rows=8,
                num_experts=ML5_NUM_EXPERTS,
                topk=ML5_TOP_K,
                bias_space="score",
                pad_to_12=True,
            ),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return tep_fused_router_top10_pad12(
            logits,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            pad_to_12=pad_to_12,
        )

    def reference(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids, weights = _ref_routing(
            logits,
            bias,
            topk,
            routed_scale,
            bias_space=bias_space,
        )
        rows = int(logits.shape[0])
        if pad_to_12 and int(logits.shape[1]) == ML5_NUM_EXPERTS and topk == ML5_TOP_K:
            ids_pad = torch.full((rows, ML5_TOP_K_PAD), -1, dtype=torch.int32, device=logits.device)
            w_pad = torch.zeros((rows, ML5_TOP_K_PAD), dtype=torch.float32, device=logits.device)
            ids_pad[:, :topk] = ids
            w_pad[:, :topk] = weights
            return ids_pad, w_pad
        return ids, weights

    def is_valid(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> None:
        del routed_scale, pad_to_12
        assert logits.ndim == 2, f"logits must be 2D [M, E], got {tuple(logits.shape)}"
        assert bias.numel() == logits.shape[1], (
            f"bias length {bias.numel()} != num_experts {logits.shape[1]}"
        )
        assert 1 <= topk <= logits.shape[1], f"invalid topk={topk} for E={logits.shape[1]}"
        assert bias_space in ("logit", "score"), f"unsupported bias_space={bias_space!r}"


class TepRouterAndLatentMxfp8(OpWrapper):
    """Single-launch SM103 TEP fused 512->top-10 router + strided BF16->MXFP8 latent quantizer."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="low-M decode strided [router; fc1_latent] slice (M=4, L=1536)",
            spec=dict(rows=4, latent_dim=ML5_LATENT_SIZE, bias_space="logit", strided=True),
        ),
        Cell(
            why="decode verify batch boundary (M=32, L=1536, score-space bias)",
            spec=dict(rows=32, latent_dim=ML5_LATENT_SIZE, bias_space="score", strided=False),
        ),
    )

    def __call__(
        self,
        router_logits: torch.Tensor,
        latent_in: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ids, weights, x_fp8, x_sf = tep_fused_router_and_latent_mxfp8(
            router_logits,
            latent_in,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            pad_to_12=pad_to_12,
        )
        if (
            x_fp8 is None
            and not router_logits.is_cuda
            and int(router_logits.shape[0]) > 0
            and pad_to_12
            and int(latent_in.shape[1]) == ML5_LATENT_SIZE
        ):
            x_fp8, x_sf = mxfp8_quantize_linear_ue8m0_ref(latent_in)
        return ids, weights, x_fp8, x_sf

    def reference(
        self,
        router_logits: torch.Tensor,
        latent_in: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        ids, weights = tep_router_top10_pad12.reference(
            router_logits,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            pad_to_12=pad_to_12,
        )
        rows = int(router_logits.shape[0])
        if rows == 0 or not pad_to_12 or int(latent_in.shape[1]) != ML5_LATENT_SIZE:
            return ids, weights, None, None
        if router_logits.is_cuda and not (
            rows <= TEP_ROUTER_QUANT_MAX_ROWS
            and latent_in.is_cuda
            and bias.is_cuda
            and latent_in.dtype == torch.bfloat16
            and int(router_logits.shape[1]) == ML5_NUM_EXPERTS
            and topk == ML5_TOP_K
            and router_logits.stride(1) == 1
            and latent_in.stride(1) == 1
            and bias.numel() == ML5_NUM_EXPERTS
        ):
            return ids, weights, None, None
        x_fp8, x_sf = mxfp8_quantize_linear_ue8m0_ref(latent_in)
        return ids, weights, x_fp8, x_sf

    def is_valid(
        self,
        router_logits: torch.Tensor,
        latent_in: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> None:
        del routed_scale, pad_to_12
        assert router_logits.ndim == 2 and latent_in.ndim == 2, (
            f"expected 2D tensors, got {tuple(router_logits.shape)} and {tuple(latent_in.shape)}"
        )
        assert router_logits.shape[0] == latent_in.shape[0], "row count mismatch"
        assert bias.numel() == router_logits.shape[1], "bias width mismatch"
        assert 1 <= topk <= router_logits.shape[1], f"invalid topk={topk}"
        assert bias_space in ("logit", "score"), f"unsupported bias_space={bias_space!r}"


tep_clamped_relu2 = TepClampedRelu2()
tep_router_top10_pad12 = TepRouterTop10Pad12()
tep_router_and_latent_mxfp8 = TepRouterAndLatentMxfp8()

__all__ = [
    "TepClampedRelu2",
    "TepRouterAndLatentMxfp8",
    "TepRouterTop10Pad12",
    "tep_clamped_relu2",
    "tep_router_and_latent_mxfp8",
    "tep_router_top10_pad12",
]
