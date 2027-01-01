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
"""Local stateless OpWrappers for SM103 DEP fused decode activations and routing."""

from __future__ import annotations

from typing import Optional

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Cell, OpWrapper

from ...archs import SM_103
from ...sm103_common.layer_views import clamped_relu2 as _ref_clamped_relu2
from ...sm103_common.layer_views import sigmoid_logit_bias_routing as _ref_routing
from ..kernels.decode_fusions import (
    ML5_LATENT_SIZE,
    ML5_MXFP8_BLOCK,
    ML5_NUM_EXPERTS,
    ML5_TOP_K,
    ML5_TOP_K_PAD,
    _normalize_bias_space,
    dep_fused_clamped_relu2,
    dep_fused_router_and_latent_mxfp8,
    dep_fused_router_top10,
)


def _dep_mxfp8_quant_ref(latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, lat_dim = int(latent.shape[0]), int(latent.shape[1])
    n_groups = lat_dim // ML5_MXFP8_BLOCK
    if rows == 0:
        return (
            torch.empty((0, lat_dim), dtype=torch.float8_e4m3fn, device=latent.device),
            torch.empty((0, n_groups), dtype=torch.uint8, device=latent.device),
        )
    lat_f = latent.to(torch.bfloat16).float().reshape(rows, n_groups, ML5_MXFP8_BLOCK)
    amax = lat_f.abs().amax(dim=-1)
    bits = (amax / 448.0).view(torch.int32)
    sf_u8 = (
        (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) > 0).to(torch.int32))
        .clamp(0, 254)
        .to(torch.uint8)
    )
    sf_u8 = torch.where(bits <= 0x00400000, torch.zeros_like(sf_u8), sf_u8)
    scale = torch.exp2(sf_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    inv_scale = torch.where(amax.unsqueeze(-1) == 0.0, torch.zeros_like(scale), 1.0 / scale)
    x_fp8 = (
        (lat_f * inv_scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(rows, lat_dim)
        .contiguous()
    )
    return x_fp8, sf_u8.contiguous()


class DepClampedRelu2(OpWrapper):
    """Single-launch SM103 DEP BF16 clamped-ReLU² activation for dense MLP and shared experts."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="DEP decode dense MLP full width (inter=22528)",
            spec=dict(rows=8, cols=22528, clamp_value=7.0),
        ),
        Cell(
            why="DEP shared-expert up-projection (shared_inter=5632)",
            spec=dict(rows=32, cols=5632, clamp_value=7.0),
        ),
        Cell(
            why="idle ADP rank empty batch (0 rows)",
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
        return dep_fused_clamped_relu2(x, clamp_value=clamp_value, out=out)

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


class DepRouterTop10(OpWrapper):
    """Single-launch SM103 DEP 512->top-10 sigmoid+bias router supporting idle M=0 ranks."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="DEP contiguous [M, 10] logit-space routing for NCCL / prefill A2A",
            spec=dict(
                rows=16,
                num_experts=ML5_NUM_EXPERTS,
                topk=ML5_TOP_K,
                bias_space="logit",
                pad_to_12=False,
            ),
        ),
        Cell(
            why="DEP padded [M, 12] routing for Ml5EpMoeFused / RunnerSort512",
            spec=dict(
                rows=8,
                num_experts=ML5_NUM_EXPERTS,
                topk=ML5_TOP_K,
                bias_space="logit",
                pad_to_12=True,
            ),
        ),
        Cell(
            why="idle ADP rank empty batch (M=0, pad_to_12=True)",
            spec=dict(
                rows=0,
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
        pad_to_12: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return dep_fused_router_top10(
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
        pad_to_12: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        norm_space = _normalize_bias_space(bias_space)
        rows = int(logits.shape[0])
        out_k = ML5_TOP_K_PAD if (pad_to_12 and topk <= ML5_TOP_K_PAD) else topk
        if rows == 0:
            return (
                torch.empty((0, out_k), dtype=torch.int32, device=logits.device),
                torch.empty((0, out_k), dtype=torch.float32, device=logits.device),
            )
        ids, weights = _ref_routing(
            logits,
            bias,
            topk,
            routed_scale,
            bias_space=norm_space,
        )
        if pad_to_12 and topk <= ML5_TOP_K_PAD:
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
        pad_to_12: bool = False,
    ) -> None:
        del routed_scale, pad_to_12
        assert logits.ndim == 2, f"logits must be 2D [M, E], got {tuple(logits.shape)}"
        assert bias.numel() == logits.shape[1], (
            f"bias length {bias.numel()} != num_experts {logits.shape[1]}"
        )
        assert 1 <= topk <= logits.shape[1], f"invalid topk={topk} for E={logits.shape[1]}"
        _normalize_bias_space(bias_space)


class DepRouterAndLatentMxfp8(OpWrapper):
    """Single-launch SM103 DEP fused 512->top-10 router + strided BF16->MXFP8 latent quantizer."""

    ARCHS = (SM_103,)
    CELLS = (
        Cell(
            why="DEP decode strided [router; fc1_latent] slice (M=16, L=1536)",
            spec=dict(rows=16, latent_dim=ML5_LATENT_SIZE, bias_space="logit", strided=True),
        ),
        Cell(
            why="idle ADP rank empty batch (M=0, L=1536)",
            spec=dict(rows=0, latent_dim=ML5_LATENT_SIZE, bias_space="logit", strided=False),
        ),
    )

    def __call__(
        self,
        logits: torch.Tensor,
        latent: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return dep_fused_router_and_latent_mxfp8(
            logits,
            latent,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            pad_to_12=pad_to_12,
        )

    def reference(
        self,
        logits: torch.Tensor,
        latent: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, weights = dep_router_top10.reference(
            logits,
            bias,
            topk=topk,
            routed_scale=routed_scale,
            bias_space=bias_space,
            pad_to_12=pad_to_12,
        )
        x_fp8, x_sf = _dep_mxfp8_quant_ref(latent)
        return ids, weights, x_fp8, x_sf

    def is_valid(
        self,
        logits: torch.Tensor,
        latent: torch.Tensor,
        bias: torch.Tensor,
        *,
        topk: int = ML5_TOP_K,
        routed_scale: float = 3.16,
        bias_space: str = "logit",
        pad_to_12: bool = True,
    ) -> None:
        del routed_scale, pad_to_12
        assert logits.ndim == 2 and latent.ndim == 2, (
            f"expected 2D tensors, got {tuple(logits.shape)} and {tuple(latent.shape)}"
        )
        assert logits.shape[0] == latent.shape[0], "row count mismatch"
        assert latent.shape[1] % ML5_MXFP8_BLOCK == 0, "latent width must be divisible by 32"
        assert bias.numel() == logits.shape[1], "bias width mismatch"
        assert 1 <= topk <= logits.shape[1], f"invalid topk={topk}"
        _normalize_bias_space(bias_space)


dep_clamped_relu2 = DepClampedRelu2()
dep_router_top10 = DepRouterTop10()
dep_router_and_latent_mxfp8 = DepRouterAndLatentMxfp8()

__all__ = [
    "DepClampedRelu2",
    "DepRouterAndLatentMxfp8",
    "DepRouterTop10",
    "dep_clamped_relu2",
    "dep_router_and_latent_mxfp8",
    "dep_router_top10",
]
