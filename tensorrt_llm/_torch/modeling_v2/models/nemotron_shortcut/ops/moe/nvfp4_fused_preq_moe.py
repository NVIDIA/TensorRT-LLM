# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 routed experts consuming pre-quantized E2M1 activations with linear block scales."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...moe import soft_clamped_relu2
from ..gemm.block_scaled import nvfp4_roundtrip
from .nvfp4_fused_moe import _assert_valid_moe_common, _run_nvfp4_grouped_moe


def _dequantize_linear_nvfp4(x_q: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    """Dequantize packed E2M1x2 rows with linear row-major E4M3 block scales (block=16)."""
    rows, half_k = x_q.shape
    k = half_k * 2
    lo = x_q & 0x0F
    hi = (x_q >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=-1).reshape(rows, k)
    sign = torch.where((nibbles & 0x08) != 0, -1.0, 1.0)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x_q.device, dtype=torch.float32
    )
    mag = lut[(nibbles & 0x07).long()]
    vals = (sign * mag).view(rows, k // 16, 16)
    scales = x_sf.view(torch.float8_e4m3fn).view(rows, k // 16, 1).float()
    return (vals * scales).reshape(rows, k)


class Nvfp4FusedPreQMoe(OpWrapper):
    """Run Blackwell grouped NVFP4 routed experts directly on pre-quantized E2M1 activations."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})
    CELLS = (
        Cell(
            why="large DEP batch above SmallM limit with pre-quantized NVFP4 AllGather input",
            spec=dict(
                tokens=264,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=0,
                num_slots=4,
                batch_invariant=False,
            ),
        ),
        Cell(
            why="nonzero expert-parallel offset with pre-quantized NVFP4 input",
            spec=dict(
                tokens=64,
                local_experts=4,
                hidden=256,
                inter=256,
                topk=2,
                ep_rank=1,
                num_slots=8,
                batch_invariant=False,
            ),
        ),
    )

    def __call__(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        num_slots: int,
        ep_rank: int,
        clamp: float,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        if expert_ids.shape[0] == 0:
            return x_q.new_empty((0, out_features), dtype=torch.float32)
        return _run_nvfp4_grouped_moe(
            x_q,
            x_sf,
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out_features,
            num_slots,
            ep_rank,
            clamp,
            batch_invariant,
        )

    def reference(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        num_slots: int,
        ep_rank: int,
        clamp: float,
        batch_invariant: bool = False,
    ) -> torch.Tensor:
        ntokens, topk = expert_ids.shape
        if ntokens == 0:
            return x_q.new_empty((0, out_features), dtype=torch.float32)
        num_local = up_weight.shape[0]
        quant_x = _dequantize_linear_nvfp4(x_q, x_sf)
        slots = quant_x.new_zeros((ntokens, topk, down_weight.shape[1]), dtype=torch.bfloat16)
        for expert in range(num_local):
            token, slot = (expert_ids == ep_rank * num_local + expert).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            up = nvfp4_gemm._dequantize(up_weight[expert], up_scales[expert])
            hidden = ((quant_x[token] @ up.T) * up_alpha[expert]).to(torch.bfloat16)
            hidden = (soft_clamped_relu2(hidden, clamp).float() * scores[token, slot, None]).to(
                torch.bfloat16
            )
            quant_hidden = nvfp4_roundtrip(hidden, down_inv_input_scale)
            down = nvfp4_gemm._dequantize(down_weight[expert], down_scales[expert])
            slots[token, slot] = ((quant_hidden @ down.T) * down_alpha[expert]).to(torch.bfloat16)
        return slots.float().sum(dim=1)[:, :out_features]

    def is_valid(
        self,
        x_q: torch.Tensor,
        x_sf: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        num_slots: int,
        ep_rank: int,
        clamp: float,
        batch_invariant: bool = False,
    ) -> None:
        assert x_q.dtype == torch.uint8 and x_q.ndim == 2 and x_q.is_contiguous()
        assert x_sf.dtype in (torch.uint8, torch.float8_e4m3fn) and x_sf.is_contiguous()
        assert expert_ids.shape[0] == x_q.shape[0]
        _assert_valid_moe_common(
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out_features,
            num_slots,
            ep_rank,
            clamp,
        )
        assert x_q.shape[1] == up_weight.shape[2]
        assert x_sf.numel() == x_q.shape[0] * (up_weight.shape[2] // 8)


nvfp4_fused_preq_moe = Nvfp4FusedPreQMoe()
