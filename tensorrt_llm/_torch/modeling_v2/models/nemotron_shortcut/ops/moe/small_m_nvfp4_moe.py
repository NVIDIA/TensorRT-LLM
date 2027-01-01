# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for small-M persistent swap-AB NVFP4 MoE on BF16 tokens."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.modeling_v2.catalog.quantization.fp4_quantize import fp4_quantize

from ...kernels.moe.small_m_experts import (
    MAX_TOKENS,
    MAX_TOPK,
    STATE_WORDS,
    activation_table,
    new_state,
    small_m_supported,
)
from ..gemm.block_scaled import nvfp4_roundtrip
from .small_m_nvfp4_preq_moe import small_m_nvfp4_preq_moe

_F32_MIN_NORMAL = float.fromhex("0x1p-126")
_F32_MAX_RECIP_NORMAL = float.fromhex("0x1p126")


class SmallMNvfp4Moe(OpWrapper):
    """Quantize BF16 tokens to NVFP4 and run persistent swap-AB routed experts up to 256 rows."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="single-token decode",
            spec=dict(
                tokens=1, local_experts=4, hidden=256, inter=256, topk=2, ep_rank=0, num_slots=4
            ),
        ),
        Cell(
            why="16-token decode n_max=16 boundary",
            spec=dict(
                tokens=16, local_experts=8, hidden=512, inter=512, topk=4, ep_rank=0, num_slots=8
            ),
        ),
        Cell(
            why="short decode with enough routes to reach the segment counter limit",
            spec=dict(
                tokens=16, local_experts=32, hidden=256, inter=256, topk=22, ep_rank=0, num_slots=32
            ),
        ),
        Cell(
            why="32-token decode n_max=32 boundary, non-square K",
            spec=dict(
                tokens=32, local_experts=8, hidden=256, inter=512, topk=4, ep_rank=0, num_slots=8
            ),
        ),
        Cell(
            why="64-token 4-word mask, nonzero EP, padded hidden",
            spec=dict(
                tokens=64,
                local_experts=4,
                hidden=256,
                inter=256,
                in_features=240,
                out_features=240,
                topk=2,
                ep_rank=1,
                num_slots=8,
            ),
        ),
        Cell(
            why="multi-unit multi-K-tile ring and queue reuse",
            spec=dict(
                tokens=64,
                local_experts=32,
                hidden=1024,
                inter=1536,
                topk=4,
                ep_rank=0,
                num_slots=32,
            ),
        ),
        Cell(
            why="131-token 8-word mask cross-segment split",
            spec=dict(
                tokens=131, local_experts=4, hidden=256, inter=256, topk=2, ep_rank=0, num_slots=4
            ),
        ),
        Cell(
            why="129-token n_max=64 with 512-wide K tiles",
            spec=dict(
                tokens=129, local_experts=4, hidden=512, inter=512, topk=2, ep_rank=0, num_slots=4
            ),
        ),
    )
    note = (
        "Serves up to MAX_TOKENS=256 tokens with 128x4-swizzled weight scales. "
        "Accumulates FC2 expert outputs directly in FP32 via red.global.add.f32 without BF16 pre-rounding. "
        "Addition order is non-deterministic for three or more local experts per token; "
        "disable under deterministic MoE modes (for example moe_disable_finalize_fusion). "
        "Pass dedicated state from new_state() when concurrent launches or graph replays overlap."
    )

    def __call__(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_inv_input_scale: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ntokens = expert_ids.shape[0]
        if ntokens == 0:
            return x.new_empty((0, out_features), dtype=torch.float32)
        hidden = up_weight.shape[2] * 2
        if x.shape[-1] < hidden:
            x = F.pad(x, (0, hidden - x.shape[-1]))
        x_q, x_sf = fp4_quantize(x.contiguous(), up_inv_input_scale, 16, False, False)
        return small_m_nvfp4_preq_moe(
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
            ep_rank,
            clamp,
            state=state,
        )

    def reference(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_inv_input_scale: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the plain-PyTorch reference and ignore ``state``."""
        del state
        ntokens, topk = expert_ids.shape
        if ntokens == 0:
            return x.new_empty((0, out_features), dtype=torch.float32)
        num_local = up_weight.shape[0]
        hidden = up_weight.shape[2] * 2
        if x.shape[-1] < hidden:
            x = F.pad(x, (0, hidden - x.shape[-1]))
        quant_x = nvfp4_roundtrip(x, up_inv_input_scale)
        up_sf = up_scales.reshape(num_local, -1)
        down_sf = down_scales.reshape(num_local, -1)
        slots = x.new_zeros((ntokens, topk, down_weight.shape[1]), dtype=torch.float32)
        for expert in range(num_local):
            token, slot = (expert_ids == ep_rank * num_local + expert).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            up = nvfp4_gemm._dequantize(up_weight[expert], up_sf[expert])
            h = ((quant_x[token] @ up.T) * up_alpha[expert]).to(x.dtype)
            act = (clamp * torch.tanh(h.float() / clamp)).to(x.dtype).relu().square()
            h = (act.float() * scores[token, slot, None]).to(x.dtype)
            quant_h = nvfp4_roundtrip(h, down_inv_input_scale)
            down = nvfp4_gemm._dequantize(down_weight[expert], down_sf[expert])
            slots[token, slot] = (quant_h @ down.T) * down_alpha[expert]
        return slots.sum(dim=1)[:, :out_features]

    def is_valid(
        self,
        x: torch.Tensor,
        expert_ids: torch.Tensor,
        scores: torch.Tensor,
        up_weight: torch.Tensor,
        up_scales: torch.Tensor,
        up_inv_input_scale: torch.Tensor,
        up_alpha: torch.Tensor,
        down_weight: torch.Tensor,
        down_scales: torch.Tensor,
        down_inv_input_scale: torch.Tensor,
        down_alpha: torch.Tensor,
        out_features: int,
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> None:
        assert x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2
        assert expert_ids.dtype == torch.int32 and expert_ids.ndim == 2
        assert scores.dtype == torch.float32 and scores.shape == expert_ids.shape
        assert expert_ids.shape[0] == x.shape[0]
        assert all(
            t.is_contiguous() and t.device == x.device
            for t in (
                x,
                expert_ids,
                scores,
                up_weight,
                up_scales,
                up_inv_input_scale,
                up_alpha,
                down_weight,
                down_scales,
                down_inv_input_scale,
                down_alpha,
            )
        )
        assert all(t.dtype == torch.uint8 for t in (up_weight, up_scales, down_weight, down_scales))
        assert up_weight.data_ptr() % 32 == 0 and down_weight.data_ptr() % 32 == 0
        assert up_scales.data_ptr() % 16 == 0 and down_scales.data_ptr() % 16 == 0
        assert all(
            t.dtype == torch.float32
            for t in (up_inv_input_scale, up_alpha, down_inv_input_scale, down_alpha)
        )
        assert up_inv_input_scale.numel() == down_inv_input_scale.numel() == 1
        assert 0 <= ep_rank
        if state is not None:
            assert (
                state.is_contiguous()
                and state.device == x.device
                and state.dtype == torch.int32
                and state.numel() >= STATE_WORDS
                and state.data_ptr() % 4 == 0
            )
        hidden = up_weight.shape[2] * 2
        if expert_ids.shape[0] > 0:
            assert small_m_supported(
                expert_ids.shape[0],
                expert_ids.shape[1],
                hidden,
                up_weight,
                down_weight,
                down_inv_input_scale,
                up_alpha,
                down_alpha,
            )
        else:
            assert 0 < expert_ids.shape[1] <= MAX_TOPK
        if expert_ids.shape[0] > 0 and expert_ids.shape[1] > 1:
            sorted_ids = expert_ids.sort(dim=1).values
            assert bool((sorted_ids[:, 1:] != sorted_ids[:, :-1]).all())
        assert up_scales.numel() == up_weight.numel() // 8
        assert down_scales.numel() == down_weight.numel() // 8
        assert x.shape[1] <= hidden and 0 < out_features <= down_weight.shape[1]
        assert _F32_MIN_NORMAL <= clamp <= _F32_MAX_RECIP_NORMAL


small_m_nvfp4_moe = SmallMNvfp4Moe()
__all__ = [
    "MAX_TOKENS",
    "SmallMNvfp4Moe",
    "activation_table",
    "new_state",
    "small_m_nvfp4_moe",
    "small_m_supported",
]
