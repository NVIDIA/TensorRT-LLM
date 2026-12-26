# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for small-M persistent swap-AB NVFP4 MoE on pre-quantized tokens."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.moe.small_m_experts import (
    MAX_TOPK,
    STATE_WORDS,
    activation_table,
    new_state,
    small_m_experts,
    small_m_supported,
)
from ..gemm.block_scaled import nvfp4_roundtrip

_F32_MIN_NORMAL = float.fromhex("0x1p-126")
_F32_MAX_RECIP_NORMAL = float.fromhex("0x1p126")


def _dequantize_linear_nvfp4(x_q: torch.Tensor, x_sf: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=x_q.device,
    )
    lo = lut[(x_q & 0xF).long()]
    hi = lut[((x_q >> 4) & 0xF).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(x_q.shape[0], -1, 16)
    sf = x_sf.view(torch.float8_e4m3fn).float().reshape(x_q.shape[0], -1, 1)
    return (vals * sf).reshape(x_q.shape[0], -1)


class SmallMNvfp4PreQMoe(OpWrapper):
    """Run persistent swap-AB NVFP4 routed experts on pre-quantized tokens up to 256 rows."""

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(
            why="single-token pre-quantized DEP4 decode",
            spec=dict(
                tokens=1, local_experts=4, hidden=256, inter=256, topk=2, ep_rank=0, num_slots=4
            ),
        ),
        Cell(
            why="32-token pre-quantized DEP4 decode",
            spec=dict(
                tokens=32, local_experts=8, hidden=512, inter=512, topk=4, ep_rank=1, num_slots=16
            ),
        ),
        Cell(
            why="131-token pre-quantized cross-segment decode",
            spec=dict(
                tokens=131, local_experts=4, hidden=256, inter=256, topk=2, ep_rank=0, num_slots=4
            ),
        ),
    )
    note = (
        "Serves up to MAX_TOKENS=256 tokens with row-major linear x_sf and 128x4-swizzled weight scales. "
        "Accumulates FC2 expert outputs directly in FP32 via red.global.add.f32 without BF16 pre-rounding. "
        "Addition order is non-deterministic for three or more local experts per token; "
        "disable under deterministic MoE modes (for example moe_disable_finalize_fusion). "
        "Pass dedicated state from new_state() when concurrent launches or graph replays overlap."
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
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ntokens = expert_ids.shape[0]
        if ntokens == 0:
            return torch.empty((0, out_features), dtype=torch.float32, device=x_q.device)
        hidden = up_weight.shape[2] * 2
        out = torch.empty((ntokens, hidden), dtype=torch.float32, device=x_q.device)
        table = activation_table(clamp, x_q.device)
        small_m_experts(
            x_q.contiguous(),
            x_sf.contiguous(),
            expert_ids.contiguous(),
            scores.contiguous(),
            up_weight,
            up_scales,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale,
            down_alpha,
            out,
            table,
            ep_rank=ep_rank,
            state=state,
        )
        return out[:, :out_features]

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
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the plain-PyTorch reference and ignore ``state``."""
        del state
        ntokens, topk = expert_ids.shape
        if ntokens == 0:
            return torch.empty((0, out_features), dtype=torch.float32, device=x_q.device)
        num_local = up_weight.shape[0]
        quant_x = _dequantize_linear_nvfp4(x_q, x_sf)
        up_sf = up_scales.reshape(num_local, -1)
        down_sf = down_scales.reshape(num_local, -1)
        slots = torch.zeros(
            (ntokens, topk, down_weight.shape[1]), dtype=torch.float32, device=x_q.device
        )
        for expert in range(num_local):
            token, slot = (expert_ids == ep_rank * num_local + expert).nonzero(as_tuple=True)
            if token.numel() == 0:
                continue
            up = nvfp4_gemm._dequantize(up_weight[expert], up_sf[expert])
            h = ((quant_x[token] @ up.T) * up_alpha[expert]).to(torch.bfloat16)
            act = (clamp * torch.tanh(h.float() / clamp)).to(torch.bfloat16).relu().square()
            h = (act.float() * scores[token, slot, None]).to(torch.bfloat16)
            quant_h = nvfp4_roundtrip(h, down_inv_input_scale)
            down = nvfp4_gemm._dequantize(down_weight[expert], down_sf[expert])
            slots[token, slot] = (quant_h @ down.T) * down_alpha[expert]
        return slots.sum(dim=1)[:, :out_features]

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
        ep_rank: int,
        clamp: float,
        state: torch.Tensor | None = None,
    ) -> None:
        assert x_q.is_cuda and x_q.dtype == torch.uint8 and x_q.ndim == 2
        assert x_sf.dtype == torch.uint8 and x_sf.ndim in (1, 2)
        assert expert_ids.dtype == torch.int32 and expert_ids.ndim == 2
        assert scores.dtype == torch.float32 and scores.shape == expert_ids.shape
        assert x_q.shape[0] == expert_ids.shape[0]
        assert all(
            t.is_contiguous() and t.device == x_q.device
            for t in (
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
            )
        )
        assert all(t.dtype == torch.uint8 for t in (up_weight, up_scales, down_weight, down_scales))
        assert up_weight.data_ptr() % 32 == 0 and down_weight.data_ptr() % 32 == 0
        assert up_scales.data_ptr() % 16 == 0 and down_scales.data_ptr() % 16 == 0
        assert x_q.data_ptr() % 16 == 0 and x_sf.data_ptr() % 4 == 0
        assert all(t.dtype == torch.float32 for t in (up_alpha, down_inv_input_scale, down_alpha))
        assert down_inv_input_scale.numel() == 1 and 0 <= ep_rank
        if state is not None:
            assert (
                state.is_contiguous()
                and state.device == x_q.device
                and state.dtype == torch.int32
                and state.numel() >= STATE_WORDS
                and state.data_ptr() % 4 == 0
            )
        hidden = up_weight.shape[2] * 2
        assert x_q.shape[1] == hidden // 2
        if x_sf.ndim == 2:
            assert x_sf.shape == (x_q.shape[0], hidden // 16)
        else:
            assert x_sf.numel() == x_q.shape[0] * (hidden // 16)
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
        assert 0 < out_features <= down_weight.shape[1]
        assert _F32_MIN_NORMAL <= clamp <= _F32_MAX_RECIP_NORMAL


small_m_nvfp4_preq_moe = SmallMNvfp4PreQMoe()
__all__ = [
    "SmallMNvfp4PreQMoe",
    "new_state",
    "small_m_nvfp4_preq_moe",
]
