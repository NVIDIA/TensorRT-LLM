# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless OpWrapper for Rubin SM107 fused NVFP4 routed experts on BF16 tokens."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm

from ...kernels.moe.fused_experts import fused_experts_supported, fused_grouped_experts
from ...moe import soft_clamped_relu2
from ..gemm.block_scaled import nvfp4_roundtrip
from .nvfp4_fused_moe import nvfp4_fused_moe


class RubinNvfp4FusedMoe(OpWrapper):
    """Run Rubin SM107 dual-die K=128 tcgen05 NVFP4 routed experts on BF16 tokens."""

    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(
            why="decode batch on SM107 with fc1_mma_n=128 and inter != hidden",
            spec=dict(
                tokens=520, local_experts=4, hidden=256, inter=512, topk=2, ep_rank=0, num_slots=4
            ),
        ),
        Cell(
            why="large mixed batch on SM107 with M-major rasterization and padded out_features",
            spec=dict(
                tokens=1344,
                local_experts=4,
                hidden=256,
                inter=512,
                out_features=192,
                topk=2,
                ep_rank=1,
                num_slots=8,
            ),
        ),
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
        num_slots: int,
        ep_rank: int,
        clamp: float,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x.new_empty((0, out_features), dtype=torch.float32)
        up = SimpleNamespace(
            weight=up_weight,
            block_scales=up_scales,
            inverse_input_scale=up_inv_input_scale,
            alpha=up_alpha,
            out_features=up_weight.shape[1],
            uniform_input_scale=True,
            live_scales=None,
        )
        down = SimpleNamespace(
            weight=down_weight,
            block_scales=down_scales,
            inverse_input_scale=(
                down_inv_input_scale.expand(up_weight.shape[0]).contiguous()
                if down_inv_input_scale.numel() == 1
                else down_inv_input_scale
            ),
            alpha=down_alpha,
            out_features=out_features,
            uniform_input_scale=True,
            live_scales=None,
        )
        phys_k = up_weight.shape[2] * 2
        x_in = torch.nn.functional.pad(x, (0, phys_k - x.shape[1])) if x.shape[1] < phys_k else x
        assert fused_experts_supported(x_in, up, down)
        return fused_grouped_experts(x_in, expert_ids, scores, up, down, ep_rank, clamp, num_slots)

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
        num_slots: int,
        ep_rank: int,
        clamp: float,
    ) -> torch.Tensor:
        ntokens = x.shape[0]
        out = x.new_zeros((ntokens, out_features), dtype=torch.float32)
        if ntokens == 0:
            return out
        phys_k = up_weight.shape[2] * 2
        x_pad = torch.nn.functional.pad(x, (0, phys_k - x.shape[1])) if x.shape[1] < phys_k else x
        x_q_ref = nvfp4_roundtrip(x_pad, up_inv_input_scale.reshape(-1)[:1]).float()
        local_experts = up_weight.shape[0]
        base = ep_rank * local_experts
        up_a = up_alpha.reshape(-1)
        dn_a = down_alpha.reshape(-1)
        dn_inv = down_inv_input_scale.reshape(-1)
        fc2_k = down_weight.shape[2] * 2
        for e in range(local_experts):
            hit = expert_ids == (base + e)
            if not hit.any():
                continue
            tok_idx, slot_idx = hit.nonzero(as_tuple=True)
            w_up = nvfp4_gemm._dequantize(up_weight[e], up_scales[e])[:fc2_k, :]
            h_bf16 = ((x_q_ref[tok_idx] @ w_up.T) * up_a[e]).to(torch.bfloat16)
            act = soft_clamped_relu2(h_bf16, clamp)
            weighted = (act.float() * scores[tok_idx, slot_idx].unsqueeze(-1)).to(torch.bfloat16)
            inv_e = dn_inv[e : e + 1] if dn_inv.numel() > 1 else dn_inv[:1]
            act_q = nvfp4_roundtrip(weighted, inv_e).float()
            w_dn = nvfp4_gemm._dequantize(down_weight[e], down_scales[e])[:out_features, :]
            contrib = (act_q @ w_dn.T) * dn_a[e]
            out.index_add_(0, tok_idx, contrib)
        return out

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
        num_slots: int,
        ep_rank: int,
        clamp: float,
    ) -> None:
        assert down_inv_input_scale.is_contiguous()
        assert down_inv_input_scale.numel() in (1, up_weight.shape[0])
        nvfp4_fused_moe.is_valid(
            x,
            expert_ids,
            scores,
            up_weight,
            up_scales,
            up_inv_input_scale,
            up_alpha,
            down_weight,
            down_scales,
            down_inv_input_scale.view(-1)[:1],
            down_alpha,
            out_features,
            num_slots,
            ep_rank,
            clamp,
        )


rubin_nvfp4_fused_moe = RubinNvfp4FusedMoe()
