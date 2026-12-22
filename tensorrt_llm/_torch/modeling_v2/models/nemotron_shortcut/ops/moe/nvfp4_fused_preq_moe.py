# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 routed experts consuming pre-quantized E2M1 activations with linear block scales."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.gemm.nvfp4_gemm import nvfp4_gemm
from tensorrt_llm._torch.utils import ActivationType

from ...moe import soft_clamped_relu2
from ..gemm.block_scaled import nvfp4_roundtrip
from .nvfp4_fused_moe import _ones_scales

_F32_MIN_NORMAL = float.fromhex("0x1p-126")
_F32_MAX_RECIP_NORMAL = float.fromhex("0x1p126")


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
        ntokens, topk = expert_ids.shape
        if ntokens == 0:
            return x_q.new_empty((0, out_features), dtype=torch.float32)
        num_local = up_weight.shape[0]
        scores = scores.contiguous()
        tile_group, tile_limit, e2p, p2e, _, num_tiles = torch.ops.trtllm.moe_sort(
            token_selected_experts=expert_ids.contiguous(),
            token_final_scales=scores,
            num_experts=num_slots,
            top_k=topk,
            local_expert_offset=ep_rank * num_local,
            local_num_experts=num_local,
            tile_tokens_dim=128,
        )
        fc1_args = dict(
            input=x_q.contiguous().view(torch.float4_e2m1fn_x2),
            weight=up_weight.view(torch.float4_e2m1fn_x2),
            input_scale=x_sf.contiguous().view(torch.uint8).view(ntokens, -1),
            weight_scale=up_scales.view(num_local, up_weight.shape[1], -1),
            alpha=up_alpha,
            tile_idx_to_group_idx=tile_group,
            tile_idx_to_mn_limit=tile_limit,
            permuted_idx_to_expanded_idx=p2e,
            num_non_exiting_tiles=num_tiles,
            global_sf=down_inv_input_scale,
            num_experts=num_slots,
            top_k=topk,
            num_local_experts=num_local,
            local_expert_offset=ep_rank * num_local,
            tile_size=128,
            activation_type=int(ActivationType.Relu2),
            relu2_clamp=clamp,
            token_final_scales=scores,
        )
        fc2_args = dict(
            weight=down_weight.view(torch.float4_e2m1fn_x2),
            weight_scale=down_scales.view(num_local, down_weight.shape[1], -1),
            alpha=down_alpha,
            tile_idx_to_group_idx=tile_group,
            num_non_exiting_tiles=num_tiles,
            num_experts=num_slots,
            top_k=topk,
            num_local_experts=num_local,
            local_expert_offset=ep_rank * num_local,
            tile_size=128,
        )
        if batch_invariant:
            fc1, fc1_sf = torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_blackwell(
                **fc1_args
            )
            fc2_args["input"] = fc1
            fc2_args["input_scale"] = fc1_sf
            fc2_out = torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_blackwell(
                **fc2_args, output_dtype=torch.bfloat16
            )
            out = fc2_out.new_zeros((ntokens, down_weight.shape[1]), dtype=torch.float32)
            for slot in range(topk):
                idx = e2p[:, slot]
                out += torch.where((idx >= 0).unsqueeze(-1), fc2_out[idx.clamp_min(0)].float(), 0.0)
        else:
            out = torch.empty(
                (ntokens, down_weight.shape[1]), dtype=torch.float32, device=x_q.device
            )
            fc1, fc1_sf = (
                torch.ops.trtllm.cute_dsl_nvfp4_gather_grouped_gemm_act_fusion_zero_blackwell(
                    **fc1_args, zero_out=out
                )
            )
            fc2_args["input"] = fc1
            fc2_args["input_scale"] = fc1_sf
            torch.ops.trtllm.cute_dsl_nvfp4_grouped_gemm_finalize_inplace_blackwell(
                **fc2_args,
                output=out,
                tile_idx_to_mn_limit=tile_limit,
                permuted_idx_to_expanded_idx=p2e,
                token_final_scales=_ones_scales(scores),
                output_dtype=torch.float32,
                round_to_bf16_before_reduce=True,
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
        assert x_q.dtype == torch.uint8 and x_q.ndim == 2
        assert x_sf.dtype in (torch.uint8, torch.float8_e4m3fn)
        assert expert_ids.dtype == torch.int32 and expert_ids.ndim == 2
        assert scores.dtype == torch.float32 and scores.shape == expert_ids.shape
        assert expert_ids.shape[0] == x_q.shape[0]
        assert all(
            t.is_contiguous()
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
        assert all(t.dtype == torch.float32 for t in (up_alpha, down_inv_input_scale, down_alpha))
        assert down_inv_input_scale.numel() == 1
        assert up_weight.ndim == down_weight.ndim == 3
        assert up_weight.shape[0] == down_weight.shape[0] == up_alpha.numel() == down_alpha.numel()
        assert up_weight.shape[0] > 0 and 0 <= ep_rank
        assert (ep_rank + 1) * up_weight.shape[0] <= num_slots <= 1024
        assert 0 < expert_ids.shape[1] <= min(num_slots, 22)
        if expert_ids.shape[0] > 0:
            is_sentinel = (expert_ids == -1) | (expert_ids == num_slots)
            assert bool((is_sentinel | ((expert_ids >= 0) & (expert_ids < num_slots))).all())
            if expert_ids.shape[1] > 1:
                sorted_ids = expert_ids.sort(dim=1).values
                dup_real = (
                    (sorted_ids[:, 1:] == sorted_ids[:, :-1])
                    & (sorted_ids[:, 1:] != -1)
                    & (sorted_ids[:, 1:] != num_slots)
                )
                assert not bool(dup_real.any())
        assert up_weight.shape[1] % 128 == down_weight.shape[1] % 128 == 0
        assert up_weight.shape[2] * 2 % 256 == 0
        assert down_weight.shape[2] * 2 % 64 == 0
        assert down_weight.shape[2] * 2 == up_weight.shape[1]
        assert x_q.shape[1] == up_weight.shape[2]
        assert x_sf.numel() == x_q.shape[0] * (up_weight.shape[2] // 8)
        assert up_scales.numel() == up_weight.numel() // 8
        assert down_scales.numel() == down_weight.numel() // 8
        assert 0 < out_features <= down_weight.shape[1]
        assert _F32_MIN_NORMAL <= clamp <= _F32_MAX_RECIP_NORMAL


nvfp4_fused_preq_moe = Nvfp4FusedPreQMoe()
