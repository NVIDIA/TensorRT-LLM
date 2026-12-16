# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage inputs and launch one CuTe DSL NVFP4 MegaMoE bucket across the EP group."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper, true_fp32_matmul
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.mega_moe import (
    assert_megamoe_nvfp4_weights_match_layout,
    build_megamoe_cutedsl_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.mega_moe.cutedsl import (
    MegaMoECuteDslWeightView,
    MegaMoeFusedStage,
    MegaMoeLaunchBucket,
    run_cutedsl_megamoe_nvfp4,
)


class MegaMoECuteDslNvfp4Op(OpWrapper):
    """All ranks enter the same collective bucket, even idle ones.

    Supply BF16 rows with ``input_scale`` or packed rows with ``x_sf``.
    For pre-routed inputs, ``topk_idx`` and ``topk_weights`` contain [N, K] picks.
    With BF16 ``fused_stage``, they are [capacity, K] destinations instead.
    The producer must leave every unused route masked before the collective starts.
    ``apply_topk_in_fc1`` weights the activation before FC2 quantization;
    otherwise the reduction weights the FC2 results. The returned BF16 view
    is [N, H], or [N, K, H] already weighted when ``defer_topk_reduce`` is set.
    Consume it before another launch reuses the symmetric workspace.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103, Arch.SM_107})
    CELLS = (
        Cell(why="a partial bucket with an idle EP rank", spec=dict(counts=(37, 0, 9, 25))),
        Cell(why="the full generic bucket", spec=dict(counts=(256, 256, 256, 256))),
    )

    def __call__(
        self,
        *,
        bucket: MegaMoeLaunchBucket,
        x: torch.Tensor,
        x_sf: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        weight_view: MegaMoECuteDslWeightView,
        num_tokens: int,
        apply_topk_in_fc1: bool,
        input_scale: torch.Tensor | None = None,
        fused_stage: MegaMoeFusedStage | None = None,
        defer_topk_reduce: bool = False,
        live_row_word: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return run_cutedsl_megamoe_nvfp4(
            bucket=bucket,
            x=x,
            x_sf=x_sf,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            weight_view=weight_view,
            num_tokens=num_tokens,
            apply_topk_in_fc1=apply_topk_in_fc1,
            input_scale=input_scale,
            fused_stage=fused_stage,
            defer_topk_reduce=defer_topk_reduce,
            live_row_word=live_row_word,
        )

    def is_valid(
        self,
        *,
        bucket: MegaMoeLaunchBucket,
        x: torch.Tensor,
        x_sf: torch.Tensor | None,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        weight_view: MegaMoECuteDslWeightView,
        num_tokens: int,
        apply_topk_in_fc1: bool,
        input_scale: torch.Tensor | None = None,
        fused_stage: MegaMoeFusedStage | None = None,
        defer_topk_reduce: bool = False,
        live_row_word: torch.Tensor | None = None,
    ) -> None:
        kernel, bufs = bucket.kernel, bucket.bufs
        p = kernel.problem
        layout = build_megamoe_cutedsl_nvfp4_launch_layout(
            p.hidden, p.intermediate, p.local_experts, ugpu_weight_layout=p.ugpu_weight_layout
        )
        assert_megamoe_nvfp4_weights_match_layout(weight_view, layout)
        assert len(bufs.peer_offsets) == p.world_size and bufs.peer_offsets[p.local_rank] == 0
        assert bufs.combine_output.shape == (kernel.capacity, 1, p.hidden)
        assert bufs.shared_workspace.numel() >= kernel.properties.shared_workspace_bytes
        route_rows = kernel.capacity if fused_stage is not None else num_tokens
        assert topk_idx.shape == topk_weights.shape == (route_rows, p.top_k)
        assert topk_idx.dtype in (torch.int32, torch.int64) and topk_weights.dtype == torch.float32
        assert x.device == topk_idx.device == topk_weights.device == weight_view.fc1_weight.device
        assert x.device == bufs.activation.device == bufs.shared_workspace.device
        if x_sf is None:
            assert x.shape == (num_tokens, p.hidden) and x.dtype == torch.bfloat16
            assert input_scale is not None and input_scale.numel() == 1
            assert input_scale.device == x.device and input_scale.dtype == torch.float32
        if fused_stage is not None:
            assert x_sf is None and x.is_contiguous()
            assert topk_idx.dtype == bufs.topk_idx_local.dtype
            packed, sf = bufs.activation, bufs.activation_sf
            for dst in (packed, sf, topk_idx, topk_weights):
                assert dst.is_contiguous(), "Fused MegaMoE staging requires contiguous destinations"
                assert dst.data_ptr() % 16 == 0, "MegaMoE launch inputs require 16-byte alignment"
        else:
            packed, sf = x, x_sf
        if sf is not None:
            assert packed.shape == (route_rows, p.hidden // 2)
            assert sf.shape == (route_rows, ((p.hidden + 63) // 64) * 4)
            assert packed.dtype in (torch.uint8, torch.float4_e2m1fn_x2)
            assert sf.dtype in (torch.uint8, torch.float8_e4m3fn) and sf.device == x.device
        if live_row_word is not None:
            assert kernel.properties.masks_invalid_routes
            assert live_row_word.device == x.device and live_row_word.dtype == torch.int32
            assert live_row_word.numel() == 1

    def reference(
        self,
        x,
        slot_ids,
        routing_weights,
        expert,
        *,
        situ=None,
        clamp=None,
        gate_sigmoid_scale=1.0,
        linear_offset=0.0,
        apply_topk_in_fc1=False,
        deferred=False,
    ):
        """FP32 reference from dequantized inputs and original experts in physical slot order.

        expert(slot) supplies dequantized gate/up/down matrices and that expert's
        FC2 input quantization multiplier. Deferred reduction retains one weighted
        FC2 result per pick. Negative slots are padding.
        """
        from .fp4_block_scale_moe_runner import quantize_nvfp4

        out = x.new_zeros((*slot_ids.shape, x.shape[-1]), dtype=torch.float32)
        with true_fp32_matmul():
            for slot in slot_ids.unique().tolist():
                if slot < 0:
                    continue
                rows, picks = torch.where(slot_ids == slot)
                w_gate, w_up, w_down, fc2_scale = expert(slot)
                gate = x[rows].float() @ w_gate.float().T
                up = x[rows].float() @ w_up.float().T
                if situ is not None:
                    gate_beta, up_beta = situ
                    act = gate_beta * torch.tanh(gate / gate_beta) * torch.sigmoid(gate)
                    act = act * (up if up_beta is None else up_beta * torch.tanh(up / up_beta))
                else:
                    if clamp is not None:
                        gate = gate.clamp(max=clamp)
                        up = up.clamp(-clamp, clamp)
                    act = gate * torch.sigmoid(gate * gate_sigmoid_scale) * (up + linear_offset)
                scores = routing_weights[rows, picks, None]
                if apply_topk_in_fc1:
                    act = act * scores
                y = (quantize_nvfp4(act, fc2_scale) / fc2_scale) @ w_down.float().T
                out[rows, picks] = y if apply_topk_in_fc1 else y * scores
        return out if deferred else out.sum(dim=1)


megamoe_cutedsl_nvfp4 = MegaMoECuteDslNvfp4Op()
