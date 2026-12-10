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
"""Modeling V2 entry for TRTLLM-Gen MXFP4 MoE consuming a bound ``TrtllmGenMxfp4Weights`` bundle."""

from __future__ import annotations

from typing import Optional

import torch

import tensorrt_llm._torch.custom_ops  # noqa: F401 — registers torch.ops.trtllm.*
from tensorrt_llm._torch.moe.core.trtllm_gen.mxfp4 import TrtllmGenMxfp4Weights

from .._op import Arch, Cell, OpWrapper
from ..weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_mxfp4_weights_match_layout,
    build_trtllm_gen_mxfp4_launch_layout,
)
from .mxe4m3_mxe2m1_block_scale_moe_runner import (
    _ROUTING_BIAS_IGNORED,
    ACT_TYPE_SITU,
    ACT_TYPE_SWIGLU,
    Operand,
    mxe4m3_mxe2m1_block_scale_moe_runner,
)


class TrtllmGenMxfp4MoeOp(OpWrapper):
    """Run local MXFP4 experts over MXFP8 activations using a bound ``TrtllmGenMxfp4Weights``.

    The forward path forwards the pre-packed operands directly to
    ``torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner``. ``is_valid`` checks
    contiguity, activation parameters, packed layout geometry, and—when
    ``weights.layout`` is attached—exact ``MoEWeightLayout`` fingerprint parity.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    GPT_OSS = dict(hidden=2880, intermediate=2880, num_experts=128, top_k=4)

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="one token -- the decode row count, where routing places one token across 128 experts",
            spec=dict(
                tokens=1,
                routed_by_kernel=True,
                local_expert_offset=0,
                local_num_experts=128,
                **GPT_OSS,
            ),
        ),
        Cell(
            why="pre-routed with an expert window and an intermediate slice narrower than the padded width",
            spec=dict(
                tokens=64,
                routed_by_kernel=False,
                local_expert_offset=32,
                local_num_experts=32,
                intermediate=576,
                intermediate_pad=768,
                hidden=2880,
                num_experts=128,
                top_k=4,
            ),
        ),
    )

    def __call__(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        weights: TrtllmGenMxfp4Weights,
        num_experts: int,
        local_expert_offset: int,
        top_k: int,
        act_type: int,
        routing_method_type: int,
        routing_logits: Optional[torch.Tensor] = None,
        routing_bias: Optional[torch.Tensor] = None,
        n_group: Optional[int] = None,
        topk_group: Optional[int] = None,
        routed_scaling_factor: Optional[float] = None,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> torch.Tensor:
        """Run the layer. Returns a fresh ``[num_tokens, hidden_size]`` bf16 tensor or ``[0]``."""
        return torch.ops.trtllm.mxe4m3_mxe2m1_block_scale_moe_runner(
            routing_logits,
            routing_bias,
            hidden_states,
            hidden_states_scale,
            weights.fc1_weight,
            weights.fc1_weight_scale,
            weights.fc1_bias,
            weights.fc1_alpha,
            weights.fc1_beta,
            weights.fc1_clamp_limit,
            weights.fc2_weight,
            weights.fc2_weight_scale,
            weights.fc2_bias,
            num_experts,
            top_k,
            n_group,
            topk_group,
            weights.intermediate_size_per_partition,
            weights.hidden_size,
            weights.valid_intermediate_size_per_partition,
            local_expert_offset,
            weights.local_num_experts,
            routed_scaling_factor,
            routing_method_type,
            act_type,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            tune_max_num_tokens=tune_max_num_tokens,
            use_dp=use_dp,
        )

    def reference(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        up: Operand,
        gate: Operand,
        down: Operand,
        alpha: Optional[torch.Tensor] = None,
        beta: Optional[torch.Tensor] = None,
        clamp_limit: Optional[torch.Tensor] = None,
        local_expert_offset: int = 0,
        local_num_experts: Optional[int] = None,
        act_type: int = ACT_TYPE_SWIGLU,
    ) -> torch.Tensor:
        """Compute reference output from unpacked logical weights and routing."""
        return mxe4m3_mxe2m1_block_scale_moe_runner.reference(
            hidden_states,
            topk_ids,
            topk_weights,
            up,
            gate,
            down,
            alpha,
            beta,
            clamp_limit,
            local_expert_offset,
            local_num_experts,
            act_type,
        )

    def is_valid(
        self,
        hidden_states: torch.Tensor,
        hidden_states_scale: torch.Tensor,
        weights: TrtllmGenMxfp4Weights,
        num_experts: int,
        local_expert_offset: int,
        top_k: int,
        act_type: int,
        routing_method_type: int,
        routing_logits: Optional[torch.Tensor] = None,
        routing_bias: Optional[torch.Tensor] = None,
        n_group: Optional[int] = None,
        topk_group: Optional[int] = None,
        routed_scaling_factor: Optional[float] = None,
        topk_weights: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        output: Optional[torch.Tensor] = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> None:
        del num_experts, local_expert_offset, top_k, n_group, topk_group, routed_scaling_factor
        del tune_max_num_tokens, use_dp
        assert isinstance(weights, TrtllmGenMxfp4Weights), (
            f"weights must be TrtllmGenMxfp4Weights, got {type(weights).__name__}"
        )
        expected_layout = build_trtllm_gen_mxfp4_launch_layout(
            weights.hidden_size,
            weights.intermediate_size_per_partition,
            is_gated=True,
            with_fc1_bias=weights.fc1_bias is not None,
            with_fc2_bias=weights.fc2_bias is not None,
        )
        assert_trtllm_gen_mxfp4_weights_match_layout(weights, expected_layout)

        for name, tensor in (
            ("routing_logits", routing_logits),
            ("routing_bias", routing_bias),
            ("hidden_states", hidden_states),
            ("hidden_states_scale", hidden_states_scale),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), (
                    f"{name} must be contiguous; a strided view is read as if dense "
                    "and silently produces wrong results"
                )
        if act_type == ACT_TYPE_SITU:
            assert weights.fc1_alpha is not None and weights.fc1_beta is not None, (
                "SiTU reads both soft caps (fc1_alpha, fc1_beta)"
            )
            assert bool((weights.fc1_alpha > 0).all()) and bool((weights.fc1_beta > 0).all()), (
                "SiTU's soft caps must be positive"
            )
            assert weights.fc1_clamp_limit is None, "SiTU takes no clamp limit"
        if routing_bias is not None:
            assert topk_ids is None, "routing_bias is ignored when pre-routed topk_ids are given"
            assert routing_method_type not in _ROUTING_BIAS_IGNORED, (
                f"routing_bias is silently ignored for routing_method_type={routing_method_type}"
            )


trtllm_gen_mxfp4_moe = TrtllmGenMxfp4MoeOp()
