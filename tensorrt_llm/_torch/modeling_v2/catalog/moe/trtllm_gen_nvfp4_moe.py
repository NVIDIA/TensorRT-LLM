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

"""Modeling V2 entry to the regular TRTLLM-Gen NVFP4 MoE launcher."""

from __future__ import annotations

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.catalog.moe.fp4_block_scale_moe_runner import (
    Operand,
    fp4_block_scale_moe_runner,
)
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.trtllm_gen import (
    assert_trtllm_gen_nvfp4_weights_match_layout,
    build_trtllm_gen_nvfp4_launch_layout,
)
from tensorrt_llm._torch.moe.core.trtllm_gen import launcher
from tensorrt_llm._torch.moe.core.trtllm_gen.nvfp4 import (
    TrtllmGenNvfp4Weights,
    validate_trtllm_gen_nvfp4_packed_layout,
)
from tensorrt_llm._torch.utils import ActType_TrtllmGen


class TrtllmGenNvfp4MoeOp(OpWrapper):
    """Run local NVFP4 experts from pre-routed slot IDs and linear activation scales.

    The slot IDs are global and the output covers only the local slot window.
    The certified cells cover R1's SwiGLU geometry and use the regular runner's
    finalized BF16 output. Routing, slot assignment, and reduction of rank-local
    outputs belong to the caller.
    """

    ARCHS = frozenset({Arch.SM_100, Arch.SM_103})

    _R1 = dict(hidden=7168, intermediate=2048, num_experts=256, top_k=8)

    CELLS: tuple[Cell, ...] = (
        Cell(
            why="dep4's own call: the 64-wide expert window at offset 0, R1 geometry",
            spec=dict(tokens=64, local_expert_offset=0, local_num_experts=64, **_R1),
        ),
        Cell(
            why="a window at a non-zero offset -- the ids this rank must answer for move with it",
            spec=dict(tokens=64, local_expert_offset=192, local_num_experts=64, **_R1),
        ),
        Cell(
            why="the single-rank shape: all 256 experts local, and one token, the decode row count",
            spec=dict(tokens=1, local_expert_offset=0, local_num_experts=256, **_R1),
        ),
    )

    def __call__(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        weights: TrtllmGenNvfp4Weights,
        num_global_slots: int,
        local_slot_offset: int,
        top_k: int,
        act_type: int,
        routing_method_type: int,
        topk_slot_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        do_finalize: bool = True,
        output: torch.Tensor | None = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> list[torch.Tensor]:
        return launcher.run_fp4_block_scale_moe(
            None,
            None,
            x_fp4,
            x_sf,
            weights.fc1_weight,
            weights.fc1_weight_scale,
            weights.fc1_bias,
            None,
            None,
            None,
            weights.fc2_weight,
            weights.fc2_weight_scale,
            weights.fc2_bias,
            weights.fc1_scale_c,
            weights.fc1_alpha,
            weights.fc2_alpha,
            num_global_slots,
            top_k,
            None,
            None,
            weights.intermediate_size_per_partition,
            local_slot_offset,
            weights.local_num_experts,
            None,
            routing_method_type,
            do_finalize,
            act_type,
            topk_weights,
            topk_slot_ids,
            output,
            tune_max_num_tokens,
            use_dp,
        )

    def is_valid(
        self,
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        weights: TrtllmGenNvfp4Weights,
        num_global_slots: int,
        local_slot_offset: int,
        top_k: int,
        act_type: int,
        routing_method_type: int,
        topk_slot_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        do_finalize: bool = True,
        output: torch.Tensor | None = None,
        tune_max_num_tokens: int = 8192,
        use_dp: bool = False,
    ) -> None:
        is_gated = act_type not in (ActType_TrtllmGen.Relu2.value, ActType_TrtllmGen.Silu.value)
        validate_trtllm_gen_nvfp4_packed_layout(weights, is_gated=is_gated)
        expected_layout = build_trtllm_gen_nvfp4_launch_layout(
            int(weights.fc1_weight.shape[-1]) * 2,
            weights.intermediate_size_per_partition,
            act_type=act_type,
            with_fc1_bias=weights.fc1_bias is not None,
            with_fc2_bias=weights.fc2_bias is not None,
        )
        assert_trtllm_gen_nvfp4_weights_match_layout(weights, expected_layout)
        for name, tensor in (
            ("x_fp4", x_fp4),
            ("x_sf", x_sf),
            ("topk_slot_ids", topk_slot_ids),
            ("topk_weights", topk_weights),
            ("output", output),
        ):
            if tensor is not None:
                assert tensor.is_contiguous(), f"{name} must be contiguous"

    def reference(
        self,
        hidden_states: torch.Tensor,
        topk_slot_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        up: Operand,
        gate: Operand,
        down: Operand,
        fc2_quant_scale: float,
        local_slot_offset: int = 0,
        local_num_slots: int | None = None,
    ) -> torch.Tensor:
        """Calculate finalized output from dequantized activations and unpacked weights.

        The reference takes the original expert ``(codes, scales)`` pairs for up, gate
        and down so its result is independent of the kernel's weight packing.
        ``fc2_quant_scale`` is the activation quantization multiplier before FC2,
        supplied separately from the final per-slot scales in the kernel's bundle.
        """
        return fp4_block_scale_moe_runner.reference(
            hidden_states,
            topk_slot_ids,
            topk_weights,
            up,
            gate,
            down,
            fc2_quant_scale,
            local_slot_offset,
            local_num_slots,
        )


trtllm_gen_nvfp4_moe = TrtllmGenNvfp4MoeOp()
