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

"""Kimi K3's fused NVFP4 FC12 with optional prezeroed counters and die-local scheduling."""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

import torch

from tensorrt_llm._torch.modeling_v2.catalog._op import Arch, Cell, OpWrapper
from tensorrt_llm._torch.modeling_v2.weight_layout.moe.cutedsl import CUTEDSL_FUSED_FC12_NVFP4_ID
from tensorrt_llm._torch.moe.core.cutedsl.experts.fused_fc12.nvfp4 import (
    FC12_MMA_TILE_K,
    FC12_TILE_SIZES,
    fused_fc12_nvfp4_experts,
)
from tensorrt_llm._torch.moe.core.cutedsl.routing import MoeSortOutputs
from tensorrt_llm._torch.moe.core.cutedsl.weights import NvFp4WeightView

from .cute_dsl_nvfp4_experts import situ_experts_reference, validate_situ_expert_inputs


class K3Fc12Experts(OpWrapper):
    ARCHS = frozenset({Arch.SM_107})
    CELLS = (
        Cell(why="one decode row, prezeroed output and counters", spec=dict(tokens=1)),
        Cell(why="24 rows, prezeroed output and counters", spec=dict(tokens=24)),
        Cell(why="64 rows with the generation SM reserve", spec=dict(tokens=64)),
        Cell(
            why="helix8 EP8, last expert window, eight speculative decode rows",
            spec=dict(
                tokens=8, hidden=3584, intermediate=3072, experts=896, top_k=16, ep=8, tile=128
            ),
        ),
        Cell(
            why="helix8 TP2 x EP4, one intermediate shard, 256-row routing tile",
            spec=dict(
                tokens=8, hidden=3584, intermediate=1536, experts=896, top_k=16, ep=4, tile=256
            ),
        ),
    )

    def is_valid(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: NvFp4WeightView,
        fc2_input_scale: torch.Tensor,
        sort_outputs: MoeSortOutputs,
        token_final_scales: torch.Tensor,
        output: torch.Tensor,
        *,
        num_experts: int,
        tile_size: int,
        zeroed_counters: torch.Tensor | None = None,
        **launch_options: object,
    ) -> None:
        """Validate the K=256 MMA tiles and optional prezeroed int32 scratch."""
        assert tile_size in FC12_TILE_SIZES
        assert output.shape[1] % FC12_MMA_TILE_K == 0, (
            f"FC12 FC1 K must be divisible by {FC12_MMA_TILE_K}"
        )
        assert weights.w3_w1_weight.shape[1] % (2 * FC12_MMA_TILE_K) == 0, (
            f"FC12 FC2 K must be divisible by {FC12_MMA_TILE_K}"
        )
        validate_situ_expert_inputs(
            x,
            x_sf,
            weights,
            fc2_input_scale,
            sort_outputs,
            token_final_scales,
            output,
            num_experts=num_experts,
            tile_size=tile_size,
            use_rubin=True,
            impl_id=CUTEDSL_FUSED_FC12_NVFP4_ID,
        )
        if zeroed_counters is not None:
            # The runner allocates its own counters if this buffer is too short.
            assert zeroed_counters.device == output.device
            assert zeroed_counters.dtype == torch.int32
            assert zeroed_counters.ndim == 1 and zeroed_counters.is_contiguous()

    def reference(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        scales: torch.Tensor,
        gate_up_down: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        fc2_input_scale: float,
        situ_beta: float,
        situ_linear_beta: float,
        slot_start: int = 0,
    ) -> torch.Tensor:
        return situ_experts_reference(
            x, ids, scales, gate_up_down, fc2_input_scale, situ_beta, situ_linear_beta, slot_start
        )

    def __call__(
        self,
        x: torch.Tensor,
        x_sf: torch.Tensor,
        weights: NvFp4WeightView,
        fc2_input_scale: torch.Tensor,
        sort_outputs: MoeSortOutputs,
        token_final_scales: torch.Tensor,
        output: torch.Tensor,
        *,
        num_experts: int,
        tile_size: int,
        ep_size: int,
        situ_beta: float,
        situ_linear_beta: float,
        reserved_sms: int,
        die_sched_min_tokens: int | None,
        zeroed_counters: torch.Tensor | None,
    ) -> torch.Tensor:
        from ...kernels.k3r_moe.fc12_runner import run_fc12

        return fused_fc12_nvfp4_experts(
            x,
            x_sf,
            weights,
            fc2_input_scale,
            sort_outputs,
            token_final_scales,
            output,
            num_experts=num_experts,
            top_k=token_final_scales.shape[1],
            tile_size=tile_size,
            ep_size=ep_size,
            launch=partial(
                run_fc12,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                reserved_sms=reserved_sms,
                die_sched_min_tokens=die_sched_min_tokens,
                zeroed_counters=zeroed_counters,
            ),
        )


k3_fc12_experts = K3Fc12Experts()
