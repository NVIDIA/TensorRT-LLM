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
"""Tune the routing tile for fused MXFP8 FC12 on Rubin and Blackwell."""

from collections.abc import Callable
from typing import Any

import torch

from tensorrt_llm._torch.autotuner import (
    AutoTuner,
    ConstraintSpec,
    DynamicTensorSpec,
    TunableRunner,
    TuningConfig,
)
from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE,
    IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE,
)
from tensorrt_llm._torch.utils import (
    get_last_power_of_2_num_tokens_buckets,
    last_positive_power_of_2,
)

from ..capture import RoutingTileRunner, _runner_tactics_match_tile_size
from ..inputs import CuteDslFusedMoENvfp4InputsHelper


class CuteDslFusedMoEMxfp8Runner(RoutingTileRunner):
    """The fused kernel uses one CTA for 128 rows and two CTAs for 256 rows.

    The routing tile must match the MMA tile M. The same rule applies when
    the planner splits the inner channels across two locality domains.
    """

    tuning_config_cache = dict()

    def __init__(
        self,
        forward_impl: Callable,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int,
        enable_alltoall: bool = False,
        output_dtype: torch.dtype = torch.bfloat16,
        tune_max_num_tokens: int | None = None,
        workload_identity: tuple | None = None,
    ) -> None:
        super().__init__()
        self.forward_impl = forward_impl
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.enable_alltoall = enable_alltoall
        assert output_dtype == torch.bfloat16
        self.output_dtype = output_dtype
        self.tune_max_num_tokens = tune_max_num_tokens
        self.workload_identity = workload_identity

    def unique_id(self) -> tuple:
        return (
            self.num_experts,
            self.top_k,
            self.num_local_experts,
            self.local_expert_offset,
            self.enable_alltoall,
            self.output_dtype,
            self.tune_max_num_tokens,
            self.workload_identity,
        )

    @staticmethod
    def _tile_sizes() -> list[int]:
        return [128, 256]

    def get_tuning_config(self) -> TuningConfig:
        key = self.unique_id()
        if key not in self.__class__.tuning_config_cache:
            # The helper only regenerates token_selected_experts.
            helper = CuteDslFusedMoENvfp4InputsHelper(
                self.num_experts, self.top_k, self.num_local_experts, self.local_expert_offset
            )
            # MXFP8 inputs: [x, token_selected_experts, token_final_scales, x_sf, moe_output]
            # Use the module's token cap so a small warmup still profiles larger buckets.
            self.__class__.tuning_config_cache[key] = TuningConfig(
                dynamic_tensor_specs=(
                    DynamicTensorSpec(
                        0, 0, get_last_power_of_2_num_tokens_buckets, last_positive_power_of_2
                    ),
                ),
                tune_max_num_tokens=self.tune_max_num_tokens,
                constraint_specs=(
                    ConstraintSpec(1, 0, helper.infer_shape_num_tokens),
                    ConstraintSpec(2, 0, helper.infer_shape_num_tokens),
                    ConstraintSpec(3, 0, helper.infer_shape_num_tokens),
                    ConstraintSpec(4, 0, helper.infer_shape_num_tokens),
                ),
                inputs_pre_hook=helper.inputs_pre_hook,
                use_cold_l2_cache=True,
            )
        return self.__class__.tuning_config_cache[key]

    def forward(
        self, inputs: list[torch.Tensor], tactic: int | None, do_preparation: bool = False
    ) -> torch.Tensor:
        if do_preparation:
            # Tune the fused kernel before CUDA graph capture of the outer tile.
            for tile_size in self._tile_sizes():
                self.forward_impl(
                    *inputs, enable_alltoall=self.enable_alltoall, tile_size=tile_size
                )
            return inputs[4]

        tile_size = self.tile_size_of(tactic)
        return self.forward_impl(*inputs, enable_alltoall=self.enable_alltoall, tile_size=tile_size)

    @AutoTuner.TacticsCapture.register_runner_tactic_comb_checker
    @staticmethod
    def runner_tactic_comb_checker(comb: list[tuple[TunableRunner, Any]]) -> bool:
        checked_runner_types: list[type] = []
        if IS_CUTLASS_DSL_MXFP8_FUSED_FC12_RUBIN_AVAILABLE:
            from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
                Sm107Mxfp8FusedFc12MoeRunner,
            )

            checked_runner_types.append(Sm107Mxfp8FusedFc12MoeRunner)
        if IS_CUTLASS_DSL_MXFP8_FUSED_FC12_BLACKWELL_AVAILABLE:
            from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
                Sm100Mxfp8FusedFc12MoeRunner,
            )

            checked_runner_types.append(Sm100Mxfp8FusedFc12MoeRunner)

        return _runner_tactics_match_tile_size(
            comb, CuteDslFusedMoEMxfp8Runner, tuple(checked_runner_types)
        )
