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
"""Tune the routing tile for BF16 grouped GEMMs on Rubin."""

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
from tensorrt_llm._torch.cute_dsl_utils import IS_CUTLASS_DSL_RUBIN_AVAILABLE
from tensorrt_llm._torch.utils import (
    get_last_power_of_2_num_tokens_buckets,
    last_positive_power_of_2,
)

from ..capture import RoutingTileRunner, _runner_tactics_match_tile_size
from ..inputs import CuteDslFusedMoEBF16InputsHelper


class CuteDslFusedMoEBF16Runner(RoutingTileRunner):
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
        workload_identity: tuple | None = None,
        prime_inner_tactics: bool = False,
    ) -> None:
        super().__init__()
        self.forward_impl = forward_impl
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.enable_alltoall = enable_alltoall
        self.output_dtype = output_dtype
        # The identity affects the cache key, not the signature of forward_impl.
        self.workload_identity = workload_identity
        self.prime_inner_tactics = prime_inner_tactics

    def unique_id(self) -> tuple:
        identity = (
            self.num_experts,
            self.top_k,
            self.num_local_experts,
            self.local_expert_offset,
            self.enable_alltoall,
            self.output_dtype,
        )
        if self.workload_identity is not None:
            identity += (self.workload_identity,)
        return identity

    @staticmethod
    def _tile_sizes() -> list[int]:
        return [64, 128, 256]

    def get_tuning_config(self) -> TuningConfig:
        key = self.unique_id()
        if key not in self.__class__.tuning_config_cache:
            helper = CuteDslFusedMoEBF16InputsHelper(
                self.num_experts, self.top_k, self.num_local_experts, self.local_expert_offset
            )
            # BF16 inputs: [x, token_selected_experts, token_final_scales, moe_output]
            self.__class__.tuning_config_cache[key] = TuningConfig(
                dynamic_tensor_specs=(
                    DynamicTensorSpec(
                        0, 0, get_last_power_of_2_num_tokens_buckets, last_positive_power_of_2
                    ),
                ),
                constraint_specs=(
                    ConstraintSpec(1, 0, helper.infer_shape_num_tokens),
                    ConstraintSpec(2, 0, helper.infer_shape_num_tokens),
                    ConstraintSpec(3, 0, helper.infer_shape_num_tokens),
                ),
                inputs_pre_hook=helper.inputs_pre_hook,
                use_cold_l2_cache=True,
            )
        return self.__class__.tuning_config_cache[key]

    def forward(
        self, inputs: list[torch.Tensor], tactic: int | None, do_preparation: bool = False
    ) -> torch.Tensor:
        if do_preparation:
            if self.prime_inner_tactics:
                # Finish nested FC tuning before CUDA graph capture of the outer tile.
                for tile_size in self._tile_sizes():
                    self.forward_impl(
                        *inputs,
                        enable_alltoall=self.enable_alltoall,
                        tile_size=tile_size,
                        overlap_moe_output_memset=False,
                    )
            return inputs[3]

        tile_size = self.tile_size_of(tactic)
        return self.forward_impl(*inputs, enable_alltoall=self.enable_alltoall, tile_size=tile_size)

    @AutoTuner.TacticsCapture.register_runner_tactic_comb_checker
    @staticmethod
    def runner_tactic_comb_checker(comb: list[tuple[TunableRunner, Any]]) -> bool:
        checked_runner_types: tuple[type, ...] = ()
        if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
                Sm107ContiguousGatherGroupedGemmSwigluFusionRunner,
                Sm107ContiguousGroupedGemmFinalizeFusionRunner,
            )

            checked_runner_types = (
                Sm107ContiguousGatherGroupedGemmSwigluFusionRunner,
                Sm107ContiguousGroupedGemmFinalizeFusionRunner,
            )

        return _runner_tactics_match_tile_size(
            comb, CuteDslFusedMoEBF16Runner, checked_runner_types
        )
