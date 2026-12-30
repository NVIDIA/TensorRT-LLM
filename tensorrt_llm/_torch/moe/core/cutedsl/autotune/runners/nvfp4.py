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
"""Tune routing tiles for NVFP4 and NVFP4_PLUS grouped GEMMs and NVFP4 fused FC12."""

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
from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import GroupedGemmInputsHelper
from tensorrt_llm._torch.cute_dsl_utils import (
    IS_CUTLASS_DSL_AVAILABLE,
    IS_CUTLASS_DSL_RUBIN_AVAILABLE,
)
from tensorrt_llm._torch.utils import (
    get_last_power_of_2_num_tokens_buckets,
    last_positive_power_of_2,
)
from tensorrt_llm._utils import get_sm_version

from ...experts.fused_fc12.nvfp4 import FC12_TILE_SIZES
from ..capture import RoutingTileRunner, _runner_tactics_match_tile_size
from ..inputs import CuteDslFusedMoENvfp4InputsHelper

# cute_dsl_custom_ops defines these runners only when IS_CUTLASS_DSL_AVAILABLE;
# without the DSL nothing is tuned, so the tuple stays empty.
_TILE_SIZE_CHECKED_RUNNERS: tuple[type, ...] = ()
if IS_CUTLASS_DSL_AVAILABLE:
    from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
        Sm100BlockScaledContiguousGroupedGemmRunner,
        Sm100BlockScaledContiguousGroupedGemmSwigluFusionRunner,
    )

    _TILE_SIZE_CHECKED_RUNNERS = (
        Sm100BlockScaledContiguousGroupedGemmRunner,
        Sm100BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
        Sm100BlockScaledContiguousGroupedGemmSwigluFusionRunner,
        Sm100BlockScaledContiguousGatherGroupedGemmActFusionRunner,
    )


class CuteDslFusedMoENvfp4Runner(RoutingTileRunner):
    tuning_config_cache = dict()

    def __init__(
        self,
        forward_impl: Callable,
        num_experts: int,
        top_k: int,
        num_local_experts: int,
        local_expert_offset: int,
        enable_finalize_fusion: bool = True,
        enable_alltoall: bool = False,
        output_dtype: torch.dtype = torch.bfloat16,
        scaling_vector_size: int = 16,
        use_direct_expert_metadata: bool = False,
        use_locality_domain: bool = False,
        workload_identity: tuple | None = None,
        prime_inner_tactics: bool = False,
        spread_tuning_tokens: bool = False,
    ) -> None:
        super().__init__()
        self.forward_impl = forward_impl
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local_experts = num_local_experts
        self.local_expert_offset = local_expert_offset
        self.enable_finalize_fusion = enable_finalize_fusion
        self.enable_alltoall = enable_alltoall
        self.use_direct_expert_metadata = use_direct_expert_metadata
        self.use_locality_domain = use_locality_domain

        assert output_dtype == torch.bfloat16
        self.output_dtype = output_dtype
        self.scaling_vector_size = scaling_vector_size
        # Extra terms that distinguish two otherwise identically-shaped
        # workloads (locality-domain topology, activation type, ...). Cache key
        # only -- it must not imply anything about ``forward_impl``'s signature.
        self.workload_identity = workload_identity
        # Locality domain only: ``forward_impl`` nests its own AutoTuner calls
        # and accepts ``overlap_moe_output_memset``. Single-op backends must
        # leave this off.
        self.prime_inner_tactics = prime_inner_tactics
        # Tuning profiles spread the expert loads (CuteDslFusedMoENvfp4InputsHelper).
        self.spread_tuning_tokens = spread_tuning_tokens

    def unique_id(self) -> tuple:
        identity = (
            self.num_experts,
            self.top_k,
            self.num_local_experts,
            self.local_expert_offset,
            self.enable_finalize_fusion,
            self.enable_alltoall,
            self.output_dtype,
            self.scaling_vector_size,
        )
        if self.workload_identity is not None:
            identity += (self.workload_identity,)
        if self.use_direct_expert_metadata:
            identity += ("direct_expert_metadata",)
        return identity

    @staticmethod
    def _tile_sizes() -> list[int]:
        # tile_size=512 is only supported on Rubin (SM107).
        if get_sm_version() == 107:
            return [128, 256, 512]
        return [128, 256]

    def get_tuning_config(self) -> TuningConfig:
        key = (self.unique_id(), self.spread_tuning_tokens)
        if key not in self.__class__.tuning_config_cache:
            if self.use_direct_expert_metadata:
                # One tuning profile is shared by the 128- and 256-row
                # tactics. Use the minimum tile size so its capacity buckets
                # cover the union needed by both tactics; each kernel still
                # rounds capacity to its selected tile size.
                helper = GroupedGemmInputsHelper(
                    self.num_experts,
                    self.top_k,
                    self.num_local_experts,
                    self.local_expert_offset,
                    128,
                )
                tuning_config = TuningConfig(
                    dynamic_tensor_specs=(
                        DynamicTensorSpec(
                            0,
                            0,
                            helper.gen_expert_capacity_tuning_buckets,
                            helper.map_to_expert_capacity_tuning_bucket,
                        ),
                    ),
                    constraint_specs=(
                        ConstraintSpec(1, 0, helper.infer_shape_input0_rows),
                        ConstraintSpec(2, 0, helper.infer_shape_input0_rows),
                        ConstraintSpec(3, 0, helper.infer_shape_input0_rows),
                        ConstraintSpec(4, 0, helper.infer_shape_input0_rows),
                    ),
                    use_cold_l2_cache=True,
                )
            else:
                helper = CuteDslFusedMoENvfp4InputsHelper(
                    self.num_experts,
                    self.top_k,
                    self.num_local_experts,
                    self.local_expert_offset,
                    spread_num_tokens=self.spread_tuning_tokens,
                )
                tuning_config = TuningConfig(
                    dynamic_tensor_specs=(
                        DynamicTensorSpec(
                            0, 0, get_last_power_of_2_num_tokens_buckets, last_positive_power_of_2
                        ),
                    ),
                    constraint_specs=(
                        ConstraintSpec(1, 0, helper.infer_shape_num_tokens),
                        ConstraintSpec(2, 0, helper.infer_shape_num_tokens),
                        ConstraintSpec(3, 0, helper.infer_shape_num_tokens),
                        ConstraintSpec(4, 0, helper.infer_shape_num_tokens),
                    ),
                    inputs_pre_hook=helper.inputs_pre_hook,
                    use_cold_l2_cache=True,
                )
            self.__class__.tuning_config_cache[key] = tuning_config
        return self.__class__.tuning_config_cache[key]

    def forward(
        self, inputs: list[torch.Tensor], tactic: int | None, do_preparation: bool = False
    ) -> torch.Tensor:
        if do_preparation:
            if self.prime_inner_tactics:
                # Inner FC tuning cannot run from inside the CUDA graph used to
                # profile an outer tile. Prime every tile's FC1/FC2 cache for
                # this optimization profile before outer profiling starts.
                for tile_size in self._tile_sizes():
                    self.forward_impl(
                        *inputs,
                        enable_alltoall=self.enable_alltoall,
                        tile_size=tile_size,
                        overlap_moe_output_memset=False,
                    )
            return inputs[4]

        tile_size = self.tile_size_of(tactic)
        if not self.use_direct_expert_metadata:
            return self.forward_impl(
                *inputs, enable_alltoall=self.enable_alltoall, tile_size=tile_size
            )

        recv_expert_count = inputs[-1]
        forward_inputs = inputs[:-1]
        num_rows = forward_inputs[0].size(0)
        if num_rows % self.num_local_experts != 0:
            raise ValueError(
                "Expert-major input rows must be divisible by the number of local experts"
            )
        deep_ep_expert_capacity = num_rows // self.num_local_experts
        # The locality-domain impl does not take the count-native arguments.
        count_native_kwargs = (
            {}
            if self.use_locality_domain
            else dict(
                recv_expert_count=recv_expert_count,
                deep_ep_expert_capacity=deep_ep_expert_capacity,
                use_count_native_expert_metadata=True,
            )
        )
        return self.forward_impl(
            *forward_inputs,
            enable_alltoall=self.enable_alltoall,
            tile_size=tile_size,
            **count_native_kwargs,
        )

    @AutoTuner.TacticsCapture.register_runner_tactic_comb_checker
    @staticmethod
    def runner_tactic_comb_checker(comb: list[tuple[TunableRunner, Any]]) -> bool:
        checked_runner_types = list(_TILE_SIZE_CHECKED_RUNNERS)
        if IS_CUTLASS_DSL_RUBIN_AVAILABLE:
            from tensorrt_llm._torch.custom_ops.cute_dsl_custom_ops import (
                Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner,
                Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
                Sm107BlockScaledContiguousGroupedGemmFusedFc12Runner,
            )

            checked_runner_types.extend(
                [
                    Sm107BlockScaledContiguousGatherGroupedGemmActFusionRunner,
                    Sm107BlockScaledContiguousGroupedGemmFinalizeFusionRunner,
                    # The fused FC12 runner also requires mma_tiler_m == tile_size;
                    # without it the Cartesian replay pairs inner tactics captured
                    # under one routing tile with a different outer tile.
                    Sm107BlockScaledContiguousGroupedGemmFusedFc12Runner,
                ]
            )

        return _runner_tactics_match_tile_size(
            comb,
            CuteDslFusedMoENvfp4Runner,
            tuple(checked_runner_types),
        )


class CuteDslFc12FusedMoENvfp4Runner(CuteDslFusedMoENvfp4Runner):
    """FC12 supports one or two CTAs per tile, not the 512-row grouped GEMM tile."""

    @staticmethod
    def _tile_sizes() -> list[int]:
        return list(FC12_TILE_SIZES)
