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
"""Whole-model gate for the deepseek_v41 modeling_v2 target flash_nvfp4__sm_103__dep.

The harness is in ``../_common.py``.
"""

import pytest

from tensorrt_llm.llmapi import MoeConfig
from tensorrt_llm.llmapi.llm_args import MoeLoadBalancerConfig, MoeWarmupPlacementConfig

from .._common import _AttentionDpGenerationGate, skip_not_sm103

# The deployed dep8 generation engine's MoE: MegaMoE (FP8 shared expert fused in, low-precision combine) over 384
# slots under static EPLB, re-placed by the engine's warmup placement. The placement re-plans every 150 steps from
# 4096 routed rows on, so a GSM8K run moves experts several times and the gate also covers the moved layouts.
_DEP8_MEGAMOE = MoeConfig(
    backend="MEGAMOE_CUTEDSL",
    use_low_precision_moe_combine=True,
    megamoe_fuse_shared_expert=True,
    load_balancer=MoeLoadBalancerConfig(
        num_slots=384,
        layer_updates_per_iter=0,
        warmup_placement=MoeWarmupPlacementConfig(
            start_step=0,
            interval_steps=150,
            count_every_steps=4,
            min_rows=4096,
            min_pos=2,
            planner="lpt",
            decay=0.5,
            max_migrations=100000,
            max_moved_fraction=0.1,
            min_gain=0.0,
        ),
    ),
)

_ACCEPTANCE_KEY = "ModelingV2DeepseekV41FlashNvfp4Sm103Dep"
_DEP8 = [pytest.mark.skip_less_mpi_world_size(8), pytest.mark.timeout(7200)]
_DEP32 = [pytest.mark.skip_less_mpi_world_size(32), pytest.mark.timeout(10800)]

# (world size, DSpark draft length, batch, DSpark on, MoE config) of each gate. DSpark is lossless, so a gate
# without it repeats the one with it on accuracy; dep8 keeps one (QA) only to gate the TRTLLM runner too.
_GATES = [
    pytest.param((8, 3, 16, True, _DEP8_MEGAMOE), id="dep8-dspark", marks=_DEP8),
    pytest.param((8, 3, 16, False, None), id="dep8-no_spec", marks=_DEP8),
    pytest.param((32, 5, 25, True, None), id="dep32-dspark", marks=_DEP32),
]


class TestModelingV2DeepseekV41FlashNvfp4Sm103Dep(_AttentionDpGenerationGate):
    """deepseek-v4.1-flash-nvfp4 / sm_103 / dep: TP = EP = world (8 or 32) + attention DP, DSpark, lm_head TP in ADP.

    dep8 runs on two GB300 trays (8 ranks), dep32 on eight (32 ranks; not a CI shape yet, in the multi-node QA
    list). ``dep8-dspark`` is the deployed engine (MegaMoE, static EPLB with warmup placement, DSpark 3/3); the
    speculative row also proves the target's verification path (drafts accepted or rejected, greedy output
    unchanged). ``dep8-no_spec`` gates the TRTLLM runner. Whether the draft reads the right hidden states shows in
    the acceptance length, not the accuracy, so the DSpark gates also read it in the same run. The deployed
    batches are 320 (dep8) and 25 (dep32); the dep8 gates run the small batch the other gates use, the dep32 gate
    its deployed 25.
    """

    @skip_not_sm103
    @pytest.mark.parametrize("gate", _GATES)
    def test_gsm8k(self, mocker, gate):
        self.WORLD, self.DRAFT_LEN, self.BATCH, dspark, moe_config = gate
        self._run(
            mocker,
            dspark,
            moe_config=moe_config,
            draft_moe_backend=moe_config.backend if moe_config else None,
            # dep32's acceptance-length reference is not measured yet (a 32-GPU run); dep8's is
            acceptance_key=f"{_ACCEPTANCE_KEY}::dep8-dspark{self.DRAFT_LEN}"
            if self.WORLD == 8
            else None,
        )

    @skip_not_sm103
    @pytest.mark.parametrize(
        "world,batch",
        [
            pytest.param(8, 16, id="dep8", marks=_DEP8),
            pytest.param(
                8,
                16,
                id="dep8-b300",
                marks=[
                    *_DEP8,
                    pytest.mark.skip_less_device(8),
                    pytest.mark.skip_device_not_contain(["B300 SXM"]),
                ],
            ),
            pytest.param(32, 25, id="dep32", marks=_DEP32),
        ],
    )
    def test_mmmu(self, world, batch):
        self.WORLD, self.BATCH = world, batch
        self._run_mmmu()
