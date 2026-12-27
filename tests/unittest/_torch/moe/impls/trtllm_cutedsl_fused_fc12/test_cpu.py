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
"""CuTe DSL MXFP8 fused FC12 scale interleave state during weight reload."""

import pytest
import torch

from tensorrt_llm._torch.moe.fused_moe.quantization import MXFP8CuteDslFusedMoEMethod

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "rebuilt, cleared",
    [
        ({"w3_w1_weight"}, False),
        ({"w3_w1_weight_scale"}, True),
        ({"w3_w1_weight", "w3_w1_weight_scale"}, True),
        ({"w2_weight"}, False),
    ],
    ids=["fc1_weight", "fc1_scale", "both", "fc2_only"],
)
def test_mxfp8_cutedsl_pre_reload_resets_interleave_state_of_rebuilt_fc1(
    rebuilt: set, cleared: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recreated FC1 scale parameter holds no slot in the CuTe DSL
    interleaved layout, so ``pre_reload_weights`` must forget its interleave
    state, and only then: a scale parameter left in place keeps its slots'
    layout for a partial refit to build on. The FC1 weight has no such state;
    it is written in the kernel layout at load time."""
    monkeypatch.setattr(
        MXFP8CuteDslFusedMoEMethod.__mro__[1], "pre_reload_weights", lambda self, module: None
    )
    module = torch.nn.Module()
    module.rebuild_tensor_metadata = {name: None for name in rebuilt}
    module._cute_dsl_mxfp8_w3_w1_scale_interleaved = {0, 1, 2}

    MXFP8CuteDslFusedMoEMethod.__new__(MXFP8CuteDslFusedMoEMethod).pre_reload_weights(module)

    slots = module._cute_dsl_mxfp8_w3_w1_scale_interleaved
    assert slots == (set() if cleared else {0, 1, 2}), slots
