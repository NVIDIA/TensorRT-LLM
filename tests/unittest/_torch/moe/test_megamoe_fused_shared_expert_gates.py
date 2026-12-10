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
"""CPU contracts of when the MegaMoE CuteDSL backend fuses the shared expert.

The backend is the real class built on CPU, so these tests claim no kernel behavior:
they check which layers keep the shared expert separate (``moe_config.megamoe_fuse_shared_expert``
ignored, with a warning) on SM100/SM103 and SM107.
"""

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from _torch.moe.moe_test_utils import MoeBackendType

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.moe.fused_moe import RenormalizeMoeRoutingMethod
from tensorrt_llm._torch.moe.fused_moe.mega_moe import MegaMoECuteDsl
from tensorrt_llm._torch.moe.fused_moe.mega_moe import mega_moe_cute_dsl as backend_module
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_ENV = "MEGAMOE_COMBINE_FORMAT"
_MXFP8 = "32e4m3xe8m0"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """SM107 unless a test sets ``env.sm``."""
    for name in (_ENV, "MEGAMOE_UGPU_LAYOUT", "MEGAMOE_TACTIC_AUTOTUNE"):
        monkeypatch.delenv(name, raising=False)
    state = SimpleNamespace(sm=107)
    monkeypatch.setattr(backend_module, "get_sm_version", lambda: state.sm)
    return state


def _backend() -> MegaMoECuteDsl:
    model_config = ModelConfig(
        mapping=Mapping(world_size=1, rank=0, tp_size=1, moe_tp_size=1, moe_ep_size=1),
        moe_backend=MoeBackendType.MEGAMOE_CUTEDSL.value,
        skip_create_weights_in_init=True,
    )
    return MegaMoECuteDsl(
        routing_method=RenormalizeMoeRoutingMethod(top_k=2),
        num_experts=8,
        hidden_size=512,
        intermediate_size=512,
        dtype=torch.bfloat16,
        model_config=model_config,
        init_load_balancer=False,
    )


@pytest.mark.parametrize(
    "sm,env_format,declined",
    [(100, None, False), (100, _MXFP8, True), (107, None, False), (107, _MXFP8, True)],
)
def test_fused_shared_expert_needs_the_bf16_combine(
    env, monkeypatch, sm, env_format, declined
) -> None:
    # A quantized combine cannot add the shared term, on either architecture.
    env.sm = sm
    if env_format is not None:
        monkeypatch.setenv(_ENV, env_format)
    monkeypatch.setattr(MegaMoECuteDsl, "fused_shared_expert_count", classmethod(lambda cls, c: 1))
    warning_once = Mock()
    monkeypatch.setattr(backend_module.logger, "warning_once", warning_once)
    backend = _backend()
    assert backend.num_fused_shared_expert == (0 if declined else 1)
    warned = any("needs the bf16 combine" in call.args[0] for call in warning_once.call_args_list)
    assert warned is declined


@pytest.mark.parametrize(
    "shared_clamp,layout,replica_plan,fusable",
    [
        (10.0, "none", False, True),
        (7.0, "none", False, False),
        (10.0, "n_split", False, False),
        (10.0, "none", True, False),
    ],
)
def test_sm107_fuses_only_what_its_kernels_run(
    env, monkeypatch, shared_clamp, layout, replica_plan, fusable
) -> None:
    # The SM107 shared expert reuses the routed clamp and runs neither beside the helper experts
    # of per-layer dynamic EPLB nor on localized weights: those keep the separate shared MLP.
    weights = {"gate_up_clamp": shared_clamp, "intermediate_size": 512}
    monkeypatch.setattr(backend_module, "build_shared_expert_weights", lambda mlp, hidden: weights)
    backend = _backend()
    backend.act_clamp = 10.0
    backend._ugpu_weight_layout = layout
    backend.layer_load_balancer = SimpleNamespace(produces_replica_plan=replica_plan)
    assert (backend._fusable_shared_weights(object()) is weights) is fusable
    env.sm = 100
    # SM100/SM103 keep their own join: none of these refuse it there.
    assert backend._fusable_shared_weights(object()) is weights


@pytest.mark.parametrize(
    "sm,layout,count", [(107, None, 1), (107, "n_split", 0), (100, "n_split", 1), (90, None, 0)]
)
def test_fused_shared_expert_count_on_sm107(env, monkeypatch, sm, layout, count) -> None:
    # SM107 fuses the upstream MXFP8 shared expert, except with localized weights.
    env.sm = sm
    if layout is not None:
        monkeypatch.setenv("MEGAMOE_UGPU_LAYOUT", layout)
    model_config = SimpleNamespace(
        megamoe_fuse_shared_expert=True,
        pretrained_config=SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"], n_shared_experts=1
        ),
        mapping=SimpleNamespace(enable_attention_dp=True, moe_tp_size=1),
    )
    assert MegaMoECuteDsl.fused_shared_expert_count(model_config) == count


def test_shared_output_is_reused_only_while_owned():
    device = torch.device("cpu")
    buffer = backend_module.shared_output_buffer(128, 512, device)
    other_layer = backend_module.shared_output_buffer(128, 512, device)
    assert other_layer is buffer
    ref = weakref.ref(buffer)
    del buffer, other_layer
    assert ref() is None
