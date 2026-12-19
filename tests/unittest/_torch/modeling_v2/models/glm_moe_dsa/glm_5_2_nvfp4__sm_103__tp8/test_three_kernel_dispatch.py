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
"""CPU-only contract tests for the GLM-5.2 sm_103 TP8 three-kernel MoE dispatch and adapter."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch.modeling_v2._router_index import ModelingV2Mode
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tp8 import (
    dispatch,
    three_kernel_routed,
)
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.kernels import (
    three_kernel_routed as family_tkr,
)

pytestmark = pytest.mark.cpu_only

_PTX_HOP = (
    Path(tensorrt_llm.__file__).parent
    / "_torch"
    / "modeling_v2"
    / "models"
    / "glm_moe_dsa"
    / "glm_5_2_nvfp4__sm_103__tp8"
    / "kernels"
    / "three_kernel_hop_route"
    / "ptx_hop.py"
)


def test_three_kernel_env_is_rank_uniform_and_in_shared_env() -> None:
    assert family_tkr.ENV in dispatch.SHARED_ENV
    assert dispatch.shared_env({}) == {}
    assert dispatch.shared_env({family_tkr.ENV: "1"}) == {family_tkr.ENV: "1"}

    off = dispatch.rank_uniform_inputs((), ModelingV2Mode.AUTO, environ={})
    on = dispatch.rank_uniform_inputs((), ModelingV2Mode.AUTO, environ={family_tkr.ENV: "1"})
    assert (family_tkr.ENV, "1") in on
    assert all(k != family_tkr.ENV for k, _ in off)

    with pytest.raises(RuntimeError, match=family_tkr.ENV):
        dispatch.check_rank_uniform(on, world_size=2, allgather=lambda _v, _w: [on, off])


def test_dispatch_resolve_auto_disables_cross_layer_expert_prefetch() -> None:
    plan_default = dispatch.resolve(ModelingV2Mode.AUTO, environ={})
    assert plan_default.enabled("cross_layer_expert_prefetch")

    plan_off = dispatch.resolve(ModelingV2Mode.AUTO, environ={family_tkr.ENV: "0"})
    assert plan_off.enabled("cross_layer_expert_prefetch")

    plan_on = dispatch.resolve(ModelingV2Mode.AUTO, environ={family_tkr.ENV: "1"})
    assert not plan_on.enabled("cross_layer_expert_prefetch")
    assert plan_on.enabled("routed_moe")
    assert plan_on.enabled("routed_moe_into_hop")


def test_adapter_declines_without_attached_weights_or_out_of_domain() -> None:
    hop = SimpleNamespace(
        _routed_enabled=True, routed_mode="fp32", can_run=lambda rows: 1 <= rows <= 8
    )
    moe = SimpleNamespace(
        experts=SimpleNamespace(),
        _routed_into_hop=hop,
        shared_experts=SimpleNamespace(),
    )
    residual = torch.zeros((4, 6144), dtype=torch.bfloat16)
    router_w = torch.zeros((256, 6144), dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=torch.ones(6144, dtype=torch.bfloat16), variance_epsilon=1e-5)

    # Default off: no _three_kernel attached -> returns None without launching anything.
    assert three_kernel_routed.hop_route_head(moe, None, residual, norm, router_w) is None
    assert three_kernel_routed.routed_output_into_hop(moe, residual, hop, None) is None

    # Attached weights, but rows > 8 or non-fp32 hop -> still declines cleanly.
    moe.experts._three_kernel = {"routed": {}, "global_scale": 1.0}
    big = torch.zeros((9, 6144), dtype=torch.bfloat16)
    assert three_kernel_routed.hop_route_head(moe, None, big, norm, router_w) is None

    hop.routed_mode = "identity"
    assert three_kernel_routed.hop_route_head(moe, None, residual, norm, router_w) is None


def test_hop_route_cluster_wait_avoids_acquire_qualified_spin() -> None:
    # MV2-EXCEPTION(unit-test): PTX synchronization contract for peer-completed cluster barriers;
    # current hardware does not reorder payload against complete-tx so runtime tests cannot detect
    # a regression to acquire-qualified spins (mirrors test_modeling_v2_cute_dsl_routed_moe_xc_sync).
    src = _PTX_HOP.read_text()
    assert "try_wait.parity.acquire.cluster" not in src
    assert "mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64" in src
    assert "fence.acquire.sync_restrict::shared::cluster.cluster" in src
