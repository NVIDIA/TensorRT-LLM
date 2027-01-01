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
"""CPU-only unit tests for Mistral Large 4 KV-weighted context chunk budget arming."""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.modeling_v2.models.mistral_large4.runtime_hooks import (
    build_dep_runtime_hooks,
    build_tep_runtime_hooks,
    build_tp_runtime_hooks,
)
from tensorrt_llm._torch.pyexecutor.runtime_hooks import QuadraticKvCostBudget, RuntimeHooks

pytestmark = pytest.mark.cpu_only

KVB850_C_CLAMP = 95114.5
KVB850_CREF = 82100.0


def test_runtime_hooks_arming_matrix():
    expected_policy = QuadraticKvCostBudget(
        c_clamp_tokens=KVB850_C_CLAMP,
        kv_ref_tokens=KVB850_CREF,
    )
    assert RuntimeHooks().context_chunk_cost_policy is None
    assert RuntimeHooks().prompts_to_owners is False

    def _m(tp_size, adp=True):
        return SimpleNamespace(local_rank=0, enable_attention_dp=adp, tp_size=tp_size)

    dep8_eager = build_dep_runtime_hooks(mapping=_m(8), use_cuda_graph=False, perf_hooks=True)
    assert dep8_eager.context_chunk_cost_policy == expected_policy
    assert dep8_eager.prompts_to_owners is True

    dep16_eager = build_dep_runtime_hooks(mapping=_m(16), use_cuda_graph=False, perf_hooks=True)
    assert dep16_eager.context_chunk_cost_policy == expected_policy
    assert dep16_eager.prompts_to_owners is True

    dep8_graph = build_dep_runtime_hooks(mapping=_m(8), use_cuda_graph=True, perf_hooks=True)
    assert dep8_graph.context_chunk_cost_policy is None
    assert dep8_graph.prompts_to_owners is False

    dep16_graph = build_dep_runtime_hooks(mapping=_m(16), use_cuda_graph=True, perf_hooks=True)
    assert dep16_graph.context_chunk_cost_policy is None
    assert dep16_graph.prompts_to_owners is False

    dep4_eager = build_dep_runtime_hooks(mapping=_m(4), use_cuda_graph=False, perf_hooks=True)
    assert dep4_eager.context_chunk_cost_policy is None
    assert dep4_eager.prompts_to_owners is True

    dep8_no_adp = build_dep_runtime_hooks(
        mapping=_m(8, adp=False),
        use_cuda_graph=False,
        enable_attention_dp=False,
        perf_hooks=True,
    )
    assert dep8_no_adp.context_chunk_cost_policy is None
    assert dep8_no_adp.prompts_to_owners is False

    assert (
        build_dep_runtime_hooks(
            mapping=_m(None), use_cuda_graph=False, perf_hooks=True
        ).context_chunk_cost_policy
        is None
    )

    tp_hooks = build_tp_runtime_hooks(
        mapping=_m(8, adp=False), use_cuda_graph=False, perf_hooks=True
    )
    assert tp_hooks.context_chunk_cost_policy is None
    assert tp_hooks.prompts_to_owners is False

    tep_hooks = build_tep_runtime_hooks(
        mapping=_m(8, adp=False), use_cuda_graph=False, perf_hooks=True
    )
    assert tep_hooks.context_chunk_cost_policy is None
    assert tep_hooks.prompts_to_owners is False
