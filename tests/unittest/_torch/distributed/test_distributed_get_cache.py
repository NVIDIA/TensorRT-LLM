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
"""Distributed.get caching for mappings that share a parallel layout.

Mapping equality compares the parallel layout only. A process that builds a
second executor with the same layout but a different attention-DP state must
still get an instance whose mapping carries that state: executor code branches
on dist.mapping.enable_attention_dp.
"""

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.distributed import communicator
from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def recorded_instances(monkeypatch: pytest.MonkeyPatch):
    """Build plain records instead of MPI communicators, starting from an empty cache."""
    monkeypatch.setattr(communicator, "mpi_disabled", lambda: False)
    monkeypatch.setattr(communicator, "MPIDist", lambda mapping: SimpleNamespace(mapping=mapping))
    Distributed._get.cache_clear()
    yield
    Distributed._get.cache_clear()


def _tp4_ep4(**attention_dp_state) -> Mapping:
    return Mapping(
        world_size=4, rank=0, gpus_per_node=4, tp_size=4, moe_ep_size=4, **attention_dp_state
    )


@pytest.mark.parametrize(
    "first_state, second_state",
    [
        ({}, {"enable_attention_dp": True}),
        ({"enable_attention_dp": True}, {}),
        (
            {"enable_attention_dp": True},
            {"enable_attention_dp": True, "enable_lm_head_tp_in_adp": True},
        ),
    ],
    ids=["tp_then_adp", "adp_then_tp", "adp_then_adp_lm_head_tp"],
)
def test_attention_dp_state_gets_its_own_instance(recorded_instances, first_state, second_state):
    first = Distributed.get(_tp4_ep4(**first_state))
    second = Distributed.get(_tp4_ep4(**second_state))

    assert second is not first
    for name in ("enable_attention_dp", "enable_lm_head_tp_in_adp"):
        assert getattr(first.mapping, name) == first_state.get(name, False)
        assert getattr(second.mapping, name) == second_state.get(name, False)


def test_same_layout_and_state_share_one_instance(recorded_instances):
    assert Distributed.get(_tp4_ep4(enable_attention_dp=True)) is Distributed.get(
        _tp4_ep4(enable_attention_dp=True)
    )
