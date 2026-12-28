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
"""CPU-only unit tests for GroupShardedVerify group and transport gating."""

import types

import pytest
import torch

from tensorrt_llm import _utils as tllm_utils
from tensorrt_llm._torch.speculative import group_sharded_sampling as gss
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("group_size, expect_accept", [(4, False), (8, True)])
def test_group_sharded_verify_declines_subgroup_when_mpi_disabled(
    monkeypatch: pytest.MonkeyPatch, group_size: int, expect_accept: bool
) -> None:
    monkeypatch.setattr(tllm_utils, "mpi_disabled", lambda: True)
    called = []
    fake_buffers = types.SimpleNamespace(
        group=None,
        nbytes=0,
        transport=gss.PeerTransport.MNNVL,
        ptrs=None,
        own=None,
        finish=lambda build: build(),
    )
    monkeypatch.setattr(
        gss.PeerBuffers,
        "create",
        classmethod(lambda cls, grp, nbytes, transport=None: called.append(grp) or fake_buffers),
    )
    monkeypatch.setattr(
        gss.GroupShardedVerify, "__init__", lambda self, group, weight, max_rows, buffers: None
    )
    mapping = Mapping(world_size=8, rank=0, gpus_per_node=4, tp_size=8, pp_size=1)
    weight = torch.empty((128, 64), dtype=torch.bfloat16)
    got = gss.GroupShardedVerify.create(
        mapping, weight, group_size, 32, transport=gss.PeerTransport.MNNVL
    )
    assert (got is not None) is expect_accept
    assert bool(called) is expect_accept


@pytest.mark.parametrize(
    "tp_size, gpus_per_node, group_size, transport_name, expect_accept",
    [
        # Node-local groups (spans_nodes=False): IPC / None / MNNVL accepted when gpus_per_node % group_size == 0
        (8, 4, 4, "IPC", True),
        (8, 4, 4, None, True),
        (8, 4, 4, "MNNVL", True),
        (8, 4, 2, "IPC", True),
        # Node-spanning groups (spans_nodes=True): require non-IPC transport AND group_size == tp_size
        (8, 4, 8, "IPC", False),
        (8, 4, 8, None, True),
        (8, 4, 8, "MNNVL", True),
        (16, 4, 8, "IPC", False),
        (16, 4, 8, None, False),
        (16, 4, 8, "MNNVL", False),
        (16, 4, 16, "MNNVL", True),
        (16, 4, 16, "IPC", False),
    ],
)
def test_group_sharded_verify_node_spanning_gating(
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    gpus_per_node: int,
    group_size: int,
    transport_name: str | None,
    expect_accept: bool,
) -> None:
    monkeypatch.setattr(tllm_utils, "mpi_disabled", lambda: False)
    transport = getattr(gss.PeerTransport, transport_name) if transport_name else None
    called = []
    fake_buffers = types.SimpleNamespace(
        group=None,
        nbytes=0,
        transport=transport,
        ptrs=None,
        own=None,
        finish=lambda build: build(),
    )
    monkeypatch.setattr(
        gss.PeerBuffers,
        "create",
        classmethod(
            lambda cls, grp, nbytes, transport=None: called.append((grp, transport)) or fake_buffers
        ),
    )
    monkeypatch.setattr(
        gss.GroupShardedVerify,
        "__init__",
        lambda self, group, weight, max_rows, buffers: None,
    )
    mapping = Mapping(
        world_size=tp_size, rank=0, gpus_per_node=gpus_per_node, tp_size=tp_size, pp_size=1
    )
    weight = torch.empty((128, 64), dtype=torch.bfloat16)
    got = gss.GroupShardedVerify.create(mapping, weight, group_size, 32, transport=transport)
    if expect_accept:
        assert got is not None and len(called) == 1 and called[0][1] is transport
    else:
        assert got is None and not called
