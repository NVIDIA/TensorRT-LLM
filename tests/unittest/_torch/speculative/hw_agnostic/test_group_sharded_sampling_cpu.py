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
from unittest.mock import Mock, call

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
        transport=gss.PeerTransport.MNNVL, confirm=Mock(return_value=None)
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
    assert fake_buffers.confirm.call_args_list == ([call(None)] if expect_accept else [])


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
    fake_buffers = types.SimpleNamespace(transport=transport, confirm=Mock(return_value=None))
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
    assert fake_buffers.confirm.call_args_list == ([call(None)] if expect_accept else [])
    if expect_accept:
        assert got is not None and len(called) == 1 and called[0][1] is transport
    else:
        assert got is None and not called


@pytest.mark.parametrize("outcome", ["constructor", "refused", "terminal"])
def test_group_sharded_verify_requires_confirmation(monkeypatch, outcome):
    error = RuntimeError("construction failed") if outcome == "constructor" else None
    confirm = Mock(return_value=0)
    if outcome == "terminal":
        confirm.side_effect = gss.RuntimeInitError("failed vote")
    monkeypatch.setattr(
        gss.PeerBuffers, "create", Mock(return_value=types.SimpleNamespace(confirm=confirm))
    )
    monkeypatch.setattr(
        gss.GroupShardedVerify, "__init__", Mock(side_effect=error, return_value=None)
    )
    mapping = Mapping(world_size=2, rank=0, tp_size=2, gpus_per_node=2)
    weight = torch.empty((8, 4), dtype=torch.bfloat16)
    if outcome == "terminal":
        with pytest.raises(gss.RuntimeInitError, match="failed vote"):
            gss.GroupShardedVerify.create(mapping, weight, 2, 1)
    else:
        assert gss.GroupShardedVerify.create(mapping, weight, 2, 1) is None
    confirm.assert_called_once_with(error)


@pytest.mark.parametrize(
    "tp_size, mpi_disabled, accepted",
    [(8, False, False), (8, True, False), (4, False, False), (4, False, True)],
)
def test_dspark_keeps_initial_head_on_refit(monkeypatch, tp_size, mpi_disabled, accepted):
    from tensorrt_llm._torch.modules.embedding import LMHead
    from tensorrt_llm._torch.speculative.dspark import DSv4DSparkWorker

    monkeypatch.setattr(tllm_utils, "mpi_disabled", lambda: mpi_disabled)
    mapping = Mapping(
        world_size=tp_size,
        rank=0,
        gpus_per_node=4,
        tp_size=tp_size,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    )
    head = Mock(
        spec=LMHead,
        mapping=mapping,
        output_dtype=None,
        weight=torch.empty(8, 4, dtype=torch.bfloat16),
    )
    worker = DSv4DSparkWorker.__new__(DSv4DSparkWorker)
    torch.nn.Module.__init__(worker)
    worker.mapping = mapping
    worker.spec_config = types.SimpleNamespace(
        use_rejection_sampling=False, enable_penalty=False, acceptance_rate_window_size=None
    )
    worker._vocab_sharded_sampler = None
    worker._vocab_sharded_sampling_prepared = False
    monkeypatch.setattr(worker, "_can_capture_fused_target_gumbel", lambda head: False)
    group = Mock(spec=gss.GroupShardedVerify, buffers=Mock())
    create = Mock(return_value=group if accepted or tp_size == 8 else None)
    monkeypatch.setattr(gss.GroupShardedVerify, "create", create)
    for_tp = Mock()
    monkeypatch.setattr(gss._PeerVote, "for_tp", for_tp)

    worker.prepare_vocab_sharded_sampling(head)
    worker.prepare_vocab_sharded_sampling(head)  # Refit keeps the first decision.
    assert worker.samples_from_vocab_shards is accepted
    assert worker._vocab_sharded_sampler is (group if accepted else None)
    assert worker._vocab_sharded_sampling_prepared
    for_tp.assert_not_called()
    assert create.call_count == int(tp_size == 4)


@pytest.mark.parametrize("outcome", ["success", "constructor", "refused", "terminal"])
def test_group_sharded_draft_requires_confirmation(monkeypatch, outcome):
    from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead

    mapping = Mapping(
        world_size=2,
        rank=0,
        tp_size=2,
        gpus_per_node=2,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    )
    error = MemoryError("draft") if outcome == "constructor" else None
    confirm = Mock(return_value=None if outcome == "success" else 0)
    if outcome == "terminal":
        confirm.side_effect = gss.RuntimeInitError("failed vote")
    monkeypatch.setattr(
        gss.PeerBuffers, "create", Mock(return_value=types.SimpleNamespace(confirm=confirm))
    )
    monkeypatch.setattr(
        GroupShardedDraftHead, "__init__", Mock(side_effect=error, return_value=None)
    )
    if outcome == "terminal":
        with pytest.raises(gss.RuntimeInitError, match="failed vote"):
            GroupShardedDraftHead.create(mapping, 16384, 64, 8)
    else:
        head = GroupShardedDraftHead.create(mapping, 16384, 64, 8)
        assert (head is not None) == (outcome == "success")
    confirm.assert_called_once_with(error)


@pytest.mark.parametrize("accepted", [True, False])
def test_dspark_draft_keeps_group_decision_on_refit(monkeypatch, accepted):
    from tensorrt_llm._torch.models import modeling_dspark as draft
    from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead

    group = object() if accepted else None
    create = Mock(return_value=group)
    monkeypatch.setattr(GroupShardedDraftHead, "create", create)
    monkeypatch.setattr(draft, "get_sm_version", lambda: 103)
    monkeypatch.setattr(draft, "fuse_megamoe_shared_experts", Mock())
    model = types.SimpleNamespace(
        mtp_layers=[],
        modules=lambda: [],
        uses_lagged_pre=True,
        _draft_group_prepared=False,
        model_config=types.SimpleNamespace(mapping=types.SimpleNamespace(enable_attention_dp=True)),
        config=types.SimpleNamespace(vocab_size=16384, hidden_size=64),
        _prepare_tp_attention=Mock(),
        _compact_tp_argmax=types.SimpleNamespace(group=None, markov_workspace=object()),
    )
    for _ in range(2):
        draft.DSv4DSparkDraftModel.post_load_weights(model)
        assert model._compact_tp_argmax.group is group
    create.assert_called_once()


def test_dspark_draft_declines_split_on_load_and_refit(monkeypatch):
    from tensorrt_llm._torch.speculative.group_sharded_draft_head import GroupShardedDraftHead

    mapping = Mapping(
        world_size=8,
        rank=4,
        gpus_per_node=4,
        tp_size=8,
        enable_attention_dp=True,
        enable_lm_head_tp_in_adp=True,
    )
    create = Mock()
    monkeypatch.setattr(gss.PeerBuffers, "create", create)
    for _ in range(2):
        assert GroupShardedDraftHead.create(mapping, 16384, 64, 8) is None
    create.assert_not_called()


def test_group_counts_use_logical_tp_ranks(monkeypatch):
    import tensorrt_llm.mapping as mapping_module
    from tensorrt_llm._torch import cute_dsl_utils

    monkeypatch.setattr(mapping_module, "mpi_disabled", lambda: False)
    mapping = mapping_module.MpiTopology(
        world_size=4, rank=5, mpi_rank_offset=4, tp_size=4, gpus_per_node=4
    )
    weight = torch.empty((8, 4), dtype=torch.bfloat16)
    buffers = Mock(local_ptr=0, peer_ptrs=[0] * 4)
    buffers.confirm.return_value = None
    create = Mock(return_value=buffers)
    monkeypatch.setattr(gss.PeerBuffers, "create", create)
    monkeypatch.setattr(cute_dsl_utils, "IS_CUTLASS_DSL_AVAILABLE", False)
    monkeypatch.setattr(gss, "_wrap", lambda *args: [None])
    monkeypatch.setattr(gss, "torch", Mock(bfloat16=torch.bfloat16))
    group = gss.GroupShardedVerify.create(mapping, weight, 4, 2)
    assert create.call_args.args[0] is mapping
    assert group is not None and group.first_dp_rank == 0
    assert group.supports(2, [2] * 4)
    assert not group.supports(2, [2, 2, 1, 2])
    assert not group.supports(2, [2] * 3)
