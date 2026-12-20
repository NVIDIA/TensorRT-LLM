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
"""GLM BF16 MTP releases an unusable pending communicator before the first batch."""

import sys
from importlib import import_module
from importlib.util import find_spec, module_from_spec
from unittest.mock import Mock, call

import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.modeling_v2._native import namespace_of
from tensorrt_llm._torch.moe.fused_moe import nccl_ep_utils as ep
from tensorrt_llm._torch.moe.fused_moe.communication import (
    AllGatherReduceScatter,
    NcclEP,
    communication_factory,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.models.modeling_utils import QuantConfig

pytestmark = pytest.mark.cpu_only
_TARGET = (
    "tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_107__high_throughput"
)


@pytest.fixture
def glm(monkeypatch: pytest.MonkeyPatch):
    # Import the experts without loading the SM107 native library.
    spec = find_spec(_TARGET)
    assert spec is not None
    package = module_from_spec(spec)
    package.native_ops = getattr(torch.ops, namespace_of(_TARGET))
    monkeypatch.setitem(sys.modules, _TARGET, package)
    monkeypatch.setenv("TRTLLM_FORCE_COMM_METHOD", "NCCL_EP")
    monkeypatch.setattr(torch.ops.trtllm, "is_oss_cutlass_moe", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_version", lambda version: True)
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_group_timeout", lambda: True)
    monkeypatch.setattr(ep, "_nccl_ep_installed", True)
    monkeypatch.setattr(ep, "_ep_comm_cache", {})
    return import_module(f"{_TARGET}._experts")


@pytest.fixture
def bootstrap(monkeypatch: pytest.MonkeyPatch) -> Mock:
    create = Mock(return_value=ep._EpCommState(comm=Mock()))
    monkeypatch.setattr(ep, "_create_ep_nccl_comm", create)
    return create


def _experts(glm, limit: int | None):
    config = ModelConfig(
        pretrained_config=PretrainedConfig(torch_dtype=torch.bfloat16, hidden_size=512),
        mapping=Mapping(
            world_size=4, tp_size=4, moe_ep_size=4, moe_tp_size=1, enable_attention_dp=True
        ),
        max_num_tokens=8,
        moe_max_num_tokens=limit,
        skip_create_weights_in_init=True,
    )
    return glm.Glm52CutlassBf16Experts(
        config,
        glm.Glm52Routing(78, 8, 2, 1, 1, 1.0),
        hidden_size=512,
        intermediate_size=8,
        quant_config=QuantConfig(),
    )


@pytest.mark.parametrize(
    "limit, strategy, chunks",
    [(None, NcclEP, 1), (32, NcclEP, 1), (31, AllGatherReduceScatter, 2)],
)
def test_comm_selected_once_before_dispatch(glm, bootstrap, monkeypatch, limit, strategy, chunks):
    pending = bootstrap.return_value.comm
    experts = _experts(glm, limit)
    logger = Mock()
    monkeypatch.setattr(glm, "logger", logger)
    experts.create_weights()
    selected = experts.comm
    assert isinstance(selected, strategy)
    if chunks > 1:
        logger.warning.assert_called_once()
        message = logger.warning.call_args.args[0]
        assert "Overriding TRTLLM_FORCE_COMM_METHOD=NCCL_EP" in message
        assert "moe_config.max_num_tokens >= 32" in message
        assert "AllGatherReduceScatter for all draft batches" in message
    else:
        logger.warning.assert_not_called()
    expected = [call.finalize(), call.destroy()] if chunks > 1 else []
    assert pending.method_calls == expected
    experts.cache_derived_state()
    bootstrap.assert_called_once_with(experts.mapping)

    # Only a remote rank reaches the limit. All ranks must make the same choice.
    chunk = Mock(side_effect=lambda comm, x, *args: x)
    monkeypatch.setattr(experts, "_chunk", chunk)
    for remote_rows in (1, 8, 1):
        counts = [1, remote_rows, 1, 1]
        assert experts.local_rows(1, counts) == 1
        experts(
            torch.zeros(1, 512),
            torch.zeros(1, 8),
            router_bias=torch.zeros(8),
            all_rank_num_tokens=counts,
            allow_deferred_topk=False,
        )
    assert chunk.call_count == 2 + chunks
    assert all(c.args[0] is selected for c in chunk.call_args_list)
    if strategy is NcclEP:
        with pytest.raises(ValueError, match="max_num_tokens=8"):
            experts.local_rows(1, [1, 9, 1, 1])
    assert pending.method_calls == expected
    assert experts.comm is selected


def test_forced_nccl_error_is_not_a_capacity_fallback(glm, bootstrap, monkeypatch):
    monkeypatch.setattr(communication_factory, "nccl_ep_supports_group_timeout", lambda: False)
    experts = _experts(glm, 31)
    with pytest.raises(ValueError, match="set_timeout_ns"):
        experts.create_weights()
    bootstrap.assert_not_called()
    assert experts.comm is None
