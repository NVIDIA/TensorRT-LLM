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
"""Check draft cache ownership and sizing at manager creation."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def deployment() -> dict:
    draft = SimpleNamespace(_kv_factor=1, _num_attn_layers=2, _head_dim=576, context_kv_fp8=True)
    return dict(
        model_engine=SimpleNamespace(model=SimpleNamespace(draft_model=draft)),
        draft_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(dflash_config={"attention_mode": "mla"}),
            mapping=Mapping(),
        ),
        spec_config=DFlashDecodingConfig(max_draft_len=7, attention_backend="VANILLA"),
        mapping=Mapping(world_size=4, tp_size=4, rank=0),
        kv_cache_config=KvCacheConfig(max_attention_window=[128]),
        is_disagg=True,
    )


def test_disaggregated_dflash_requires_a_loaded_drafter(deployment: dict) -> None:
    deployment["model_engine"].model.draft_model = None
    with pytest.raises(ValueError, match="draft_model"):
        KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)


def test_disaggregated_target_without_speculation_has_no_draft_layers(deployment: dict) -> None:
    deployment["spec_config"] = SimpleNamespace(
        spec_dec_mode=SpeculativeDecodingMode.NONE, _use_shared_kv_cache=False
    )
    assert KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment) == {}


def test_context_only_prefill_preserves_fp8_draft_layers(deployment: dict) -> None:
    deployment["model_engine"].model.draft_model.context_kv_only = True
    storage = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    assert (storage["draft_num_layers"], storage["draft_dtype"]) == (2, DataType.FP8)


def test_disaggregated_target_builds_one_kv_cache(
    deployment: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The target owns the drafter's FP8 MLA history in both sizing and allocation."""
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "1")
    target_config = SimpleNamespace(
        is_generation=True, pretrained_config=SimpleNamespace(), dkv_config=None
    )
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = deployment["model_engine"]
    creator._model_engine.model.model_config = target_config
    creator._draft_config = deployment["draft_config"]
    creator._is_disagg = deployment["is_disagg"]
    creator._tokens_per_block = 32
    manager_cls = KimiK3DSAHybridCacheManager
    creator._kv_cache_manager_cls = manager_cls
    creator._kv_cache_config = deployment["kv_cache_config"]
    creator._speculative_config = deployment["spec_config"]
    creator._max_batch_size = 2
    creator._max_num_tokens = 128
    creator._max_beam_width = 1
    creator._kv_connector_manager = creator._execution_stream = None
    creator._sparse_attention_config = None
    creator._disable_overlap_scheduler = True
    creator._llm_args = SimpleNamespace(kv_cache_config=creator._kv_cache_config)
    creator._mapping = deployment["mapping"]
    creator._model_engine.model.modules = lambda: ()
    creator._skip_est = False
    creator._max_seq_len = 128
    creator._remote_donor = None
    creator._fp8_ctx_mla_kv_len_cap = None
    monkeypatch.setattr(creator, "_is_encoder_decoder", lambda: False)
    monkeypatch.setattr(
        creator, "_warn_if_admitted_concurrency_outruns_graph_capture", lambda: None
    )
    monkeypatch.setattr(creator, "_create_kv_cache_compression_manager", lambda _: None)
    monkeypatch.setattr(creator, "_get_model_kv_cache_manager_cls", lambda *_: manager_cls)
    monkeypatch.setattr(creator, "_enable_kv_cache_stats", lambda: False)
    target = MagicMock(spec=manager_cls)
    target.max_seq_len = creator._max_seq_len
    allocate = Mock(return_value=target)
    estimate = Mock(return_value=(100, 0))
    monkeypatch.setattr(_util, "_create_kv_cache_manager", allocate)
    monkeypatch.setattr(manager_cls, "get_cache_size_per_token", estimate)
    monkeypatch.setattr(_util, "_register_kv_cache_monitor_providers", lambda *_: None)

    creator._per_manager_cache_cost(manager_cls, target_config)
    resources = {}
    creator.build_managers(resources)
    for call in (estimate, allocate):
        assert call.call_count == 1
        args = call.call_args.kwargs
        assert args.get("layer_specs") is None
        assert {k: v for k, v in args.items() if k.startswith("draft_")} == {
            "draft_num_layers": 2,
            "draft_num_kv_heads": 1,
            "draft_total_num_kv_heads": 1,
            "draft_head_dim": 576,
            "draft_kv_factor": 1,
            "draft_scratch_tokens": 8,
            "draft_dtype": DataType.FP8,
            "draft_cp_size": 1,
        }
    assert allocate.call_args.kwargs["kv_cache_manager_cls"] is manager_cls
    assert resources[ResourceManagerType.KV_CACHE_MANAGER] is target
    assert resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] is None
