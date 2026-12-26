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
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_dsa_cache_manager import (
    KimiK3DSAHybridCacheManager,
)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, DSparkDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("dspark", [False, True], ids=["dflash", "dspark"])
def test_disaggregated_target_builds_one_kv_cache(
    dspark: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sizing and allocation receive identical draft settings for a single target manager."""
    from tensorrt_llm._torch.pyexecutor import _util

    if dspark:
        monkeypatch.setenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", "1")
        spec = DSparkDecodingConfig(max_draft_len=7, attention_backend="VANILLA")
    else:
        monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
        spec = DFlashDecodingConfig(max_draft_len=7, attention_backend="VANILLA")
    draft = SimpleNamespace(_kv_factor=1, _num_attn_layers=2, _head_dim=576, context_kv_fp8=True)
    target_config = SimpleNamespace(
        is_generation=True,
        pretrained_config=SimpleNamespace(),
        dkv_config=None,
        attn_backend="TRTLLM",
    )
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=target_config, draft_model=draft, modules=lambda: ()),
        batch_size=2,
        max_cuda_graph_batch_size=1,
        max_seq_len=128,
    )
    creator._draft_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(dflash_config={"attention_mode": "mla"}),
        mapping=Mapping(),
    )
    creator._is_disagg = True
    creator._tokens_per_block = 32
    manager_cls = KimiK3DSAHybridCacheManager
    creator._kv_cache_manager_cls = manager_cls
    creator._kv_cache_config = KvCacheConfig(max_attention_window=[128])
    creator._speculative_config = spec
    creator._max_batch_size = 2
    creator._max_num_tokens = 128
    creator._max_beam_width = 1
    creator._kv_connector_manager = creator._execution_stream = None
    creator._sparse_attention_config = None
    creator._disable_overlap_scheduler = True
    creator._llm_args = SimpleNamespace(
        kv_cache_config=creator._kv_cache_config, disable_overlap_scheduler=True
    )
    creator._dummy_reqs = [SimpleNamespace(input_token_ids=range(127))]
    creator._max_gpu_total_bytes_in = None
    creator._is_kv_cache_manager_v2 = True
    creator._mapping = Mapping(world_size=4, tp_size=4, rank=0)
    creator._skip_est = False
    creator._max_seq_len = 128
    creator._remote_donor = None
    creator._fp8_ctx_mla_kv_len_cap = None
    monkeypatch.setattr(creator, "_is_encoder_decoder", lambda: False)
    monkeypatch.setattr(
        creator, "_warn_if_admitted_concurrency_outruns_graph_capture", lambda: None
    )
    monkeypatch.setattr(creator, "_create_kv_cache_compression_manager", lambda *_: None)
    monkeypatch.setattr(creator, "_get_model_kv_cache_manager_cls", lambda *_: manager_cls)
    monkeypatch.setattr(creator, "_enable_kv_cache_stats", lambda: False)
    target = MagicMock(spec=manager_cls)
    target.max_seq_len = creator._max_seq_len
    allocate = Mock(return_value=target)
    estimate = Mock(return_value=(100, 0))
    monkeypatch.setattr(_util, "_create_kv_cache_manager", allocate)
    monkeypatch.setattr(manager_cls, "get_cache_size_per_token", estimate)
    monkeypatch.setattr(_util, "_register_kv_cache_monitor_providers", lambda *_: None)

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1 << 30, 1 << 30))
    assert creator.try_prepare_estimation()
    # The temporary cache needs five 32-token blocks in each of two pools.
    assert creator._kv_cache_config.max_tokens == 2 * 5 * 32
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
