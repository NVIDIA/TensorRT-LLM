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
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.unified_draft_cache import (
    draft_layer_sizes,
)
from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import DFlashDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

# K3 DSpark MLA drafter: five layers of one 576-wide latent per token.
MLA_LAYERS = 5
MLA_LATENT = 576


def _deployment(
    *, disagg=False, dtype=None, context_kv_only=False, is_dflash=True, helix=False, draft=None
):
    return dict(
        model_engine=SimpleNamespace(model=SimpleNamespace(draft_model=draft)),
        mapping=SimpleNamespace(has_cp_helix=lambda: helix, helix_repurposed_cp_size=1),
        kv_cache_config=SimpleNamespace(),
        draft_config=SimpleNamespace(
            pretrained_config=SimpleNamespace(dflash_config={"attention_mode": "mla"}),
            mapping=Mapping(),
        ),
        spec_config=SimpleNamespace(
            spec_dec_mode=SpeculativeDecodingMode.DFLASH
            if is_dflash
            else SpeculativeDecodingMode.NONE,
            _use_shared_kv_cache=False,
            context_kv_only=context_kv_only,
            context_kv_dtype=dtype,
            max_draft_len=7,
            attention_backend="TRTLLM",
        ),
        is_disagg=disagg,
    )


@pytest.mark.parametrize(
    "disagg, helix, always_paged, managed",
    [
        (False, False, False, False),
        (False, False, True, True),
        (False, True, False, True),
        (True, False, False, True),
        (True, True, False, True),
    ],
)
@pytest.mark.parametrize("dtype", [None, "auto", "fp8"])
def test_k31_draft_cache_ownership(disagg, helix, always_paged, managed, dtype):
    draft = _mla_drafter(context_kv_fp8=dtype == "fp8")
    draft.unified_draft_cache_when_aggregated = always_paged
    deployment = _deployment(disagg=disagg, helix=helix, dtype=dtype, draft=draft)
    storage = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    if managed:
        assert storage["draft_num_layers"] == MLA_LAYERS
        assert storage["draft_dtype"] == (DataType.FP8 if dtype == "fp8" else DataType.BF16)
    else:
        assert storage == {}


@pytest.mark.parametrize("context_kv_only", [False, True], ids=["generation", "context"])
def test_disaggregated_workers_agree_on_storage(context_kv_only):
    draft = _mla_drafter()
    deployment = _deployment(disagg=True, dtype="fp8", context_kv_only=context_kv_only, draft=draft)
    storage = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    assert storage["draft_num_layers"] == MLA_LAYERS
    assert storage["draft_dtype"] == DataType.FP8


def test_k31_disaggregated_worker_requires_a_loaded_drafter():
    with pytest.raises(ValueError, match="draft_model"):
        KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**_deployment(disagg=True))


def test_disaggregated_target_builds_one_kv_cache(monkeypatch):
    """The target owns the drafter's FP8 MLA history in the factory's estimate and allocation."""
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.delenv("TRTLLM_DISAGG_SHARED_DRAFT_KV", raising=False)
    deployment = _deployment(disagg=True, draft=_mla_drafter())
    creator = object.__new__(KvCacheCreator)
    target_config = SimpleNamespace(
        is_generation=True,
        pretrained_config=SimpleNamespace(),
        dkv_config=None,
    )
    manager_cls = KimiK3DSAHybridCacheManager
    creator._kv_cache_manager_cls = manager_cls
    creator._kv_cache_config = KvCacheConfig(max_attention_window=[128])
    creator._speculative_config = DFlashDecodingConfig(max_draft_len=7, attention_backend="VANILLA")
    creator._tokens_per_block = 64
    creator._max_batch_size = 2
    creator._max_num_tokens = 128
    creator._max_beam_width = 1
    creator._kv_connector_manager = creator._execution_stream = None
    creator._sparse_attention_config = None
    creator._disable_overlap_scheduler = True
    creator._llm_args = SimpleNamespace(kv_cache_config=creator._kv_cache_config)
    creator._draft_config = deployment["draft_config"]
    creator._mapping = Mapping(world_size=4, tp_size=4, rank=0)
    creator._model_engine = deployment["model_engine"]
    creator._model_engine.model.model_config = target_config
    creator._model_engine.model.modules = lambda: ()
    creator._is_disagg = True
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
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util._register_kv_cache_monitor_providers", lambda *_: None
    )

    creator._per_manager_cache_cost(manager_cls, target_config)
    resources = {}
    creator.build_managers(resources)
    for call in (estimate, allocate):
        assert call.call_count == 1
        args = call.call_args.kwargs
        assert args.get("layer_specs") is None
        assert {k: v for k, v in args.items() if k.startswith("draft_")} == {
            "draft_num_layers": MLA_LAYERS,
            "draft_num_kv_heads": 1,
            "draft_total_num_kv_heads": 1,
            "draft_head_dim": MLA_LATENT,
            "draft_kv_factor": 1,
            "draft_scratch_tokens": 8,
            "draft_dtype": DataType.FP8,
            "draft_cp_size": 1,
        }
    assert allocate.call_args.kwargs["kv_cache_manager_cls"] is manager_cls
    assert resources[ResourceManagerType.KV_CACHE_MANAGER] is target
    assert resources[ResourceManagerType.DRAFT_KV_CACHE_MANAGER] is None


@pytest.mark.parametrize("disagg", [False, True])
def test_family_policy_applies_only_to_dflash(disagg):
    deployment = _deployment(disagg=disagg, is_dflash=False, draft=_mla_drafter())
    assert KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment) == {}


def _mla_drafter(*, helix_mapping=None, context_kv_fp8=True):
    return SimpleNamespace(
        supports_unified_draft_cache=True,
        _helix_mapping=helix_mapping,
        _kv_factor=1,
        _num_attn_layers=MLA_LAYERS,
        _head_dim=MLA_LATENT,
        dflash_attention_backend="TRTLLM",
        config=SimpleNamespace(max_position_embeddings=262144),
        fc=SimpleNamespace(weight=torch.empty(0, dtype=torch.bfloat16)),
        context_kv_fp8=context_kv_fp8,
    )


@pytest.mark.parametrize(
    "helix_mapping, draft_cp_size",
    [(None, 1), (SimpleNamespace(has_cp_helix=lambda: True, cp_size=8), 8)],
    ids=["no_helix", "helix8"],
)
@pytest.mark.parametrize(
    "context_kv_fp8, dtype", [(True, DataType.FP8), (False, DataType.BF16)], ids=["fp8", "bf16"]
)
def test_unified_draft_cache_kwargs_of_an_mla_drafter(
    helix_mapping, draft_cp_size, context_kv_fp8, dtype
):
    deployment = _deployment(
        disagg=True,
        draft=_mla_drafter(helix_mapping=helix_mapping, context_kv_fp8=context_kv_fp8),
    )
    kwargs = KimiK3DSAHybridCacheManager.unified_draft_cache_kwargs(**deployment)
    assert kwargs == dict(
        draft_num_layers=MLA_LAYERS,
        draft_kv_factor=1,
        draft_cp_size=draft_cp_size,
        draft_num_kv_heads=1,
        draft_head_dim=MLA_LATENT,
        draft_dtype=dtype,
        draft_total_num_kv_heads=1,
        draft_scratch_tokens=8,  # max_draft_len + 1
    )
    # The manager and its static estimator take the same kwargs.
    latent_bytes = MLA_LATENT if context_kv_fp8 else 2 * MLA_LATENT
    assert draft_layer_sizes(**kwargs) == (latent_bytes,) * MLA_LAYERS


def test_context_server_spec_reserve_needs_context_kv_only():
    creator = object.__new__(KvCacheCreator)
    creator._model_engine = _deployment()["model_engine"]
    assert creator._get_context_kv_only_drafter_reserve(0.9) == 0
