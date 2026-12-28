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
"""CPU unit tests for SWA draft KV budget sizing and unpaired draft lifecycle handling."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from transformers import PretrainedConfig

from tensorrt_llm._torch.model_config import ModelConfig
from tensorrt_llm._torch.pyexecutor._util import CacheCost, KvCacheCreator
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvcm
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    BlockReusePolicy,
    KVCacheLayerOwner,
    KVCacheManagerV2,
    Role,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheLayerSpec as KVCacheStorageLayerSpec,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_MAX_SEQ_LEN = 1_048_576
_GIB = 1 << 30
_SWA_WINDOW = 2048
_PAGE_SIZE = 32
_POOL_GRANULARITY = 2 << 20


def _make_dspark_spec_config() -> DSparkDecodingConfig:
    cfg = DSparkDecodingConfig(
        max_draft_len=3,
        speculative_model="/unused/checkpoint",
    )
    cfg._draft_model_config = {
        "n_layers": 3,
        "ragged_attention": "2048,2048,2048",
    }
    return cfg


def _make_swa_draft_pretrained() -> PretrainedConfig:
    return PretrainedConfig(
        num_hidden_layers=3,
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=1,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        intermediate_size=16384,
        vocab_size=131072,
        max_position_embeddings=_MAX_SEQ_LEN,
        sliding_window=_SWA_WINDOW,
        torch_dtype=torch.bfloat16,
    )


def _make_stub_draft_v2_manager(
    *,
    is_draft: bool = True,
    mirror_uses_draft_view: bool = False,
    can_publish_block_reuse: bool = False,
    enable_block_reuse: bool = True,
    draft_pool_fixes: bool = False,
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = is_draft
    manager.enable_joint_kv_cache_reuse = can_publish_block_reuse and is_draft
    manager._mirror_uses_draft_view = mirror_uses_draft_view
    manager._can_publish_block_reuse = can_publish_block_reuse
    manager._is_dflash_draft = is_draft and not mirror_uses_draft_view
    manager._draft_pool_fixes = draft_pool_fixes
    manager.enable_block_reuse = enable_block_reuse
    manager.block_reuse_policy = BlockReusePolicy.PER_CONVERSATION
    manager._commit_branch_snapshots = False
    manager.conversation_manager = None
    manager.kv_cache_type = CacheType.SELFKONLY
    manager.kv_cache_map = {}
    manager._pending_alignment_forfeits = {}
    manager.num_extra_kv_tokens = 2
    manager._shared_draft_block_width = 0
    manager._after_shrink = Mock()
    manager._resume_and_restore = Mock(return_value=True)
    manager._draft_pool_diagnostic = Mock(return_value=" [draft pool: mock]")
    manager.try_commit_blocks = Mock()
    return manager


def _make_context_req(
    *,
    request_id: int = 1908,
    context_current_position: int = 21920,
    context_chunk_size: int = 16288,
    is_last_context_chunk: bool = False,
    is_disagg_generation_init_state: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=request_id,
        context_current_position=context_current_position,
        context_chunk_size=context_chunk_size,
        is_last_context_chunk=is_last_context_chunk,
        is_disagg_generation_init_state=is_disagg_generation_init_state,
        py_draft_tokens=[1, 2, 3],
    )


@pytest.mark.parametrize(
    "enable_joint_reuse,mirror_uses_draft_view,expect_called",
    [
        pytest.param(False, False, True, id="unpaired_external_drafter"),
        pytest.param(False, True, False, id="unpaired_draft_view_drafter"),
        pytest.param(True, True, True, id="paired_joint_reuse"),
    ],
)
def test_update_v2_context_resources_advances_unpaired_external_draft_history(
    enable_joint_reuse: bool,
    mirror_uses_draft_view: bool,
    expect_called: bool,
) -> None:
    """Unpaired external one-model drafts advance context history without committing blocks."""
    target_mgr = Mock(spec=KVCacheManagerV2)
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=mirror_uses_draft_view,
        can_publish_block_reuse=enable_joint_reuse,
    )
    kv_cache = Mock(is_active=True, capacity=21922, history_length=5632)
    kv_cache.resize.return_value = True
    draft_mgr.kv_cache_map[1908] = kv_cache

    req = SimpleNamespace(
        py_request_id=1908,
        context_current_position=21920,
        context_remaining_length=16288,
        is_dummy_request=False,
        expect_snapshot_points=(),
    )
    batch = SimpleNamespace(context_requests=[req], generation_requests=[])
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = None
    executor = SimpleNamespace(
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        enable_joint_kv_cache_reuse=enable_joint_reuse,
        resource_manager=resource_manager,
    )

    PyExecutor._update_v2_context_resources(executor, batch)

    target_mgr.update_context_resources.assert_called_once_with(batch)
    if expect_called:
        kv_cache.resize.assert_called_once_with(None, 21920, complete_optional_recovery=True)
    else:
        kv_cache.resize.assert_not_called()
    draft_mgr.try_commit_blocks.assert_not_called()


@pytest.mark.parametrize(
    "draft_mgr,enable_joint_reuse",
    [
        pytest.param(Mock(spec=KVCacheManagerV2), False, id="mock_without_view_attr"),
        pytest.param(None, True, id="missing_draft_manager"),
    ],
)
def test_update_v2_context_resources_skips_mock_or_missing_draft(
    draft_mgr, enable_joint_reuse: bool
) -> None:
    """Missing draft managers and mocks lacking ``_mirror_uses_draft_view`` are safely skipped."""
    target_mgr = Mock(spec=KVCacheManagerV2)
    resource_manager = Mock()
    resource_manager.get_resource_manager.return_value = None
    executor = SimpleNamespace(
        kv_cache_manager=target_mgr,
        draft_kv_cache_manager=draft_mgr,
        enable_joint_kv_cache_reuse=enable_joint_reuse,
        resource_manager=resource_manager,
    )
    batch = SimpleNamespace(context_requests=[], generation_requests=[])

    PyExecutor._update_v2_context_resources(executor, batch)

    target_mgr.update_context_resources.assert_called_once_with(batch)
    if draft_mgr is not None:
        draft_mgr.update_context_resources.assert_not_called()


@pytest.mark.parametrize(
    "position,capacity,history_length,expected_history",
    [
        pytest.param(5632, 21922, 5632, None, id="monotonic_equal_skips"),
        pytest.param(4096, 21922, 5632, None, id="monotonic_behind_skips"),
        pytest.param(25000, 21922, 5632, 21922, id="exceeds_capacity_clamps"),
        pytest.param(25000, 21922, 21922, None, id="already_at_capacity_skips"),
        pytest.param(21920, 21922, 5632, 21920, id="in_range_advances"),
    ],
)
def test_unpaired_draft_update_context_resources_guards_history_bounds(
    position: int,
    capacity: int,
    history_length: int,
    expected_history: int | None,
) -> None:
    """Unpaired draft context history updates stay monotonic and never exceed capacity."""
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=False,
        can_publish_block_reuse=False,
    )
    kv_cache = Mock(is_active=True, capacity=capacity, history_length=history_length)
    kv_cache.resize.return_value = True
    draft_mgr.kv_cache_map[7] = kv_cache

    req = SimpleNamespace(
        py_request_id=7,
        context_current_position=position,
        context_remaining_length=0,
        is_dummy_request=False,
        expect_snapshot_points=(),
    )
    draft_mgr.update_context_resources(SimpleNamespace(context_requests=[req]))

    if expected_history is None:
        kv_cache.resize.assert_not_called()
    else:
        kv_cache.resize.assert_called_once_with(
            None, expected_history, complete_optional_recovery=True
        )


@pytest.mark.parametrize(
    "history_length,resize_results,expected_calls,should_raise",
    [
        pytest.param(
            5632,
            [False, True, True],
            [call(38210, 21920), call(None, 21920), call(38210, 21920)],
            False,
            id="shrink_then_grow_recovers",
        ),
        pytest.param(
            5632,
            [True],
            [call(38210, 21920)],
            False,
            id="happy_path_single_call",
        ),
        pytest.param(
            21920,
            [False],
            [call(38210, 21920)],
            True,
            id="unchanged_history_raises_without_retry",
        ),
        pytest.param(
            5632,
            [False, False],
            [call(38210, 21920), call(None, 21920)],
            True,
            id="shrink_failure_raises_without_second_grow",
        ),
        pytest.param(
            5632,
            [False, True, False],
            [call(38210, 21920), call(None, 21920), call(38210, 21920)],
            True,
            id="retry_still_fails_raises_diagnostic",
        ),
    ],
)
def test_prepare_draft_resources_shrinks_before_grow_when_combined_resize_fails(
    history_length: int,
    resize_results: list[bool],
    expected_calls: list,
    should_raise: bool,
) -> None:
    """When combined resize(cap, hist) fails with stale blocks, fallback shrinks before growing."""
    req = _make_context_req()
    kv_cache = Mock(is_active=True, capacity=21922, history_length=history_length)
    kv_cache.resize.side_effect = resize_results
    draft_mgr = _make_stub_draft_v2_manager(mirror_uses_draft_view=False, draft_pool_fixes=False)
    draft_mgr.kv_cache_map[req.py_request_id] = kv_cache

    batch = SimpleNamespace(context_requests=[req], generation_requests=[])

    if should_raise:
        with pytest.raises(RuntimeError, match="Draft KV cache context resize failed"):
            draft_mgr._prepare_draft_resources(batch)
    else:
        draft_mgr._prepare_draft_resources(batch)

    assert kv_cache.resize.call_args_list == expected_calls


@pytest.mark.parametrize(
    "resize_results,expected_calls,should_raise",
    [
        pytest.param(
            [True, True],
            [call(21922, history_length=21920), call(38210, history_length=21920)],
            False,
            id="two_step_helper_succeeds",
        ),
        pytest.param(
            [True, False],
            [call(21922, history_length=21920), call(38210, history_length=21920)],
            True,
            id="two_step_helper_failure_raises_without_fallback",
        ),
    ],
)
def test_prepare_draft_resources_draft_pool_fixes_keeps_two_step_resize(
    resize_results: list[bool],
    expected_calls: list,
    should_raise: bool,
) -> None:
    """With ``draft_pool_fixes=True``, ``_resize_draft_context`` runs directly without re-retrying."""
    req = _make_context_req()
    kv_cache = Mock(is_active=True, capacity=21922, history_length=5632)
    kv_cache.resize.side_effect = resize_results
    draft_mgr = _make_stub_draft_v2_manager(mirror_uses_draft_view=False, draft_pool_fixes=True)
    draft_mgr.kv_cache_map[req.py_request_id] = kv_cache

    batch = SimpleNamespace(context_requests=[req], generation_requests=[])

    if should_raise:
        with pytest.raises(RuntimeError, match="Draft KV cache context resize failed"):
            draft_mgr._prepare_draft_resources(batch)
    else:
        draft_mgr._prepare_draft_resources(batch)

    assert kv_cache.resize.call_args_list == expected_calls


@pytest.mark.parametrize(
    "mbs,mnt,is_disagg,disable_overlap_scheduler,pp_size,expected_max_adm",
    [
        pytest.param(32, 16384, False, False, 1, 64, id="agg_overlap_mbs32"),
        pytest.param(32, 16384, False, True, 1, 32, id="agg_no_overlap_mbs32"),
        pytest.param(16, 16384, False, False, 2, 32, id="agg_pp2_mbs16"),
        pytest.param(32, 256, True, False, 1, 64, id="disagg_gen_mbs32"),
        pytest.param(64, 256, True, False, 1, 128, id="disagg_gen_mbs64"),
    ],
)
def test_swa_draft_budget_split_covers_max_admissible_sequences(
    monkeypatch: pytest.MonkeyPatch,
    mbs: int,
    mnt: int,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    pp_size: int,
    expected_max_adm: int,
) -> None:
    """GPU budget split sizes pure-SWA draft pools for ``_max_admissible_sequences`` + extra slots."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_swa_draft_pretrained()
    mapping = Mapping(
        world_size=4 * pp_size,
        tp_size=4,
        pp_size=pp_size,
        rank=0,
        enable_attention_dp=not is_disagg and pp_size == 1,
    )
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
    base_kv_cfg = KvCacheConfig(
        enable_block_reuse=not is_disagg,
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=int(95 * _GIB),
        host_cache_size=160 * _GIB,
    )

    creator = object.__new__(KvCacheCreator)
    creator._is_kv_cache_manager_v2 = True
    creator._is_disagg = is_disagg
    creator._kv_cache_manager_cls = KVCacheManagerV2
    creator._mapping = mapping
    creator._speculative_config = spec_config
    creator._max_seq_len = _MAX_SEQ_LEN
    creator._unification_max_seq_len = _MAX_SEQ_LEN
    creator._max_batch_size = mbs
    creator._max_num_tokens = mnt
    creator._max_beam_width = 1
    creator._tokens_per_block = _PAGE_SIZE
    creator._gen_preemption_headroom = 0
    creator._disable_overlap_scheduler = disable_overlap_scheduler
    creator._cache_transceiver_config = None
    creator._kv_cache_config = base_kv_cfg
    creator._draft_kv_opt_ins = {}
    creator._draft_config = SimpleNamespace(pretrained_config=draft_pretrained, mapping=mapping)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=PretrainedConfig()))
    )
    creator._should_create_separate_draft_kv_cache = lambda: True
    creator._get_draft_kv_model_config = lambda: draft_model_config
    creator._get_draft_tokens_per_block = lambda: _PAGE_SIZE
    creator._get_num_draft_layers = lambda: 3
    creator._validate_or_fallback_kv_cache_manager_v2 = lambda cls, *a, **kw: cls
    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
        lambda *a, **kw: KVCacheManagerV2,
    )
    original_per_mgr = KvCacheCreator._per_manager_cache_cost

    def _per_mgr(self, manager_cls, model_config, kv_cache_config=None, *, is_draft=False, **kw):
        if not is_draft:
            return CacheCost(slope=47_136, intercept=0)
        return original_per_mgr(
            self,
            manager_cls,
            model_config,
            kv_cache_config,
            is_draft=True,
            **kw,
        )

    monkeypatch.setattr(KvCacheCreator, "_per_manager_cache_cost", _per_mgr)

    target_gpu_cfg, draft_gpu_cfg = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert draft_gpu_cfg is not None
    draft_gpu = draft_gpu_cfg.max_gpu_total_bytes
    assert draft_gpu is not None
    assert target_gpu_cfg.max_gpu_total_bytes + draft_gpu == base_kv_cfg.max_gpu_total_bytes

    _, draft_host_cfg = creator._split_kv_cache_budget_for_draft("host_cache_size")
    assert draft_host_cfg is not None
    assert draft_host_cfg.host_cache_size == 0

    draft_kv_cfg = base_kv_cfg.model_copy(update={"max_attention_window": [_SWA_WINDOW]})
    draft_slope, direct_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        use_max_admissible_sequences=True,
    )
    assert draft_slope == 0
    assert draft_gpu == direct_fixed
    assert draft_gpu < _GIB

    local_layers = len(mapping.pp_layers(3))
    slot_bytes = local_layers * (512 + 64) * 2 * _PAGE_SIZE
    pool_bytes = math.ceil(draft_gpu / _POOL_GRANULARITY) * _POOL_GRANULARITY
    pool_slots = pool_bytes // slot_bytes
    resume_cap = int(pool_slots * float(np.float32(0.95)))
    chunk_slots = math.ceil(mnt / _PAGE_SIZE)
    required_slots = expected_max_adm * 67 + chunk_slots + min(mbs, chunk_slots) + 1
    assert resume_cap >= required_slots

    legacy_slope, legacy_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=mbs,
        max_num_tokens=mnt,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
    )
    assert legacy_slope == 0
    assert legacy_fixed < draft_gpu


def test_swa_draft_sizing_includes_prefetch_headroom_and_handles_non_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``use_max_admissible_sequences`` adds disagg prefetch leases and supports non-Mapping stubs."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_swa_draft_pretrained()
    mapping = Mapping(world_size=4, tp_size=4, rank=0)
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
    draft_kv_cfg = KvCacheConfig(
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
        max_attention_window=[_SWA_WINDOW],
    )

    common_kwargs = dict(
        num_layers=3,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=16,
        max_num_tokens=256,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=True,
        disable_overlap_scheduler=False,
        use_max_admissible_sequences=True,
    )

    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    _, base_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, mapping, **common_kwargs
    )

    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 8)
    _, prefetched_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, mapping, **common_kwargs
    )
    assert prefetched_fixed > base_fixed

    # Non-Mapping stub falls back to getattr(mapping, "pp_size", None).
    stub_mapping = SimpleNamespace(
        pp_size=1,
        tp_size=4,
        enable_attention_dp=False,
        pp_layers=lambda n: list(range(n)),
        has_cp_ulysses=lambda: False,
    )
    stub_slope, stub_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, stub_mapping, **common_kwargs
    )
    assert stub_slope == 0
    assert stub_fixed == base_fixed


def test_swa_draft_layer_specs_applies_max_admissible_sequences_and_extra_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``layer_specs`` also scale by admissible sequences and add extra slots before resume rounding."""
    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    draft_layer = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=16,
        buffer_roles=(Role.KEY, Role.VALUE),
        sliding_window_size=128,
        num_sink_tokens=0,
    )
    kv_cfg = KvCacheConfig(enable_block_reuse=False, max_util_for_resume=0.95)
    common_kwargs = dict(
        tokens_per_block=64,
        max_seq_len=4096,
        kv_cache_config=kv_cfg,
        layer_specs=[draft_layer],
        max_batch_size=2,
        max_num_tokens=64,
        is_draft=True,
        is_disagg=True,
        disable_overlap_scheduler=False,
    )

    legacy_slope, legacy_fixed = KVCacheManagerV2.get_cache_size_per_token(
        None, Mapping(), **common_kwargs
    )
    admissible_slope, admissible_fixed = KVCacheManagerV2.get_cache_size_per_token(
        None, Mapping(), use_max_admissible_sequences=True, **common_kwargs
    )
    assert legacy_slope == 0
    assert admissible_slope == 0
    # Disagg doubles resident_capacity (2 -> 4) and adds extra_slots = 1 + min(2, 1) = 2.
    slot_bytes = 64 * 64
    resume_util = float(np.float32(0.95))
    # Each sequence retains 3 slots (window=128, headroom=1, tpb=64), plus 1 chunk slot.
    expected_legacy = math.ceil((2 * 3 + 1) / resume_util) * slot_bytes
    expected_admissible = math.ceil(((4 * 3 + 1) + 2) / resume_util) * slot_bytes
    assert legacy_fixed == expected_legacy
    assert admissible_fixed == expected_admissible
