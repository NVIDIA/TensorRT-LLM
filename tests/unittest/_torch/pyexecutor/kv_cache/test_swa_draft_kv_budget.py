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
from typing import Any
from unittest.mock import Mock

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
from tensorrt_llm.llmapi.llm_args import DSparkDecodingConfig, Eagle3DecodingConfig, KvCacheConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only

_MAX_SEQ_LEN = 1_048_576
_GIB = 1 << 30
_SWA_WINDOW = 2048
_PAGE_SIZE = 32
_DSPARK_SLOT_BYTES = 3 * (512 + 64) * 2 * _PAGE_SIZE
_DSPARK_WINDOW_SLOTS = 67


class _DraftMirror:
    """Page-model fake that holds stale window pages for rollback until resize returns."""

    def __init__(
        self,
        *,
        capacity: int,
        history_length: int,
        token_budget: int,
        window: int = _SWA_WINDOW,
        page_size: int = _PAGE_SIZE,
    ) -> None:
        self.is_active = True
        self.capacity = capacity
        self.history_length = history_length
        self.token_budget = token_budget
        self.window = window
        self.page_size = page_size
        self.calls: list[tuple[int | None, int | None]] = []

    def resize(self, capacity: int | None, history_length: int | None = None) -> bool:
        self.calls.append((capacity, history_length))
        target_cap = self.capacity if capacity is None else capacity
        target_hist = self.history_length if history_length is None else history_length
        first_page = max(0, self.history_length + 1 - self.window) // self.page_size
        end_page = math.ceil(target_cap / self.page_size)
        if (end_page - first_page) * self.page_size > self.token_budget:
            return False
        self.capacity = target_cap
        self.history_length = target_hist
        return True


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


def _make_split_creator(
    monkeypatch: pytest.MonkeyPatch,
    *,
    mapping: Mapping,
    spec_config: Any,
    draft_pretrained: PretrainedConfig,
    base_kv_cfg: KvCacheConfig,
    mbs: int,
    mnt: int,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    has_kv_connector: bool = False,
    num_draft_layers: int = 3,
    target_slope: int = 47_136,
) -> tuple[KvCacheCreator, ModelConfig]:
    draft_model_config = ModelConfig(pretrained_config=draft_pretrained, mapping=mapping)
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
    creator._kv_connector_manager = object() if has_kv_connector else None
    creator._kv_cache_config = base_kv_cfg
    creator._draft_kv_opt_ins = {}
    creator._draft_config = SimpleNamespace(pretrained_config=draft_pretrained, mapping=mapping)
    creator._model_engine = SimpleNamespace(
        model=SimpleNamespace(model_config=SimpleNamespace(pretrained_config=PretrainedConfig()))
    )
    creator._should_create_separate_draft_kv_cache = lambda: True
    creator._get_draft_kv_model_config = lambda: draft_model_config
    creator._get_draft_tokens_per_block = lambda: _PAGE_SIZE
    creator._get_num_draft_layers = lambda: num_draft_layers
    creator._validate_or_fallback_kv_cache_manager_v2 = lambda cls, *a, **kw: cls
    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor._util.get_kv_cache_manager_cls",
        lambda *a, **kw: KVCacheManagerV2,
    )
    original_per_mgr = KvCacheCreator._per_manager_cache_cost

    def _per_mgr(
        self: KvCacheCreator,
        manager_cls: type,
        model_config: ModelConfig,
        kv_cache_config: KvCacheConfig | None = None,
        *,
        is_draft: bool = False,
        **kw: Any,
    ) -> CacheCost:
        if not is_draft:
            return CacheCost(slope=target_slope, intercept=0)
        return original_per_mgr(
            self,
            manager_cls,
            model_config,
            kv_cache_config,
            is_draft=True,
            **kw,
        )

    monkeypatch.setattr(KvCacheCreator, "_per_manager_cache_cost", _per_mgr)
    return creator, draft_model_config


def _make_runtime_quota_draft_manager(
    *,
    mapping: Mapping,
    mbs: int,
    mnt: int,
    is_disagg: bool,
    disable_overlap_scheduler: bool,
    layer_sizes: list[int],
    attention_windows: list[int | None],
    generation_capacity_headroom: int,
    tokens_per_block: int = _PAGE_SIZE,
    layer_specs: tuple[KVCacheStorageLayerSpec, ...] | None = None,
    has_kv_connector: bool = False,
) -> KVCacheManagerV2:
    manager = object.__new__(KVCacheManagerV2)
    manager.is_draft = True
    manager.mapping = mapping
    manager.is_disagg = is_disagg
    manager._disable_overlap_scheduler = disable_overlap_scheduler
    manager.kv_connector_manager = object() if has_kv_connector else None
    manager.max_batch_size = mbs
    manager.max_num_tokens = mnt
    manager.gen_preemption_headroom = 0
    manager.tokens_per_block = tokens_per_block
    manager._ledger_tokens_per_block = tokens_per_block
    manager.enable_swa_scratch_reuse = False
    manager._generation_kv_capacity_headroom = generation_capacity_headroom
    manager.layer_specs = layer_specs
    manager._get_runtime_cache_size_layer_components = lambda: (
        list(layer_sizes),
        list(attention_windows),
    )
    manager._fixed_region_quota = lambda: 0
    return manager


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
    """Unpaired external one-model drafts advance history without committing blocks."""
    target_mgr = Mock(spec=KVCacheManagerV2)
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=mirror_uses_draft_view,
        can_publish_block_reuse=enable_joint_reuse,
    )
    kv_cache = Mock(
        is_active=True,
        capacity=21922,
        history_length=5632,
        num_committed_tokens=0,
    )
    kv_cache.resize.return_value = True
    draft_mgr.kv_cache_map[1908] = kv_cache
    if enable_joint_reuse:
        draft_mgr.try_commit_blocks = Mock()

    # Use context_remaining_length=0 so unpaired drafts execute the real try_commit_blocks.
    req = SimpleNamespace(
        py_request_id=1908,
        context_current_position=21920,
        context_remaining_length=0,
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
    if not enable_joint_reuse:
        kv_cache.commit.assert_not_called()


@pytest.mark.parametrize(
    "history_length,token_budget,draft_pool_fixes,expected_calls,should_raise",
    [
        pytest.param(
            5632,
            20_000,
            False,
            [(38210, 21920), (21922, 21920), (38210, 21920)],
            False,
            id="tight_budget_releases_stale_window_and_recovers",
        ),
        pytest.param(
            5632,
            40_000,
            False,
            [(38210, 21920)],
            False,
            id="ample_budget_single_combined_resize",
        ),
        pytest.param(
            21920,
            16_000,
            False,
            [(38210, 21920)],
            True,
            id="unchanged_history_raises_without_retry",
        ),
        pytest.param(
            5632,
            18_367,
            False,
            [(38210, 21920), (21922, 21920)],
            True,
            id="budget_too_small_for_shrink_raises_without_grow",
        ),
        pytest.param(
            5632,
            18_368,
            False,
            [(38210, 21920), (21922, 21920), (38210, 21920)],
            False,
            id="exact_post_release_budget_recovers",
        ),
        pytest.param(
            5632,
            16_000,
            True,
            [(21922, 21920)],
            True,
            id="draft_pool_fixes_failure_raises_without_fallback",
        ),
    ],
)
def test_prepare_draft_resources_shrinks_before_grow_when_combined_resize_fails(
    history_length: int,
    token_budget: int,
    draft_pool_fixes: bool,
    expected_calls: list[tuple[int | None, int | None]],
    should_raise: bool,
) -> None:
    """When combined resize fails under held stale pages, fallback runs _resize_draft_context."""
    req = _make_context_req()
    kv_cache = _DraftMirror(
        capacity=21922,
        history_length=history_length,
        token_budget=token_budget,
    )
    draft_mgr = _make_stub_draft_v2_manager(
        mirror_uses_draft_view=False,
        draft_pool_fixes=draft_pool_fixes,
    )
    draft_mgr.kv_cache_map[req.py_request_id] = kv_cache
    batch = SimpleNamespace(context_requests=[req], generation_requests=[])

    if should_raise:
        with pytest.raises(RuntimeError, match="Draft KV cache context resize failed"):
            draft_mgr._prepare_draft_resources(batch)
    else:
        draft_mgr._prepare_draft_resources(batch)
        assert kv_cache.capacity == 38210
        assert kv_cache.history_length == 21920

    assert kv_cache.calls == expected_calls


@pytest.mark.parametrize(
    "mbs,mnt,is_disagg,enable_adp,disable_overlap_scheduler,pp_size,has_kv_connector,"
    "expected_residents,uses_admissible",
    [
        pytest.param(32, 16384, False, True, False, 1, False, 64, True, id="agg_adp_overlap"),
        pytest.param(32, 16384, False, True, True, 1, False, 32, True, id="agg_adp_no_overlap"),
        pytest.param(16, 16384, False, False, False, 2, False, 32, True, id="agg_pp2"),
        pytest.param(32, 16384, False, False, False, 1, True, 64, True, id="agg_kv_connector"),
        pytest.param(32, 256, True, False, False, 1, False, 64, True, id="disagg_gen"),
        pytest.param(32, 16384, False, False, False, 1, False, 32, False, id="agg_tp_non_adp"),
    ],
)
def test_swa_draft_budget_split_scopes_max_admissible_sequences(
    monkeypatch: pytest.MonkeyPatch,
    mbs: int,
    mnt: int,
    is_disagg: bool,
    enable_adp: bool,
    disable_overlap_scheduler: bool,
    pp_size: int,
    has_kv_connector: bool,
    expected_residents: int,
    uses_admissible: bool,
) -> None:
    """GPU budget split uses admissible sequences only where multiple mirror cohorts coexist."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_swa_draft_pretrained()
    mapping = Mapping(
        world_size=4 * pp_size,
        tp_size=4,
        pp_size=pp_size,
        rank=0,
        enable_attention_dp=enable_adp,
    )
    base_kv_cfg = KvCacheConfig(
        enable_block_reuse=not is_disagg,
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=int(95 * _GIB),
        host_cache_size=160 * _GIB,
    )
    creator, _ = _make_split_creator(
        monkeypatch,
        mapping=mapping,
        spec_config=spec_config,
        draft_pretrained=draft_pretrained,
        base_kv_cfg=base_kv_cfg,
        mbs=mbs,
        mnt=mnt,
        is_disagg=is_disagg,
        disable_overlap_scheduler=disable_overlap_scheduler,
        has_kv_connector=has_kv_connector,
    )

    target_gpu_cfg, draft_gpu_cfg = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert draft_gpu_cfg is not None
    draft_gpu = draft_gpu_cfg.max_gpu_total_bytes
    assert draft_gpu is not None
    assert target_gpu_cfg.max_gpu_total_bytes + draft_gpu == base_kv_cfg.max_gpu_total_bytes

    _, draft_host_cfg = creator._split_kv_cache_budget_for_draft("host_cache_size")
    assert draft_host_cfg is not None
    assert draft_host_cfg.host_cache_size == 0

    local_layers = len(mapping.pp_layers(3))
    slot_bytes = local_layers * (512 + 64) * 2 * _PAGE_SIZE
    chunk_slots = math.ceil(mnt / _PAGE_SIZE)
    extra_slots = (1 + min(mbs, chunk_slots)) if uses_admissible else 0
    resume_util = float(np.float32(base_kv_cfg.max_util_for_resume))
    expected_fixed = (
        math.ceil(
            (expected_residents * _DSPARK_WINDOW_SLOTS + chunk_slots + extra_slots) / resume_util
        )
        * slot_bytes
    )
    assert draft_gpu == expected_fixed


def test_eagle3_non_adp_windowed_draft_keeps_single_batch_intercept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-ADP non-PP EAGLE3 separate draft pools keep single-batch SWA sizing."""
    spec_config = Eagle3DecodingConfig(
        max_draft_len=3,
        speculative_model="/unused/eagle3",
    )
    draft_pretrained = PretrainedConfig(
        num_hidden_layers=1,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=11008,
        vocab_size=32000,
        max_position_embeddings=_MAX_SEQ_LEN,
        sliding_window=_SWA_WINDOW,
        torch_dtype=torch.bfloat16,
    )
    mapping = Mapping(world_size=4, tp_size=4, rank=0, enable_attention_dp=False)
    base_kv_cfg = KvCacheConfig(
        enable_block_reuse=False,
        use_kv_cache_manager_v2=True,
        max_gpu_total_bytes=int(95 * _GIB),
    )
    creator, draft_model_config = _make_split_creator(
        monkeypatch,
        mapping=mapping,
        spec_config=spec_config,
        draft_pretrained=draft_pretrained,
        base_kv_cfg=base_kv_cfg,
        mbs=32,
        mnt=4096,
        is_disagg=False,
        disable_overlap_scheduler=False,
        num_draft_layers=1,
    )

    _, draft_gpu_cfg = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
    assert draft_gpu_cfg is not None

    draft_kv_cfg = base_kv_cfg.model_copy(update={"max_attention_window": [_SWA_WINDOW]})
    legacy_slope, legacy_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config,
        mapping,
        num_layers=1,
        tokens_per_block=_PAGE_SIZE,
        kv_cache_config=draft_kv_cfg,
        max_seq_len=_MAX_SEQ_LEN,
        max_batch_size=32,
        max_num_tokens=4096,
        spec_config=spec_config,
        is_draft=True,
        is_disagg=False,
        disable_overlap_scheduler=False,
        use_max_admissible_sequences=False,
    )
    assert legacy_slope == 0
    assert draft_gpu_cfg.max_gpu_total_bytes == legacy_fixed


def test_swa_draft_sizing_includes_prefetch_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``use_max_admissible_sequences`` adds disagg prefetch leases to the exact intercept."""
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
    resume_util = float(np.float32(draft_kv_cfg.max_util_for_resume))
    chunk_slots = math.ceil(256 / _PAGE_SIZE)
    extra_slots = 1 + min(16, chunk_slots)

    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    base_slope, base_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, mapping, **common_kwargs
    )
    assert base_slope == 0
    assert base_fixed == (
        math.ceil((32 * _DSPARK_WINDOW_SLOTS + chunk_slots + extra_slots) / resume_util)
        * _DSPARK_SLOT_BYTES
    )

    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 8)
    prefetched_slope, prefetched_fixed = KVCacheManagerV2.get_cache_size_per_token(
        draft_model_config, mapping, **common_kwargs
    )
    assert prefetched_slope == 0
    assert prefetched_fixed == (
        math.ceil((40 * _DSPARK_WINDOW_SLOTS + chunk_slots + extra_slots) / resume_util)
        * _DSPARK_SLOT_BYTES
    )


def test_swa_draft_layer_specs_applies_max_admissible_sequences_and_extra_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit ``layer_specs`` scale by admissible sequences and add extra slots before rounding."""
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


def test_split_swa_draft_gpu_quota_reconciles_with_runtime_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nonbinding max_tokens keeps the split draft quota while restrictive caps still bind."""
    spec_config = _make_dspark_spec_config()
    draft_pretrained = _make_swa_draft_pretrained()
    mapping = Mapping(world_size=4, tp_size=4, rank=0)
    mbs = 32
    mnt = 256
    fake_dist = SimpleNamespace(allreduce=lambda val, op=None: val)
    monkeypatch.setattr(kvcm.Distributed, "get", classmethod(lambda cls, _mapping: fake_dist))

    _, headroom = kvcm._get_generation_kv_capacity(spec_config, is_draft=True)
    trail = kvcm._draft_slot_trail_tokens(spec_config, is_draft=True, tokens_per_block=_PAGE_SIZE)
    runtime_windows = kvcm._extend_swa_windows_for_reuse([_SWA_WINDOW] * 3, trail, _MAX_SEQ_LEN)
    runtime_mgr = _make_runtime_quota_draft_manager(
        mapping=mapping,
        mbs=mbs,
        mnt=mnt,
        is_disagg=True,
        disable_overlap_scheduler=False,
        layer_sizes=[1152, 1152, 1152],
        attention_windows=runtime_windows,
        generation_capacity_headroom=headroom,
    )

    def _split_and_resolve(max_tokens: int | None) -> tuple[int, int]:
        base_kv_cfg = KvCacheConfig(
            enable_block_reuse=False,
            use_kv_cache_manager_v2=True,
            max_gpu_total_bytes=int(95 * _GIB),
            max_tokens=max_tokens,
        )
        creator, _ = _make_split_creator(
            monkeypatch,
            mapping=mapping,
            spec_config=spec_config,
            draft_pretrained=draft_pretrained,
            base_kv_cfg=base_kv_cfg,
            mbs=mbs,
            mnt=mnt,
            is_disagg=True,
            disable_overlap_scheduler=False,
        )
        _, draft_gpu_cfg = creator._split_kv_cache_budget_for_draft("max_gpu_total_bytes")
        assert draft_gpu_cfg is not None
        assert draft_gpu_cfg.max_gpu_total_bytes is not None
        resolved = runtime_mgr._resolve_gpu_quota_from_config(draft_gpu_cfg)
        return draft_gpu_cfg.max_gpu_total_bytes, resolved

    restrictive_max_tokens = 128
    split_none, quota_none = _split_and_resolve(None)
    split_nonbinding, quota_nonbinding = _split_and_resolve(4_194_304)
    split_restrictive, quota_restrictive = _split_and_resolve(restrictive_max_tokens)

    resume_util = float(np.float32(KvCacheConfig().max_util_for_resume))
    restrictive_context_slots = math.ceil(restrictive_max_tokens / _PAGE_SIZE)
    restrictive_extra_slots = 1 + min(mbs, restrictive_context_slots)
    expected_restrictive = (
        math.ceil(
            (2 * mbs * _DSPARK_WINDOW_SLOTS + restrictive_context_slots + restrictive_extra_slots)
            / resume_util
        )
        * _DSPARK_SLOT_BYTES
    )

    assert split_none == 501_202_944
    assert quota_none == split_none
    assert split_nonbinding == split_none
    assert quota_nonbinding == quota_none
    assert split_restrictive == split_none
    assert quota_restrictive == expected_restrictive < split_none


def test_hybrid_draft_runtime_quota_respects_restrictive_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restrictive max_tokens still caps a hybrid full-plus-SWA draft below its split share."""
    monkeypatch.setattr(kvcm, "disagg_gen_prefetch_leases", lambda **_kw: 0)
    full_layer = KVCacheStorageLayerSpec(
        global_layer_id=0,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=64,
        buffer_roles=(Role.KEY, Role.VALUE),
        sliding_window_size=None,
        num_sink_tokens=0,
    )
    swa_layer = KVCacheStorageLayerSpec(
        global_layer_id=1,
        owner=KVCacheLayerOwner.DRAFT,
        dtype=DataType.BF16,
        num_kv_heads=1,
        head_dim=64,
        buffer_roles=(Role.KEY, Role.VALUE),
        sliding_window_size=256,
        num_sink_tokens=0,
    )
    mapping = Mapping(world_size=1, tp_size=1, rank=0)
    runtime_mgr = _make_runtime_quota_draft_manager(
        mapping=mapping,
        mbs=8,
        mnt=256,
        is_disagg=True,
        disable_overlap_scheduler=False,
        layer_sizes=[256, 256],
        attention_windows=[None, 256],
        generation_capacity_headroom=1,
        tokens_per_block=64,
        layer_specs=(full_layer, swa_layer),
    )

    draft_share = 512 << 20
    restrictive_max_tokens = 4096
    quota_none = runtime_mgr._resolve_gpu_quota_from_config(
        KvCacheConfig(max_gpu_total_bytes=draft_share, max_tokens=None)
    )
    quota_nonbinding = runtime_mgr._resolve_gpu_quota_from_config(
        KvCacheConfig(max_gpu_total_bytes=draft_share, max_tokens=4_194_304)
    )
    quota_restrictive = runtime_mgr._resolve_gpu_quota_from_config(
        KvCacheConfig(max_gpu_total_bytes=draft_share, max_tokens=restrictive_max_tokens)
    )

    max_util_for_resume = KvCacheConfig().max_util_for_resume
    resume_util = float(np.float32(max_util_for_resume))
    swa_window_slots = math.ceil((256 + 1 - 2) / 64) + 1
    swa_context_slots = math.ceil(min(restrictive_max_tokens, 256) / 64)
    swa_extra_slots = 1 + min(8, swa_context_slots)
    expected_fixed = math.ceil(
        (2 * 8 * swa_window_slots + swa_context_slots + swa_extra_slots) / resume_util
    ) * (256 * 64)
    expected_slope = math.ceil((restrictive_max_tokens * 256) / max_util_for_resume)
    expected_restrictive = expected_fixed + expected_slope

    assert quota_none == draft_share
    assert quota_nonbinding == draft_share
    assert quota_restrictive == expected_restrictive < draft_share
