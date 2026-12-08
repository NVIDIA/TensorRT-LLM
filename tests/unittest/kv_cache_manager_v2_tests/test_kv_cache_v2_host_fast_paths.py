# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit and GPU equivalence tests for KV Cache Manager V2 host fast paths."""

from __future__ import annotations

import types
from typing import Optional

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    Role,
    _count_unstarted_local_donors,
    _disagg_prealloc_tokens,
    _donor_skipped_for_rank,
    _remote_donor_min_rank,
    _resolve_gpu_host_numa_node,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import KvCacheConfig
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    BufferConfig,
    DataRole,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)


class _FakeKvCache:
    def __init__(self, capacity: int, history_length: int, *, fail_above: Optional[int] = None):
        self.capacity, self.history_length = capacity, history_length
        self.is_active, self.has_scratch_slots, self.suspended = True, False, False
        self.batch_row: Optional[int] = None
        self.fail_above = fail_above
        self.resize_calls: list[tuple[Optional[int], Optional[int]]] = []

    def resize(self, capacity: Optional[int] = None, history_length: Optional[int] = None) -> bool:
        new_cap = self.capacity if capacity is None else capacity
        new_hist = self.history_length if history_length is None else history_length
        if new_hist < self.history_length or new_cap < new_hist:
            raise ValueError(f"Invalid resize({capacity}, {history_length})")
        if self.fail_above is not None and new_cap > self.fail_above:
            return False
        self.resize_calls.append((capacity, history_length))
        self.capacity, self.history_length = new_cap, new_hist
        return True

    def suspend(self) -> None:
        self.is_active, self.suspended = False, True

    def resume(self, _stream: int) -> bool:
        self.is_active, self.suspended = True, False
        return True


def _make_stub_manager(
    *,
    tpb: int = 32,
    max_seq_len: int = 512,
    max_draft_len: int = 0,
    windows: Optional[list[int]] = None,
) -> KVCacheManagerV2:
    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)

    def noop(*_args: object, **_kwargs: object) -> None:
        return None

    false_attrs = (
        "is_draft enable_block_reuse _has_cp_helix kv_compression_manages_history "
        "enable_swa_scratch_reuse _keep_growth_block"
    ).split()
    none_attrs = (
        "_sharing _fresh_page_fill kv_connector_manager _sparse_kv_offload "
        "_swa_lazy_sync_flag _swa_lazy_shift_cached _disagg_prealloc_tokens_cached"
    ).split()
    dict_attrs = (
        "kv_cache_map _allocated_draft_lens _retained_generation_allocations _inflight_draft_lens "
        "_kept_growth_slack _logical_cap _cpp_cap _prealloc_floor_cpp _synced_hist_block "
        "_deferred_hist_len _disagg_prealloc_credit _disagg_prealloc_inflight_used "
        "_disagg_receive_ready"
    ).split()
    noop_attrs = (
        "_fill_fresh_kv_pages _log_window_crossing _after_shrink "
        "_restore_page_index_bufs try_commit_generation_blocks"
    ).split()
    zero_attrs = (
        "reuse_match_backoff _kv_reserve_draft_tokens num_extra_kv_tokens _shared_draft_block_width"
    ).split()
    mgr.__dict__.update(
        {k: False for k in false_attrs}
        | {k: None for k in none_attrs}
        | {k: {} for k in dict_attrs}
        | {k: noop for k in noop_attrs}
        | {k: 0 for k in zero_attrs}
    )
    mgr.__dict__.update(
        tokens_per_block=tpb,
        max_seq_len=max_seq_len,
        max_draft_len=max_draft_len,
        max_attention_window_vec=windows,
        max_beam_width=1,
        kv_cache_type=CacheType.SELF,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        impl=types.SimpleNamespace(cache_tier_list=[0], any_remote_level_failed=False),
        _stream=types.SimpleNamespace(cuda_stream=0),
        _ensure_generation_beam_width=lambda req, kv: True,
        _effective_draft_len=lambda req: len(req.py_draft_tokens),
        _generation_history_length=lambda req: req.max_beam_num_tokens - 1,
    )
    return mgr


def _make_req(
    req_id: int,
    prompt_len: int = 30,
    num_tokens: int = 30,
    draft_len: int = 0,
    accepted: int = 0,
    state: LlmRequestState = LlmRequestState.GENERATION_IN_PROGRESS,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        py_request_id=req_id,
        prompt_len=prompt_len,
        max_beam_num_tokens=num_tokens,
        py_draft_tokens=[0] * draft_len,
        py_num_accepted_draft_tokens=accepted,
        py_num_accepted_draft_tokens_indices=[],
        py_beam_width=1,
        py_rewind_len=max(0, draft_len - accepted),
        state=state,
        is_dummy_request=False,
        is_first_context_chunk=True,
        py_ctx_pre_resize_cap=None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("tpb", "draft_len", "windows", "backoff", "expected"),
    [
        (128, 0, [512], 0, 1),
        (128, 5, [512], 0, 6),
        (128, 1, [515], 0, 4),
        (128, 3, [512, 600], 0, 89),
        (32, 2, [64], 4, 7),
        (16, 20, [32], 0, 15),
    ],
)
def test_swa_lazy_shift_calculation(tpb, draft_len, windows, backoff, expected):
    mgr = _make_stub_manager(tpb=tpb, max_seq_len=2048, max_draft_len=draft_len, windows=windows)
    mgr.reuse_match_backoff = backoff
    assert mgr._get_swa_lazy_shift() == expected


@pytest.mark.cpu_only
def test_env_helpers_and_numa_fallback(monkeypatch):
    monkeypatch.delenv("TRTLLM_REMOTE_KV_DONOR_MIN_RANK", raising=False)
    monkeypatch.delenv("TRTLLM_KV2_DISAGG_PREALLOC_TOKENS", raising=False)
    assert _remote_donor_min_rank() == 0 and _disagg_prealloc_tokens() == 0
    assert not _donor_skipped_for_rank(Mapping(world_size=4, rank=0, tp_size=4, pp_size=1))

    monkeypatch.setenv("TRTLLM_REMOTE_KV_DONOR_MIN_RANK", "2")
    assert _donor_skipped_for_rank(Mapping(world_size=4, rank=1, tp_size=4, pp_size=1))
    assert not _donor_skipped_for_rank(Mapping(world_size=4, rank=2, tp_size=4, pp_size=1))

    monkeypatch.setenv("TRTLLM_KV2_DISAGG_PREALLOC_TOKENS", "96")
    assert _disagg_prealloc_tokens() == 96

    for var in ("TRTLLM_REMOTE_KV_DONOR_MIN_RANK", "TRTLLM_KV2_DISAGG_PREALLOC_TOKENS"):
        monkeypatch.setenv(var, "-1")
        with pytest.raises(ValueError, match="must be >= 0"):
            _remote_donor_min_rank() if "DONOR" in var else _disagg_prealloc_tokens()

    monkeypatch.setattr(
        torch.cuda, "current_device", lambda: (_ for _ in ()).throw(RuntimeError("no cuda"))
    )
    assert _resolve_gpu_host_numa_node() is None


@pytest.mark.cpu_only
def test_swa_lazy_sync_reduces_resizes_and_preserves_invariants(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV2_SWA_LAZY_SYNC", "1")
    mgr = _make_stub_manager(tpb=32, max_seq_len=256, max_draft_len=3, windows=[64])
    kv = _FakeKvCache(capacity=28, history_length=28)
    mgr.kv_cache_map[1] = kv

    cur_tokens = 28
    for step in range(40):
        accepted = step % 4
        req = _make_req(1, 28, cur_tokens, draft_len=3)
        assert mgr.try_allocate_generation(req) and kv.capacity >= mgr._logical_cap[1]
        cur_tokens += 1 + accepted
        req.max_beam_num_tokens, req.py_num_accepted_draft_tokens = cur_tokens, accepted
        req.py_rewind_len = 3 - accepted
        mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
        assert mgr.get_history_length(req) == cur_tokens - 1
    assert len(kv.resize_calls) < 25

    req = _make_req(1, 28, cur_tokens, draft_len=3)
    prev_logical = mgr._logical_cap[1]
    assert mgr.try_allocate_generation(req) and mgr._logical_cap[1] == prev_logical + 4
    mgr.revert_allocate_generation(req)
    assert mgr._logical_cap[1] == prev_logical

    assert mgr.try_allocate_generation(req)
    req.py_draft_tokens = [0] * 5
    mgr.extend_capacity_for_tokens(req)
    assert mgr._logical_cap[1] == prev_logical + 6 and kv.capacity >= mgr._logical_cap[1]

    mgr.suspend_request(req)
    assert kv.suspended and kv.capacity == prev_logical + 6 and kv.history_length == cur_tokens - 1
    assert 1 not in mgr._logical_cap and 1 not in mgr._deferred_hist_len

    assert kv.resume(0)
    done = _make_req(1, 28, cur_tokens + 1, state=LlmRequestState.GENERATION_COMPLETE)
    assert mgr.try_allocate_generation(done)
    mgr.update_resources(types.SimpleNamespace(generation_requests=[done]))
    assert kv.history_length == cur_tokens and 1 not in mgr._logical_cap


@pytest.mark.cpu_only
def test_disagg_prealloc_credit_consumption_revert_and_fallback(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV2_DISAGG_PREALLOC_TOKENS", "96")
    monkeypatch.setenv("TRTLLM_KV2_SWA_LAZY_SYNC", "0")
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    mgr = _make_stub_manager(tpb=32, max_seq_len=512, max_draft_len=5)
    kv = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[7] = kv
    mgr.prepare_context_cache = lambda req: 0

    assert mgr._prepare_disagg_gen_init_cache(_make_req(7, 100, 100))
    assert kv.capacity == 196 and mgr._disagg_prealloc_credit[7] == 96
    initial_resizes = len(kv.resize_calls)
    for _ in range(16):
        assert mgr.try_allocate_generation(_make_req(7, 100, 100, draft_len=5))
    assert len(kv.resize_calls) == initial_resizes and 7 not in mgr._disagg_prealloc_credit

    mgr.revert_allocate_generation(_make_req(7, 100, 100, draft_len=5))
    assert mgr._disagg_prealloc_credit[7] == 6 and kv.capacity == 196

    kv_tight = _FakeKvCache(capacity=0, history_length=0, fail_above=120)
    mgr.kv_cache_map[8] = kv_tight
    assert mgr._prepare_disagg_gen_init_cache(_make_req(8, 100, 100))
    assert kv_tight.capacity == 100 and 8 not in mgr._disagg_prealloc_credit

    # Speculative rewind with overlap scheduler returns unused slots back to credit without shrinking.
    kv_ov = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[9] = kv_ov
    assert mgr._prepare_disagg_gen_init_cache(_make_req(9, 100, 100))
    assert kv_ov.capacity == 196 and mgr._disagg_prealloc_credit[9] == 96
    s1 = _make_req(9, 100, 100, draft_len=5)
    assert mgr.try_allocate_generation(s1)
    s2 = _make_req(9, 100, 100, draft_len=5)
    assert mgr.try_allocate_generation(s2)
    assert kv_ov.capacity == 196 and mgr._disagg_prealloc_credit[9] == 84
    s1.max_beam_num_tokens, s1.py_num_accepted_draft_tokens, s1.py_rewind_len = 102, 1, 4
    mgr.update_resources(types.SimpleNamespace(generation_requests=[s1]))
    assert kv_ov.capacity == 196 and mgr._disagg_prealloc_credit[9] == 88

    # Prealloc cap must never shrink base_target when base_target already exceeds max_cap.
    kv_near_max = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[101] = kv_near_max
    req_near_max = _make_req(101, 511, 511, draft_len=3)
    assert mgr._prepare_disagg_gen_init_cache(req_near_max)
    assert kv_near_max.capacity == 514 and 101 not in mgr._disagg_prealloc_credit

    # revert_unexecuted_context_chunk must drop prealloc credit when rolling back capacity.
    kv_ctx = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[10] = kv_ctx
    req_ctx = _make_req(10, 100, 100)
    assert mgr._prepare_disagg_gen_init_cache(req_ctx)
    assert 10 in mgr._disagg_prealloc_credit and req_ctx.py_ctx_pre_resize_cap == 0
    mgr.revert_unexecuted_context_chunk(req_ctx)
    assert 10 not in mgr._disagg_prealloc_credit and 10 not in mgr._disagg_prealloc_inflight_used


@pytest.mark.cpu_only
def test_swa_lazy_sync_combined_with_disagg_prealloc_and_gating(monkeypatch):
    monkeypatch.setenv("TRTLLM_KV2_SWA_LAZY_SYNC", "1")
    monkeypatch.setenv("TRTLLM_KV2_DISAGG_PREALLOC_TOKENS", "96")
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    mgr = _make_stub_manager(tpb=32, max_seq_len=512, max_draft_len=3, windows=[64])
    kv = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[11] = kv
    mgr.prepare_context_cache = lambda req: 0

    assert mgr._prepare_disagg_gen_init_cache(_make_req(11, 100, 100))
    assert kv.capacity == 196 and mgr._disagg_prealloc_credit[11] == 96

    # Step 1 enters lazy sync while preserving preallocated blocks across update and revert.
    req = _make_req(11, 100, 100, draft_len=3)
    assert mgr.try_allocate_generation(req)
    assert kv.capacity == 196 and mgr._prealloc_floor_cpp[11] == 196
    mgr.revert_allocate_generation(req)
    assert kv.capacity == 196 and mgr._logical_cap[11] == 100

    assert mgr.try_allocate_generation(req)
    req.max_beam_num_tokens, req.py_num_accepted_draft_tokens, req.py_rewind_len = 102, 1, 2
    mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
    assert kv.capacity == 196 and mgr.get_history_length(req) == 101

    # Overlap scheduler trace under SWA lazy sync: step N+1 allocates before step N updates.
    req_ov1 = _make_req(11, 100, 102, draft_len=3)
    req_ov2 = _make_req(11, 100, 102, draft_len=3)
    assert mgr.try_allocate_generation(req_ov1)
    assert mgr.try_allocate_generation(req_ov2)
    req_ov1.max_beam_num_tokens, req_ov1.py_num_accepted_draft_tokens, req_ov1.py_rewind_len = (
        104,
        1,
        2,
    )
    mgr.update_resources(types.SimpleNamespace(generation_requests=[req_ov1]))
    assert mgr.get_history_length(req_ov1) == 103 and kv.capacity == 196

    # Non-terminal inactive cache clears lazy tracking so the next step resumes cleanly.
    kv.suspend()
    resizes_before = len(kv.resize_calls)
    req_ov2.max_beam_num_tokens, req_ov2.py_num_accepted_draft_tokens, req_ov2.py_rewind_len = (
        105,
        0,
        3,
    )
    mgr.update_resources(types.SimpleNamespace(generation_requests=[req_ov2]))
    assert 11 not in mgr._logical_cap and 11 not in mgr._prealloc_floor_cpp
    assert len(kv.resize_calls) == resizes_before
    assert mgr.try_allocate_generation(_make_req(11, 100, 105, draft_len=1))
    assert kv.is_active and 11 in mgr._logical_cap

    # Subclasses, CROSS caches, and Batch-seated caches must not enter lazy sync.
    class _SubManager(KVCacheManagerV2):
        pass

    sub = _make_stub_manager(tpb=32, max_seq_len=256)
    sub.__class__ = _SubManager
    assert not sub._can_swa_lazy_sync()

    cross = _make_stub_manager(tpb=32, max_seq_len=256)
    cross.kv_cache_type = CacheType.CROSS
    assert not cross._can_swa_lazy_sync()

    konly = _make_stub_manager(tpb=32, max_seq_len=256)
    konly.kv_cache_type = CacheType.SELFKONLY
    assert konly._can_swa_lazy_sync()

    kv_seated = _FakeKvCache(capacity=32, history_length=32)
    kv_seated.batch_row = 0
    mgr.kv_cache_map[12] = kv_seated
    assert mgr.try_allocate_generation(_make_req(12, 32, 32))
    assert 12 not in mgr._logical_cap and kv_seated.capacity == 33

    # First lazy step exceeding preallocated capacity must still preserve pre_capacity on revert.
    kv_small_credit = _FakeKvCache(capacity=98, history_length=96)
    mgr.kv_cache_map[13] = kv_small_credit
    mgr._disagg_prealloc_credit[13] = 2
    req_small = _make_req(13, 96, 96, draft_len=3)
    assert mgr.try_allocate_generation(req_small)
    assert mgr._prealloc_floor_cpp[13] == 98 and kv_small_credit.capacity == 128
    mgr.revert_allocate_generation(req_small)
    assert mgr._logical_cap[13] == 96 and kv_small_credit.capacity == 98

    # Bare instances built via object.__new__ (without __init__) must not raise AttributeError.
    monkeypatch.setenv("TRTLLM_KV2_SWA_LAZY_SYNC", "0")
    bare = object.__new__(KVCacheManagerV2)
    bare.kv_cache_map = {99: _FakeKvCache(capacity=32, history_length=32)}
    assert not bare._can_swa_lazy_sync()
    assert bare.get_history_length(_make_req(99, 32, 32)) == 32
    bare._clear_deferred_tracking(99)


@pytest.mark.cpu_only
def test_remote_donor_min_rank_colocated_counting(monkeypatch):
    import socket

    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod

    monkeypatch.setenv("TRTLLM_REMOTE_KV_DONOR_MIN_RANK", "2")
    host = socket.gethostname()

    # Simulate 4 co-located ranks on this host (ranks 0-1 skipped, ranks 2-3 donating) + 2 remote.
    unstarted_entries = [
        (host, False, False),
        (host, False, False),
        (host, True, False),
        (host, True, False),
        ("other-node", True, False),
        ("other-node", True, False),
    ]
    sent_unstarted: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        kv2_mod.Distributed,
        "get",
        staticmethod(
            lambda _m: types.SimpleNamespace(
                allgather=lambda v: (sent_unstarted.append(v), unstarted_entries)[1]
            )
        ),
    )
    for rank in range(4):
        m = Mapping(world_size=6, rank=rank, tp_size=6, pp_size=1)
        assert _count_unstarted_local_donors(m, donation_started=False) == 2
        assert sent_unstarted[-1] == (host, rank >= 2, False)

    started_entries = [
        (host, False, False),
        (host, False, False),
        (host, True, True),
        (host, True, True),
    ]
    sent_started: list[tuple[str, bool, bool]] = []
    monkeypatch.setattr(
        kv2_mod.Distributed,
        "get",
        staticmethod(
            lambda _m: types.SimpleNamespace(
                allgather=lambda v: (sent_started.append(v), started_entries)[1]
            )
        ),
    )
    for rank in range(4):
        m = Mapping(world_size=4, rank=rank, tp_size=4, pp_size=1)
        assert _count_unstarted_local_donors(m, donation_started=(rank >= 2)) == 0
        assert sent_started[-1] == (host, rank >= 2, rank >= 2)


@pytest.mark.cpu_only
def test_host_numa_fallback_and_early_donor_rank_gate_wiring(monkeypatch):
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod
    from tensorrt_llm._torch.pyexecutor.kv_cache import remote_donor as remote_donor_mod

    # 1. Verify KVCacheManagerV2.__init__ host-tier NUMA wiring for fallback vs strict mode.
    class _CapturedConfig(Exception):
        def __init__(self, config, mgr):
            self.config = config
            self.mgr = mgr

    def capture_alloc(self, config, **_kwargs):
        raise _CapturedConfig(config, self)

    monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", capture_alloc)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(kv2_mod, "_resolve_gpu_host_numa_node", lambda: 0)

    def build_and_capture() -> tuple[object, KVCacheManagerV2]:
        try:
            KVCacheManagerV2(
                KvCacheConfig(
                    max_gpu_total_bytes=64 << 20,
                    host_cache_size=32 << 20,
                    host_cache_bind_to_gpu_numa_node=True,
                ),
                CacheType.SELF,
                num_layers=1,
                num_kv_heads=2,
                head_dim=64,
                tokens_per_block=16,
                max_seq_len=128,
                max_batch_size=2,
                mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
                dtype=DataType.HALF,
                vocab_size=1024,
                execution_stream=types.SimpleNamespace(cuda_stream=0),
            )
        except _CapturedConfig as caught:
            return caught.config, caught.mgr
        raise AssertionError("Expected _allocate_cache_pools to capture config")

    monkeypatch.setenv("TRTLLM_KV2_HOST_NUMA_FALLBACK", "1")
    monkeypatch.setattr(
        kv2_mod,
        "_host_tier_numa_node",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("strict path must not run")),
    )
    cfg_fb, mgr_fb = build_and_capture()
    assert cfg_fb.host_mem_backing is not None
    assert cfg_fb.host_mem_backing.numa_node == 0
    assert cfg_fb.host_mem_backing.allow_remote_numa_fallback is True
    assert mgr_fb._donation_prefers_gpu_node is True

    monkeypatch.delenv("TRTLLM_KV2_HOST_NUMA_FALLBACK", raising=False)
    strict_calls: list[int] = []
    monkeypatch.setattr(
        kv2_mod, "_host_tier_numa_node", lambda quota, _m: (strict_calls.append(quota), 0)[1]
    )
    cfg_strict, mgr_strict = build_and_capture()
    assert len(strict_calls) == 1
    assert cfg_strict.host_mem_backing is not None
    assert cfg_strict.host_mem_backing.numa_node == 0
    assert cfg_strict.host_mem_backing.allow_remote_numa_fallback is False
    assert mgr_strict._donation_prefers_gpu_node is False

    # 2. Verify KvCacheCreator._start_remote_donation early rank gate with min_rank=2.
    monkeypatch.setenv("TRTLLM_REMOTE_KV_DONOR_MIN_RANK", "2")
    started_calls: list[dict[str, object]] = []

    class _FakeDonor:
        def __init__(self):
            self.wait_calls = 0

        def wait_started(self):
            self.wait_calls += 1

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        remote_donor_mod,
        "start_donation",
        lambda cfg, dev, **kw: (started_calls.append({"dev": dev, **kw}), _FakeDonor())[1],
    )
    remote_cfg = types.SimpleNamespace(donor=types.SimpleNamespace(size=1 << 20))

    creator_r1 = object.__new__(KvCacheCreator)
    creator_r1._kv_cache_config = types.SimpleNamespace(
        remote_cache_config=remote_cfg,
        host_cache_bind_to_gpu_numa_node=False,
        host_cache_size=0,
    )
    creator_r1._mapping = Mapping(world_size=4, rank=1, tp_size=4, pp_size=1)
    creator_r1._remote_donor = None
    creator_r1._start_remote_donation()
    assert creator_r1._remote_donor is None and not started_calls

    creator_r2 = object.__new__(KvCacheCreator)
    creator_r2._kv_cache_config = types.SimpleNamespace(
        remote_cache_config=remote_cfg,
        host_cache_bind_to_gpu_numa_node=True,
        host_cache_size=32 << 20,
    )
    creator_r2._mapping = Mapping(world_size=4, rank=2, tp_size=4, pp_size=1)
    creator_r2._remote_donor = None
    monkeypatch.setenv("TRTLLM_KV2_HOST_NUMA_FALLBACK", "1")
    creator_r2._start_remote_donation()
    assert isinstance(creator_r2._remote_donor, _FakeDonor)
    assert creator_r2._remote_donor.wait_calls == 1
    assert started_calls == [{"dev": 0, "prefer_gpu_numa_node": True}]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("window_size", [64, 70])
def test_gpu_swa_lazy_sync_bitwise_equivalent_to_default(monkeypatch, window_size):
    from cuda.bindings import driver as drv

    def run_trace(lazy_sync: bool) -> tuple[int, list[bytes]]:
        monkeypatch.setenv("TRTLLM_KV2_SWA_LAZY_SYNC", "1" if lazy_sync else "0")
        mgr = KVCacheManagerV2(
            KvCacheConfig(
                max_gpu_total_bytes=64 << 20,
                host_cache_size=0,
                enable_block_reuse=False,
                max_attention_window=[window_size, 512],
            ),
            CacheType.SELF,
            num_layers=2,
            num_kv_heads=2,
            head_dim=64,
            tokens_per_block=16,
            max_seq_len=256,
            max_batch_size=2,
            mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
            dtype=DataType.HALF,
            vocab_size=1024,
            max_draft_len=3,
        )
        try:
            kv = mgr.impl.create_kv_cache(id=1)
            kv.stop_committing()
            assert kv.resume(mgr._stream.cuda_stream) and kv.resize(20, 20)
            mgr.kv_cache_map[1] = kv
            mgr.index_mapper.add_new_sequence(1)
            base_addr = int(mgr.impl.get_mem_pool_base_address(0, Role.KEY))
            stride = int(mgr.impl.get_page_stride(0, Role.KEY))
            key_bytes = mgr.get_layer_bytes_per_token(0, Role.KEY) * 16
            written_blocks: set[int] = set()
            cur_tokens = 20
            for step in range(36):
                accepted = step % 4
                req = _make_req(1, 20, cur_tokens, draft_len=3)
                assert mgr.try_allocate_generation(req)
                swa_indices = list(kv.get_base_page_indices(0))
                first_live = max(0, (cur_tokens - window_size) // 16)
                last_live = (cur_tokens - 1) // 16
                for blk in range(first_live, last_live + 1):
                    assert swa_indices[blk] >= 0
                    if blk not in written_blocks:
                        payload = torch.full((key_bytes,), (blk * 29 + 7) & 0xFF, dtype=torch.uint8)
                        (err,) = drv.cuMemcpyHtoDAsync(
                            base_addr + int(swa_indices[blk]) * stride,
                            payload.data_ptr(),
                            key_bytes,
                            mgr._stream.cuda_stream,
                        )
                        assert err == drv.CUresult.CUDA_SUCCESS
                        written_blocks.add(blk)
                cur_tokens += 1 + accepted
                req.max_beam_num_tokens, req.py_num_accepted_draft_tokens = cur_tokens, accepted
                req.py_rewind_len = 3 - accepted
                mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
            done = _make_req(1, 20, cur_tokens, state=LlmRequestState.GENERATION_COMPLETE)
            mgr.update_resources(types.SimpleNamespace(generation_requests=[done]))
            final_hist = kv.history_length
            swa_indices = list(kv.get_base_page_indices(0))
            first_live = max(0, (final_hist - window_size) // 16)
            assert first_live > 0 and all(swa_indices[b] < 0 for b in range(first_live))
            live_bytes: list[bytes] = []
            readback = torch.empty((key_bytes,), dtype=torch.uint8)
            for blk in range(first_live, (final_hist - 1) // 16 + 1):
                assert swa_indices[blk] >= 0
                (err,) = drv.cuMemcpyDtoHAsync(
                    readback.data_ptr(),
                    base_addr + int(swa_indices[blk]) * stride,
                    key_bytes,
                    mgr._stream.cuda_stream,
                )
                assert err == drv.CUresult.CUDA_SUCCESS
                mgr._stream.synchronize()
                live_bytes.append(bytes(readback.tolist()))
            mgr._remove_kv_cache(1)
            return final_hist, live_bytes
        finally:
            mgr.shutdown()

    assert run_trace(lazy_sync=True) == run_trace(lazy_sync=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_cpp_fast_paths_commit_evict_restore_bitwise():
    from cuda.bindings import driver as drv

    tpb, buf_bytes, role = 16, 4096, DataRole("k")
    # Two distinct pool groups (full attention + SWA) so SlotIds overlap across LifeCycleIds
    # and recycled slots carry distinct readyEvents during KvCache::resize().
    cfg = KVCacheManagerConfig(
        tokens_per_block=tpb,
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role=role, size=buf_bytes)]),
            AttentionLayerConfig(
                layer_id=1,
                buffers=[BufferConfig(role=role, size=buf_bytes)],
                sliding_window_size=64,
            ),
        ],
        cache_tiers=[
            GpuCacheTierConfig(quota=64 * buf_bytes),
            HostCacheTierConfig(quota=256 * buf_bytes),
        ],
    )
    mgr = KVCacheManager(cfg)
    stream = torch.cuda.Stream()
    try:
        # Warm and release two caches on distinct lifecycles to populate recycled SlotIds with events.
        for warmup_id in (100, 101):
            warm = mgr.create_kv_cache(id=warmup_id)
            assert warm.resume(stream.cuda_stream) and warm.resize(8 * tpb, 8 * tpb)
            warm.close()

        base0, stride0 = mgr.get_mem_pool_base_address(0, role), mgr.get_page_stride(0, role)
        base1, stride1 = mgr.get_mem_pool_base_address(1, role), mgr.get_page_stride(1, role)
        tokens = list(range(1, 1 + 16 * tpb))
        kvc = mgr.create_kv_cache(id=1, input_tokens=tokens)
        assert kvc.resume(stream.cuda_stream) and kvc.resize(len(tokens), len(tokens))
        expected0 = [
            torch.full((buf_bytes,), (i * 17 + 3) & 0xFF, dtype=torch.uint8) for i in range(16)
        ]
        expected1 = [
            torch.full((buf_bytes,), (i * 23 + 11) & 0xFF, dtype=torch.uint8) for i in range(16)
        ]
        for i, page_idx in enumerate(kvc.get_base_page_indices(0)):
            (err,) = drv.cuMemcpyHtoDAsync(
                int(base0) + int(page_idx) * int(stride0),
                expected0[i].data_ptr(),
                buf_bytes,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
        initial1 = [int(idx) for idx in kvc.get_base_page_indices(1)]
        assert len(initial1) == 16 and all(idx >= 0 for idx in initial1[12:16])
        for i in range(12, 16):
            (err,) = drv.cuMemcpyHtoDAsync(
                int(base1) + initial1[i] * int(stride1),
                expected1[i].data_ptr(),
                buf_bytes,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
        kvc.commit(tokens, is_end=False)
        kvc.suspend()

        filler = mgr.create_kv_cache(id=2)
        assert filler.resume(stream.cuda_stream) and filler.resize(30 * tpb, 30 * tpb)
        filler.close()

        assert kvc.resume(stream.cuda_stream)
        restored0 = [int(idx) for idx in kvc.get_base_page_indices(0)]
        assert len(restored0) == 16 and all(idx >= 0 for idx in restored0)
        readback = torch.empty((buf_bytes,), dtype=torch.uint8)
        for i, page_idx in enumerate(restored0):
            (err,) = drv.cuMemcpyDtoHAsync(
                readback.data_ptr(),
                int(base0) + page_idx * int(stride0),
                buf_bytes,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
            stream.synchronize()
            assert torch.equal(readback, expected0[i])
        restored1 = [int(idx) for idx in kvc.get_base_page_indices(1)]
        assert len(restored1) == 16 and all(idx >= 0 for idx in restored1[12:16])
        for i in range(12, 16):
            (err,) = drv.cuMemcpyDtoHAsync(
                readback.data_ptr(),
                int(base1) + restored1[i] * int(stride1),
                buf_bytes,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
            stream.synchronize()
            assert torch.equal(readback, expected1[i])
        kvc.close()

        reused = mgr.create_kv_cache(id=3, input_tokens=tokens)
        assert reused.num_committed_tokens == len(tokens) and reused.resume(stream.cuda_stream)
        reused.close()
    finally:
        mgr.shutdown()
