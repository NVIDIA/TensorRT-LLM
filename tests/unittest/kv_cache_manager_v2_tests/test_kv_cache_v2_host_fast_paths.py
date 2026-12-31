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

import sys
import types
from collections import deque
from typing import Any, Optional

import pytest
import torch
from pydantic import ValidationError

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    Role,
    _count_unstarted_local_donors,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings import DataType
from tensorrt_llm.bindings.internal.batch_manager import CacheType
from tensorrt_llm.llmapi.llm_args import (
    CapacitySchedulerPolicy,
    KvCacheConfig,
    MTPDecodingConfig,
    RemoteCacheConfig,
    RemoteDonorConfig,
)
from tensorrt_llm.mapping import Mapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import (
    AttentionLayerConfig,
    AttnLifeCycle,
    BufferConfig,
    CacheLevel,
    CacheTier,
    DataRole,
    GpuCacheTierConfig,
    HostCacheTierConfig,
    KVCacheManager,
    KVCacheManagerConfig,
)


class _FakeKvCache:
    def __init__(
        self,
        capacity: int,
        history_length: int,
        *,
        fail_above: Optional[int] = None,
        tokens_per_block: int = 32,
    ):
        self.capacity, self.history_length = capacity, history_length
        self.tokens_per_block = tokens_per_block
        self.is_active, self.has_scratch_slots, self.suspended = True, False, False
        self.batch_row: Optional[int] = None
        self.fail_above = fail_above
        self.resize_calls: list[tuple[Optional[int], Optional[int]]] = []

    @property
    def num_blocks(self) -> int:
        return (self.capacity + self.tokens_per_block - 1) // self.tokens_per_block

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
    windows: Optional[list[Optional[int]]] = None,
    sink_tokens: int = 0,
    defer_decode_resize: bool = False,
    disagg_gen_prealloc_tokens: int = 0,
) -> KVCacheManagerV2:
    mgr = KVCacheManagerV2.__new__(KVCacheManagerV2)

    def noop(*_args: object, **_kwargs: object) -> None:
        return None

    false_attrs = (
        "is_draft enable_block_reuse _has_cp_helix kv_compression_manages_history "
        "enable_swa_scratch_reuse _keep_growth_block _enable_kv_pool_rebalance "
        "_disagg_prealloc_warned"
    ).split()
    none_attrs = (
        "_sharing _fresh_page_fill kv_connector_manager _sparse_kv_offload _swa_life_cycles_cached"
    ).split()
    dict_attrs = (
        "kv_cache_map _allocated_draft_lens _retained_generation_allocations _inflight_draft_lens "
        "_kept_growth_slack _logical_cap _cpp_cap _prealloc_floor_cpp _next_swa_sync_hist "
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
    life_cycles = [
        AttnLifeCycle.make(w, sink_tokens if w is not None else None, tpb)
        for w in (windows if windows is not None else [None])
    ]
    mgr.__dict__.update(
        tokens_per_block=tpb,
        _ledger_tokens_per_block=tpb,
        _generation_kv_capacity_headroom=1,
        _disagg_completion_pool_counts={},
        _disagg_completion_limits={},
        _completion_dummy_limits={},
        _completion_waiter=None,
        max_seq_len=max_seq_len,
        _lazy_max_cap=max_seq_len,
        max_draft_len=max_draft_len,
        max_total_draft_tokens=max_draft_len,
        max_attention_window_vec=windows,
        _layer_group_life_cycles=life_cycles,
        max_beam_width=1,
        kv_cache_type=CacheType.SELF,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        impl=types.SimpleNamespace(cache_tier_list=[0], any_remote_level_failed=False),
        _stream=types.SimpleNamespace(cuda_stream=0),
        _ensure_generation_beam_width=lambda req, kv: True,
        _effective_draft_len=lambda req: len(req.py_draft_tokens),
        _generation_history_length=lambda req: req.max_beam_num_tokens - 1,
        _defer_decode_resize_flag=None if defer_decode_resize else False,
        _disagg_prealloc_tokens_cached=disagg_gen_prealloc_tokens,
    )
    return mgr


def _make_req(
    req_id: int,
    prompt_len: int = 30,
    num_tokens: int = 30,
    draft_len: int = 0,
    accepted: int = 0,
    state: LlmRequestState = LlmRequestState.GENERATION_IN_PROGRESS,
    max_new_tokens: int = 512,
) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        py_request_id=req_id,
        prompt_len=prompt_len,
        max_beam_num_tokens=num_tokens,
        max_new_tokens=max_new_tokens,
        py_draft_tokens=[0] * draft_len,
        py_num_accepted_draft_tokens=accepted,
        py_num_accepted_draft_tokens_indices=[],
        py_beam_width=1,
        py_rewind_len=max(0, draft_len - accepted),
        state=state,
        is_dummy=False,
        is_dummy_request=False,
        is_generation_only_request=True,
        is_first_context_chunk=True,
        is_disagg_generation_transmission_complete=False,
        py_ctx_pre_resize_cap=None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("tpb", "windows", "sink_tokens", "history", "expected_next"),
    [
        (16, [None], 0, 20, sys.maxsize),
        (16, [64], 0, 20, 79),
        (16, [64], 0, 78, 79),
        (16, [64], 0, 79, 95),
        (16, [64], 16, 78, 95),
        (16, [64], 16, 79, 95),
        (16, [70], 0, 20, 85),
        (128, [512, 600], 0, 520, 639),
        (128, [512, 600], 0, 639, 727),
        (128, [512, 600], 0, 727, 767),
    ],
)
def test_swa_next_stale_history_exact_multi_window(
    tpb: int,
    windows: list[Optional[int]],
    sink_tokens: int,
    history: int,
    expected_next: int,
) -> None:
    mgr = _make_stub_manager(tpb=tpb, max_seq_len=2048, windows=windows, sink_tokens=sink_tokens)
    assert mgr._next_swa_stale_history(history) == expected_next


@pytest.mark.cpu_only
def test_kv_cache_and_remote_donor_config_validation() -> None:
    donor_default = RemoteDonorConfig(size=1 << 30)
    assert donor_default.ranks is None
    assert RemoteDonorConfig(size=1 << 30, ranks=None).ranks is None
    assert RemoteDonorConfig(size=1 << 30, ranks=[0, 2, 4, 6]).ranks == [0, 2, 4, 6]
    for bad_ranks in ([], [2, 2], [-1], [True], 2):
        with pytest.raises(ValidationError):
            RemoteDonorConfig(size=1 << 30, ranks=bad_ranks)

    default_cfg = KvCacheConfig()
    assert not hasattr(default_cfg, "defer_decode_resize")
    assert default_cfg.disagg_gen_prealloc_tokens == 0

    for v2 in (True, "auto"):
        cfg = KvCacheConfig(
            use_kv_cache_manager_v2=v2,
            disagg_gen_prealloc_tokens=96,
        )
        assert cfg.disagg_gen_prealloc_tokens == 96

    with pytest.raises(ValidationError):
        KvCacheConfig(defer_decode_resize=True)
    with pytest.raises(ValidationError, match="disagg_gen_prealloc_tokens requires"):
        KvCacheConfig(use_kv_cache_manager_v2=False, disagg_gen_prealloc_tokens=96)
    with pytest.raises(ValidationError):
        KvCacheConfig(disagg_gen_prealloc_tokens=-1)
    with pytest.raises(ValidationError):
        KvCacheConfig(disagg_gen_prealloc_tokens=True)


@pytest.mark.cpu_only
def test_swa_lazy_sync_reduces_resizes_and_preserves_invariants() -> None:
    mgr = _make_stub_manager(
        tpb=32, max_seq_len=256, max_draft_len=3, windows=[64], defer_decode_resize=True
    )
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
        resizes_before_update = len(kv.resize_calls)
        mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
        if step == 0:
            # _next_swa_sync_hist is seeded from native history_length on lazy-mode entry,
            # avoiding a redundant first-step history-only native resize.
            assert len(kv.resize_calls) == resizes_before_update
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

    # Refusal path: growth beyond pool capacity returns False without corrupting tracking.
    kv_refuse = _FakeKvCache(capacity=32, history_length=30, fail_above=32)
    mgr.kv_cache_map[2] = kv_refuse
    assert not mgr.try_allocate_generation(_make_req(2, 30, 30, draft_len=3))
    assert 2 not in mgr._logical_cap and kv_refuse.capacity == 32

    # Recovery path when stale-history flush succeeds but retry growth still fails:
    # native history and next-sync boundary advance, logical/cpp capacity stay unchanged,
    # and a subsequent retry once memory frees succeeds cleanly.
    kv_flush_refuse = _FakeKvCache(capacity=64, history_length=32, fail_above=64)
    mgr.kv_cache_map[3] = kv_flush_refuse
    mgr._logical_cap[3] = 63
    mgr._cpp_cap[3] = 64
    mgr._deferred_hist_len[3] = 62
    mgr._next_swa_sync_hist[3] = mgr._next_swa_stale_history(32)
    retry_req = _make_req(3, 32, 62, draft_len=3)
    assert not mgr.try_allocate_generation(retry_req)
    assert kv_flush_refuse.history_length == 62 and kv_flush_refuse.capacity == 64
    assert mgr._logical_cap[3] == 63 and mgr._cpp_cap[3] == 64
    assert 3 not in mgr._deferred_hist_len
    assert mgr._next_swa_sync_hist[3] == mgr._next_swa_stale_history(62)
    kv_flush_refuse.fail_above = None
    assert mgr.try_allocate_generation(retry_req)
    assert kv_flush_refuse.capacity == 96 and mgr._cpp_cap[3] == 96 and mgr._logical_cap[3] == 67

    mgr.suspend_request(req)
    assert kv.suspended and kv.capacity == prev_logical + 6 and kv.history_length == cur_tokens - 1
    assert 1 not in mgr._logical_cap and 1 not in mgr._deferred_hist_len

    assert kv.resume(0)
    done = _make_req(1, 28, cur_tokens + 1, state=LlmRequestState.GENERATION_COMPLETE)
    assert mgr.try_allocate_generation(done)
    mgr.update_resources(types.SimpleNamespace(generation_requests=[done]))
    assert kv.history_length == cur_tokens and 1 not in mgr._logical_cap


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure_mode",
    ["resize", "beam_width", "retained_extra", "deferred", "already_active", "resume_refused"],
)
def test_try_allocate_generation_records_prior_active_state_without_premature_suspend(
    failure_mode: str,
) -> None:
    """Post-resume refusals stay active for retries and record the prior active state."""
    is_deferred = failure_mode == "deferred"
    mgr = _make_stub_manager(
        tpb=32,
        max_seq_len=512,
        max_draft_len=3 if failure_mode == "retained_extra" else 0,
        windows=[64] if is_deferred else None,
        defer_decode_resize=is_deferred,
    )
    kv = _FakeKvCache(capacity=32, history_length=32, fail_above=32)
    kv.is_active = failure_mode == "already_active"
    kv.suspended = not kv.is_active
    if failure_mode == "resume_refused":
        kv.resume = lambda _stream: False
    if failure_mode == "beam_width":
        mgr._ensure_generation_beam_width = lambda _req, _kv: False
    if failure_mode == "retained_extra":
        mgr._retained_generation_allocations[7] = 1
    mgr.kv_cache_map[7] = kv

    req = _make_req(
        7,
        prompt_len=32,
        num_tokens=32,
        draft_len=3 if failure_mode == "retained_extra" else 0,
    )
    assert not mgr.try_allocate_generation(req)
    assert mgr._last_gen_alloc_was_active is (failure_mode == "already_active")
    assert kv.is_active is (failure_mode != "resume_refused")
    assert kv.suspended is (failure_mode == "resume_refused")
    if failure_mode == "retained_extra":
        assert mgr._retained_generation_allocations[7] == 1

    # Missing cache also records an inactive prior state on refusal.
    assert not mgr.try_allocate_generation(_make_req(99, prompt_len=32, num_tokens=32))
    assert mgr._last_gen_alloc_was_active is False


@pytest.mark.cpu_only
def test_scheduler_rollback_with_real_manager_preserves_host_decodes_and_detects_deadlock() -> None:
    """Real manager+scheduler rollback avoids false recompute-pause and trips deadlock detection."""
    mgr = _make_stub_manager(tpb=32, max_seq_len=512)
    kv0 = _FakeKvCache(capacity=32, history_length=32, fail_above=32)
    kv0.is_active, kv0.suspended = False, True
    kv1 = _FakeKvCache(capacity=32, history_length=32, fail_above=32)
    kv1.is_active, kv1.suspended = False, True
    mgr.kv_cache_map[0] = kv0
    mgr.kv_cache_map[1] = kv1
    mgr.__dict__.update(
        dkv=None,
        enable_joint_kv_cache_reuse=False,
        can_share_inflight_prefix=False,
        _reserves_completion=False,
        _reserves_disagg_completion=False,
        _can_evict=True,
        _only_remote_below_gpu=False,
        _pending_preemption={},
        _deferred_closes=deque(),
        inforward_snapshot_rows=0,
        index_mapper=None,
        impl=types.SimpleNamespace(
            cache_tier_list=[CacheTier.GPU_MEM, CacheTier.HOST_MEM],
            any_remote_level_failed=False,
        ),
        # Only req 0 has HELD GPU pages when suspended; req 1's pages are on host.
        _get_storage_statistics=lambda _lvl: [
            types.SimpleNamespace(evictable=0 if kv0.is_active else kv0.num_blocks)
        ],
        free_resources=lambda req, pin_on_release=False: mgr.kv_cache_map.pop(
            req.py_request_id, None
        ),
    )

    def _make_sched_gen_req(req_id: int) -> types.SimpleNamespace:
        req = _make_req(req_id, prompt_len=32, num_tokens=32)
        req.__dict__.update(
            request_id=req_id,
            state_value=LlmRequestState.GENERATION_IN_PROGRESS.value,
            is_finished=False,
            is_context_init_state=False,
            is_generation_in_progress_state=True,
            is_generation_to_complete_state=False,
            is_context_only_request=False,
            is_first_context_chunk=False,
            is_generation_only_request=False,
            context_current_position=32,
            prepopulated_prompt_len=0,
            num_draft_tokens=0,
            has_draft_tokens=False,
            lora_task_id=None,
            py_batch_idx=5,
            py_csa2_remote_tail_mode=None,
            py_encoder_output_ready_event=None,
            py_multimodal_data=None,
            py_prompt_embeds=None,
            py_connector_prefix_start=None,
            kv_cache_retention_config=None,
            py_lora_ckpt_source=None,
            get_beam_width_by_iter=lambda for_next_iteration=False: 1,
            get_num_tokens=lambda beam=0: 32,
        )
        return req

    sched = KVCacheV2Scheduler(
        max_batch_size=4,
        max_num_tokens=1000,
        kv_cache_manager=mgr,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        enable_prefix_aware_scheduling=False,
        enable_recompute_pause=True,
        native_generation_admission=False,
    )
    sched._DEADLOCK_STALL_ITERS = 3
    reqs = [_make_sched_gen_req(0), _make_sched_gen_req(1)]

    for step in range(1, sched._DEADLOCK_STALL_ITERS):
        out = sched.schedule_request(reqs, set())
        assert out.generation_requests == []
        assert out.paused_requests == []
        assert out.recompute_paused_requests == []
        assert out.failed_requests == []
        assert not kv0.is_active and kv0.suspended
        assert reqs[0].py_batch_idx is None
        assert 1 in mgr.kv_cache_map
        assert sched._stalled_schedules == step

    final = sched.schedule_request(reqs, set())
    assert final.recompute_paused_requests == []
    assert [req.py_request_id for req in final.failed_requests] == [1]


@pytest.mark.cpu_only
def test_disagg_prealloc_credit_consumption_revert_fallback_and_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    mgr = _make_stub_manager(
        tpb=32, max_seq_len=512, max_draft_len=5, disagg_gen_prealloc_tokens=96
    )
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

    # Speculative rewind with overlap scheduler: use distinct per-step credit amounts (6 then 0)
    # so popping FIFO vs LIFO produces distinguishable capacity/credit outcomes.
    mgr_fifo = _make_stub_manager(
        tpb=32, max_seq_len=512, max_draft_len=5, disagg_gen_prealloc_tokens=6
    )
    mgr_fifo.prepare_context_cache = lambda req: 0
    kv_ov = _FakeKvCache(capacity=0, history_length=0)
    mgr_fifo.kv_cache_map[9] = kv_ov
    assert mgr_fifo._prepare_disagg_gen_init_cache(_make_req(9, 100, 100))
    assert kv_ov.capacity == 106 and mgr_fifo._disagg_prealloc_credit[9] == 6
    s1 = _make_req(9, 100, 100, draft_len=5)
    assert mgr_fifo.try_allocate_generation(s1)  # consumes all 6 credits, capacity stays 106
    assert kv_ov.capacity == 106 and 9 not in mgr_fifo._disagg_prealloc_credit
    s2 = _make_req(9, 100, 100, draft_len=5)
    assert mgr_fifo.try_allocate_generation(s2)  # consumes 0 credits, grows capacity to 112
    assert kv_ov.capacity == 112
    # Finishing s1 with 4 unused slots pops s1's 6-credit entry (FIFO) and restores 4 credits
    # without shrinking; popping s2's 0-credit entry (LIFO) would shrink kv_ov to 108.
    s1.max_beam_num_tokens, s1.py_num_accepted_draft_tokens, s1.py_rewind_len = 102, 1, 4
    mgr_fifo.update_resources(types.SimpleNamespace(generation_requests=[s1]))
    assert kv_ov.capacity == 112 and mgr_fifo._disagg_prealloc_credit[9] == 4

    # base_target holds no draft tokens, as the first decode step reserves its own, so a prompt
    # near max_seq_len still takes the one token of credit left below max_cap.
    kv_near_max = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[101] = kv_near_max
    req_near_max = _make_req(101, 511, 511, draft_len=3)
    assert mgr._prepare_disagg_gen_init_cache(req_near_max)
    assert kv_near_max.capacity == 512 and mgr._disagg_prealloc_credit[101] == 1

    # Prealloc cap must never shrink base_target when base_target already exceeds max_cap.
    kv_over_cap = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[102] = kv_over_cap
    assert mgr._prepare_disagg_gen_init_cache(_make_req(102, 514, 514))
    assert kv_over_cap.capacity == 514 and 102 not in mgr._disagg_prealloc_credit

    # revert_unexecuted_context_chunk must drop prealloc credit and release extra capacity.
    kv_ctx = _FakeKvCache(capacity=0, history_length=0)
    mgr.kv_cache_map[10] = kv_ctx
    req_ctx = _make_req(10, 100, 100)
    assert mgr._prepare_disagg_gen_init_cache(req_ctx)
    assert kv_ctx.capacity == 196 and 10 in mgr._disagg_prealloc_credit
    assert req_ctx.py_ctx_pre_resize_cap == 0
    mgr.revert_unexecuted_context_chunk(req_ctx)
    assert kv_ctx.capacity == kv_ctx.history_length == 100
    assert 10 not in mgr._disagg_prealloc_credit and 10 not in mgr._disagg_prealloc_inflight_used

    # Ineligible generation workers must skip preallocation and log a warning once on rank 0.
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod

    warnings: list[str] = []
    monkeypatch.setattr(kv2_mod.logger, "warning", lambda msg, *a, **kw: warnings.append(str(msg)))

    for attr, val, expected_reason in (
        ("enable_block_reuse", True, "enable_block_reuse=True"),
        ("is_draft", True, "is_draft=True"),
        (
            "mapping",
            Mapping(world_size=2, rank=0, tp_size=1, pp_size=2),
            "pipeline parallelism enabled (pp_size=2)",
        ),
        ("_has_cp_helix", True, "helix context parallelism enabled"),
        ("_sparse_kv_offload", types.SimpleNamespace(), "sparse KV offload enabled"),
        ("kv_compression_manages_history", True, "kv_compression_manages_history=True"),
    ):
        warnings.clear()
        mgr_excl = _make_stub_manager(tpb=32, max_seq_len=512, disagg_gen_prealloc_tokens=96)
        setattr(mgr_excl, attr, val)
        mgr_excl.prepare_context_cache = lambda req: 0
        for req_id in (20, 21):
            kv_excl = _FakeKvCache(capacity=0, history_length=0)
            mgr_excl.kv_cache_map[req_id] = kv_excl
            req_excl = _make_req(req_id, 128, 128)
            req_excl.total_input_len_cp = 128
            req_excl.context_current_position = 0
            req_excl.py_served_prefix_end = 0
            req_excl.context_remaining_length = 128
            req_excl.set_prepopulated_prompt_len = lambda _reuse, _tpb: None
            assert mgr_excl._prepare_disagg_gen_init_cache(req_excl)
            assert kv_excl.capacity == 128 and req_id not in mgr_excl._disagg_prealloc_credit
        assert len(warnings) == 1 and expected_reason in warnings[0]

    # Non-zero ranks must not duplicate the warning.
    warnings.clear()
    mgr_rank1 = _make_stub_manager(tpb=32, max_seq_len=512, disagg_gen_prealloc_tokens=96)
    mgr_rank1.enable_block_reuse = True
    mgr_rank1.mapping = Mapping(world_size=2, rank=1, tp_size=2, pp_size=1)
    mgr_rank1.prepare_context_cache = lambda req: 0
    kv_r1 = _FakeKvCache(capacity=0, history_length=0)
    mgr_rank1.kv_cache_map[22] = kv_r1
    req_r1 = _make_req(22, 128, 128)
    req_r1.context_current_position = 0
    req_r1.py_served_prefix_end = 0
    req_r1.context_remaining_length = 128
    req_r1.set_prepopulated_prompt_len = lambda _reuse, _tpb: None
    assert mgr_rank1._prepare_disagg_gen_init_cache(req_r1)
    assert kv_r1.capacity == 128 and not warnings


@pytest.mark.cpu_only
def test_context_reverts_preserve_or_deduct_disagg_prealloc_credit() -> None:
    # CSA2 remote-tail scenario: preallocated capacity already covers prompt_len, so resize_context
    # leaves py_ctx_pre_resize_cap=None. No-op reverts must preserve credit (and logical capacity).
    for defer in (False, True):
        mgr = _make_stub_manager(
            tpb=128,
            max_seq_len=2048,
            defer_decode_resize=defer,
            disagg_gen_prealloc_tokens=96,
        )
        kv = _FakeKvCache(capacity=1120, history_length=512, tokens_per_block=128)
        mgr.kv_cache_map[1] = kv
        mgr._disagg_prealloc_credit[1] = 96
        req = _make_req(1, 1024, 1024)
        req.py_ctx_pre_resize_cap = None
        mgr.revert_unexecuted_context_chunk(req)
        assert mgr._disagg_prealloc_credit[1] == 96 and kv.capacity == 1120
        assert mgr.revert_allocate_context(req)
        assert mgr._disagg_prealloc_credit[1] == 96 and kv.capacity == 1120
        assert mgr.try_allocate_generation(req)
        if defer:
            # Logical capacity advances from 1024 to 1025 (not 1121); lazy target rounds to the
            # same 9-block boundary (1152) without spilling into a 10th physical block.
            assert mgr._logical_cap[1] == 1025 and kv.capacity == 1152 and kv.num_blocks == 9
        else:
            assert mgr._disagg_prealloc_credit[1] == 95 and kv.capacity == 1120

    # No-op reverts on a suspended cache or with pre_cap >= capacity keep credit intact.
    mgr = _make_stub_manager(tpb=128, max_seq_len=2048, disagg_gen_prealloc_tokens=96)
    kv_noop = _FakeKvCache(capacity=1120, history_length=512, tokens_per_block=128)
    mgr.kv_cache_map[2] = kv_noop
    mgr._disagg_prealloc_credit[2] = 96
    req_noop = _make_req(2, 1024, 1024)
    kv_noop.suspend()
    req_noop.py_ctx_pre_resize_cap = 1024
    mgr.revert_unexecuted_context_chunk(req_noop)
    assert mgr._disagg_prealloc_credit[2] == 96
    req_noop.py_ctx_pre_resize_cap = 1024
    assert mgr.revert_allocate_context(req_noop)
    assert mgr._disagg_prealloc_credit[2] == 96
    assert kv_noop.resume(0)
    req_noop.py_ctx_pre_resize_cap = 1120
    mgr.revert_unexecuted_context_chunk(req_noop)
    assert mgr._disagg_prealloc_credit[2] == 96
    req_noop.py_ctx_pre_resize_cap = 1120
    assert mgr.revert_allocate_context(req_noop)
    assert mgr._disagg_prealloc_credit[2] == 96

    # Partial shrink deducts exactly old_cap - new_cap so capacity - credit == logical_capacity.
    kv_part = _FakeKvCache(capacity=1120, history_length=512, tokens_per_block=128)
    mgr.kv_cache_map[3] = kv_part
    mgr._disagg_prealloc_credit[3] = 96
    req_part = _make_req(3, 1024, 1024)
    req_part.py_ctx_pre_resize_cap = 1050
    mgr.revert_unexecuted_context_chunk(req_part)
    assert kv_part.capacity == 1050 and mgr._disagg_prealloc_credit[3] == 26
    req_part.py_ctx_pre_resize_cap = 1024
    assert mgr.revert_allocate_context(req_part)
    assert kv_part.capacity == 1024 and 3 not in mgr._disagg_prealloc_credit

    # Drop path (history_length > pre_cap) clears credit via drop_context_allocation.
    kv_drop = _FakeKvCache(capacity=1120, history_length=1024, tokens_per_block=128)
    mgr.kv_cache_map[4] = kv_drop
    mgr._disagg_prealloc_credit[4] = 96
    dropped: list[int] = []

    def _drop(r) -> None:
        dropped.append(r.py_request_id)
        mgr._clear_deferred_tracking(r.py_request_id)
        mgr.kv_cache_map.pop(r.py_request_id, None)

    mgr.drop_context_allocation = _drop
    req_drop = _make_req(4, 1024, 1024)
    req_drop.py_ctx_pre_resize_cap = 512
    assert not mgr.revert_allocate_context(req_drop)
    assert dropped == [4] and 4 not in mgr._disagg_prealloc_credit


@pytest.mark.cpu_only
def test_disagg_prealloc_respects_max_new_tokens_and_completion_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )

    # Without completion reservation, preallocation stops at base_target + max(0, max_new_tokens - 1)
    # because prefill already produced the first output token and the final token does not enter decode.
    mgr_short = _make_stub_manager(tpb=32, max_seq_len=2048, disagg_gen_prealloc_tokens=96)
    mgr_short.prepare_context_cache = lambda req: 0
    kv_short = _FakeKvCache(capacity=0, history_length=0, tokens_per_block=32)
    mgr_short.kv_cache_map[30] = kv_short
    assert mgr_short._prepare_disagg_gen_init_cache(_make_req(30, 1000, 1000, max_new_tokens=8))
    assert kv_short.capacity == 1007 and mgr_short._disagg_prealloc_credit[30] == 7

    for req_id, max_new in ((31, 0), (32, 1)):
        kv_none = _FakeKvCache(capacity=0, history_length=0, tokens_per_block=32)
        mgr_short.kv_cache_map[req_id] = kv_none
        assert mgr_short._prepare_disagg_gen_init_cache(
            _make_req(req_id, 1000, 1000, max_new_tokens=max_new)
        )
        assert kv_none.capacity == 1000 and req_id not in mgr_short._disagg_prealloc_credit

    # With completion reservation on a shared 11-slot pool (tpb=32, prealloc=96):
    # Request A (limit=9) holds 4 blocks and needs 5 more; Request B (max_new_tokens=2, limit=2)
    # fits because 2 + 5 == 7 <= 7 free slots. Preallocation must stay within B's 2-block bound
    # so A can still grow through all 5 of its reserved blocks.
    total_slots = 11
    pool = {"used": 0}

    class _PooledFakeKvCache(_FakeKvCache):
        def resize(
            self, capacity: Optional[int] = None, history_length: Optional[int] = None
        ) -> bool:
            new_cap = self.capacity if capacity is None else capacity
            old_blocks = self.num_blocks
            new_blocks = (new_cap + self.tokens_per_block - 1) // self.tokens_per_block
            delta = new_blocks - old_blocks
            if pool["used"] + delta > total_slots:
                return False
            ok = super().resize(capacity, history_length)
            if ok:
                pool["used"] += delta
            return ok

    mgr = _make_stub_manager(tpb=32, max_seq_len=512, disagg_gen_prealloc_tokens=96)
    mgr._reserves_disagg_completion = True
    mgr._disagg_completion_pool_counts = {0: 1}
    mgr._get_storage_statistics = lambda _lvl: {
        0: types.SimpleNamespace(available=total_slots - pool["used"])
    }

    kv_a = _PooledFakeKvCache(capacity=0, history_length=0, tokens_per_block=32)
    assert kv_a.resize(128, 128)  # 4 blocks held by already-admitted request A
    mgr.kv_cache_map[1] = kv_a
    mgr._disagg_completion_limits[1] = 9  # needs 5 more blocks out of 7 free
    assert pool["used"] == 4

    kv_b = _PooledFakeKvCache(capacity=0, history_length=0, tokens_per_block=32)

    def _prepare_ctx(req: types.SimpleNamespace) -> int:
        mgr.kv_cache_map[req.py_request_id] = kv_b
        return 0

    mgr.prepare_context_cache = _prepare_ctx
    req_b = _make_req(2, 32, 32, max_new_tokens=2)
    assert mgr._disagg_generation_limit(req_b, 32) == 2
    assert mgr._prepare_disagg_gen_init_cache(req_b)
    assert kv_b.capacity == 33 and kv_b.num_blocks == 2
    assert mgr._disagg_prealloc_credit[2] == 1
    assert mgr._disagg_completion_limits[2] == 2
    assert total_slots - pool["used"] == 5

    # Request A must now be able to allocate all 5 of its reserved completion blocks (160 tokens).
    req_a = _make_req(1, 128, 128, max_new_tokens=159)
    for _ in range(159):
        assert mgr.try_allocate_generation(req_a)
    assert kv_a.num_blocks == 9 and pool["used"] == total_slots

    # A request that drafts preallocates no draft tokens, so base_target + (max_new_tokens - 1)
    # stays within the completion bound.
    pool["used"] = 0
    mgr._disagg_completion_limits.clear()
    mgr.kv_cache_map.clear()
    kv_c = _PooledFakeKvCache(capacity=0, history_length=0, tokens_per_block=32)
    mgr.prepare_context_cache = lambda req: (
        mgr.kv_cache_map.__setitem__(req.py_request_id, kv_c),
        0,
    )[1]
    req_c = _make_req(3, 32, 32, draft_len=3, max_new_tokens=31)
    assert (
        mgr._disagg_generation_limit(req_c, 32) == 2
    )  # ceil((32 + 31 + 1) / 32) == 2 -> 64 tokens
    assert mgr._prepare_disagg_gen_init_cache(req_c)
    assert kv_c.capacity == 62 and kv_c.num_blocks == 2
    assert mgr._disagg_prealloc_credit[3] == 30


@pytest.mark.cpu_only
def test_disagg_prealloc_gated_off_for_pp_keeps_stages_aligned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under PP=2 with heterogeneous stages, gating preallocation off keeps admission aligned."""
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )

    def _make_stage(
        pp_rank: int,
        pp_size: int,
        *,
        window: Optional[int],
        total_pages: int,
    ) -> tuple[KVCacheManagerV2, dict[str, int]]:
        pool = {"used": 0}
        tpb = 32

        class _StageCache(_FakeKvCache):
            def _pages_for(self, cap: int, hist: int) -> int:
                if cap <= 0:
                    return 0
                if window is None:
                    return (cap + tpb - 1) // tpb
                # Match AttnLifeCycle SWA residency: blocks intersecting [hist - window, cap).
                first_live = max(0, hist - window) // tpb
                last_live = (cap - 1) // tpb
                return max(0, last_live - first_live + 1)

            def resize(
                self, capacity: Optional[int] = None, history_length: Optional[int] = None
            ) -> bool:
                new_cap = self.capacity if capacity is None else capacity
                new_hist = self.history_length if history_length is None else history_length
                old_pages = self._pages_for(self.capacity, self.history_length)
                new_pages = self._pages_for(new_cap, new_hist)
                if pool["used"] + (new_pages - old_pages) > total_pages:
                    return False
                ok = super().resize(capacity, history_length)
                if ok:
                    pool["used"] += new_pages - old_pages
                return ok

        mgr = _make_stub_manager(
            tpb=tpb,
            max_seq_len=2048,
            windows=[window],
            disagg_gen_prealloc_tokens=64,
        )
        mgr.mapping = Mapping(world_size=pp_size, rank=pp_rank, tp_size=1, pp_size=pp_size)

        def _prepare(req: types.SimpleNamespace) -> int:
            if req.py_request_id not in mgr.kv_cache_map:
                mgr.kv_cache_map[req.py_request_id] = _StageCache(
                    capacity=0, history_length=0, tokens_per_block=tpb
                )
            return 0

        mgr.prepare_context_cache = _prepare
        return mgr, pool

    # Stage 0 uses SWA 128 and Stage 1 uses full attention with 32 available pages.
    # Admitting A (928, 64) then B (62, 2) in one pass: with PP=2 preallocation is gated off,
    # so A takes 4 and 29 pages respectively and B (2 pages) is prepared on both stages.
    stage0, pool0 = _make_stage(0, 2, window=128, total_pages=32)
    stage1, pool1 = _make_stage(1, 2, window=None, total_pages=32)
    req_a = _make_req(1, prompt_len=928, num_tokens=928, max_new_tokens=64)
    req_b = _make_req(2, prompt_len=62, num_tokens=62, max_new_tokens=2)

    admitted_s0 = [r.py_request_id for r in (req_a, req_b) if stage0.prepare_disagg_gen_init(r)]
    admitted_s1 = [r.py_request_id for r in (req_a, req_b) if stage1.prepare_disagg_gen_init(r)]
    assert admitted_s0 == admitted_s1 == [1, 2]
    assert pool0["used"] == 6 and pool1["used"] == 31
    assert not stage0._disagg_prealloc_credit and not stage1._disagg_prealloc_credit
    assert stage0.kv_cache_map[2].history_length == 62
    assert stage1.kv_cache_map[2].history_length == 62

    # Sanity check: with PP=1 on the same 32-page full-attention pool, preallocation=64 takes
    # 31 pages for A (928 + 63 = 991), and admitting B reclaims A's two optional pages on demand.
    single_stage, single_pool = _make_stage(0, 1, window=None, total_pages=32)
    assert single_stage.prepare_disagg_gen_init(req_a)
    assert single_pool["used"] == 31 and single_stage._disagg_prealloc_credit[1] == 63
    assert single_stage.prepare_disagg_gen_init(req_b)
    assert single_pool["used"] == 31 and 1 not in single_stage._disagg_prealloc_credit
    assert single_stage.kv_cache_map[1].capacity == 928
    assert single_stage.kv_cache_map[2].capacity == 62


@pytest.mark.cpu_only
def test_disagg_prealloc_preserves_k31_decode_headroom_across_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kimi K3.1's custom prepare_disagg_gen_init headroom gate must opt out of preallocation."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k31.ops.ssm.kda_cache_manager import (
        K31GenInitDecodeHeadroom,
        K31HybridCacheManager,
    )
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod

    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    warnings: list[str] = []
    monkeypatch.setattr(kv2_mod.logger, "warning", lambda msg, *a, **kw: warnings.append(str(msg)))

    def _make_k31_req(
        req_id: int,
        state: LlmRequestState,
        prompt_len: int,
        *,
        num_tokens: Optional[int] = None,
        max_new_tokens: int,
    ) -> types.SimpleNamespace:
        cur = prompt_len if num_tokens is None else num_tokens
        req = _make_req(
            req_id,
            prompt_len=prompt_len,
            num_tokens=cur,
            state=state,
            max_new_tokens=max_new_tokens,
        )
        req.state_value = state.value
        req.py_max_new_tokens = max_new_tokens
        req.get_num_tokens = lambda _beam: cur
        return req

    def _make_k31_manager(
        total_slots: int, *, prealloc_tokens: int
    ) -> tuple[K31HybridCacheManager, dict[str, int]]:
        tpb = 64
        slots_per_block = 2
        pool = {"used_slots": 0}

        class _K31PoolCache(_FakeKvCache):
            def resize(
                self, capacity: Optional[int] = None, history_length: Optional[int] = None
            ) -> bool:
                new_cap = self.capacity if capacity is None else capacity
                old_slots = self.num_blocks * slots_per_block
                new_blocks = (new_cap + tpb - 1) // tpb
                new_slots = new_blocks * slots_per_block
                if pool["used_slots"] + (new_slots - old_slots) > total_slots:
                    return False
                ok = super().resize(capacity, history_length)
                if ok:
                    pool["used_slots"] += new_slots - old_slots
                return ok

        stub = _make_stub_manager(
            tpb=tpb,
            max_seq_len=16384,
            disagg_gen_prealloc_tokens=prealloc_tokens,
        )
        mgr = object.__new__(K31HybridCacheManager)
        mgr.__dict__.update(stub.__dict__)
        mgr._gates_gen_init_admission = True
        mgr._gen_init_pass = None
        mgr.gen_init_admission = K31GenInitDecodeHeadroom(1024)
        mgr.token_growth_slots_per_block = lambda: {0: slots_per_block}
        mgr.get_available_primary_slots = lambda: [total_slots - pool["used_slots"]]
        mgr.is_request_active = lambda rid: (
            rid in mgr.kv_cache_map and mgr.kv_cache_map[rid].is_active
        )

        def _prepare_ctx(req: types.SimpleNamespace) -> int:
            if req.py_request_id not in mgr.kv_cache_map:
                mgr.kv_cache_map[req.py_request_id] = _K31PoolCache(
                    capacity=0, history_length=0, tokens_per_block=tpb
                )
            return 0

        mgr.prepare_context_cache = _prepare_ctx
        return mgr, pool

    # Case 1: 264 available slots, resident holding 10 blocks (outside available) + arriving
    # 6400/2048 with prealloc=2048. Headroom must remain free (64 slots) so resident can cross
    # its next block boundary while the receive is in flight.
    mgr1, pool1 = _make_k31_manager(total_slots=264, prealloc_tokens=2048)
    # Resident holds 10 blocks (capacity=640) on top of the 264 free slots.
    res_cache = _FakeKvCache(capacity=640, history_length=640, tokens_per_block=64)
    # Track resident growth against the same free slot pool.
    orig_res_resize = res_cache.resize

    def _res_resize(capacity: Optional[int] = None, history_length: Optional[int] = None) -> bool:
        new_cap = res_cache.capacity if capacity is None else capacity
        old_blocks = res_cache.num_blocks
        new_blocks = (new_cap + 63) // 64
        delta_slots = (new_blocks - old_blocks) * 2
        if pool1["used_slots"] + delta_slots > 264:
            return False
        ok = orig_res_resize(capacity, history_length)
        if ok:
            pool1["used_slots"] += delta_slots
        return ok

    res_cache.resize = _res_resize
    mgr1.kv_cache_map[0] = res_cache
    resident = _make_k31_req(
        0, LlmRequestState.GENERATION_IN_PROGRESS, 600, num_tokens=640, max_new_tokens=2048
    )
    arriving = _make_k31_req(1, LlmRequestState.DISAGG_GENERATION_INIT, 6400, max_new_tokens=2048)

    mgr1._gen_init_pass = mgr1.gen_init_admission.begin_pass(mgr1, [resident, arriving])
    assert mgr1.prepare_disagg_gen_init(arriving)
    assert mgr1.kv_cache_map[1].capacity == 6400 and 1 not in mgr1._disagg_prealloc_credit
    assert 264 - pool1["used_slots"] == 64
    assert (
        len(warnings) == 1
        and "K31HybridCacheManager overrides prepare_disagg_gen_init" in warnings[0]
    )
    # Resident crosses its next block boundary (640 -> 641) while the receive is in flight.
    assert mgr1.try_allocate_generation(resident)
    assert res_cache.capacity == 641 and 264 - pool1["used_slots"] == 62

    # Case 2: 232 blocks (464 slots) and two 6400/1024 requests arriving in successive passes.
    # Admission decisions across passes must match prealloc=0 and prealloc=1024.
    decisions: dict[int, tuple[bool, bool]] = {}
    for prealloc in (0, 1024):
        mgr2, pool2 = _make_k31_manager(total_slots=464, prealloc_tokens=prealloc)
        req_a = _make_k31_req(10, LlmRequestState.DISAGG_GENERATION_INIT, 6400, max_new_tokens=1024)
        mgr2._gen_init_pass = mgr2.gen_init_admission.begin_pass(mgr2, [req_a])
        admitted_a = mgr2.prepare_disagg_gen_init(req_a)
        req_a.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        req_a.state_value = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS.value

        req_b = _make_k31_req(11, LlmRequestState.DISAGG_GENERATION_INIT, 6400, max_new_tokens=1024)
        mgr2._gen_init_pass = mgr2.gen_init_admission.begin_pass(mgr2, [req_a, req_b])
        admitted_b = mgr2.prepare_disagg_gen_init(req_b)
        decisions[prealloc] = (admitted_a, admitted_b)
        assert pool2["used_slots"] == 400 and not mgr2._disagg_prealloc_credit
    assert decisions[0] == decisions[1024] == (True, True)


@pytest.mark.cpu_only
@pytest.mark.parametrize("prealloc_tokens", [0, 32, 64])
def test_disagg_prealloc_bounds_credit_by_remaining_gen_writes_for_tight_fill(
    monkeypatch: pytest.MonkeyPatch,
    prealloc_tokens: int,
) -> None:
    """Bounding preallocation by max_new_tokens - 1 avoids spilling an unused page on tight fills."""
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    tpb = 32
    total_pages = 11
    pool = {"used": 0}

    class _TightPoolCache(_FakeKvCache):
        def resize(
            self, capacity: Optional[int] = None, history_length: Optional[int] = None
        ) -> bool:
            new_cap = self.capacity if capacity is None else capacity
            old_blocks = self.num_blocks
            new_blocks = (new_cap + tpb - 1) // tpb
            if pool["used"] + (new_blocks - old_blocks) > total_pages:
                return False
            ok = super().resize(capacity, history_length)
            if ok:
                pool["used"] += new_blocks - old_blocks
            return ok

    mgr = _make_stub_manager(tpb=tpb, max_seq_len=512, disagg_gen_prealloc_tokens=prealloc_tokens)

    def _prepare(req: types.SimpleNamespace) -> int:
        if req.py_request_id not in mgr.kv_cache_map:
            mgr.kv_cache_map[req.py_request_id] = _TightPoolCache(
                capacity=0, history_length=0, tokens_per_block=tpb
            )
        return 0

    mgr.prepare_context_cache = _prepare
    # A (128 prompt, 33 max new) writes at most 32 GEN positions (160 total = 5 pages);
    # B (177 prompt, 4 max new) writes at most 3 GEN positions (180 total = 6 pages).
    req_a = _make_req(1, prompt_len=128, num_tokens=128, max_new_tokens=33)
    req_b = _make_req(2, prompt_len=177, num_tokens=177, max_new_tokens=4)
    assert mgr.prepare_disagg_gen_init(req_a)
    assert mgr.prepare_disagg_gen_init(req_b)
    assert mgr.kv_cache_map[1].num_blocks == (4 if prealloc_tokens == 0 else 5)
    assert mgr.kv_cache_map[2].num_blocks == 6
    assert pool["used"] == (10 if prealloc_tokens == 0 else 11)

    # Complete all remaining non-overlap GEN decode steps without needing a 12th page.
    for _ in range(32):
        assert mgr.try_allocate_generation(req_a)
    for _ in range(3):
        assert mgr.try_allocate_generation(req_b)
    assert mgr.kv_cache_map[1].capacity == 160 and mgr.kv_cache_map[1].num_blocks == 5
    assert mgr.kv_cache_map[2].capacity == 180 and mgr.kv_cache_map[2].num_blocks == 6
    assert pool["used"] == 11


@pytest.mark.cpu_only
@pytest.mark.parametrize("prealloc_tokens", [0, 256])
@pytest.mark.parametrize("defer_decode_resize", [False, True])
def test_disagg_prealloc_async_receive_gpu_only_resume_threshold(
    monkeypatch: pytest.MonkeyPatch,
    prealloc_tokens: int,
    defer_decode_resize: bool,
) -> None:
    """Optional GEN preallocation must not strand a resident decode above the 0.95 resume limit."""
    from collections import deque

    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
    from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    tpb = 64
    total_pages = 128
    max_util_for_resume = 0.95
    pool = {"used": 0}

    class _GpuOnlyPoolCache(_FakeKvCache):
        def __init__(self, capacity: int = 0, history_length: int = 0, *, is_active: bool = True):
            super().__init__(capacity=capacity, history_length=history_length, tokens_per_block=tpb)
            self.is_active = is_active
            self.suspended = not is_active
            self._pages = self.num_blocks
            pool["used"] += self._pages

        def resize(
            self, capacity: Optional[int] = None, history_length: Optional[int] = None
        ) -> bool:
            new_cap = self.capacity if capacity is None else capacity
            new_pages = (new_cap + tpb - 1) // tpb if new_cap > 0 else 0
            if pool["used"] + (new_pages - self._pages) > total_pages:
                return False
            ok = super().resize(capacity, history_length)
            if ok:
                pool["used"] += new_pages - self._pages
                self._pages = new_pages
            return ok

        def resume(self, _stream: int) -> bool:
            # GPU-only HELD pages stay allocated on suspend, so utilization counts all held pages.
            if pool["used"] / total_pages > max_util_for_resume:
                return False
            return super().resume(_stream)

        def close(self) -> None:
            pool["used"] -= self._pages
            self._pages = 0
            self.capacity = 0
            self.is_active = False

    class _SchedReq:
        def __init__(
            self, req_id: int, prompt_len: int, max_new_tokens: int, state: LlmRequestState
        ):
            self.request_id = req_id
            self.py_request_id = req_id
            self.prompt_len = prompt_len
            self.max_new_tokens = max_new_tokens
            self.max_beam_num_tokens = prompt_len + 1
            self.py_beam_width = 1
            self.py_draft_tokens: list[int] = []
            self.num_draft_tokens = 0
            self.has_draft_tokens = False
            self.py_num_accepted_draft_tokens = 0
            self.py_num_accepted_draft_tokens_indices: list[int] = []
            self.py_rewind_len = 0
            self.lora_task_id = None
            self.is_dummy = False
            self.is_dummy_request = False
            self.is_generation_only_request = True
            self.is_context_only_request = False
            self.is_first_context_chunk = True
            self.context_current_position = 0
            self.context_remaining_length = prompt_len
            self.prepopulated_prompt_len = 0
            self.py_csa2_remote_tail_mode = None
            self.py_csa2_remote_tail_start = None
            self.py_encoder_output_ready_event = None
            self.py_multimodal_data = None
            self.py_ctx_pre_resize_cap = None
            self.py_batch_idx = None
            self.py_is_gen_only_first_token = False
            self.is_disagg_generation_transmission_complete = False
            self.set_state(state)

        def set_state(self, state: LlmRequestState) -> None:
            self.state = state
            self.state_value = state.value
            self.is_context_init_state = state == LlmRequestState.CONTEXT_INIT
            self.is_generation_in_progress_state = state == LlmRequestState.GENERATION_IN_PROGRESS
            self.is_generation_to_complete_state = state == LlmRequestState.GENERATION_TO_COMPLETE
            self.is_disagg_generation_init_state = state == LlmRequestState.DISAGG_GENERATION_INIT
            self.is_finished = state == LlmRequestState.GENERATION_COMPLETE

        def get_beam_width_by_iter(self, _iter: int = 0) -> int:
            return 1

        def get_num_tokens(self, _beam: int = 0) -> int:
            return self.max_beam_num_tokens

    mgr = _make_stub_manager(
        tpb=tpb,
        max_seq_len=8192,
        windows=[None],
        defer_decode_resize=defer_decode_resize,
        disagg_gen_prealloc_tokens=prealloc_tokens,
    )
    mgr.__dict__.update(
        enable_joint_kv_cache_reuse=False,
        has_remote_cache_level=False,
        can_share_inflight_prefix=False,
        reserves_completion=False,
        _reserves_completion=False,
        _reserves_disagg_completion=False,
        inforward_snapshot_rows=0,
        _can_evict=False,
        _only_remote_below_gpu=False,
        _deferred_closes=deque(),
        _pending_preemption={},
        _pending_alignment_forfeits=set(),
        _on_allocation_stream=set(),
        num_locality_domains=1,
    )

    def _prepare(req: _SchedReq) -> int:
        if req.py_request_id not in mgr.kv_cache_map:
            cache = _GpuOnlyPoolCache(capacity=0, history_length=0, is_active=False)
            if not mgr._resume_and_restore(req.py_request_id, cache):
                cache.close()
                return 0
            mgr.kv_cache_map[req.py_request_id] = cache
        return 0

    def _free(req: _SchedReq, pin_on_release: bool = False) -> None:
        del pin_on_release
        mgr._clear_deferred_tracking(req.py_request_id)
        cache = mgr.kv_cache_map.pop(req.py_request_id, None)
        if cache is not None:
            cache.close()

    mgr.prepare_context_cache = _prepare
    mgr.free_resources = _free

    sched = KVCacheV2Scheduler(
        max_batch_size=8,
        max_num_tokens=8192,
        kv_cache_manager=mgr,
        scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
        enable_prefix_aware_scheduling=False,
        enable_recompute_pause=False,
    )

    # A (3712 prompt, 386 max new) reaches 4096 KV positions on the pass admitting B (3840, 257).
    req_a = _SchedReq(
        1, prompt_len=3712, max_new_tokens=386, state=LlmRequestState.GENERATION_IN_PROGRESS
    )
    req_a.max_beam_num_tokens = 4096
    req_a.is_first_context_chunk = False
    mgr.kv_cache_map[1] = _GpuOnlyPoolCache(capacity=4095, history_length=4095)

    req_b = _SchedReq(
        2, prompt_len=3840, max_new_tokens=257, state=LlmRequestState.DISAGG_GENERATION_INIT
    )
    active: list[_SchedReq] = [req_a, req_b]
    b_recv_passes_left: Optional[int] = None
    completed: list[int] = []
    failed: list[int] = []

    for _ in range(1500):
        if not active:
            break
        if b_recv_passes_left is not None:
            if b_recv_passes_left == 0:
                req_b.set_state(LlmRequestState.GENERATION_IN_PROGRESS)
                req_b.is_first_context_chunk = False
                req_b.is_disagg_generation_transmission_complete = True
                b_recv_passes_left = None
            else:
                b_recv_passes_left -= 1

        out = sched.schedule_request(active, set())
        if out.failed_requests:
            failed.extend(r.py_request_id for r in out.failed_requests)
            break

        for r in out.fitting_disagg_gen_init_requests:
            r.set_state(LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS)
            if r is req_b:
                # Keep B receiving for one extra scheduling pass after admission.
                b_recv_passes_left = 1

        if out.generation_requests:
            batch = ScheduledRequests()
            batch.generation_requests = list(out.generation_requests)
            for r in batch.generation_requests:
                r.max_beam_num_tokens += 1
                if r.max_beam_num_tokens >= r.prompt_len + r.max_new_tokens:
                    r.set_state(LlmRequestState.GENERATION_COMPLETE)
            mgr.update_resources(batch)
            for r in batch.generation_requests:
                if r.is_finished:
                    mgr.free_resources(r)
                    active.remove(r)
                    completed.append(r.py_request_id)

    assert failed == []
    assert completed == [1, 2]
    assert pool["used"] == 0
    assert sched._stalled_schedules == 0


@pytest.mark.cpu_only
def test_disagg_prealloc_reclaims_across_multi_receiver_lazy_floor_and_resume_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On-demand reclaim covers multi-receiver credit, lazy floors, and 0.95 resume checks."""
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    tpb = 64
    total_pages = 128
    max_util_for_resume = 0.95

    def _make_pool_mgr(
        *, defer_decode_resize: bool
    ) -> tuple[KVCacheManagerV2, dict[str, int], Any]:
        pool = {"used": 0}

        class _PoolCache(_FakeKvCache):
            def __init__(
                self, capacity: int = 0, history_length: int = 0, *, is_active: bool = True
            ):
                super().__init__(
                    capacity=capacity, history_length=history_length, tokens_per_block=tpb
                )
                self.is_active = is_active
                self.suspended = not is_active
                self._pages = self.num_blocks
                pool["used"] += self._pages

            def resize(
                self, capacity: Optional[int] = None, history_length: Optional[int] = None
            ) -> bool:
                new_cap = self.capacity if capacity is None else capacity
                new_pages = (new_cap + tpb - 1) // tpb if new_cap > 0 else 0
                if pool["used"] + (new_pages - self._pages) > total_pages:
                    return False
                ok = super().resize(capacity, history_length)
                if ok:
                    pool["used"] += new_pages - self._pages
                    self._pages = new_pages
                return ok

            def resume(self, _stream: int) -> bool:
                if pool["used"] / total_pages > max_util_for_resume:
                    return False
                return super().resume(_stream)

        mgr = _make_stub_manager(
            tpb=tpb,
            max_seq_len=8192,
            windows=[None],
            defer_decode_resize=defer_decode_resize,
            disagg_gen_prealloc_tokens=256,
        )
        mgr.__dict__.update(_on_allocation_stream=set(), num_locality_domains=1)

        def _prepare(req: types.SimpleNamespace) -> int:
            if req.py_request_id not in mgr.kv_cache_map:
                cache = _PoolCache(capacity=0, history_length=0, is_active=False)
                if mgr._resume_and_restore(req.py_request_id, cache):
                    mgr.kv_cache_map[req.py_request_id] = cache
            return 0

        mgr.prepare_context_cache = _prepare
        return mgr, pool, _PoolCache

    # 1) Multi-receiver reclaim (newest first): A needs 6 pages across B2 then B1.
    mgr1, pool1, cache1 = _make_pool_mgr(defer_decode_resize=False)
    mgr1.kv_cache_map[1] = cache1(capacity=60 * tpb, history_length=60 * tpb)
    req_b1 = _make_req(2, prompt_len=26 * tpb, num_tokens=26 * tpb, max_new_tokens=300)
    req_b2 = _make_req(3, prompt_len=34 * tpb, num_tokens=34 * tpb, max_new_tokens=300)
    assert mgr1.prepare_disagg_gen_init(req_b1)
    assert mgr1.prepare_disagg_gen_init(req_b2)
    assert pool1["used"] == 128
    assert mgr1._resize_with_prealloc_reclaim(1, mgr1.kv_cache_map[1], 66 * tpb)
    assert pool1["used"] == 126
    assert mgr1.kv_cache_map[2].capacity == 26 * tpb and 2 not in mgr1._disagg_prealloc_credit
    assert mgr1.kv_cache_map[3].capacity == 34 * tpb and 3 not in mgr1._disagg_prealloc_credit

    # 2) Post-receive lazy decode (_prealloc_floor_cpp) reclaim without suspending B.
    mgr2, pool2, cache2 = _make_pool_mgr(defer_decode_resize=True)
    mgr2.kv_cache_map[1] = cache2(capacity=64 * tpb, history_length=64 * tpb)
    req_a2 = _make_req(1, prompt_len=64 * tpb, num_tokens=64 * tpb, max_new_tokens=512)
    req_b = _make_req(2, prompt_len=60 * tpb, num_tokens=60 * tpb, max_new_tokens=300)
    assert mgr2.prepare_disagg_gen_init(req_b)
    assert pool2["used"] == 128
    # B enters lazy decode (logical 3841 -> 61 pages needed, floor holds 64 pages = 3 spare pages).
    assert mgr2.try_allocate_generation(req_b)
    assert mgr2._prealloc_floor_cpp[2] == 64 * tpb and mgr2._cpp_cap[2] == 64 * tpb
    # A grows by 1 token (needs page 65): reclaims B's 3 unused tail pages without suspending B.
    assert mgr2.try_allocate_generation(req_a2)
    assert mgr2.kv_cache_map[1].num_blocks == 65
    assert mgr2.kv_cache_map[2].is_active and mgr2.kv_cache_map[2].num_blocks == 61
    assert mgr2._cpp_cap[2] == 61 * tpb and 2 not in mgr2._prealloc_floor_cpp
    assert pool2["used"] == 126

    # 3) resume_request above 0.95 reclaims unused optional prealloc to bring utilization <= 0.95.
    mgr3, pool3, cache3 = _make_pool_mgr(defer_decode_resize=False)
    mgr3.kv_cache_map[1] = cache3(capacity=60 * tpb, history_length=60 * tpb)
    req_b3 = _make_req(2, prompt_len=58 * tpb, num_tokens=58 * tpb, max_new_tokens=300)
    assert mgr3.prepare_disagg_gen_init(req_b3)
    assert pool3["used"] == 122  # 95.3125% > 0.95
    req_c3 = _make_req(3, prompt_len=tpb, num_tokens=tpb, max_new_tokens=64)
    mgr3.kv_cache_map[3] = cache3(capacity=0, history_length=0, is_active=False)
    assert mgr3.resume_request(req_c3)
    assert mgr3.kv_cache_map[3].is_active
    assert mgr3.kv_cache_map[2].capacity == 58 * tpb and 2 not in mgr3._disagg_prealloc_credit
    assert pool3["used"] == 118  # 92.1875% <= 0.95

    # 4) Cancelled disagg receives reclaim unused prealloc while respecting GNE TP lock-step.
    mgr4, pool4, _ = _make_pool_mgr(defer_decode_resize=False)
    mgr4.__dict__.update(_disagg_completion_limits={}, _completion_limits={})
    req_b4 = _make_req(2, prompt_len=60 * tpb, num_tokens=60 * tpb, max_new_tokens=300)
    assert mgr4.prepare_disagg_gen_init(req_b4)
    mgr4._disagg_completion_limits[2] = 65
    assert pool4["used"] == 64
    mgr4.release_disagg_completion_reservation(req_b4)
    assert 2 not in mgr4._disagg_completion_limits and 2 not in mgr4._disagg_prealloc_credit
    assert mgr4.kv_cache_map[2].capacity == 60 * tpb and pool4["used"] == 60

    mgr4_gne, pool4_gne, _ = _make_pool_mgr(defer_decode_resize=False)
    mgr4_gne.__dict__.update(_disagg_completion_limits={}, _completion_limits={2: 65})
    req_b4_gne = _make_req(2, prompt_len=60 * tpb, num_tokens=60 * tpb, max_new_tokens=300)
    assert mgr4_gne.prepare_disagg_gen_init(req_b4_gne)
    mgr4_gne._reserves_completion = True
    assert pool4_gne["used"] == 64
    # Before TP-agreed cancellation, release_disagg_completion_reservation must not shrink GNE pages.
    mgr4_gne.release_disagg_completion_reservation(req_b4_gne)
    assert mgr4_gne.kv_cache_map[2].capacity == 64 * tpb and pool4_gne["used"] == 64
    # Once TP agrees on cancellation, release_cancelled_completion_bound drops bound and prealloc.
    mgr4_gne.release_cancelled_completion_bound(req_b4_gne)
    assert 2 not in mgr4_gne._completion_limits and 2 not in mgr4_gne._disagg_prealloc_credit
    assert mgr4_gne.kv_cache_map[2].capacity == 60 * tpb and pool4_gne["used"] == 60

    # 5) Pending deferred closes are flushed before stripping live requests' preallocated blocks.
    mgr5, pool5, cache5 = _make_pool_mgr(defer_decode_resize=False)
    dead_cache = cache5(capacity=10 * tpb, history_length=10 * tpb)

    def _close_dead() -> None:
        pool5["used"] -= dead_cache._pages
        dead_cache._pages = 0
        dead_cache.is_active = False

    dead_cache.close = _close_dead
    mgr5.__dict__.update(
        _deferred_closes=deque([(99, dead_cache)]),
        impl=types.SimpleNamespace(clear_stats_excluded=lambda _rid: None),
    )
    mgr5.kv_cache_map[1] = cache5(capacity=54 * tpb, history_length=54 * tpb)
    req_b5 = _make_req(2, prompt_len=60 * tpb, num_tokens=60 * tpb, max_new_tokens=300)
    assert mgr5.prepare_disagg_gen_init(req_b5)
    assert pool5["used"] == 128
    assert mgr5._resize_with_prealloc_reclaim(1, mgr5.kv_cache_map[1], 56 * tpb)
    assert not mgr5._deferred_closes and not dead_cache.is_active
    assert mgr5.kv_cache_map[2].capacity == 64 * tpb and 2 in mgr5._disagg_prealloc_credit
    assert pool5["used"] == 120

    # 6) _flush_deferred_state clamps partial prealloc shrink to min_cap and notifies _after_shrink;
    # subclasses overriding _prepare_disagg_gen_init_cache are gated off from preallocation.
    mgr6, pool6, cache6 = _make_pool_mgr(defer_decode_resize=False)
    shrunk_ids: list[int] = []
    mgr6._after_shrink = lambda rid, _kv: shrunk_ids.append(rid)
    kv6 = cache6(capacity=64 * tpb, history_length=62 * tpb)
    mgr6.kv_cache_map[6] = kv6
    mgr6._disagg_prealloc_credit[6] = 4 * tpb
    mgr6._flush_deferred_state(6, kv6)
    assert kv6.capacity == 62 * tpb and pool6["used"] == 62 and shrunk_ids == [6]

    # suspend_request skips kv_cache.capacity/history_length reads when a request has no deferred
    # state (matching minimal slot-only cache doubles such as _SlotCache in KDA replay tests).
    class _MinimalSlotCache:
        def __init__(self) -> None:
            self.is_active = True

        def suspend(self) -> None:
            self.is_active = False

    slot_mgr = object.__new__(KVCacheManagerV2)
    slot_mgr.kv_cache_map = {7: _MinimalSlotCache()}
    slot_mgr.suspend_request(types.SimpleNamespace(py_request_id=7))
    assert not slot_mgr.kv_cache_map[7].is_active

    mgr6._disagg_prealloc_credit[99] = tpb
    mgr6.kv_cache_map[8] = _MinimalSlotCache()
    mgr6.suspend_request(types.SimpleNamespace(py_request_id=8))
    assert not mgr6.kv_cache_map[8].is_active and mgr6._disagg_prealloc_credit[99] == tpb

    class _CustomPrepareCacheSubManager(KVCacheManagerV2):
        def _prepare_disagg_gen_init_cache(self, req):
            return super()._prepare_disagg_gen_init_cache(req)

    sub_mgr = _make_stub_manager(tpb=tpb, max_seq_len=1024, disagg_gen_prealloc_tokens=256)
    sub_mgr.__class__ = _CustomPrepareCacheSubManager
    assert sub_mgr._disagg_prealloc_ineligible_reason() is not None

    dkv_mgr = _make_stub_manager(
        tpb=tpb, max_seq_len=1024, defer_decode_resize=True, disagg_gen_prealloc_tokens=256
    )
    dkv_mgr.dkv = object()
    assert not dkv_mgr._can_defer_decode_resize()
    assert dkv_mgr._disagg_prealloc_ineligible_reason() == "DKV enabled"


@pytest.mark.cpu_only
def test_disagg_prealloc_reclaim_syncs_fresh_page_fill_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pressure reclaim and rewind shrinks keep _fresh_pages_filled aligned with num_blocks."""
    from unittest.mock import Mock, call

    import numpy as np

    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv_cache_v2_module

    tpb = 64
    total_pages = 128
    fill_value = 0.0
    buffer = torch.full((total_pages, 2), -1.0)
    free_pages = list(range(total_pages - 1, -1, -1))

    monkeypatch.setattr(torch.cuda, "current_stream", Mock(return_value=Mock()))
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    fill_mock = Mock(wraps=kv_cache_v2_module._fill_kv_pages)
    monkeypatch.setattr(kv_cache_v2_module, "_fill_kv_pages", fill_mock)

    class _PagedKvCache:
        def __init__(self, capacity: int = 0, history_length: int = 0) -> None:
            self.capacity = capacity
            self.history_length = history_length
            self.is_active = True
            self.beam_width = 1
            self.num_committed_tokens = 0
            self.pages: list[int] = []
            need = (capacity + tpb - 1) // tpb
            for _ in range(need):
                self.pages.append(free_pages.pop())

        @property
        def num_blocks(self) -> int:
            return len(self.pages)

        def get_base_page_indices(self, pool_id: int) -> np.ndarray:
            del pool_id
            return np.asarray(self.pages, dtype=np.int32)

        def resize(self, capacity: Optional[int], history_length: Optional[int] = None) -> bool:
            new_cap = self.capacity if capacity is None else capacity
            new_hist = self.history_length if history_length is None else history_length
            need = (new_cap + tpb - 1) // tpb
            delta = need - len(self.pages)
            if delta > len(free_pages):
                return False
            if delta > 0:
                for _ in range(delta):
                    self.pages.append(free_pages.pop())
            elif delta < 0:
                for _ in range(-delta):
                    free_pages.append(self.pages.pop())
            self.capacity, self.history_length = new_cap, new_hist
            return True

        def resume(self, _stream: int) -> bool:
            self.is_active = True
            return True

    mgr = _make_stub_manager(
        tpb=tpb,
        max_seq_len=8192,
        windows=[None],
        defer_decode_resize=False,
        disagg_gen_prealloc_tokens=256,
    )
    mgr.__dict__.pop("_fill_fresh_kv_pages")
    mgr.__dict__.pop("_after_shrink")

    def _prepare(req: types.SimpleNamespace) -> int:
        if req.py_request_id not in mgr.kv_cache_map:
            mgr.kv_cache_map[req.py_request_id] = _PagedKvCache()
        return 0

    mgr.__dict__.update(
        _fresh_page_fill=fill_value,
        _fresh_pages_filled={},
        _fresh_fill_announced=True,
        _fresh_fill_unavailable_announced=False,
        _on_allocation_stream=set(),
        num_locality_domains=1,
        layer_specs=None,
        num_pools=1,
        pp_layers=[0],
        layer_offsets={0: 0},
        layer_to_pool_mapping_dict={0: 0},
        kv_factor=1,
        get_buffers=lambda _idx: buffer,
        get_layer_page_index_scale=lambda _idx: 1,
        _stream=types.SimpleNamespace(cuda_stream=0, device=torch.device("cuda:0")),
        _reserves_completion=False,
        _reserves_disagg_completion=False,
        prepare_context_cache=_prepare,
    )

    kv_a = _PagedKvCache(capacity=64 * tpb, history_length=64 * tpb)
    mgr.kv_cache_map[1] = kv_a
    mgr._fill_fresh_kv_pages(1)

    req_b = _make_req(2, prompt_len=60 * tpb, num_tokens=60 * tpb, max_new_tokens=257)
    assert mgr.prepare_disagg_gen_init(req_b)
    kv_b = mgr.kv_cache_map[2]
    assert kv_b.num_blocks == 64 and not free_pages
    assert mgr._fresh_pages_filled[2][0].size == 64
    b_prompt_pages = list(kv_b.pages[:60])
    b_optional_pages = list(kv_b.pages[60:])
    # Prompt KV arrives over the transfer backend into B's 60 prompt pages.
    for p in b_prompt_pages:
        buffer[p] = 1.5

    # A grows to page 65, reclaiming B's 4 optional pages under pressure.
    fill_mock.reset_mock()
    req_a = _make_req(1, prompt_len=64 * tpb, num_tokens=64 * tpb, max_new_tokens=512)
    assert mgr.try_allocate_generation(req_a)
    assert kv_a.num_blocks == 65
    assert kv_b.num_blocks == 60 and 2 not in mgr._disagg_prealloc_credit
    assert mgr._fresh_pages_filled[2][0].size == 60
    page_taken_by_a = kv_a.pages[-1]
    assert page_taken_by_a in b_optional_pages
    assert fill_mock.call_args_list == [call(buffer, [page_taken_by_a], fill_value)]
    # A writes into the reclaimed page; another free page holds stale data.
    buffer[page_taken_by_a] = 7.0
    different_page = next(p for p in free_pages if p != b_optional_pages[0])
    free_pages.remove(different_page)
    free_pages.append(different_page)
    buffer[different_page] = 9.0

    # B grows to ordinal 60 with a different physical page: only that page is filled.
    fill_mock.reset_mock()
    req_b.max_beam_num_tokens = 60 * tpb
    assert mgr.try_allocate_generation(req_b)
    assert kv_b.num_blocks == 61 and kv_b.pages[60] == different_page
    assert fill_mock.call_args_list == [call(buffer, [different_page], fill_value)]
    assert torch.equal(buffer[different_page], torch.full((2,), fill_value))
    for p in b_prompt_pages:
        assert torch.equal(buffer[p], torch.full((2,), 1.5))

    # Reconcile B's first decode step, then release A's reclaimed page (still holding 7.0).
    req_b.max_beam_num_tokens = 60 * tpb + 1
    mgr.update_resources(types.SimpleNamespace(generation_requests=[req_b]))
    assert kv_a.resize(64 * tpb)
    assert free_pages[-1] == page_taken_by_a

    # B grows across the block-61 boundary with 1 speculative draft token (acquiring
    # page_taken_by_a at ordinal 61), rejects it in update_resources, then regrows.
    assert kv_b.resize(61 * tpb - 1, 61 * tpb - 1)
    fill_mock.reset_mock()
    req_b.max_beam_num_tokens = 61 * tpb - 1
    req_b.py_draft_tokens = [0]
    assert mgr.try_allocate_generation(req_b)
    assert kv_b.num_blocks == 62 and kv_b.pages[61] == page_taken_by_a
    assert fill_mock.call_args_list == [call(buffer, [page_taken_by_a], fill_value)]
    assert torch.equal(buffer[page_taken_by_a], torch.full((2,), fill_value))

    # Speculative rewind in update_resources shrinks B back to 61 pages and trims the snapshot.
    req_b.max_beam_num_tokens = 61 * tpb
    req_b.py_num_accepted_draft_tokens = 0
    req_b.py_rewind_len = 1
    mgr.update_resources(types.SimpleNamespace(generation_requests=[req_b]))
    assert kv_b.num_blocks == 61 and mgr._fresh_pages_filled[2][0].size == 61
    assert free_pages[-1] == page_taken_by_a
    buffer[page_taken_by_a] = 8.0

    fill_mock.reset_mock()
    req_b.max_beam_num_tokens = 61 * tpb
    req_b.py_draft_tokens = []
    req_b.py_rewind_len = 0
    assert mgr.try_allocate_generation(req_b)
    assert kv_b.num_blocks == 62 and kv_b.pages[61] == page_taken_by_a
    assert fill_mock.call_args_list == [call(buffer, [page_taken_by_a], fill_value)]
    assert torch.equal(buffer[page_taken_by_a], torch.full((2,), fill_value))
    for p in b_prompt_pages:
        assert torch.equal(buffer[p], torch.full((2,), 1.5))


@pytest.mark.cpu_only
def test_swa_lazy_sync_combined_with_disagg_prealloc_and_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda, "Event", lambda **flags: types.SimpleNamespace(record=lambda _stream=None: None)
    )
    mgr = _make_stub_manager(
        tpb=32,
        max_seq_len=512,
        max_draft_len=3,
        windows=[64],
        defer_decode_resize=True,
        disagg_gen_prealloc_tokens=96,
    )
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

    # Subclasses require explicit opt-in (_supports_defer_decode_resize = True), which
    # is inherited by their own subclasses.
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    assert CSA2CacheManager._supports_defer_decode_resize is True

    class _SubManager(KVCacheManagerV2):
        pass

    class _OptedInSubManager(KVCacheManagerV2):
        _supports_defer_decode_resize = True

    class _InheritedSubManager(_OptedInSubManager):
        pass

    sub = _make_stub_manager(tpb=32, max_seq_len=256, defer_decode_resize=True)
    sub.__class__ = _SubManager
    assert not sub._can_defer_decode_resize()

    for cls in (_OptedInSubManager, _InheritedSubManager):
        opted_in = _make_stub_manager(tpb=32, max_seq_len=256, defer_decode_resize=True)
        opted_in.__class__ = cls
        assert opted_in._can_defer_decode_resize(), f"expected acceptance for {cls.__name__}"

    for attr, val in (
        ("kv_cache_type", CacheType.CROSS),
        ("is_draft", True),
        ("enable_block_reuse", True),
        ("_sharing", types.SimpleNamespace()),
        ("impl", types.SimpleNamespace(cache_tier_list=[0, 1], any_remote_level_failed=False)),
        ("kv_compression_manages_history", True),
        ("_has_cp_helix", True),
        ("_fresh_page_fill", 0),
        ("max_beam_width", 2),
        ("tokens_per_block", 1),
        ("kv_connector_manager", types.SimpleNamespace()),
        ("_sparse_kv_offload", types.SimpleNamespace()),
        ("_enable_kv_pool_rebalance", True),
        ("enable_swa_scratch_reuse", True),
    ):
        ineligible = _make_stub_manager(tpb=32, max_seq_len=256, defer_decode_resize=True)
        setattr(ineligible, attr, val)
        assert not ineligible._can_defer_decode_resize(), f"expected rejection for {attr}={val!r}"

    konly = _make_stub_manager(tpb=32, max_seq_len=256, defer_decode_resize=True)
    konly.kv_cache_type = CacheType.SELFKONLY
    assert konly._can_defer_decode_resize()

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
    bare = object.__new__(KVCacheManagerV2)
    bare.kv_cache_map = {99: _FakeKvCache(capacity=32, history_length=32)}
    assert not bare._can_defer_decode_resize()
    assert bare._get_disagg_prealloc_tokens() == 0
    assert bare.get_history_length(_make_req(99, 32, 32)) == 32
    bare._clear_deferred_tracking(99)


@pytest.mark.cpu_only
def test_remote_donor_ranks_colocated_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod

    remote_cfg = RemoteCacheConfig(
        directory="d", donor=RemoteDonorConfig(size=1 << 30, ranks=[0, 2, 4])
    )
    host = kv2_mod._local_host_identity()
    assert host

    # Simulate 4 co-located ranks on this host (even ranks 0, 2 donating; odd ranks 1, 3 skipped)
    # + 2 remote ranks (rank 4 donating, rank 5 skipped).
    unstarted_entries = [
        (host, True, False),
        (host, False, False),
        (host, True, False),
        (host, False, False),
        ("other-node", True, False),
        ("other-node", False, False),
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
        assert _count_unstarted_local_donors(m, remote_cfg, donation_started=False) == 2
        assert sent_unstarted[-1] == (host, rank in (0, 2, 4), False)

    started_entries = [
        (host, True, True),
        (host, False, False),
        (host, True, True),
        (host, False, False),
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
        donates = rank in (0, 2)
        assert _count_unstarted_local_donors(m, remote_cfg, donation_started=donates) == 0
        assert sent_started[-1] == (host, donates, donates)


@pytest.mark.cpu_only
def test_early_donor_rank_gate_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.pyexecutor._util import KvCacheCreator
    from tensorrt_llm._torch.pyexecutor.kv_cache import remote_donor as remote_donor_mod

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    started_calls: list[dict[str, object]] = []

    class _FakeDonor:
        def __init__(self) -> None:
            self.wait_calls = 0

        def wait_started(self) -> None:
            self.wait_calls += 1

    monkeypatch.setattr(
        remote_donor_mod,
        "start_donation",
        lambda cfg, dev, **kw: (started_calls.append({"dev": dev, **kw}), _FakeDonor())[1],
    )
    remote_cfg = RemoteCacheConfig(
        directory="d", donor=RemoteDonorConfig(size=1 << 30, ranks=[0, 2])
    )
    shared_kv_cfg = KvCacheConfig(
        remote_cache_config=remote_cfg,
        host_cache_bind_to_gpu_numa_node=True,
        host_cache_size=32 << 20,
    )

    creator_r1 = object.__new__(KvCacheCreator)
    creator_r1._kv_cache_config = shared_kv_cfg
    creator_r1._mapping = Mapping(world_size=4, rank=1, tp_size=4, pp_size=1)
    creator_r1._remote_donor = None
    creator_r1._start_remote_donation()
    assert creator_r1._remote_donor is None and not started_calls

    creator_r2 = object.__new__(KvCacheCreator)
    creator_r2._kv_cache_config = shared_kv_cfg
    creator_r2._mapping = Mapping(world_size=4, rank=2, tp_size=4, pp_size=1)
    creator_r2._remote_donor = None
    creator_r2._start_remote_donation()
    assert isinstance(creator_r2._remote_donor, _FakeDonor)
    assert creator_r2._remote_donor.wait_calls == 1
    assert started_calls == [{"dev": 0, "prefer_gpu_numa_node": False}]

    # Also verify KVCacheManagerV2._add_remote_level enforces donor.ranks when no early donor ran.
    monkeypatch.setattr(remote_donor_mod, "resolve_rendezvous_directory", lambda d: d)
    monkeypatch.setattr(remote_donor_mod, "ensure_rendezvous_directory", lambda _d: None)
    started_calls.clear()
    for rank, expect_started in ((1, False), (2, True)):
        mgr = object.__new__(KVCacheManagerV2)
        mgr.is_draft = False
        mgr.mapping = Mapping(world_size=4, rank=rank, tp_size=4, pp_size=1)
        mgr._remote_donor = None
        mgr._donation_prefers_gpu_node = False
        tiers: list[object] = []
        mgr._add_remote_level(remote_cfg, tiers)
        if expect_started:
            assert isinstance(mgr._remote_donor, _FakeDonor)
            assert started_calls == [{"dev": 0, "prefer_gpu_numa_node": False}]
        else:
            assert mgr._remote_donor is None and not started_calls


@pytest.mark.cpu_only
def test_constructor_donor_ranks_host_tier_sizing(monkeypatch: pytest.MonkeyPatch) -> None:
    """KVCacheManagerV2.__init__ subtracts only unstarted donating co-located ranks when donor.ranks is set."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kv2_mod

    gib = 1 << 30
    donor_size = 10 * gib
    gpu_quota = 40 * gib
    mem_available = 60 * gib
    host = kv2_mod._local_host_identity()

    # 4 co-located ranks, donor.ranks=[0, 2]: rank 0 already started, ranks 1 & 3 skipped, rank 2 pending.
    # Subtracting only the 1 pending donor leaves 50 GiB available (vs 20 GiB if 4*10 GiB subtracted).
    entries = [
        (host, True, True),
        (host, False, False),
        (host, True, False),
        (host, False, False),
    ]
    fake_dist = types.SimpleNamespace(
        local_world_size=4,
        allgather=lambda _v: entries,
        allreduce=lambda v, **_kw: v,
    )
    monkeypatch.setattr(kv2_mod.Distributed, "get", staticmethod(lambda _m: fake_dist))
    monkeypatch.setattr(
        kv2_mod,
        "get_host_memory_limits",
        lambda _m: kv2_mod.HostMemoryLimits(4, float(mem_available), float("inf")),
    )
    monkeypatch.setattr(kv2_mod, "is_device_integrated", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _CapturedQuota(Exception):
        def __init__(self, host_quota: int) -> None:
            self.host_quota = host_quota

    def capture_alloc(
        self: KVCacheManagerV2, config: KVCacheManagerConfig, **_kwargs: object
    ) -> None:
        host_tiers = [t for t in config.cache_tiers if isinstance(t, HostCacheTierConfig)]
        raise _CapturedQuota(host_tiers[0].quota if host_tiers else 0)

    monkeypatch.setattr(KVCacheManagerV2, "_allocate_cache_pools", capture_alloc)
    monkeypatch.setattr(KVCacheManagerV2, "_add_remote_level", lambda self, _rc, _tiers: None)

    expected_host_quota = kv2_mod._compute_auto_host_tier_quota(
        gpu_quota,
        4,
        float(mem_available - donor_size),
        float("inf"),
        shares_device_memory=False,
        pins_offloaded_history=False,
    )
    wrong_all_ranks_quota = kv2_mod._compute_auto_host_tier_quota(
        gpu_quota,
        4,
        float(mem_available - 4 * donor_size),
        float("inf"),
        shares_device_memory=False,
        pins_offloaded_history=False,
    )
    assert expected_host_quota > wrong_all_ranks_quota

    with pytest.raises(_CapturedQuota) as exc_info:
        KVCacheManagerV2(
            KvCacheConfig(
                max_gpu_total_bytes=gpu_quota,
                remote_cache_config=RemoteCacheConfig(
                    directory="d", donor=RemoteDonorConfig(size=donor_size, ranks=[0, 2])
                ),
            ),
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=2,
            head_dim=64,
            tokens_per_block=16,
            max_seq_len=128,
            max_batch_size=2,
            mapping=Mapping(world_size=4, rank=1, tp_size=4, pp_size=1),
            dtype=DataType.HALF,
            vocab_size=1024,
            execution_stream=types.SimpleNamespace(cuda_stream=0),
        )
    assert exc_info.value.host_quota == expected_host_quota

    # Defense in depth: even if foreign containers collide on host identity,
    # donors_to_subtract is clamped to the physical local_ranks count (4), never aborting init.
    colliding_entries = [(host, True, False)] * 8
    fake_dist_collide = types.SimpleNamespace(
        local_world_size=4,
        allgather=lambda _v: colliding_entries,
        allreduce=lambda v, **_kw: v,
    )
    monkeypatch.setattr(kv2_mod.Distributed, "get", staticmethod(lambda _m: fake_dist_collide))
    with pytest.raises(_CapturedQuota) as exc_collide:
        KVCacheManagerV2(
            KvCacheConfig(
                max_gpu_total_bytes=gpu_quota,
                remote_cache_config=RemoteCacheConfig(
                    directory="d", donor=RemoteDonorConfig(size=donor_size, ranks=[0, 2, 4, 6])
                ),
            ),
            CacheType.SELF,
            num_layers=1,
            num_kv_heads=2,
            head_dim=64,
            tokens_per_block=16,
            max_seq_len=128,
            max_batch_size=2,
            mapping=Mapping(world_size=8, rank=1, tp_size=8, pp_size=1),
            dtype=DataType.HALF,
            vocab_size=1024,
            execution_stream=types.SimpleNamespace(cuda_stream=0),
        )
    assert exc_collide.value.host_quota == wrong_all_ranks_quota


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("windows", [[64, 512], [64, 70]])
def test_gpu_swa_lazy_sync_bitwise_equivalent_to_default(windows: list[int]) -> None:
    from cuda.bindings import driver as drv

    def run_trace(lazy_sync: bool) -> tuple[int, list[bytes], list[bytes]]:
        mgr = KVCacheManagerV2(
            KvCacheConfig(
                max_gpu_total_bytes=64 << 20,
                host_cache_size=0,
                enable_block_reuse=False,
                max_attention_window=windows,
            ),
            CacheType.SELF,
            num_layers=len(windows),
            num_kv_heads=2,
            head_dim=64,
            tokens_per_block=16,
            max_seq_len=256,
            max_batch_size=2,
            mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
            dtype=DataType.HALF,
            vocab_size=1024,
            spec_config=MTPDecodingConfig(num_nextn_predict_layers=3),
        )
        upload_bufs: list[torch.Tensor] = []
        try:
            if not lazy_sync:
                mgr._defer_decode_resize_flag = False
            assert mgr._can_defer_decode_resize() is lazy_sync
            kv = mgr.impl.create_kv_cache(id=1)
            mgr.kv_cache_map[1] = kv
            mgr.index_mapper.add_new_sequence(1)
            kv.stop_committing()
            assert kv.resume(mgr._stream.cuda_stream) and kv.resize(20, 20)
            base_addrs = [int(mgr.impl.get_mem_pool_base_address(i, Role.KEY)) for i in range(2)]
            strides = [int(mgr.impl.get_page_stride(i, Role.KEY)) for i in range(2)]
            key_bytes = [mgr.get_layer_bytes_per_token(i, Role.KEY) * 16 for i in range(2)]
            written_blocks: list[set[int]] = [set(), set()]
            saw_deferred = False
            checked_second_boundary = False
            cur_tokens = 20
            for step in range(36):
                accepted = step % 4
                req = _make_req(1, 20, cur_tokens, draft_len=3)
                assert mgr.try_allocate_generation(req)
                for layer_idx, w in enumerate(windows):
                    indices = list(kv.get_base_page_indices(layer_idx))
                    first_live = 0 if w >= 256 else max(0, (cur_tokens - w) // 16)
                    last_live = (cur_tokens - 1) // 16
                    for blk in range(first_live, last_live + 1):
                        assert indices[blk] >= 0
                        if blk not in written_blocks[layer_idx]:
                            val = (blk * (29 + layer_idx * 14) + 7) & 0xFF
                            payload = torch.full((key_bytes[layer_idx],), val, dtype=torch.uint8)
                            upload_bufs.append(payload)
                            (err,) = drv.cuMemcpyHtoDAsync(
                                base_addrs[layer_idx] + int(indices[blk]) * strides[layer_idx],
                                payload.data_ptr(),
                                key_bytes[layer_idx],
                                mgr._stream.cuda_stream,
                            )
                            assert err == drv.CUresult.CUDA_SUCCESS
                            mgr._stream.synchronize()
                            written_blocks[layer_idx].add(blk)
                cur_tokens += 1 + accepted
                req.max_beam_num_tokens, req.py_num_accepted_draft_tokens = cur_tokens, accepted
                req.py_rewind_len = 3 - accepted
                mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
                if kv.history_length < (mgr.get_history_length(req) or 0):
                    saw_deferred = True
                # Verify layer 1 immediately at its own SWA boundary (history >= 85 for window=70).
                logical_hist = mgr.get_history_length(req) or 0
                if not checked_second_boundary and logical_hist >= 85:
                    checked_second_boundary = True
                    l1_indices = list(kv.get_base_page_indices(1))
                    if windows[1] == 70:
                        assert l1_indices[0] < 0
                        readback = torch.empty((key_bytes[1],), dtype=torch.uint8)
                        for blk in range(1, logical_hist // 16 + 1):
                            if blk in written_blocks[1]:
                                assert l1_indices[blk] >= 0
                                (err,) = drv.cuMemcpyDtoHAsync(
                                    readback.data_ptr(),
                                    base_addrs[1] + int(l1_indices[blk]) * strides[1],
                                    key_bytes[1],
                                    mgr._stream.cuda_stream,
                                )
                                assert err == drv.CUresult.CUDA_SUCCESS
                                mgr._stream.synchronize()
                                expected_val = (blk * 43 + 7) & 0xFF
                                assert torch.all(readback == expected_val)
                    else:
                        assert l1_indices[0] >= 0
            assert saw_deferred is lazy_sync and checked_second_boundary
            done = _make_req(1, 20, cur_tokens, state=LlmRequestState.GENERATION_COMPLETE)
            mgr.update_resources(types.SimpleNamespace(generation_requests=[done]))
            final_hist = kv.history_length
            layer_live_bytes: list[list[bytes]] = [[], []]
            for layer_idx, w in enumerate(windows):
                indices = list(kv.get_base_page_indices(layer_idx))
                first_live = 0 if w >= 256 else max(0, (final_hist - w) // 16)
                if w < 256:
                    assert first_live > 0 and all(indices[b] < 0 for b in range(first_live))
                else:
                    assert indices[0] >= 0
                readback = torch.empty((key_bytes[layer_idx],), dtype=torch.uint8)
                for blk in range(first_live, (final_hist - 1) // 16 + 1):
                    assert indices[blk] >= 0
                    (err,) = drv.cuMemcpyDtoHAsync(
                        readback.data_ptr(),
                        base_addrs[layer_idx] + int(indices[blk]) * strides[layer_idx],
                        key_bytes[layer_idx],
                        mgr._stream.cuda_stream,
                    )
                    assert err == drv.CUresult.CUDA_SUCCESS
                    mgr._stream.synchronize()
                    layer_live_bytes[layer_idx].append(bytes(readback.tolist()))
            return final_hist, layer_live_bytes[0], layer_live_bytes[1]
        finally:
            mgr._stream.synchronize()
            upload_bufs.clear()
            mgr._remove_kv_cache(1)
            mgr.shutdown()

    assert run_trace(lazy_sync=True) == run_trace(lazy_sync=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_swa_lazy_sync_exhausted_pool_releases_stale_block_on_growth() -> None:
    """Release deferred stale SWA pages before retrying growth on an exhausted GPU-only pool."""
    mgr = KVCacheManagerV2(
        KvCacheConfig(
            max_gpu_total_bytes=4 << 20,
            host_cache_size=0,
            enable_block_reuse=False,
            max_attention_window=[64],
            max_util_for_resume=1.0,
        ),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=16,
        max_seq_len=256,
        max_batch_size=128,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=1024,
    )
    fillers = []
    try:
        assert mgr._can_defer_decode_resize()
        kv = mgr.impl.create_kv_cache(id=1)
        mgr.kv_cache_map[1] = kv
        mgr.index_mapper.add_new_sequence(1)
        kv.stop_committing()
        # Start at history=64, capacity=80 (5 blocks: 0..4). At history=79 block 0 is stale.
        assert kv.resume(mgr._stream.cuda_stream) and kv.resize(80, 64)
        mgr._logical_cap[1] = 80
        mgr._cpp_cap[1] = 80
        # Hold deferred history=79 where SWA layer 0 block 0 is newly stale (stale=[0,1)).
        mgr._deferred_hist_len[1] = 79
        mgr._next_swa_sync_hist[1] = 95

        # Exhaust the SWA pool group (pg 0) completely.
        swa_pg = int(mgr.impl.get_buffer_group_id(0, Role.KEY))
        next_id = 100
        while mgr.impl.get_storage_statistics(CacheLevel(0))[swa_pg].free > 0:
            free_swa = mgr.impl.get_storage_statistics(CacheLevel(0))[swa_pg].free
            take_blks = min(free_swa, 4)
            f = mgr.impl.create_kv_cache(id=next_id)
            fillers.append(f)
            next_id += 1
            f.stop_committing()
            assert f.resume(mgr._stream.cuda_stream) and f.resize(take_blks * 16, take_blks * 16)
            assert mgr.impl.get_storage_statistics(CacheLevel(0))[swa_pg].free < free_swa
        assert mgr.impl.get_storage_statistics(CacheLevel(0))[swa_pg].free == 0

        # Growth to 81 -> target_cpp=96 needs 1 SWA slot with 0 free; fallback flushes history=79
        # first to free stale block 0 and retries growth cleanly.
        assert mgr.try_allocate_generation(_make_req(1, 64, 80, draft_len=0))
        assert kv.capacity == 96 and kv.history_length == 79
        assert 1 not in mgr._deferred_hist_len
    finally:
        for f in fillers:
            f.close()
        mgr._remove_kv_cache(1)
        mgr.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_cpp_fast_paths_commit_evict_restore_bitwise() -> None:
    from cuda.bindings import driver as drv

    tpb, role = 16, DataRole("k")
    # Distinct buffer sizes (64 KiB vs 128 KiB) create two separate pool groups (PG 0 dense,
    # PG 1 SWA) with overlapping 0-based SlotIds and exact slot counts (32 / 16 per 2 MiB grain)
    # so fillers deterministically evict all suspended pages to the host tier and restore them.
    buf0, buf1 = 64 * 1024, 128 * 1024
    cfg = KVCacheManagerConfig(
        tokens_per_block=tpb,
        max_util_for_resume=1.0,
        layers=[
            AttentionLayerConfig(layer_id=0, buffers=[BufferConfig(role=role, size=buf0)]),
            AttentionLayerConfig(
                layer_id=1,
                buffers=[BufferConfig(role=role, size=buf1)],
                sliding_window_size=64,
            ),
        ],
        cache_tiers=[
            GpuCacheTierConfig(quota=4 << 20),
            HostCacheTierConfig(quota=16 << 20),
        ],
    )
    mgr = KVCacheManager(cfg)
    stream = torch.cuda.Stream()
    opened: list[object] = []
    try:
        gpu_stats = mgr.get_storage_statistics(CacheLevel(0))
        assert len(gpu_stats) == 2

        # Warm and release two caches to populate recycled SlotIds with distinct readyEvents.
        for warmup_id in (100, 101):
            warm = mgr.create_kv_cache(id=warmup_id)
            opened.append(warm)
            assert warm.resume(stream.cuda_stream) and warm.resize(4 * tpb, 4 * tpb)
            warm.close()
            opened.remove(warm)

        base0, stride0 = mgr.get_mem_pool_base_address(0, role), mgr.get_page_stride(0, role)
        base1, stride1 = mgr.get_mem_pool_base_address(1, role), mgr.get_page_stride(1, role)
        tokens = list(range(1, 1 + 16 * tpb))
        kvc = mgr.create_kv_cache(id=1, input_tokens=tokens)
        opened.append(kvc)
        assert kvc.resume(stream.cuda_stream) and kvc.resize(len(tokens), len(tokens))
        expected0 = [torch.full((buf0,), (i * 17 + 3) & 0xFF, dtype=torch.uint8) for i in range(16)]
        expected1 = [
            torch.full((buf1,), (i * 23 + 11) & 0xFF, dtype=torch.uint8) for i in range(16)
        ]
        for i, page_idx in enumerate(kvc.get_base_page_indices(0)):
            (err,) = drv.cuMemcpyHtoDAsync(
                int(base0) + int(page_idx) * int(stride0),
                expected0[i].data_ptr(),
                buf0,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
        initial1 = [int(idx) for idx in kvc.get_base_page_indices(1)]
        assert len(initial1) == 16 and all(idx >= 0 for idx in initial1[12:16])
        for i in range(12, 16):
            (err,) = drv.cuMemcpyHtoDAsync(
                int(base1) + initial1[i] * int(stride1),
                expected1[i].data_ptr(),
                buf1,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
        kvc.commit(tokens, is_end=False)
        kvc.suspend()

        # Derive eviction pressure dynamically from actual GPU pool totals to guarantee eviction
        # of both pool groups (16 dense pages + 4 live SWA pages) onto the host tier.
        host_before = [s.total - s.free for s in mgr.get_storage_statistics(CacheLevel(1))]
        gpu_totals = [s.total for s in mgr.get_storage_statistics(CacheLevel(0))]
        swa_blks_per_filler = 4
        num_fillers = gpu_totals[1] // swa_blks_per_filler
        blks_per_filler = gpu_totals[0] // num_fillers
        assert num_fillers >= 1 and blks_per_filler >= swa_blks_per_filler
        fillers = []
        for idx in range(num_fillers):
            f = mgr.create_kv_cache(id=200 + idx)
            opened.append(f)
            assert f.resume(stream.cuda_stream)
            assert f.resize(blks_per_filler * tpb, blks_per_filler * tpb)
            fillers.append(f)

        host_after_evict = [s.total - s.free for s in mgr.get_storage_statistics(CacheLevel(1))]
        assert host_after_evict[0] - host_before[0] >= 16
        assert host_after_evict[1] - host_before[1] >= 4
        assert all(s.evictable == 0 for s in mgr.get_storage_statistics(CacheLevel(0)))

        for f in fillers:
            f.close()
            opened.remove(f)

        assert kvc.resume(stream.cuda_stream)
        host_after_restore = [s.total - s.free for s in mgr.get_storage_statistics(CacheLevel(1))]
        assert host_after_restore[0] <= host_after_evict[0] - 16
        assert host_after_restore[1] <= host_after_evict[1] - 4

        restored0 = [int(idx) for idx in kvc.get_base_page_indices(0)]
        assert len(restored0) == 16 and all(idx >= 0 for idx in restored0)
        readback0 = torch.empty((buf0,), dtype=torch.uint8)
        for i, page_idx in enumerate(restored0):
            (err,) = drv.cuMemcpyDtoHAsync(
                readback0.data_ptr(),
                int(base0) + page_idx * int(stride0),
                buf0,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
            stream.synchronize()
            assert torch.equal(readback0, expected0[i])
        restored1 = [int(idx) for idx in kvc.get_base_page_indices(1)]
        assert len(restored1) == 16 and all(idx >= 0 for idx in restored1[12:16])
        readback1 = torch.empty((buf1,), dtype=torch.uint8)
        for i in range(12, 16):
            (err,) = drv.cuMemcpyDtoHAsync(
                readback1.data_ptr(),
                int(base1) + restored1[i] * int(stride1),
                buf1,
                stream.cuda_stream,
            )
            assert err == drv.CUresult.CUDA_SUCCESS
            stream.synchronize()
            assert torch.equal(readback1, expected1[i])
        kvc.close()
        opened.remove(kvc)

        reused = mgr.create_kv_cache(id=3, input_tokens=tokens)
        opened.append(reused)
        assert reused.num_committed_tokens == len(tokens) and reused.resume(stream.cuda_stream)
        reused.close()
        opened.remove(reused)
    finally:
        stream.synchronize()
        for c in list(opened):
            c.close()
        mgr.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_csa2_defer_decode_resize_and_scratch_guard() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import (
        CSA2CacheManager,
        CSA2CacheRole,
    )
    from tensorrt_llm._torch.attention.backends.sparse.csa2.params import CSA2Layout

    layout = CSA2Layout((0, 2), (1,), (1,), window_size=256)
    roles = (
        (0, CSA2CacheRole.SWA),
        (1, CSA2CacheRole.SWA),
        (1, CSA2CacheRole.GLOBAL),
        (1, CSA2CacheRole.COMPRESSOR_KV),
    )

    def make_csa2(enable_swa_scratch_reuse: bool) -> CSA2CacheManager:
        return CSA2CacheManager(
            KvCacheConfig(
                max_gpu_total_bytes=64 << 20,
                host_cache_size=0,
                enable_block_reuse=False,
                enable_swa_scratch_reuse=enable_swa_scratch_reuse,
                dtype="bfloat16",
            ),
            CacheType.SELFKONLY,
            num_layers=2,
            tokens_per_block=128,
            max_seq_len=512,
            max_batch_size=2,
            max_num_tokens=256,
            mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
            dtype=DataType.BF16,
            vocab_size=1024,
            layout=layout,
            encoder_replay=False,
        )

    # enable_swa_scratch_reuse=True must disable automatic deferred decode resize on CSA2CacheManager.
    mgr_scratch = make_csa2(enable_swa_scratch_reuse=True)
    try:
        assert not mgr_scratch._can_defer_decode_resize()
        kv_s = mgr_scratch.impl.create_kv_cache(id=1)
        mgr_scratch.kv_cache_map[1] = kv_s
        mgr_scratch.index_mapper.add_new_sequence(1)
        kv_s.stop_committing()
        assert kv_s.resume(mgr_scratch._stream.cuda_stream)
        assert kv_s.resize(120, 0) and kv_s.resize(120, 120)
        req_s = _make_req(1, 120, 120)
        assert mgr_scratch.try_allocate_generation(req_s)
        assert 1 not in mgr_scratch._logical_cap and kv_s.capacity == 121
    finally:
        if 1 in mgr_scratch.kv_cache_map:
            mgr_scratch.free_resources(_make_req(1, 120, 121))
        mgr_scratch.shutdown()

    def run_trace(lazy: bool) -> tuple[list[dict[tuple[int, CSA2CacheRole], list[bool]]], int]:
        mgr = make_csa2(enable_swa_scratch_reuse=False)
        try:
            if not lazy:
                mgr._defer_decode_resize_flag = False
            assert mgr._can_defer_decode_resize() is lazy
            kv = mgr.impl.create_kv_cache(id=1)
            mgr.kv_cache_map[1] = kv
            mgr.index_mapper.add_new_sequence(1)
            kv.stop_committing()
            assert kv.resume(mgr._stream.cuda_stream)
            assert kv.resize(120, 0) and kv.resize(120, 120)

            saw_deferred = False
            checked_boundaries: set[int] = set()
            step_masks: list[dict[tuple[int, CSA2CacheRole], list[bool]]] = []
            cur_tokens = 120
            # Cross COMPRESSOR_KV (w=2: stale at 129, 257, 385) and SWA (w=256: stale at 383).
            while cur_tokens < 400:
                req = _make_req(1, 120, cur_tokens)
                assert mgr.try_allocate_generation(req)
                cur_tokens += 1
                req.max_beam_num_tokens = cur_tokens
                mgr.update_resources(types.SimpleNamespace(generation_requests=[req]))
                if kv.history_length < (mgr.get_history_length(req) or 0):
                    saw_deferred = True
                masks = {
                    (layer, role): [idx >= 0 for idx in mgr.get_cache_indices(1, layer, role)]
                    for layer, role in roles
                }
                hist = mgr.get_history_length(req)
                if hist == 129:
                    checked_boundaries.add(129)
                    assert masks[1, CSA2CacheRole.COMPRESSOR_KV] == [False, True]
                    assert masks[0, CSA2CacheRole.SWA] == [True, True]
                    assert masks[1, CSA2CacheRole.GLOBAL] == [True, True]
                elif hist == 383:
                    checked_boundaries.add(383)
                    assert masks[0, CSA2CacheRole.SWA] == [False, True, True]
                    assert masks[1, CSA2CacheRole.SWA] == [False, True, True]
                    assert masks[1, CSA2CacheRole.GLOBAL] == [True, True, True]
                    assert masks[1, CSA2CacheRole.COMPRESSOR_KV] == [False, False, True]
                step_masks.append(masks)
            assert saw_deferred is lazy and checked_boundaries == {129, 383}
            done = _make_req(1, 120, cur_tokens, state=LlmRequestState.GENERATION_COMPLETE)
            mgr.update_resources(types.SimpleNamespace(generation_requests=[done]))
            final_hist = kv.history_length
            return step_masks, final_hist
        finally:
            if 1 in mgr.kv_cache_map:
                mgr.free_resources(_make_req(1, 120, 400))
            mgr.shutdown()

    ref_masks, ref_hist = run_trace(lazy=False)
    lazy_masks, lazy_hist = run_trace(lazy=True)
    assert lazy_hist == ref_hist == 399
    assert lazy_masks == ref_masks


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gpu_disagg_prealloc_reclaim_prevents_resume_threshold_stall() -> None:
    """Real GPU-only KVCacheManagerV2 reclaims optional disagg prealloc for growth and 0.95 resume."""
    import math

    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
    from tensorrt_llm.bindings import SamplingConfig

    tpb = 64
    mgr = KVCacheManagerV2(
        KvCacheConfig(
            max_tokens=128 * tpb,
            host_cache_size=0,
            enable_block_reuse=False,
            max_util_for_resume=0.95,
            disagg_gen_prealloc_tokens=256,
        ),
        CacheType.SELF,
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        tokens_per_block=tpb,
        max_seq_len=16384,
        max_batch_size=8,
        mapping=Mapping(world_size=1, rank=0, tp_size=1, pp_size=1),
        dtype=DataType.HALF,
        vocab_size=1024,
    )

    def _real_gen_init_req(rid: int, prompt: int, output: int) -> LlmRequest:
        req = LlmRequest(
            request_id=rid,
            max_new_tokens=output,
            input_tokens=[rid] * prompt,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
        )
        req.state = LlmRequestState.DISAGG_GENERATION_INIT
        return req

    reqs: list[LlmRequest] = []
    fillers = []
    try:
        total_pages = mgr.impl.get_storage_statistics(CacheLevel(0))[0].total
        assert total_pages >= 128

        # 1) Exact tight GPU-only pool: filler + A (64 pages) + B (60 prompt + 4 optional) = total_pages.
        pad_pages = total_pages - 128
        if pad_pages > 0:
            kv_fill = mgr.impl.create_kv_cache(id=99)
            fillers.append(kv_fill)
            kv_fill.stop_committing()
            assert kv_fill.resume(mgr._stream.cuda_stream) and kv_fill.resize(
                pad_pages * tpb, pad_pages * tpb
            )

        req_a = _real_gen_init_req(1, prompt=3712, output=386)
        req_b = _real_gen_init_req(2, prompt=3840, output=257)
        reqs.extend([req_a, req_b])

        kv_a = mgr.impl.create_kv_cache(id=1)
        mgr.kv_cache_map[1] = kv_a
        mgr.index_mapper.add_new_sequence(1)
        kv_a.stop_committing()
        assert kv_a.resume(mgr._stream.cuda_stream) and kv_a.resize(4096, 4096)

        assert mgr.prepare_disagg_gen_init(req_b)
        kv_b = mgr.kv_cache_map[2]
        assert kv_b.capacity == 4096 and kv_b.history_length == 3840
        assert mgr._disagg_prealloc_credit[2] == 256
        assert mgr.impl.get_storage_statistics(CacheLevel(0))[0].free == 0
        b_prompt_pages = [int(idx) for idx in kv_b.get_base_page_indices(0)[:60]]

        # A needs page 65 while B is still receiving: reclaims B's 4 optional tail pages in place
        # without moving or releasing any of B's 60 prompt receive pages.
        req_a.state = LlmRequestState.GENERATION_IN_PROGRESS
        assert mgr.try_allocate_generation(req_a)
        assert kv_a.is_active and kv_a.num_blocks == 65
        assert kv_b.is_active and kv_b.capacity == 3840 and kv_b.history_length == 3840
        assert 2 not in mgr._disagg_prealloc_credit
        assert [int(idx) for idx in kv_b.get_base_page_indices(0)[:60]] == b_prompt_pages
        assert mgr.impl.get_storage_statistics(CacheLevel(0))[0].free == 3

        # 2) Real C++ max_util_for_resume=0.95 gate: push utilization just above 0.95 using E's 4
        # optional prealloc pages, verify direct resume() rejects, and verify resume_request()
        # reclaims E's optional pages to bring utilization <= 0.95 and succeeds.
        mgr.free_resources(req_a)
        mgr.free_resources(req_b)
        reqs.clear()
        for f in fillers:
            f.close()
        fillers.clear()

        threshold_pages = math.floor(total_pages * 0.95)
        e_prompt_pages = 58
        d_pages = (threshold_pages + 1) - (e_prompt_pages + 4)
        assert d_pages > 0

        req_d = _real_gen_init_req(3, prompt=d_pages * tpb, output=64)
        req_e = _real_gen_init_req(4, prompt=e_prompt_pages * tpb, output=300)
        req_c = _real_gen_init_req(5, prompt=tpb, output=64)
        reqs.extend([req_d, req_e, req_c])

        kv_d = mgr.impl.create_kv_cache(id=3)
        mgr.kv_cache_map[3] = kv_d
        mgr.index_mapper.add_new_sequence(3)
        kv_d.stop_committing()
        assert kv_d.resume(mgr._stream.cuda_stream) and kv_d.resize(d_pages * tpb, d_pages * tpb)

        assert mgr.prepare_disagg_gen_init(req_e)
        kv_e = mgr.kv_cache_map[4]
        assert kv_e.capacity == (e_prompt_pages + 4) * tpb and mgr._disagg_prealloc_credit[4] == 256
        stats = mgr.impl.get_storage_statistics(CacheLevel(0))[0]
        assert stats.total - stats.free == threshold_pages + 1

        kv_c = mgr.impl.create_kv_cache(id=5)
        mgr.kv_cache_map[5] = kv_c
        mgr.index_mapper.add_new_sequence(5)
        kv_c.stop_committing()
        assert not kv_c.is_active
        assert not kv_c.resume(mgr._stream.cuda_stream)  # Real C++ 0.95 gate blocks resume.
        assert mgr.resume_request(req_c)
        assert kv_c.is_active
        assert kv_e.capacity == e_prompt_pages * tpb and 4 not in mgr._disagg_prealloc_credit
        stats_after = mgr.impl.get_storage_statistics(CacheLevel(0))[0]
        assert stats_after.total - stats_after.free == threshold_pages - 3
    finally:
        mgr._stream.synchronize()
        for f in fillers:
            f.close()
        for r in list(reqs):
            if r.py_request_id in mgr.kv_cache_map:
                mgr.free_resources(r)
        mgr.shutdown()
