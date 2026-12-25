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
"""KvHostHelper windows and the KVCacheManagerV2 work it runs (deferred closes and GPU-tier
context prefetches), on mock KvCaches. No GPU required."""

import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import host_helper as host_helper_mod
from tensorrt_llm._torch.pyexecutor.kv_cache.host_helper import PREFETCH, RELEASE, KvHostHelper
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm.runtime.kv_cache_manager_v2 import RemoteMemError, RemoteTransport

pytestmark = pytest.mark.cpu_only


def _helper() -> KvHostHelper:
    """A helper driven by `run_one` on the test thread."""
    return KvHostHelper(None, start_thread=False)


# A protective timeout for the threaded tests: far beyond what any of them needs.
_TIMEOUT_S = 30


def _release_when_waiting(helper: KvHostHelper, release: threading.Event):
    """Let the item finish only once the executor starts waiting under the condition."""
    wait_for = helper._cond.wait_for

    def unblock(predicate):
        assert not predicate()
        release.set()
        return wait_for(predicate, timeout=_TIMEOUT_S)

    return patch.object(helper._cond, "wait_for", side_effect=unblock)


class _Clock:
    """time.monotonic for the helper, moved by the test."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


# ---------------------------------------------------------------------------
# KvHostHelper
# ---------------------------------------------------------------------------


def test_nothing_runs_outside_a_window() -> None:
    helper = _helper()
    ran = []
    for kind in (RELEASE, PREFETCH):
        helper.submit(kind, lambda kind=kind: ran.append(kind))

    assert helper.run_one() is False
    helper.begin_wait()
    helper.end_wait()
    helper.begin_forward(may_capture=True)
    assert helper.run_one() is False
    helper.end_forward()
    assert ran == []


def test_the_wait_window_runs_releases_only() -> None:
    helper = _helper()
    ran = []
    helper.submit(PREFETCH, lambda: ran.append("prefetch"))
    helper.submit(RELEASE, lambda: ran.append("release"))

    helper.begin_wait()
    while helper.run_one():
        pass

    assert ran == ["release"]
    assert helper.num_pending(PREFETCH) == 1


def test_a_forward_without_capture_runs_every_kind_in_priority_order() -> None:
    helper = _helper()
    ran = []
    helper.submit(PREFETCH, lambda: ran.append("prefetch"))
    helper.submit(RELEASE, lambda: ran.append("release"))

    helper.begin_forward(may_capture=False)
    while helper.run_one():
        pass

    assert ran == ["release", "prefetch"]
    assert helper.num_run == [1, 1]


def test_prefetches_start_only_early_in_a_forward(monkeypatch) -> None:
    clock = _Clock()
    monkeypatch.setattr(host_helper_mod, "time", SimpleNamespace(monotonic=clock.monotonic))
    helper = KvHostHelper(None, start_thread=False, forward_start_fraction=0.5)
    helper.begin_forward(may_capture=False)
    clock.now += 0.01  # one 10 ms forward: the cutoff is 5 ms into the next
    helper.end_forward()
    assert helper._forward_ema == pytest.approx(0.01)
    ran = []
    helper.submit(PREFETCH, lambda: ran.append("early"))
    helper.submit(RELEASE, lambda: ran.append("release"))

    helper.begin_forward(may_capture=False)
    clock.now += 0.005  # at the cutoff: too late for it
    while helper.run_one():
        pass
    assert ran == ["release"]
    helper.end_forward()  # a 5 ms forward: the average is now 9 ms, the cutoff 4.5 ms in

    helper.begin_forward(may_capture=False)
    clock.now += 0.0044  # just before the cutoff
    assert helper.run_one() is True
    assert ran == ["release", "early"]


def test_a_forward_that_may_capture_waits_for_the_running_item() -> None:
    helper = KvHostHelper(None, name="kv-host-helper-test")
    started, release = threading.Event(), threading.Event()
    done = []

    def item():
        started.set()
        release.wait(_TIMEOUT_S)
        done.append(True)

    try:
        helper.submit(RELEASE, item)
        helper.begin_wait()
        assert started.wait(_TIMEOUT_S)
        helper.end_wait()
        with _release_when_waiting(helper, release):
            helper.begin_forward(may_capture=True)

        assert done == [True]
        assert helper.num_forward_waits == 1
    finally:
        helper.stop()


def test_an_item_error_is_raised_on_the_executor_thread() -> None:
    helper = _helper()

    def failing():
        raise RuntimeError("close failed")

    helper.submit(RELEASE, failing)
    helper.begin_wait()
    assert helper.run_one() is True

    with pytest.raises(RuntimeError, match="close failed"):
        helper.begin_forward(may_capture=True)
    helper.begin_forward(may_capture=True)  # raised once


def test_failed_capacity_probe_does_not_block_later_prefetches() -> None:
    helper = _helper()

    def failing_close():
        raise RuntimeError("close failed")

    def probe_during_read():
        # run_one drives both sides on this thread, with the read still in flight.
        with pytest.raises(RuntimeError, match="close failed"):
            helper.hold_running_prefetch()

    helper.submit(RELEASE, failing_close)
    helper.submit(PREFETCH, probe_during_read)
    helper.submit(PREFETCH, lambda: None)
    helper.begin_forward(may_capture=False)
    assert helper.run_one()
    assert helper.run_one()
    helper.raise_pending_error()
    assert helper.run_one()
    helper.end_forward()


def test_drain_runs_inline_and_drops_the_queued_items() -> None:
    helper = _helper()
    ran = []
    helper.submit(RELEASE, lambda: ran.append("ticket"))

    helper.drain(RELEASE, lambda: ran.append("inline"))

    assert ran == ["inline"]
    assert helper.num_pending(RELEASE) == 0


def test_the_thread_runs_items_and_stops() -> None:
    helper = KvHostHelper(None)
    done = threading.Event()
    try:
        helper.submit(RELEASE, done.set)
        helper.begin_wait()
        assert done.wait(_TIMEOUT_S)
    finally:
        helper.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        helper.submit(RELEASE, done.set)


# ---------------------------------------------------------------------------
# Deferred closes on the helper
# ---------------------------------------------------------------------------


def _manager(request_ids=(), is_draft=False, cls=KVCacheManagerV2):
    """A manager whose release and claim paths run for real on mock KvCaches."""
    manager = object.__new__(cls)
    caches = {rid: Mock(beam_width=1, locality_domain_id=0) for rid in request_ids}
    manager.kv_cache_map = dict(caches)
    manager.impl = Mock(num_locality_domains=1)
    manager.impl.init_config.layers = []
    manager.index_mapper = Mock()
    manager.index_mapper.num_free_slots.return_value = 8
    manager.num_pools = 1
    manager.is_draft = is_draft
    manager.kv_connector_manager = None
    manager.conversation_manager = None
    manager.enable_block_reuse = True
    manager._can_publish_block_reuse = not is_draft
    manager.tokens_per_block = 4
    manager._has_cp_helix = False
    manager._early_freed_index_requests = set()
    manager._mixed_precision_low_prefix_len = {}
    manager._deferred_closes = deque()
    manager._failed_deferred_closes = deque()
    manager._pending_preemption = {}
    manager._allocated_draft_lens = {}
    manager._inflight_draft_lens = {}
    manager._request_stats_enabled_ids = set()
    manager._fresh_pages_filled = {}
    manager._disagg_receive_ready = {}
    manager._on_allocation_stream = set()
    manager._allocation_ready = {}
    manager._retained_generation_allocations = {}
    return manager, caches


def _finished(request_id, *, generation_only=False, context_only=False, termination_requested=True):
    return Mock(
        py_request_id=request_id,
        is_generation_only_request=generation_only,
        is_context_only_request=context_only,
        is_dummy=False,
        py_request_termination_requested=termination_requested,
        py_request_terminated=False,
    )


def test_deferred_closes_run_on_the_helper_in_a_wait() -> None:
    manager, caches = _manager([7])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True, start_thread=False)

    manager.free_resources(_finished(7, generation_only=True))

    caches[7].close.assert_not_called()
    assert helper.num_pending(RELEASE) == 1
    helper.begin_wait()
    assert helper.run_one() is True
    caches[7].close.assert_called_once_with()
    manager.impl.clear_stats_excluded.assert_called_once_with(7)
    # Its pages were back before a scheduler could run out: a flush does not report it, so a
    # context request out of pages preempts instead of waiting for pages that are not coming.
    assert manager.flush_deferred_closes() is False


def test_a_flush_reports_the_close_the_helper_was_running() -> None:
    manager, caches = _manager([7])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True)
    started, release = threading.Event(), threading.Event()

    def close():
        started.set()
        release.wait(_TIMEOUT_S)

    caches[7].close.side_effect = close
    try:
        manager.free_resources(_finished(7, generation_only=True))
        helper.begin_wait()
        assert started.wait(_TIMEOUT_S)
        helper.end_wait()
        # A popped close still has pages to give back. Retry the allocation
        # before stripping another request's preallocated credit.
        assert not manager._deferred_closes
        manager._disagg_prealloc_credit = {9: 3}
        with _release_when_waiting(helper, release):
            assert manager._retry_after_reclaiming_disagg_prealloc(lambda: True)
        assert manager._disagg_prealloc_credit == {9: 3}
        assert manager.flush_deferred_closes() is False
    finally:
        manager.stop_host_helper()


def test_a_flush_reports_a_close_that_ended_after_its_window_before_the_flush() -> None:
    """A close the helper started in a wait and finished after the executor left the wait (here,
    before the flush even begins) may have given its pages back after the executor's allocation
    failed: the next flush reports it, once."""
    manager, caches = _manager([7])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True)
    started, release = threading.Event(), threading.Event()

    def close():
        started.set()
        release.wait(_TIMEOUT_S)

    caches[7].close.side_effect = close
    try:
        manager.free_resources(_finished(7, generation_only=True))
        helper.begin_wait()
        assert started.wait(_TIMEOUT_S)
        helper.end_wait()
        release.set()
        # Completion, not time: drain waits for the running item to return in full (both of
        # its counts included) and reports nothing itself.
        helper.drain(RELEASE, lambda: None)
        assert manager._num_helper_closes == 1
        assert manager._num_late_helper_closes == 1

        assert manager.flush_deferred_closes() is True
        assert manager.flush_deferred_closes() is False
    finally:
        manager.stop_host_helper()


def test_a_flush_closes_what_the_helper_has_not_started() -> None:
    manager, caches = _manager([7, 8])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True, start_thread=False)
    manager.free_resources(_finished(7, generation_only=True))
    manager.free_resources(_finished(8, generation_only=True))

    assert manager.flush_deferred_closes() is True

    caches[7].close.assert_called_once_with()
    caches[8].close.assert_called_once_with()
    helper.begin_wait()
    assert helper.run_one() is False  # its tickets were dropped
    assert not manager._deferred_closes


@pytest.mark.parametrize(
    "options, immediate",
    [
        ({}, {"context_only": True}),
        ({"context_only": True, "generation_only": False}, {"generation_only": True}),
        ({"context_only": True}, {"context_only": True, "termination_requested": False}),
    ],
    ids=["context-disabled", "generation-disabled", "admission-rollback"],
)
def test_only_enabled_terminal_releases_are_deferred(options, immediate) -> None:
    manager, caches = _manager([7, 8])
    manager.enable_deferred_close(True, **options)
    manager.free_resources(_finished(7, **immediate))
    caches[7].close.assert_called_once_with()
    assert not manager._deferred_closes

    # A terminal release of an enabled kind still goes through the queue.
    context_enabled = options.get("context_only", False)
    manager.free_resources(
        _finished(8, context_only=context_enabled, generation_only=not context_enabled)
    )
    caches[8].close.assert_not_called()
    assert list(manager._deferred_closes) == [caches[8]]
    manager.flush_deferred_closes()
    caches[8].close.assert_called_once_with()


def test_close_rejection_keeps_ownership_and_retries_only_failed_handles() -> None:
    manager, caches = _manager([7, 8, 9])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True, start_thread=False)
    helper.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        manager.free_resources(_finished(9, generation_only=True))
    caches[9].close.assert_called_once_with()
    assert not manager._deferred_closes
    manager.stop_host_helper()
    for rid in (7, 8):
        caches[rid].close.side_effect = [RuntimeError(f"close {rid}"), None]
        manager.free_resources(_finished(rid, generation_only=True))
    with pytest.raises(RuntimeError, match="close 7"):
        manager.stop_host_helper()
    assert list(manager._failed_deferred_closes) == [caches[7], caches[8]]
    manager._shutdown_caches()
    for rid in (7, 8):
        assert caches[rid].close.call_count == 2
        caches[rid]._detach_request_stats.assert_called_once_with()
    manager.impl.shutdown.assert_called_once_with()


def test_a_deferred_release_forgets_the_request_at_once() -> None:
    manager, _ = _manager([7])
    manager.impl.num_locality_domains = 2  # read through the impl
    manager._locality_domain_load = [1, 0]
    manager._mixed_precision_low_prefix_len[7] = 16
    manager.enable_deferred_close(True)

    manager.free_resources(_finished(7, generation_only=True))

    assert manager._locality_domain_load == [0, 0]
    assert 7 not in manager._mixed_precision_low_prefix_len


def test_the_helper_does_not_release_for_a_cache_lender() -> None:
    manager, _ = _manager([7])
    manager._sharing = Mock()
    manager.enable_deferred_close(True)

    assert manager.enable_host_helper(None, releases=True, start_thread=False) is None
    assert manager._helper_releases is False


def test_stopping_the_helper_runs_the_pending_closes() -> None:
    manager, caches = _manager([7])
    manager.enable_deferred_close(True)
    manager.enable_host_helper(None, releases=True, start_thread=False)
    manager.free_resources(_finished(7, generation_only=True))

    manager.stop_host_helper()

    caches[7].close.assert_called_once_with()
    assert manager._host_helper is None


# ---------------------------------------------------------------------------
# Context claims ahead
# ---------------------------------------------------------------------------


def _context_request(request_id, num_tokens=16):
    req = Mock(
        py_request_id=request_id,
        is_first_context_chunk=True,
        is_dummy=False,
        is_disagg_generation_init_state=False,
        lora_task_id=None,
        cache_salt=None,
        return_perf_metrics=False,
        kv_cache_retention_config=None,
    )
    req.tokens = list(range(num_tokens))
    return req


def test_committed_prompt_depth() -> None:
    mixed, _ = _manager()
    mixed.impl.init_config.layers = [Mock(sliding_window_size=None), Mock(sliding_window_size=16)]
    assert mixed.committed_prompt_depth(10) == 0
    manager, _ = _manager()  # tokens_per_block 4
    assert manager.committed_prompt_depth(10) == 8
    manager._can_publish_block_reuse = False
    assert manager.committed_prompt_depth(10) == 0
    manager._can_publish_block_reuse = True
    manager.reuse_match_backoff = 1
    assert manager.committed_prompt_depth(10) == 0
    manager.reuse_match_backoff = 0
    manager.enable_block_reuse = False
    assert manager.committed_prompt_depth(10) == 0


# ---------------------------------------------------------------------------
# Context prefetch
# ---------------------------------------------------------------------------


def _prefetch_manager(limit, cls=KVCacheManagerV2, *, releases=False):
    manager, _ = _manager(cls=cls)
    # req.tokens represents the evidence after excluding the final prompt token.
    manager._reuse_token_source = lambda req: range(len(req.tokens) + 1)
    manager._context_reuse_tokens = lambda req, reuse_limit=None: req.tokens
    manager.context_reuse_claim_limit = lambda req: None
    manager.reuse_match_backoff = 0
    manager.impl.num_locality_domains = 1
    manager.kv_cache_manager_py_config = None
    manager._derive_reuse_salt = lambda salt: None
    manager._can_evict = True  # a host or disk tier below the GPU
    manager.impl._prefetch_reuse_to_gpu.return_value = (limit, False)
    helper = manager.enable_host_helper(
        None, releases=releases, prefetch_blocks=limit, start_thread=False
    )
    return manager, helper


@pytest.mark.parametrize("partial_reuse", [False, True])
def test_prefetch_charges_partial_pages_after_connector_alignment(partial_reuse) -> None:
    manager, _ = _prefetch_manager(limit=1)
    manager.tokens_per_block = manager._ledger_tokens_per_block = 64
    # A 66-token continuation can match an entire 65-token single-beam commit.
    manager.kv_cache_manager_py_config = SimpleNamespace(
        enable_partial_reuse=partial_reuse, enable_partial_commit=not partial_reuse
    )
    req = _context_request(5, num_tokens=65)
    assert manager.context_prefetch_blocks_for(req) == 2
    assert manager.offer_context_prefetch([req]) == 0
    manager.kv_connector_manager = SimpleNamespace(requires_block_aligned_reuse=True)
    assert manager.context_prefetch_blocks_for(req) == 1
    manager.context_reuse_claim_limit = lambda req: 0
    assert manager.context_prefetch_blocks_for(req) == 0


def test_prefetch_plan_respects_fp4_mla_whole_block_reuse_limit() -> None:
    from tensorrt_llm._torch.attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2

    manager, helper = _prefetch_manager(limit=1, cls=Fp4MlaKVCacheManagerV2)
    del manager._context_reuse_tokens
    manager._augment_tokens_for_block_reuse = lambda tokens, req, end=None: list(tokens[:end])
    manager.tokens_per_block = manager._ledger_tokens_per_block = 64
    manager.kv_cache_manager_py_config = SimpleNamespace(
        enable_partial_reuse=True, enable_partial_commit=False
    )
    # 66-token prompt (len(_reuse_token_source(req)) == 66) with partial reuse on:
    # base KVCacheManagerV2 charges 2 blocks, FP4 MLA narrows to 64 tokens -> 1 block.
    req = _context_request(5, num_tokens=65)
    assert manager.context_prefetch_blocks_for(req) == 1
    assert manager.offer_context_prefetch([req]) == 1
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is True
    (_, tokens, _, _), _ = manager.impl._prefetch_reuse_to_gpu.call_args
    assert len(tokens) == 64


def test_prefetch_plan_respects_csa2_decoder_replay_reuse_limit() -> None:
    from tensorrt_llm._torch.attention.backends.sparse.csa2.cache_manager import CSA2CacheManager

    manager, helper = _prefetch_manager(limit=4, cls=CSA2CacheManager)
    del manager._context_reuse_tokens
    manager._augment_tokens_for_block_reuse = lambda tokens, req, end=None: list(tokens[:end])
    manager.tokens_per_block = manager._ledger_tokens_per_block = 64
    manager._decoder_replay_window = 128
    manager._encoder_replay_enabled = False
    req = SimpleNamespace(
        py_request_id=5,
        is_first_context_chunk=True,
        is_dummy=False,
        is_disagg_generation_init_state=False,
        lora_task_id=None,
        cache_salt=None,
        prompt_len=256,
        tokens=list(range(255)),
        py_return_context_logits=False,
    )
    assert manager.context_prefetch_blocks_for(req) == 2
    assert manager.offer_context_prefetch([req]) == 1
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is True
    (_, tokens, _, _), _ = manager.impl._prefetch_reuse_to_gpu.call_args
    assert len(tokens) == 128

    full_decoder_req = SimpleNamespace(
        **{**req.__dict__, "py_request_id": 6, "py_return_context_logits": True}
    )
    assert manager.context_prefetch_blocks_for(full_decoder_req) == 0
    assert manager.offer_context_prefetch([full_decoder_req]) == 0

    remote_tail_req = SimpleNamespace(
        **{
            **req.__dict__,
            "py_request_id": 7,
            "py_csa2_remote_tail_start": 64,
            "py_csa2_remote_tail_mode": "source",
        }
    )
    assert manager.context_prefetch_blocks_for(remote_tail_req) == 0


def test_a_prefetch_brings_the_prefix_to_the_gpu_tier_in_a_forward() -> None:
    manager, helper = _prefetch_manager(limit=8)

    assert manager.offer_context_prefetch([_context_request(5, num_tokens=16)]) == 1
    helper.begin_wait()
    assert helper.run_one() is False  # not in a GPU wait
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is True

    (scope, tokens, domain, _), _ = manager.impl._prefetch_reuse_to_gpu.call_args
    assert tokens == list(range(16)) and domain is None
    assert manager._prefetch_blocks == 4


def test_prefetched_blocks_stay_within_the_bound_until_claimed() -> None:
    manager, helper = _prefetch_manager(limit=6)
    first, second = _context_request(5, num_tokens=16), _context_request(6, num_tokens=16)

    assert manager.offer_context_prefetch([first, second]) == 1  # 4 + 4 blocks > 6
    manager._end_prefetch(5)  # its cache was created
    assert manager._prefetch_blocks == 0
    assert manager.offer_context_prefetch([second]) == 1


def test_the_scheduler_reads_the_prefetch_room_and_state() -> None:
    """What scheduler_config.context_prefetch_hold reads: the block limit, remaining room, and
    already-prefetched request membership."""
    manager, _ = _manager()
    assert manager.context_prefetch_block_limit == 0 and manager.context_prefetch_block_room() == 0
    manager, _ = _prefetch_manager(limit=10)
    assert (
        manager.context_prefetch_block_limit == 10 and manager.context_prefetch_block_room() == 10
    )
    manager.offer_context_prefetch([_context_request(5, num_tokens=16)])  # 4 blocks
    assert manager.context_prefetch_block_room() == 6
    assert manager.has_context_prefetch(5) and not manager.has_context_prefetch(6)
    manager._can_evict = False
    assert manager.context_prefetch_block_limit == 0 and manager.context_prefetch_block_room() == 0
    assert manager.offer_context_prefetch([_context_request(6)]) == 0
    assert not manager.has_context_prefetch(6)


@pytest.mark.parametrize("transport", [RemoteTransport.NIXL, RemoteTransport.FABRIC])
def test_only_retained_staged_sources_leave_no_prefetch_room(transport) -> None:
    manager, _ = _manager()
    manager._can_evict = manager._only_remote_below_gpu = True
    manager.impl.any_remote_level_failed = False
    tier = SimpleNamespace(
        transfer=SimpleNamespace(transport=transport), keep_copy_after_restore=True
    )
    manager.kv_cache_manager_py_config = SimpleNamespace(cache_tiers=[None, tier])
    helper = manager.enable_host_helper(None, releases=True, prefetch_blocks=8, start_thread=False)
    assert helper is not None and manager._helper_releases
    assert manager.context_prefetch_block_limit == (0 if transport == RemoteTransport.NIXL else 8)
    manager.stop_host_helper()


def test_stopping_the_helper_clears_a_live_prefetch_reservation() -> None:
    manager, helper = _prefetch_manager(limit=8)
    assert manager.offer_context_prefetch([_context_request(5, num_tokens=16)]) == 1
    assert manager._prefetch_blocks == 4 and helper.num_pending(PREFETCH) == 1
    prefetch = manager._prefetches[5]

    manager.stop_host_helper()

    assert manager._prefetches == {} and manager._prefetch_blocks == 0
    assert prefetch.cancelled
    manager.impl._prefetch_reuse_to_gpu.assert_not_called()


def test_creating_the_cache_cancels_a_queued_prefetch() -> None:
    manager, helper = _prefetch_manager(limit=8)
    manager.enable_stats = True
    manager._set_page_index_bufs = Mock()
    manager._impl_create_args = lambda *args, **kwargs: ("scope", {})
    manager.offer_context_prefetch([_context_request(5, num_tokens=16)])

    manager._create_kv_cache(5, None, list(range(16)))

    assert manager._prefetch_blocks == 0 and manager._prefetches == {}
    assert helper.num_pending(PREFETCH) == 0
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is False
    manager.impl._prefetch_reuse_to_gpu.assert_not_called()


@pytest.mark.parametrize("reason", ["miss", "full", "retired"])
def test_no_work_refunds_once_and_full_budget_does_not_build_keys(reason) -> None:
    manager, helper = _prefetch_manager(limit=4)
    if reason == "retired":
        manager.impl._prefetch_reuse_to_gpu.side_effect = RemoteMemError("retired")
    else:
        manager.impl._prefetch_reuse_to_gpu.return_value = (0, reason == "full")
    manager._context_reuse_tokens = Mock(wraps=manager._context_reuse_tokens)
    first, second = _context_request(5, num_tokens=16), _context_request(6, num_tokens=16)
    oversized = _context_request(7, num_tokens=32)
    assert manager.context_prefetch_blocks_for(first) == 4
    assert manager.offer_context_prefetch([oversized, first, second]) == 1
    assert manager.offer_context_prefetch([second]) == 0
    assert manager._context_reuse_tokens.call_count == 1
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is True
    helper.raise_pending_error()
    manager.impl.probe_reuse.assert_not_called()
    assert manager._prefetches[5].item is None

    # Neither kind of close proves room for this request's locality domain.
    assert manager.context_prefetch_block_room() == 4
    manager.kv_cache_map[8] = Mock()
    manager._remove_kv_cache(8)
    assert manager.offer_context_prefetch([first]) == 0
    manager._close_deferred(Mock())
    assert manager.has_context_prefetch(5)
    assert manager.offer_context_prefetch([first]) == 0
    manager.impl._prefetch_reuse_to_gpu.assert_called_once()
    # The second request takes the budget while the first one still waits.
    assert manager.offer_context_prefetch([first, second]) == 1
    assert manager._context_reuse_tokens.call_count == 2
    assert sorted(manager._prefetches) == [5, 6]
    assert manager._prefetch_blocks == 4
    manager._end_prefetch(5)
    assert not manager.has_context_prefetch(5)
    assert manager._prefetch_blocks == 4


@pytest.mark.parametrize("raises", [False, True])
def test_a_possible_migration_keeps_its_blocks(raises: bool) -> None:
    manager, helper = _prefetch_manager(limit=4)
    if raises:
        manager.impl._prefetch_reuse_to_gpu.side_effect = RuntimeError("partial migration")
    first, second = _context_request(5, num_tokens=16), _context_request(6, num_tokens=16)
    manager.offer_context_prefetch([first])
    helper.begin_forward(may_capture=False)
    helper.run_one()

    if raises:
        with pytest.raises(RuntimeError, match="partial migration"):
            helper.raise_pending_error()
    assert manager.offer_context_prefetch([second]) == 0
    assert manager._prefetch_blocks == 4
    assert manager._prefetches[5].item is None  # run: the tokens are not kept
    assert manager.offer_context_prefetch([first]) == 0  # nor is it offered again


@pytest.mark.parametrize("pages,one_to_one,room", [(1, True, 63), (1, False, 0), (None, True, 0)])
def test_only_clean_dense_prefetch_refunds_unused_blocks(pages, one_to_one, room) -> None:
    manager, helper = _prefetch_manager(limit=64)
    manager._prefetch_one_page_per_block = one_to_one
    manager.impl._prefetch_reuse_to_gpu.return_value = (pages, True)
    assert manager.offer_context_prefetch([_context_request(5, num_tokens=256)]) == 1
    helper.begin_forward(may_capture=False)
    assert helper.run_one()
    helper.raise_pending_error()
    assert manager._prefetch_blocks == 64
    assert manager.context_prefetch_block_room() == room
    assert manager.context_prefetch_block_room() == room
    manager._close_deferred(Mock())
    assert manager.has_context_prefetch(5)
    second = _context_request(6, num_tokens=252)
    assert manager.offer_context_prefetch([second]) == int(room == 63)
    manager._end_prefetch(5)
    assert manager.context_prefetch_block_room() == 64 - room


def test_rejected_submission_returns_its_entire_charge() -> None:
    manager, helper = _prefetch_manager(limit=4)
    helper.stop()
    with pytest.raises(RuntimeError, match="stopped"):
        manager.offer_context_prefetch([_context_request(5, num_tokens=16)])
    assert manager.context_prefetch_block_room() == 4
    assert not manager.has_context_prefetch(5)


def test_late_refund_cannot_cancel_a_new_reservation_with_the_same_id() -> None:
    manager, helper = _prefetch_manager(limit=4)
    req = _context_request(5, num_tokens=16)

    def reissue_before_refund(_scope, _tokens, _domain, is_cancelled):
        # The first transfer is still in flight when its ID is recycled.
        assert not is_cancelled()
        manager._end_prefetch(5)
        assert is_cancelled()
        assert manager.context_prefetch_block_room() == 0
        assert manager.offer_context_prefetch([_context_request(5, num_tokens=16)]) == 0
        return 0, True

    manager.impl._prefetch_reuse_to_gpu.side_effect = reissue_before_refund
    assert manager.offer_context_prefetch([req]) == 1
    helper.begin_forward(may_capture=False)
    assert helper.run_one()
    assert manager.offer_context_prefetch([_context_request(5, num_tokens=16)]) == 1
    assert helper.num_pending(PREFETCH) == 1
    assert manager.has_context_prefetch(5)
    assert manager.context_prefetch_block_room() == 0


def test_cancelled_prefetches_leave_the_helper_queue() -> None:
    manager, helper = _prefetch_manager(limit=8)
    # Offered and freed again and again with no forward window in between.
    for rid in range(3):
        assert manager.offer_context_prefetch([_context_request(rid)]) == 1
        manager.free_resources(_finished(rid, context_only=True))
        assert helper.num_pending(PREFETCH) == 0
        assert manager.context_prefetch_block_room() == 8

    manager.impl._prefetch_reuse_to_gpu.assert_not_called()
    assert manager.offer_context_prefetch([_context_request(3)]) == 1
    helper.begin_forward(may_capture=False)
    while helper.run_one():
        pass
    manager.impl._prefetch_reuse_to_gpu.assert_called_once()


def test_failed_helper_close_aborts_reuse_reset_before_publication() -> None:
    manager, caches = _manager([7])
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True, start_thread=False)
    caches[7].close.side_effect = RuntimeError("release failed")
    manager.free_resources(_finished(7, generation_only=True))
    helper.begin_wait()
    assert helper.run_one()
    helper.end_wait()

    on_cleared = Mock()
    with pytest.raises(RuntimeError, match="release failed"):
        manager.reset_reuse_state(on_cleared=on_cleared)

    manager.impl.clear_reusable_blocks.assert_not_called()
    on_cleared.assert_not_called()
    assert list(manager._failed_deferred_closes) == [caches[7]]
    # Consuming the worker error does not release the failed handle.
    with pytest.raises(RuntimeError, match="failed deferred"):
        manager.reset_reuse_state()
    manager.impl.clear_reusable_blocks.assert_not_called()


@pytest.mark.parametrize("reset", [False, True])
def test_prefetch_error_surfaces_after_both_queues_are_settled(reset: bool) -> None:
    manager, helper = _prefetch_manager(limit=8, releases=True)
    manager.event_manager = None
    manager.impl._prefetch_reuse_to_gpu.side_effect = RuntimeError("prefetch failed")
    assert manager.offer_context_prefetch([_context_request(5), _context_request(6)]) == 2
    helper.begin_forward(may_capture=False)
    assert helper.run_one()
    helper.end_forward()
    on_cleared = Mock()
    with pytest.raises(RuntimeError, match="prefetch failed"):
        if reset:
            manager.reset_reuse_state(on_cleared=on_cleared)
        else:
            manager.drain_host_helper_work()

    assert not manager._prefetches and not manager._prefetch_refunds
    assert helper.num_pending(PREFETCH) == 0
    assert manager._prefetch_blocks == (0 if reset else 4)
    assert manager.impl.clear_reusable_blocks.call_count == int(reset)
    assert on_cleared.call_count == int(reset)
    helper.raise_pending_error()


def test_a_reuse_reset_withdraws_queued_prefetches_first() -> None:
    manager, helper = _prefetch_manager(limit=8)
    manager._sharing = None
    manager.event_manager = None
    manager.offer_context_prefetch([_context_request(5, num_tokens=16)])
    seen_at_clear = []
    manager.impl.clear_reusable_blocks.side_effect = lambda: seen_at_clear.append(
        (dict(manager._prefetches), manager._prefetch_blocks, helper.num_pending(PREFETCH))
    )

    manager.reset_reuse_state()

    assert seen_at_clear == [({}, 0, 0)]


def test_stopping_the_helper_finishes_after_a_failing_release() -> None:
    manager, caches = _manager([7, 8])
    manager._reuse_token_source = lambda req: range(len(req.tokens) + 1)
    manager._context_reuse_tokens = lambda req, reuse_limit=None: req.tokens
    manager.context_reuse_claim_limit = lambda req: None
    manager.reuse_match_backoff = 0
    manager.impl.num_locality_domains = 1
    manager.kv_cache_manager_py_config = None
    manager._derive_reuse_salt = lambda salt: None
    manager._can_evict = True
    manager.enable_deferred_close(True)
    helper = manager.enable_host_helper(None, releases=True, prefetch_blocks=8, start_thread=False)
    manager.offer_context_prefetch([_context_request(5, num_tokens=16)])
    caches[7].close.side_effect = RuntimeError("release failed")
    manager.free_resources(_finished(7, generation_only=True))
    manager.free_resources(_finished(8, generation_only=True))

    with pytest.raises(RuntimeError, match="release failed"):
        manager.stop_host_helper()

    assert manager._host_helper is None and helper._stopped
    caches[8].close.assert_called_once_with()  # the close after the failing one still ran
    assert manager._prefetches == {} and manager._prefetch_blocks == 0
    assert not manager._deferred_closes
    manager.stop_host_helper()  # nothing left: a second call is a no-op


def test_a_helper_whose_device_setup_fails_does_not_start(monkeypatch) -> None:
    import torch

    def set_device(device):
        raise RuntimeError("no such device")

    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    with pytest.raises(RuntimeError, match="could not start") as raised:
        KvHostHelper(0)
    assert "no such device" in str(raised.value.__cause__)


def test_stopping_the_helper_surfaces_pending_error_without_releases() -> None:
    manager, helper = _prefetch_manager(limit=8)
    manager._helper_releases = False
    manager._sharing = manager._waiter_snapshot_points = manager.event_manager = None
    manager._guarding_construction = True
    manager._reserves_completion = False
    manager._disagg_completion_limits = {}
    cache = Mock()
    manager.kv_cache_map[1] = cache
    helper.raise_pending_error = Mock(side_effect=RuntimeError("prefetch worker failed"))
    with pytest.raises(RuntimeError, match="prefetch worker failed"):
        manager.shutdown()
    assert manager._host_helper is None and helper._stopped
    cache.close.assert_called_once_with()
    manager.impl.shutdown.assert_called_once_with()


def test_committed_prompt_depth_returns_zero_for_recurrent_caches() -> None:
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaHybridCacheManagerV2,
    )

    mgr = object.__new__(MambaHybridCacheManagerV2)
    assert mgr.committed_prompt_depth(258) == 0


def test_validate_and_release_memory_drain_deferred_closes_and_prefetches() -> None:
    """Sleep preflight and memory release flush deferred closes and withdraw queued prefetches
    before checking or releasing native memory."""
    from tensorrt_llm._torch.virtual_memory import RestoreMode

    for method in ("validate_memory_release", "release_memory"):
        manager, helper = _prefetch_manager(limit=8)
        manager.validate_sleep_config = Mock()
        manager._sleep_restore_mode = None
        manager._fresh_pages_filled = set()
        manager.conversation_manager = None
        manager.event_manager = None
        manager.kv_cache_map = {}

        deferred_cache = Mock()
        manager._deferred_closes = deque([deferred_cache])
        manager.offer_context_prefetch([_context_request(5, num_tokens=16)])

        seen: list[tuple[int, dict, int, int]] = []

        def record(*_args, **_kwargs):
            seen.append(
                (
                    len(manager._deferred_closes),
                    dict(manager._prefetches),
                    deferred_cache.close.call_count,
                    helper.num_pending(PREFETCH),
                )
            )

        if method == "validate_memory_release":
            manager.impl.validate_memory_release.side_effect = record
            manager.validate_memory_release(RestoreMode.NONE)
        else:
            manager.impl.release_gpu_memory.side_effect = record
            manager.release_memory(RestoreMode.NONE)

        assert seen == [(0, {}, 1, 0)], method


@pytest.mark.parametrize("action", ["hot_reload", "drain", "retry", "cancel_then_retry"])
def test_wait_for_running_prefetch_without_release_thread(action: str) -> None:
    """A capacity retry waits only for the live read. Bulk operations drain all work."""
    import threading

    manager, helper = _prefetch_manager(limit=8)
    manager._helper_releases = False

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def slow_prefetch(_scope, _tokens, _domain, _is_cancelled):
        started.set()
        assert release.wait(timeout=5.0)
        finished.set()
        return 4, False

    manager.impl._prefetch_reuse_to_gpu.side_effect = slow_prefetch
    worker = threading.Thread(target=helper.run_one)
    try:
        assert manager.offer_context_prefetch([_context_request(5), _context_request(6)]) == 2
        helper.begin_forward(may_capture=False)
        worker.start()
        assert started.wait(timeout=5.0)
        helper.end_forward()

        # Neither a replay-only decode nor a release flush requires the remote data.
        helper.begin_forward(may_capture=False, generation=True)
        helper.end_forward()
        manager._helper_releases = True
        assert not manager.flush_deferred_closes()
        manager._helper_releases = False
        assert not finished.is_set()

        if action == "cancel_then_retry":
            manager._end_prefetch(5)
            assert manager.hold_running_prefetch()
        with _release_when_waiting(helper, release) as wait:
            if action == "hot_reload":
                manager.forward_hot_reload_keep_cache_support = lambda: None
                manager.impl.get_life_cycle_pool_group_indices.return_value = [0]
                manager.begin_forward_hot_reload_keep_cache()
            elif action == "drain":
                manager.drain_host_helper_work()
            else:
                manager.wait_for_running_prefetch()
        wait.assert_called_once()
        assert finished.is_set()
        if action in ("retry", "cancel_then_retry"):
            assert helper.num_pending(PREFETCH) == 1
            assert manager.has_context_prefetch(6)
            if action == "cancel_then_retry":
                helper._forward_ema = None
                helper.begin_forward(may_capture=False)
                assert not helper.run_one()
                assert not manager.hold_running_prefetch()
                assert helper.run_one()
                helper.end_forward()
        else:
            assert manager._prefetches == {}
            assert manager._prefetch_blocks == 0
    finally:
        release.set()
        if worker.is_alive():
            worker.join(timeout=5.0)
        manager.stop_host_helper()


def test_prefetch_snapshots_borrowed_token_array_and_passes_locality_domain() -> None:
    """Queued prefetches own a copy of borrowed text token arrays and forward locality_domain_id."""
    import numpy as np

    manager, helper = _prefetch_manager(limit=8)
    manager.impl.num_locality_domains = 2
    source = np.arange(16, dtype=np.int32)
    req = _context_request(5, num_tokens=16)
    req.tokens = source
    req.py_locality_domain_id = 1
    assert manager.offer_context_prefetch([req]) == 1
    # Mutating the caller's token array must not alter the queued prefetch's snapshot.
    source[:] = 999
    helper.begin_forward(may_capture=False)
    assert helper.run_one() is True
    (scope, seen_tokens, domain_id, _), _ = manager.impl._prefetch_reuse_to_gpu.call_args
    assert isinstance(seen_tokens, np.ndarray)
    assert not np.shares_memory(seen_tokens, source)
    assert seen_tokens.tolist() == list(range(16))
    assert domain_id == 1


@pytest.mark.parametrize("deferred", [False, True])
def test_shutdown_retries_failed_close_without_losing_the_handle(deferred: bool) -> None:
    """A failed close keeps its handle and prevents native teardown until a retry succeeds."""
    manager, caches = _manager([7, 8])
    manager._sharing = None
    manager.conversation_manager = None
    manager._waiter_snapshot_points = None
    manager._disagg_completion_limits = {}
    manager._reserves_completion = False
    manager.enable_deferred_close(True)
    caches[7].close.side_effect = [RuntimeError("close failed"), None]
    if deferred:
        manager.free_resources(_finished(7, generation_only=True))

    with pytest.raises(RuntimeError, match="close failed"):
        manager._shutdown_caches()
    manager.impl.shutdown.assert_not_called()
    assert (7 in manager.kv_cache_map) is not deferred
    assert (8 in manager.kv_cache_map) is deferred

    manager._shutdown_caches()
    assert caches[7].close.call_count == 2

    caches[8].close.assert_called_once_with()
    manager.impl.shutdown.assert_called_once_with()
    assert manager.kv_cache_map == {}
