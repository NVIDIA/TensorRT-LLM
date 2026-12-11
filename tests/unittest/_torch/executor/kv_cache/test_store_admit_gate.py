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
"""Opt-in store-tier admission gate (``store_admit_gate``), without GPU, SDK or KVCMv2.

Pins the knob parsing; the gate's pending / landed / timeout / idle / work-conserving rules over
fake store read counters (hold budget across re-prefetches, re-basing once the store IO is idle);
the store counters the KV cache manager reports; the stage agreement's reservation order with ``deprioritize`` (both the
arrival and the shortest-uncached-first order, aged chunks first, refused-alone tail last); and the
executor wiring on stand-in ranks: the first PP rank brackets each prefetch with the counters and
leaves the pending first chunks out of its scheduler pass (a started prompt still in flight does
not keep them out), other ranks only widen the prefetch window, and without pipeline parallelism the
gate stays off.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.pyexecutor.kv_cache import store_admit_gate
from tensorrt_llm._torch.pyexecutor.kv_cache.store_admit_gate import StoreAdmitGate
from tensorrt_llm._torch.pyexecutor.pp_stage_agree import PPStageAgreement

pytestmark = pytest.mark.cpu_only


# ---------------------------------------------------------------- knobs


@pytest.mark.parametrize("value", [None, "", "0", " 0 "])
def test_off_by_default(value):
    env = {} if value is None else {store_admit_gate.ENABLE_ENV: value}
    assert not store_admit_gate.gate_requested(env)
    assert StoreAdmitGate.from_env(env) is None


def test_on_with_defaults():
    gate = StoreAdmitGate.from_env({store_admit_gate.ENABLE_ENV: "1"})
    assert gate is not None
    assert gate.max_hold_s == store_admit_gate.DEFAULT_MAX_HOLD_S
    assert gate.probe_reqs == store_admit_gate.DEFAULT_PROBE_REQS


def test_on_with_values():
    gate = StoreAdmitGate.from_env(
        {
            store_admit_gate.ENABLE_ENV: "1",
            store_admit_gate.MAX_HOLD_S_ENV: "7.5",
            store_admit_gate.PROBE_REQS_ENV: "128",
        }
    )
    assert gate.max_hold_s == 7.5
    assert gate.probe_reqs == 128


@pytest.mark.parametrize(
    "env",
    [
        {store_admit_gate.ENABLE_ENV: "yes"},
        {store_admit_gate.ENABLE_ENV: "1", store_admit_gate.MAX_HOLD_S_ENV: "0"},
        {store_admit_gate.ENABLE_ENV: "1", store_admit_gate.MAX_HOLD_S_ENV: "nan"},
        {store_admit_gate.ENABLE_ENV: "1", store_admit_gate.MAX_HOLD_S_ENV: "x"},
        {store_admit_gate.ENABLE_ENV: "1", store_admit_gate.PROBE_REQS_ENV: "0"},
        {store_admit_gate.ENABLE_ENV: "1", store_admit_gate.PROBE_REQS_ENV: "1.5"},
    ],
)
def test_bad_knobs_raise(env):
    with pytest.raises(ValueError, match=r"\[store_admit\]"):
        StoreAdmitGate.from_env(env)


# ---------------------------------------------------------------- gate rules

NONE: frozenset = frozenset()


def _gate(**kwargs) -> StoreAdmitGate:
    return StoreAdmitGate(**{"max_hold_s": 10.0, "probe_reqs": 8, **kwargs})


def test_prefetch_without_reads_is_admissible():
    gate = _gate()
    gate.note_prefetch(1, 100, 100, now=0.0)
    gate.observe(enqueued=500, completed=0)  # other reads outstanding
    assert not gate.is_pending(1)
    assert gate.hold([1], NONE, has_started_prompt=False, now=0.0) == NONE


def test_pending_until_its_reads_land():
    gate = _gate()
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.note_prefetch(2, 100, 150, now=0.0)
    gate.observe(enqueued=150, completed=40)
    assert gate.is_pending(1) and gate.is_pending(2)
    # A started prompt runs, so both stay held.
    assert gate.hold([1, 2, 3], NONE, has_started_prompt=True, now=1.0) == {1, 2}
    gate.observe(enqueued=150, completed=100)
    assert not gate.is_pending(1) and gate.is_pending(2)
    assert gate.hold([1, 2, 3], NONE, has_started_prompt=True, now=2.0) == {2}
    assert gate.num_landed == 1
    gate.observe(enqueued=150, completed=150)
    assert gate.hold([2, 3], NONE, has_started_prompt=True, now=3.0) == NONE


def test_timeout_releases():
    gate = _gate(max_hold_s=5.0)
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.observe(enqueued=100, completed=0)
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=4.9) == {1}
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=5.0) == NONE
    assert gate.num_timed_out == 1
    # Released for good: the same reads do not hold it again.
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=6.0) == NONE


def test_reprefetch_keeps_first_hold_start():
    gate = _gate(max_hold_s=5.0)
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.note_prefetch(1, 100, 200, now=4.0)  # a new reservation prefetched again
    gate.observe(enqueued=200, completed=150)
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=4.5) == {1}
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=5.0) == NONE


def test_hold_budget_spans_re_prefetches():
    """A request is held at most ``max_hold_s`` in total, also when a new reservation's prefetch
    enqueues reads again after it timed out or was let through."""
    gate = _gate(max_hold_s=5.0)
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.observe(enqueued=100, completed=0)
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=5.0) == NONE
    assert gate.num_timed_out == 1
    gate.note_prefetch(1, 100, 200, now=6.0)  # its hold budget is spent
    gate.observe(enqueued=200, completed=0)
    assert not gate.is_pending(1)
    assert gate.hold([1, 2], NONE, has_started_prompt=True, now=6.5) == NONE
    # Let through by the work-conserving rule at 1 s, pending again at 2 s: held until 5 s, not 7 s.
    gate.note_prefetch(3, 200, 300, now=0.0)
    gate.observe(enqueued=300, completed=0)
    assert gate.hold([3], NONE, has_started_prompt=False, now=1.0) == NONE
    gate.note_prefetch(3, 300, 400, now=2.0)
    gate.observe(enqueued=400, completed=0)
    assert gate.hold([3, 4], NONE, has_started_prompt=True, now=4.9) == {3}
    assert gate.hold([3, 4], NONE, has_started_prompt=True, now=5.0) == NONE


def test_idle_io_rebaselines_reads_that_never_complete():
    """Reads the IO finished without counting them (a failed get under an opt-in degrade mode) do
    not keep requests pending once every store op finished."""
    gate = _gate()
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.observe(enqueued=100, completed=90)  # 10 rows failed, never counted
    assert gate.outstanding == 10 and gate.is_pending(1)
    gate.observe(enqueued=100, completed=90, io_idle=True)
    assert gate.outstanding == 0 and not gate.is_pending(1)
    gate.note_prefetch(2, 100, 150, now=1.0)
    gate.observe(enqueued=150, completed=120)
    assert gate.outstanding == 20 and gate.is_pending(2)
    gate.observe(enqueued=150, completed=140)
    assert not gate.is_pending(2)


def test_idle_store_releases_everything():
    gate = _gate()
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.note_prefetch(2, 100, 200, now=0.0)
    gate.observe(enqueued=200, completed=200)
    assert gate.outstanding == 0
    assert not gate.is_pending(1)
    assert gate.hold([1, 2], NONE, has_started_prompt=False, now=1.0) == NONE
    assert gate.num_idle_released == 2


def test_self_test_surplus_is_offset():
    """Rows the IO completed that no migration enqueued (a bring-up self-test) do not count."""
    gate = _gate()
    gate.observe(enqueued=0, completed=8)  # idle, 8 surplus rows
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.observe(enqueued=100, completed=100)  # 92 of its 100 reads done
    assert gate.outstanding == 8
    assert gate.is_pending(1)
    gate.observe(enqueued=100, completed=108)
    assert gate.outstanding == 0
    assert not gate.is_pending(1)


def test_work_conserving_release_of_the_earliest():
    gate = _gate()
    gate.note_prefetch(1, 100, 300, now=0.0)
    gate.note_prefetch(2, 0, 100, now=0.0)
    gate.observe(enqueued=300, completed=10)
    # Every candidate is held and no started prompt runs: the one enqueued first goes through.
    assert gate.hold([1, 2], NONE, has_started_prompt=False, now=1.0) == {1}
    assert gate.num_work_released == 1
    # Request 2 is forgotten by the gate; request 1 is the only candidate left.
    assert gate.hold([1], NONE, has_started_prompt=False, now=1.5) == NONE
    assert gate.num_work_released == 2


def test_other_holds_are_not_candidates():
    gate = _gate()
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.observe(enqueued=100, completed=0)
    # Request 2 is held by the stage agreement, so request 1 is the only candidate: released.
    assert gate.hold([1, 2], frozenset({2}), has_started_prompt=False, now=1.0) == NONE
    gate.note_prefetch(3, 100, 200, now=1.0)
    gate.observe(enqueued=200, completed=0)
    # Request 4 needs no store read and is admissible, so request 3 stays held.
    assert gate.hold([3, 4], NONE, has_started_prompt=False, now=2.0) == {3}


def test_requests_no_longer_waiting_are_forgotten():
    gate = _gate()
    gate.note_prefetch(1, 0, 100, now=0.0)
    gate.note_prefetch(2, 100, 200, now=0.0)
    gate.observe(enqueued=200, completed=0)
    assert gate.hold([2, 3], NONE, has_started_prompt=True, now=1.0) == {2}
    assert not gate.is_pending(1)
    gate.discard(2)
    assert gate.hold([2, 3], NONE, has_started_prompt=True, now=1.0) == NONE


def test_summary_interval():
    gate = _gate()
    assert gate.maybe_summary(0.0) is None
    assert gate.maybe_summary(store_admit_gate.LOG_INTERVAL_S - 1) is None
    line = gate.maybe_summary(store_admit_gate.LOG_INTERVAL_S)
    assert line is not None and line.startswith("[store_admit] held_now=0")
    assert gate.maybe_summary(store_admit_gate.LOG_INTERVAL_S + 1, force=True) is not None


# ---------------------------------------------------------------- stage agreement order


def _waiting(*uncached: int) -> dict:
    return {
        index + 1: SimpleNamespace(py_request_id=index + 1, uncached=tokens)
        for index, tokens in enumerate(uncached)
    }


def test_arrival_order_puts_pending_last():
    agreement = PPStageAgreement(pp_rank=0, pp_size=2, lag=1, reuse_enabled=True)
    waiting = _waiting(10, 20, 30, 40)
    assert agreement._reservation_order(waiting) == [1, 2, 3, 4]
    agreement.deprioritize = lambda request_id: request_id in (1, 3)
    assert agreement._reservation_order(waiting) == [2, 4, 1, 3]
    assert agreement.num_deprioritized == 2
    agreement._tried_alone[2] = None
    assert agreement._reservation_order(waiting) == [4, 1, 3, 2]


def test_spf_order_puts_pending_last_and_keeps_aged_first():
    agreement = PPStageAgreement(
        pp_rank=0,
        pp_size=2,
        lag=1,
        reuse_enabled=True,
        uncached_estimate=lambda req: req.uncached,
        max_wait_iterations=100,
    )
    waiting = _waiting(500, 10, 20, 300)
    agreement._first_seen.update({request_id: 0 for request_id in waiting})
    assert agreement._reservation_order(waiting) == [2, 3, 4, 1]
    # The short resumed chunks 2 and 3 still wait for store reads: the others go first.
    agreement.deprioritize = lambda request_id: request_id in (2, 3)
    assert agreement._reservation_order(waiting) == [4, 1, 2, 3]
    # An aged first chunk keeps its place at the front even while pending.
    agreement._first_seen[3] = -100
    assert agreement._reservation_order(waiting) == [3, 4, 1, 2]


def test_without_deprioritize_the_order_is_unchanged():
    agreement = PPStageAgreement(
        pp_rank=0,
        pp_size=2,
        lag=1,
        reuse_enabled=True,
        uncached_estimate=lambda req: req.uncached,
    )
    waiting = _waiting(30, 10, 20)
    agreement._first_seen.update({request_id: 0 for request_id in waiting})
    assert agreement._reservation_order(waiting) == [2, 3, 1]
    assert agreement.num_deprioritized == 0


# ---------------------------------------------------------------- store counters


def test_store_read_progress_reads_the_store_level_stats():
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2

    manager = object.__new__(KVCacheManagerV2)
    assert manager.store_read_progress() is None  # no store tier
    stats = {
        "promoted_pages": 120,
        "get_rows": 100,
        "ops_enqueued": 7,
        "ops_submitted": 7,
        "queued_ops": 2,
    }
    manager.store_level = 2
    manager.impl = SimpleNamespace(get_store_level_stats=lambda: dict(stats))
    assert manager.store_read_progress() == (120, 100, False)
    stats["queued_ops"] = 0
    assert manager.store_read_progress() == (120, 100, True)
    stats["ops_enqueued"] = 8  # one op still waits for its host function
    assert manager.store_read_progress() == (120, 100, False)


# ---------------------------------------------------------------- executor wiring


class _FakeStoreManager:
    """The KV cache manager surface the executor's store prefetch and gate use."""

    def __init__(self, reads: dict):
        self.reads = reads  # request id -> store pages its prefetch enqueues
        self.kv_cache_map: dict = {}
        self.enqueued = 0
        self.completed = 0
        self.io_idle = False
        self.prefetch_calls: list = []

    def prefetch_for_context_tokens(self, requests: list) -> bool:
        self.prefetch_calls.append([req.py_request_id for req in requests])
        for req in requests:
            self.enqueued += self.reads.get(req.py_request_id, 0)
        return True

    def prefetch_held_context(self, request_id: int) -> bool:
        return False

    def store_read_progress(self):
        return self.enqueued, self.completed, self.io_idle


def _first_chunk(request_id: int, started: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=request_id,
        is_context_init_state=True,
        is_first_context_chunk=not started,
        is_dummy_request=False,
        is_attention_dp_dummy=False,
    )


def _executor(monkeypatch, rank: int, pp_size: int, reads: dict, requests: list, tp_size: int = 1):
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    monkeypatch.setenv(store_admit_gate.ENABLE_ENV, "1")
    monkeypatch.setenv(store_admit_gate.PROBE_REQS_ENV, "32")
    executor = PyExecutor.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=rank, pp_size=pp_size, tp_size=tp_size)
    executor.kv_cache_manager = _FakeStoreManager(reads)
    executor.active_requests = requests
    executor.inflight_req_ids = set()
    executor._store_prefetched = {}
    return executor


def test_first_rank_holds_pending_first_chunks(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2), _first_chunk(3)]
    executor = _executor(monkeypatch, rank=0, pp_size=4, reads={1: 100, 3: 50}, requests=requests)
    executor._prefetch_store_tier_context_requests(1)
    manager = executor.kv_cache_manager
    # Probe window widened from 1 to 32; one call per request to bracket its reads.
    assert manager.prefetch_calls == [[1], [2], [3]]
    gate = executor._store_admit_gate
    assert gate is not None and gate.is_pending(1) and gate.is_pending(3)
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [2]
    manager.completed = 100
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [1, 2]
    manager.completed = 150
    assert executor._schedulable_active_requests() is requests


def test_first_rank_never_idles_on_the_gate(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2)]
    executor = _executor(monkeypatch, rank=0, pp_size=4, reads={1: 100, 2: 100}, requests=requests)
    executor._prefetch_store_tier_context_requests(16)
    # Both wait for reads and nothing else runs: request 1 (enqueued first) goes through.
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [1]
    # With a started prompt in the pass, both pending first chunks stay out.
    executor.active_requests = [_first_chunk(9, started=True), *requests]
    executor._store_admit_gate.note_prefetch(1, 0, 100, now=time.monotonic())
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [9]


def test_in_flight_started_prompt_does_not_keep_the_gate_closed(monkeypatch):
    """Under PP a started prompt whose chunk is still in a micro-batch cannot run in this pass, so
    it does not count as work that keeps every pending first chunk out."""
    requests = [_first_chunk(9, started=True), _first_chunk(1), _first_chunk(2)]
    executor = _executor(monkeypatch, rank=0, pp_size=4, reads={1: 100, 2: 100}, requests=requests)
    executor._prefetch_store_tier_context_requests(16)
    executor.inflight_req_ids = {9}
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [9, 1]
    # Its chunk landed: it runs in this pass, so the other pending first chunk stays out.
    executor.inflight_req_ids = set()
    assert [r.py_request_id for r in executor._schedulable_active_requests()] == [9, 1]
    assert executor._store_admit_gate.held_now == 1


def test_follower_widens_prefetch_without_holds(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2)]
    executor = _executor(monkeypatch, rank=2, pp_size=4, reads={1: 100}, requests=requests)
    executor._prefetch_store_tier_context_requests(1)
    assert executor.kv_cache_manager.prefetch_calls == [[1, 2]]
    assert executor._store_admit_gate is not None
    assert executor._schedulable_active_requests() is requests


def test_gate_off_without_pipeline_parallelism(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2)]
    executor = _executor(monkeypatch, rank=0, pp_size=1, reads={1: 100}, requests=requests)
    executor._prefetch_store_tier_context_requests(1)
    assert executor._store_admit_gate is None
    assert executor.kv_cache_manager.prefetch_calls == [[1]]
    assert executor._schedulable_active_requests() is requests


def test_gate_off_with_tensor_parallelism(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2)]
    executor = _executor(
        monkeypatch, rank=0, pp_size=4, reads={1: 100}, requests=requests, tp_size=2
    )
    executor._prefetch_store_tier_context_requests(1)
    assert executor._store_admit_gate is None
    assert executor._schedulable_active_requests() is requests


def test_gate_off_keeps_the_old_prefetch(monkeypatch):
    requests = [_first_chunk(1), _first_chunk(2)]
    executor = _executor(monkeypatch, rank=0, pp_size=4, reads={1: 100}, requests=requests)
    monkeypatch.delenv(store_admit_gate.ENABLE_ENV)
    executor._prefetch_store_tier_context_requests(1)
    assert executor._store_admit_gate is None
    assert executor.kv_cache_manager.prefetch_calls == [[1]]
    assert executor._schedulable_active_requests() is requests
