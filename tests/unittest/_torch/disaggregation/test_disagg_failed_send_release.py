# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A failed context send must give its KV pages back once nobody owns the request.

In one run (5 ctx : 3 gen) the UCX cuda_ipc import of a decode peer failed
(``cuMemSetAccess ... out of memory``) on every large transfer, ``TxSession rid=.. failed`` was
reported, and the request's pages were never freed: ``release_transfer`` dropped the last claim of
a request that had already left the active list and then returned without terminating it, and the
synchronized error pass only looks at requests still on the active list. Each failed send of an
N-token prompt pinned N / tokens_per_block pages for good; seven to ten of them per rank filled the
pool, every first chunk was page-refused and the V2 scheduler declared a deadlock.

These tests run the coordinator against the contract fake transceiver, the real
``AsyncTransferManager`` and a stateful fake of the executor effects.
"""

from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness as _Harness
from coordinator_harness import TransferRequest as _Request
from fake_executor_effects import FakeExecutorEffects

from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only


@pytest.fixture(autouse=True)
def _release_departed_failed_send(monkeypatch):
    """The switch the GB300 context servers set (deployment defaults); off by default."""
    monkeypatch.setenv(coordinator_module.RELEASE_DEPARTED_FAILED_SEND_ENV, "1")


@pytest.fixture
def log(monkeypatch):
    """Replace the coordinator's logger so its warning lines can be read back."""
    mock = Mock()
    monkeypatch.setattr(coordinator_module, "logger", mock)
    return mock


def _failed_lines(log) -> list[str]:
    return [c.args[0] for c in log.warning.call_args_list if "failed transfer" in c.args[0]]


def test_failed_send_of_a_request_off_the_active_list_is_terminated_once(log) -> None:
    """The case of the incident: the request left the active list when its context finished,
    the transfer manager owned it alone, and the failure used to end with nothing freeing it."""
    h = _Harness()
    req = _Request(7, prompt_len=300_000)
    h.send(req)  # not on h.active
    assert h.in_transfer(req)
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]
    assert h.effects.failed == []  # the generation side owns the client error
    lines = _failed_lines(log)
    assert len(lines) == 1 and "rid=7" in lines[0] and "prompt 300000 tokens" in lines[0]


def test_connector_claim_released_after_the_failure_terminates_at_the_last_release() -> None:
    """Transceiver and KV connector share one refcount: the failed send alone must not free pages
    the connector still reads, and the connector's release must free them."""
    h = _Harness()
    req = _Request(1)
    h.send(req)
    h.transfers.start_transfer(req)  # the connector's claim
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert h.in_transfer(req)
    assert h.effects.terminated == []

    h.coordinator.release_transfer(req)  # the connector finishes; the state is still TRANS_ERROR

    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]


def test_connector_claim_released_before_the_failure_terminates_at_the_failure() -> None:
    h = _Harness()
    req = _Request(1)
    h.send(req)
    h.transfers.start_transfer(req)

    h.coordinator.release_transfer(req)  # the connector's saves land first

    assert h.in_transfer(req)
    assert h.effects.terminated == []

    h.transceiver.finish_send(req, outcome="error")
    h.coordinator.reap_context_sends(0)

    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]


def test_early_terminated_request_is_not_terminated_again_on_failure() -> None:
    """PP=1 with partial reuse terminates the request when its prefill is done; the release only
    drops the claim, failed or not."""
    h = _Harness(force_terminate_ctx_for_partial_reuse=True)
    req = _Request(1)
    h.send(req)
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert not h.in_transfer(req)
    assert h.effects.terminated == []


def test_failed_send_of_a_request_still_on_the_active_list_is_left_to_the_error_path() -> None:
    """Unchanged: the synchronized error pass fails (and so terminates) a still-active request."""
    h = _Harness()
    req = _Request(1)
    h.active.append(req)
    h.send(req)
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert not h.in_transfer(req)
    assert h.active == [req]
    assert h.effects.terminated == []
    assert h.effects.failed == [("Error in kv cache transfer for context requests", [req], False)]


def test_successful_send_is_unchanged_and_logs_nothing(log) -> None:
    h = _Harness()
    req = _Request(1)
    h.send(req)
    h.transceiver.finish_send(req, outcome="complete")

    h.coordinator.reap_context_sends(0)

    assert h.effects.terminated == [req]
    assert _failed_lines(log) == []


def test_counters_and_page_estimate_accumulate(log) -> None:
    h = _Harness()
    h.kv_cache_manager.tokens_per_block = 32
    reqs = [_Request(i, prompt_len=3200) for i in range(1, 4)]
    for r in reqs:
        h.send(r)
        h.transceiver.finish_send(r, outcome="error")

    h.coordinator.reap_context_sends(0)

    lines = _failed_lines(log)
    assert len(lines) == 3
    assert "3 failed sends so far, ~300 pages" in lines[-1]  # 3 x 100 pages


def test_warn_is_rate_limited_but_the_counters_stay_exact(log) -> None:
    """A failure storm (~60 failed sends per worker in two minutes) logs the first 10 events and then
    every 100th; the counters count every one."""
    h = _Harness()
    h.kv_cache_manager.tokens_per_block = 32
    reqs = [_Request(i, prompt_len=320) for i in range(1, 151)]
    for r in reqs:
        h.send(r)
        h.transceiver.finish_send(r, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert len(h.effects.terminated) == 150
    assert h.coordinator._failed_release_terminated == 150
    assert h.coordinator._failed_release_pages == 1500  # 150 x 10 pages
    lines = _failed_lines(log)
    assert len(lines) == 11  # events 1..10 and 100
    assert "100 failed sends so far" in lines[-1]


def test_periodic_stats_line_reports_the_counters_once_per_minute(log, clock) -> None:
    """The stats line appears only when failed sends were released since the last one, at most every 60 s."""
    h = _Harness()
    h.kv_cache_manager.tokens_per_block = 32

    def fail(first_id: int, count: int) -> None:
        for i in range(first_id, first_id + count):
            r = _Request(i, prompt_len=320)
            h.send(r)
            h.transceiver.finish_send(r, outcome="error")
        h.coordinator.reap_context_sends(0)

    def stats_lines() -> list[str]:
        return [
            c.args[0]
            for c in log.info.call_args_list
            if "failed context sends released" in c.args[0]
        ]

    h.coordinator.reap_context_sends(0)
    assert stats_lines() == []  # nothing released, nothing said

    fail(1, 3)
    assert (
        len(stats_lines()) == 1
        and "released over the last 60 s or more: 3; total 3, ~30 " in stats_lines()[0]
    )

    clock["t"] += 10.0
    fail(10, 2)  # inside the minute: counted, not yet reported
    assert len(stats_lines()) == 1
    assert h.coordinator._failed_release_terminated == 5

    clock["t"] += 61.0
    h.coordinator.reap_context_sends(0)
    assert len(stats_lines()) == 2 and ": 2; total 5, ~50 " in stats_lines()[1]

    clock["t"] += 120.0
    h.coordinator.reap_context_sends(0)
    assert len(stats_lines()) == 2  # quiet again


def test_missing_page_figures_never_block_the_release() -> None:
    """The log figures are advisory: a request without prompt_len and a manager without
    tokens_per_block (the harness Mock) still terminate."""
    h = _Harness()
    req = _Request(1)
    h.send(req)
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert h.effects.terminated == [req]


class _PoolEffects(FakeExecutorEffects):
    """Executor effects over a fake page pool: terminating a request returns its pages."""

    def __init__(self, pool) -> None:
        super().__init__()
        self.pool = pool

    def terminate_request(self, request) -> None:
        super().terminate_request(request)
        self.pool.free(request)


class _Pool:
    def __init__(self, pages: int) -> None:
        self.pages = pages
        self.held: dict[int, int] = {}

    def take(self, request, pages: int) -> bool:
        if sum(self.held.values()) + pages > self.pages:
            return False
        self.held[request.py_request_id] = pages
        return True

    def free(self, request) -> None:
        self.held.pop(request.py_request_id, None)

    @property
    def used(self) -> int:
        return sum(self.held.values())


def test_a_burst_of_failed_sends_does_not_exhaust_the_pool() -> None:
    """The incident in miniature: 20 big prompts on a pool that holds 9. Every send fails. The pool
    must be empty again afterwards; before the fix 'used' stayed at the sum of the failed prompts
    and the next first chunk was refused for good."""
    pool = _Pool(pages=90)
    h = _Harness()
    h.effects = _PoolEffects(pool)
    h.coordinator._effects = h.effects
    reqs = [_Request(i) for i in range(1, 21)]
    for r in reqs:
        assert pool.take(r, 10)
        h.send(r)
        h.transceiver.finish_send(r, outcome="error")
        h.coordinator.reap_context_sends(0)
        assert pool.used == 0, f"request {r.py_request_id}: pages stayed pinned"
        assert not h.in_transfer(r)

    assert pool.take(_Request(99), 90)  # the next prompt fits


def test_failure_and_success_interleave_without_double_release() -> None:
    pool = _Pool(pages=60)
    h = _Harness()
    h.effects = _PoolEffects(pool)
    h.coordinator._effects = h.effects
    reqs = [_Request(i) for i in range(1, 7)]
    for r in reqs:
        assert pool.take(r, 10)
        h.send(r)
    for i, r in enumerate(reqs):
        h.transceiver.finish_send(r, outcome="error" if i % 2 else "complete")
    h.coordinator.reap_context_sends(0)

    assert pool.used == 0
    assert sorted(x.py_request_id for x in h.effects.terminated) == [1, 2, 3, 4, 5, 6]
