# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Abandon on the fence-polled receive publication: a receive dropped before publication tells the context peer.

The coordinator holds an admitted generation receive in ``_unpublished_gen_receives`` until the readiness event its
cache admission recorded has completed (``defer_unready_gen_receives``). It drops such a receive
unpublished in two places: the next publication poll, when the request failed or finished meanwhile, and
``forget_request``, when the request is freed. Before, neither tells the context peer, which then keeps its send
session and DFlash drafter-state staging slot until it times out. The fix hands the request to the transceiver's
``abandon_unpublished_receive`` there (a CANCEL_SESSION carrying only the request id; the wire and the peer's side are
covered by test_disagg_abandon_unpublished_receive.py). These run the real coordinator over the contract fake
transceiver, with the notice recorded on it.
"""

from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest

from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only

_RECEIVING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS


@pytest.fixture(autouse=True)
def _async_transfer_mode(monkeypatch) -> None:
    """Deferral applies to asynchronous generation transfers only."""
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)


class _Fence:
    """Readiness event stub: ``query`` answers ``ready``; waiting on it is a test failure."""

    def __init__(self, ready: bool) -> None:
        self.ready = ready

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        raise AssertionError("a deferred receive fence must be polled, never waited on")


def _harness(fences=None, *, notice=True, defer=True) -> CoordinatorHarness:
    """A coordinator that defers receives behind ``fences`` (request id -> event), its transceiver noting abandons."""
    h = CoordinatorHarness(defer_unready_gen_receives=defer)
    fences = fences or {}
    h.kv_cache_manager.take_disagg_receive_ready = lambda req: fences.get(req.py_request_id)
    h.notices = []
    if notice is True:
        h.transceiver.abandon_unpublished_receive = (
            lambda req: h.notices.append(req.py_request_id) or True
        )
    elif notice is not None:
        h.transceiver.abandon_unpublished_receive = notice
    return h


def _gen_init(h: CoordinatorHarness, rid: int) -> TransferRequest:
    req = TransferRequest(
        rid, is_context_only_request=False, state=LlmRequestState.DISAGG_GENERATION_INIT
    )
    h.active.append(req)
    return req


def _started(h: CoordinatorHarness, rid: int) -> bool:
    return f"request_and_receive_async:{rid}" in h.transceiver.call_log


def test_a_freed_unpublished_receive_tells_the_context_peer_once() -> None:
    fence = _Fence(False)
    h = _harness({1: fence})
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])
    assert req.state == _RECEIVING and not _started(h, 1)

    h.coordinator.forget_request(1)

    assert h.notices == [1]
    fence.ready = True
    h.coordinator.poll_gen_transfers()
    h.coordinator.publish_ready_gen_receives()
    h.coordinator.forget_request(1)
    assert not _started(h, 1)  # the fence's guarantee: never published into freed blocks
    assert h.notices == [1]  # told exactly once
    assert h.coordinator._abandoned_cancelled_to_ctx == 1


@pytest.mark.parametrize(
    "terminal_state",
    [LlmRequestState.DISAGG_TRANS_ERROR, LlmRequestState.GENERATION_COMPLETE],
)
@pytest.mark.parametrize("publish_point", ["poll_gen_transfers", "publish_ready_gen_receives"])
def test_a_request_that_ended_before_publication_tells_the_peer_at_the_next_publication_point(
    terminal_state, publish_point
) -> None:
    fence = _Fence(False)
    h = _harness({1: fence})
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])
    req.state = terminal_state
    fence.ready = True

    getattr(h.coordinator, publish_point)()

    assert h.notices == [1] and not _started(h, 1)
    h.coordinator.poll_gen_transfers()
    h.coordinator.forget_request(1)  # the executor frees it later: the notice is not repeated
    assert h.notices == [1]
    assert req.state == terminal_state


def test_a_published_receive_is_never_abandoned() -> None:
    """At admission (fence done) or at a later poll: once published, the started receive's own cancel path owns it."""
    late = _Fence(False)
    h = _harness({1: _Fence(True), 2: late})
    first, second = _gen_init(h, 1), _gen_init(h, 2)
    h.coordinator.receive_gen_init([first, second])
    assert _started(h, 1) and not _started(h, 2)
    late.ready = True
    h.coordinator.poll_gen_transfers()
    assert _started(h, 2)

    for rid in (1, 2):
        h.coordinator.forget_request(rid)

    assert h.notices == []


def test_without_deferral_receives_start_at_admission_and_nothing_is_abandoned() -> None:
    h = _harness(defer=False)
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])
    h.coordinator.forget_request(1)
    assert _started(h, 1) and h.notices == []


def test_a_transceiver_without_the_notice_keeps_the_drop_silent() -> None:
    """The contract fake (like the C++ transceiver) has no abandon_unpublished_receive: the existing drop, unchanged."""
    h = _harness({1: _Fence(False)}, notice=None)
    assert not hasattr(h.transceiver, "abandon_unpublished_receive")
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])
    h.coordinator.forget_request(1)
    assert not _started(h, 1)
    assert h.coordinator._abandoned_cancelled_to_ctx == 0
    assert h.coordinator._abandoned_notify_failed == 0


def test_a_failing_notice_never_raises_and_is_counted(monkeypatch) -> None:
    log = Mock()
    monkeypatch.setattr(coordinator_module, "logger", log)

    def boom(req):
        raise RuntimeError("peer socket gone")

    h = _harness({1: _Fence(False), 2: _Fence(False)}, notice=boom)
    a, b = _gen_init(h, 1), _gen_init(h, 2)
    h.coordinator.receive_gen_init([a, b])

    h.coordinator.forget_request(1)
    b.state = LlmRequestState.DISAGG_TRANS_ERROR
    h.coordinator.poll_gen_transfers()

    assert h.coordinator._abandoned_notify_failed == 2
    assert h.coordinator._abandoned_cancelled_to_ctx == 0
    told = [
        c for c in log.warning.call_args_list if "could not tell the context peer" in str(c.args[0])
    ]
    assert len(told) == 2
    assert any(
        "first receive dropped before publication" in str(c.args[0])
        for c in log.info.call_args_list
    )


def test_a_notice_that_reached_nobody_counts_as_not_told() -> None:
    h = _harness({1: _Fence(False)}, notice=lambda req: False)
    h.coordinator.receive_gen_init([_gen_init(h, 1)])
    h.coordinator.forget_request(1)
    assert h.coordinator._abandoned_notify_failed == 1
    assert h.coordinator._abandoned_cancelled_to_ctx == 0
