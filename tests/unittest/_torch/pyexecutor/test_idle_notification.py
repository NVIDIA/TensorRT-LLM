# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only ordering tests for request-arrival notification."""

import copy
import datetime
import errno
import json
import os
import queue
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, cast
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor import remote_wake as _remote_wake
from tensorrt_llm._torch.pyexecutor.idle_notification import IdleRequestNotification
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import (
    IdleNotificationRuntime,
    _validate_progress_modes,
    can_park_idle_requests,
)
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

pytestmark = pytest.mark.cpu_only

# The never rules' screens, as remote_wake defines them; the section "Socket paths" tests them on host shapes.
_REFUSED_PATH = _remote_wake.refused_path
_REFUSED_EGRESS = _remote_wake.refused_egress


@pytest.fixture(autouse=True)
def _socket_paths_allowed(monkeypatch):
    """Most tests use addresses that no interface of the test host holds, which the never rules refuse."""
    monkeypatch.setattr(_remote_wake, "refused_path", lambda *args, **kwargs: None)
    monkeypatch.setattr(_remote_wake, "refused_egress", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def _own_retained_lists(monkeypatch):
    """Each test gets its own retained communicators and unmet meetings, and leaves the process's
    lists as they were: every runtime keeps its communicator, and a teardown meeting that timed
    out its barrier, for the process's life."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    monkeypatch.setattr(runtime, "_RETAINED_COMMS", [])
    monkeypatch.setattr(runtime, "_UNMET_MEETINGS", [])


def test_ready_requests_keep_one_count_and_do_not_notify() -> None:
    send, receive, fetch = Mock(), Mock(), Mock()
    broadcast = Mock(return_value=1)
    requests = [object()]
    gate = IdleRequestNotification(send, receive)

    result, count = gate.count(0, requests, broadcast, fetch)

    assert result is requests
    assert count == 1
    broadcast.assert_called_once_with(1)
    send.assert_not_called()
    receive.assert_not_called()
    fetch.assert_not_called()


@pytest.mark.parametrize("max_inline_count", [10, None])
def test_leader_announces_idle_before_fetch_then_notifies(max_inline_count) -> None:
    operations = []

    def broadcast(count: int) -> int:
        operations.append(("count", count))
        return count

    def fetch() -> list:
        operations.append(("fetch",))
        return [object()]

    gate = IdleRequestNotification(
        lambda notice: operations.append(("notice", notice)), Mock(), max_inline_count
    )
    requests, count = gate.count(0, [], broadcast, fetch)

    assert len(requests) == count == 1
    if max_inline_count is None:
        assert operations == [("count", -1), ("fetch",), ("notice", (0, True, None)), ("count", 1)]
    else:
        # The notice carries the count, so no rank resumes the count collective.
        assert operations == [("count", -1), ("fetch",), ("notice", (0, True, 1))]


@pytest.mark.parametrize("notice_count", [1, None])
def test_follower_receives_notice_before_resuming_collective(notice_count) -> None:
    operations = []
    counts = iter([-1, 1])

    def broadcast(count: int) -> int:
        operations.append("count")
        return next(counts)

    def receive() -> tuple:
        operations.append("notice")
        return 0, True, notice_count

    gate = IdleRequestNotification(Mock(), receive)

    assert gate.count(1, [], broadcast, None) == ([], 1)
    # A follower follows the notice: it resumes the count collective only
    # when the notice carries no count.
    resumed = ["count"] if notice_count is None else []
    assert operations == ["count", "notice", *resumed]


def test_failed_leader_fetch_notifies_followers_without_error_content() -> None:
    send = Mock()

    def fetch() -> list:
        raise RuntimeError("private request failure detail")

    gate = IdleRequestNotification(send, Mock())
    with pytest.raises(RuntimeError, match="private request failure detail"):
        gate.count(0, [], lambda count: count, fetch)
    send.assert_called_once_with((0, False, None))


@pytest.mark.parametrize("notice", [(1, True, 1), (1, True, None), (0, False, None)])
def test_stale_epoch_or_fetch_failure_does_not_enter_next_count(notice) -> None:
    broadcast = Mock(return_value=-1)
    gate = IdleRequestNotification(Mock(), lambda: notice)

    with pytest.raises((ValueError, RuntimeError)):
        gate.count(1, [], broadcast, None)
    broadcast.assert_called_once()


def test_empty_fetch_and_next_epoch_remain_ordered() -> None:
    send = Mock()
    broadcast = Mock(side_effect=lambda count: count)
    gate = IdleRequestNotification(send, Mock(), 10)

    assert gate.count(0, [], broadcast, lambda: []) == ([], 0)
    assert gate.count(0, [], broadcast, lambda: []) == ([], 0)
    assert [call.args[0] for call in send.call_args_list] == [(0, True, 0), (1, True, 0)]
    assert [call.args[0] for call in broadcast.call_args_list] == [-1, -1]


def _ordered(operations, name, result=None):
    """A callable that records its call in ``operations`` and returns ``result``."""

    def call(*args):
        operations.append((name, *args))
        return result

    return call


def test_a_request_queued_before_the_proposal_takes_the_ordinary_count() -> None:
    """The leader's last check before its proposal finds a queued request: it fetches it the
    ordinary way, the count goes out, and no rank waits for a notice. Fail-before: the leader
    proposed the wait whenever its fetch was deferred, and every follower parked."""
    operations = []
    request = object()

    def broadcast(count: int) -> int:
        operations.append(("count", count))
        return count

    leader = IdleRequestNotification(
        _ordered(operations, "notice"), Mock(), 10, open_epoch=_ordered(operations, "open")
    )
    requests, count = leader.count(
        0,
        [],
        broadcast,
        _ordered(operations, "fetch", [request]),
        ready=_ordered(operations, "ready", True),
    )

    assert (requests, count) == ([request], 1)
    assert operations == [("ready",), ("fetch",), ("count", 1)]
    # No notice went out, so the epoch the next notice carries stays.
    assert leader.epoch == 0
    # A follower takes the count the leader broadcast and never waits for a notice.
    receive = Mock()
    follower = IdleRequestNotification(Mock(), receive, 10)
    assert follower.count(1, [], lambda proposed: 1, None) == ([], 1)
    receive.assert_not_called()


def test_an_empty_queue_at_the_check_keeps_the_notice_path() -> None:
    """Nothing queued at the leader's check: the wait goes out unchanged, then the one deferred
    fetch; a request that arrives right after the check is in that fetch, and its notice wakes
    the followers with its count, so no wake is lost."""
    operations = []

    def broadcast(count: int) -> int:
        operations.append(("count", count))
        return count

    leader = IdleRequestNotification(
        _ordered(operations, "notice"), Mock(), 10, open_epoch=_ordered(operations, "open")
    )
    requests, count = leader.count(
        0,
        [],
        broadcast,
        _ordered(operations, "fetch", ["arrived after the check"]),
        ready=_ordered(operations, "ready", False),
    )

    assert count == 1
    assert operations == [
        ("ready",),
        ("count", -1),
        ("open", 0),
        ("fetch",),
        ("notice", (0, True, 1)),
    ]


@pytest.mark.parametrize("failing", ["fetch", "ready"])
def test_a_failed_early_fetch_still_releases_the_followers(failing) -> None:
    """The check, or the fetch after a positive check, fails: the leader still proposes the wait
    and sends the not-ready notice before it raises, so every follower leaves its wait as on the
    notice path. Fail-before ("ready"): the leader raised before any collective."""
    operations = []

    def failing_call(name):
        def call():
            operations.append((name,))
            raise RuntimeError("queue failure")

        return call

    ready = failing_call("ready") if failing == "ready" else _ordered(operations, "ready", True)
    leader = IdleRequestNotification(_ordered(operations, "notice"), Mock(), 10)
    with pytest.raises(RuntimeError, match="queue failure"):
        leader.count(0, [], _ordered(operations, "count", -1), failing_call("fetch"), ready=ready)
    fetched = [("fetch",)] if failing == "fetch" else []
    assert operations == [("ready",), *fetched, ("count", -1), ("notice", (0, False, None))]


def test_the_queue_check_needs_the_deferred_fetch() -> None:
    """Without a deferred fetch (the leader already fetched, or a follower), ``ready`` is never
    read."""
    ready = Mock(return_value=True)
    leader = IdleRequestNotification(Mock(), Mock(), 10)
    requests = [object()]
    assert leader.count(0, requests, lambda count: count, None, ready=ready) == (requests, 1)
    follower = IdleRequestNotification(Mock(), Mock(return_value=(1, True, 0)), 10)
    assert follower.count(1, [], lambda count: 2, None, ready=ready) == ([], 2)
    ready.assert_not_called()


@pytest.mark.parametrize("idle", [True, False])
def test_the_leaders_wait_proposal_opens_the_vote_on_every_rank(idle) -> None:
    """With a vote, the leader's proposal to wait opens it on every rank. A vote that is idle
    everywhere keeps the notice path; a busy one parks no rank: the leader takes what it has
    without waiting, and its count follows as on the busy path. A count that goes out at once
    opens no vote. Fail-before: count() took no vote."""
    request = object()
    operations = []

    def broadcast(count: int) -> int:
        operations.append(("count", count))
        return count

    leader = IdleRequestNotification(
        _ordered(operations, "notice"), Mock(), 10, open_epoch=_ordered(operations, "open")
    )
    requests, count = leader.count(
        0,
        [],
        broadcast,
        _ordered(operations, "fetch", [request]),
        ready=_ordered(operations, "ready", False),
        vote=_ordered(operations, "vote", idle),
        take=_ordered(operations, "take", [request]),
    )

    assert (requests, count) == ([request], 1)
    if idle:
        assert operations == [
            ("ready",),
            ("count", -1),
            ("vote",),
            ("open", 0),
            ("fetch",),
            ("notice", (0, True, 1)),
        ]
        assert leader.epoch == 1
    else:
        assert operations == [("ready",), ("count", -1), ("vote",), ("take",), ("count", 1)]
        assert leader.epoch == 0
    # A follower follows the proposal: it votes, then waits for the notice or takes the count.
    steps = []
    counts = iter([-1, 1])
    follower = IdleRequestNotification(Mock(), _ordered(steps, "notice", (0, True, 1)), 10)
    assert follower.count(
        1,
        [],
        lambda proposed: steps.append(("count", proposed)) or next(counts),
        None,
        vote=_ordered(steps, "vote", idle),
    ) == ([], 1)
    assert steps == [("count", 0), ("vote",), ("notice",) if idle else ("count", 0)]
    # A count that goes out at once opens no vote.
    vote = Mock(return_value=True)
    assert leader.count(0, [request], lambda count: count, None, vote=vote) == ([request], 1)
    vote.assert_not_called()


@pytest.mark.parametrize("failing,idle", [("take", False), ("ready", False), ("ready", True)])
def test_a_failed_leader_fetch_around_the_vote_still_releases_the_followers(failing, idle) -> None:
    """The leader's fetch fails after its proposal to wait: either the fetch after a busy vote
    ("take"), or the check before the proposal ("ready"), after which the leader still proposes
    the wait and takes part in the vote. Each follower then learns that the fetch failed where it
    waits: from the not-ready notice after an idle vote, and after a busy one from the count,
    which carries the wait's value. Fail-before: count() took no vote."""
    operations = []

    def failing_call(name):
        def call():
            operations.append((name,))
            raise RuntimeError("queue failure")

        return call

    leader = IdleRequestNotification(_ordered(operations, "notice"), Mock(), 10)
    with pytest.raises(RuntimeError, match="queue failure"):
        leader.count(
            0,
            [],
            _ordered(operations, "count", -1),
            Mock(),
            ready=failing_call("ready") if failing == "ready" else _ordered(operations, "ready"),
            vote=_ordered(operations, "vote", idle),
            take=failing_call("take"),
        )
    if failing == "take":
        told = [("take",), ("count", -1)]
    elif idle:
        told = [("notice", (0, False, None))]
    else:
        told = [("count", -1)]
    assert operations == [("ready",), ("count", -1), ("vote",), *told]
    # After a busy vote, a follower raises at the count that carries the wait's value.
    follower = IdleRequestNotification(Mock(), Mock(), 10)
    with pytest.raises(RuntimeError, match="Leader request fetch failed"):
        follower.count(1, [], Mock(return_value=-1), None, vote=Mock(return_value=False))


def test_request_broadcaster_defers_fetch_and_preserves_payload_path() -> None:
    broadcaster = RequestBroadcaster(
        SimpleNamespace(rank=0, world_size=2, has_pp=False, supports_single_round_broadcast=False),
        SimpleNamespace(pause=nullcontext),
    )
    send = Mock()
    broadcaster.idle_notification = IdleRequestNotification(send, Mock(), 10)
    broadcaster._broadcast_request_count = Mock(side_effect=lambda count, **kwargs: count)
    broadcaster._broadcast_requests = Mock()
    requests = [object()]

    result = broadcaster.broadcast([], prefer_cpu=True, idle_fetch=lambda: requests)

    assert result is requests
    assert [call.args[0] for call in broadcaster._broadcast_request_count.call_args_list] == [-1]
    broadcaster._broadcast_requests.assert_called_once_with(requests)
    send.assert_called_once_with((0, True, 1))


@pytest.mark.parametrize("path", ["deferred", "ready", "busy"])
def test_requests_the_idle_fetch_takes_skip_prompt_ids_as_others_do(monkeypatch, path) -> None:
    """With the prompt-ID skip's threshold (TLLM_DISAGG_GEN_SKIP_PROMPT_TOKENS), rank 0 swaps each
    eligible generation request for a copy without its prompt IDs (strip_for_gen_skip) before the
    broadcast. The idle path takes its requests inside the count, after that step: its deferred
    fetch, its fetch of what is already queued ("ready"), or its take after a busy vote. Rank 0
    strips them there, once, and both the payload and rank 0's own list hold the stripped copies;
    the count is unchanged. Fail-before: they went out with their prompt IDs."""
    from tensorrt_llm._torch.pyexecutor import request_utils

    stripped = []

    def strip(items, threshold):
        stripped.append((list(items), threshold))
        return [f"{item} without prompt IDs" for item in items]

    monkeypatch.setattr(request_utils, "strip_for_gen_skip", strip)
    broadcaster = RequestBroadcaster(
        SimpleNamespace(rank=0, world_size=2, has_pp=False, supports_single_round_broadcast=False),
        SimpleNamespace(pause=nullcontext),
    )
    # The executor's threshold, set here: the constructor's check of the prompt's pickled form
    # needs the real bindings.
    broadcaster._gen_skip_min_bytes = 4096
    send = Mock()
    broadcaster.idle_notification = IdleRequestNotification(send, Mock(), 10)
    broadcaster._broadcast_request_count = Mock(side_effect=lambda count, **kwargs: count)
    broadcaster._broadcast_requests = Mock()
    paths = {
        "deferred": {},
        "ready": {"idle_ready": lambda: True},
        "busy": {"idle_vote": lambda: False, "idle_take": lambda: ["request"]},
    }

    result = broadcaster.broadcast(
        [], prefer_cpu=True, idle_fetch=lambda: ["request"], **paths[path]
    )

    assert result == ["request without prompt IDs"]
    assert stripped == [(["request"], 4096)]
    broadcaster._broadcast_requests.assert_called_once_with(["request without prompt IDs"])
    counts = [call.args[0] for call in broadcaster._broadcast_request_count.call_args_list]
    assert counts == {"deferred": [-1], "ready": [1], "busy": [-1, 1]}[path]
    # Only the deferred fetch waited: its notice carries the count.
    if path == "deferred":
        send.assert_called_once_with((0, True, 1))
    else:
        send.assert_not_called()


@pytest.mark.parametrize("case", ["no_notification", "gpu_probe", "known_nonempty"])
def test_a_deferred_fetch_is_refused_off_the_idle_notification_path(case) -> None:
    """Only the idle notification's count runs a deferred fetch: without a notification, with the
    probe off the CPU transport, or with the count skipped (``known_nonempty``), the broadcaster
    refuses it before the fetch, a notice or any collective, as each of these would otherwise
    broadcast without ever running the fetch."""
    dist = SimpleNamespace(
        rank=0,
        world_size=2,
        has_pp=False,
        supports_single_round_broadcast=False,
        broadcast_int64=Mock(return_value=[0]),
        broadcast=Mock(return_value=[]),
    )
    broadcaster = RequestBroadcaster(dist, SimpleNamespace(pause=nullcontext))
    send = Mock()
    if case != "no_notification":
        broadcaster.idle_notification = IdleRequestNotification(send, Mock(), 10)
    fetch = Mock(return_value=[object()])

    with pytest.raises(ValueError, match="Deferred queue fetch requires the idle notification"):
        broadcaster.broadcast(
            [],
            known_nonempty=case == "known_nonempty",
            prefer_cpu=case != "gpu_probe",
            idle_fetch=fetch,
        )
    fetch.assert_not_called()
    send.assert_not_called()
    dist.broadcast_int64.assert_not_called()
    dist.broadcast.assert_not_called()


@pytest.mark.parametrize(
    ("queued", "batch_wait_ms", "wait_for_batch", "expected"),
    [
        (0, 0, True, False),  # nothing queued
        (1, 0, True, True),  # no batch wait
        (1, 100, True, False),  # the fetch would wait to fill a batch
        (1, 100, False, True),  # this fetch does not wait for a batch
        (4, 100, True, True),  # a full batch is already queued
    ],
)
def test_the_queue_says_when_a_fetch_would_not_wait(
    queued, batch_wait_ms, wait_for_batch, expected
) -> None:
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        ExecutorRequestQueue,
        RequestQueueItem,
    )

    requests = ExecutorRequestQueue(
        SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1, pp_size=1, has_pp=False),
        max_batch_size=4,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=batch_wait_ms,
    )
    for index in range(queued):
        requests.request_queue.put(RequestQueueItem(index + 1))

    assert requests.can_fetch_without_waiting(wait_for_batch=wait_for_batch) is expected
    assert requests.get_request_queue_size() == queued  # read, not taken


def test_the_queue_check_does_not_wait_for_the_queue_lock() -> None:
    """The idle leader's check reads the queue's length without its lock, so it
    never waits for a thread that holds it (a put or a get in progress)."""
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        ExecutorRequestQueue,
        RequestQueueItem,
    )

    requests = ExecutorRequestQueue(
        SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1, pp_size=1, has_pp=False),
        max_batch_size=4,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0,
    )
    requests.request_queue.put(RequestQueueItem(1))
    held, release, checked = threading.Event(), threading.Event(), threading.Event()
    results = []

    def hold_the_lock():
        # Held until the test releases it; the bound only ends a test that failed to.
        with requests.request_queue.mutex:
            held.set()
            release.wait(30)

    def check():
        results.append(
            (
                requests.request_queue_size_snapshot(),
                requests.can_fetch_without_waiting(wait_for_batch=True),
            )
        )
        checked.set()

    holder = threading.Thread(target=hold_the_lock)
    checker = threading.Thread(target=check)
    holder.start()
    try:
        assert held.wait(5)
        checker.start()
        # The checks complete while the holder still holds the lock.
        assert checked.wait(5), "the check waited for the queue's lock"
        assert results == [(1, True)]
    finally:
        release.set()
        holder.join(5)
        if checker.ident is not None:
            checker.join(5)


def test_request_broadcaster_passes_the_queue_check_to_the_count() -> None:
    broadcaster = RequestBroadcaster(
        SimpleNamespace(rank=0, world_size=2, has_pp=False, supports_single_round_broadcast=False),
        SimpleNamespace(pause=nullcontext),
    )
    send = Mock()
    broadcaster.idle_notification = IdleRequestNotification(send, Mock(), 10)
    broadcaster._broadcast_request_count = Mock(side_effect=lambda count, **kwargs: count)
    broadcaster._broadcast_requests = Mock()
    requests = [object()]

    result = broadcaster.broadcast(
        [], prefer_cpu=True, idle_fetch=lambda: requests, idle_ready=lambda: True
    )

    assert result is requests
    assert [call.args[0] for call in broadcaster._broadcast_request_count.call_args_list] == [1]
    broadcaster._broadcast_requests.assert_called_once_with(requests)
    send.assert_not_called()


def test_active_single_round_path_does_not_use_notification() -> None:
    broadcaster = RequestBroadcaster(
        SimpleNamespace(rank=0, world_size=2, has_pp=False, supports_single_round_broadcast=True),
        SimpleNamespace(pause=nullcontext),
    )
    broadcaster.idle_notification = Mock()
    requests = [object()]
    broadcaster._broadcast_single_round = Mock(return_value=requests)

    assert broadcaster.broadcast(requests) is requests
    broadcaster.idle_notification.count.assert_not_called()


class _QueueItem:
    """A stand-in queued request for the broadcast tests, with no ``request``.

    Rank 0's payload broadcast reads each item's ``request``: it leaves an
    ``ExecutorRequest``'s prompt_embeds rows on rank 0 and sends any other item
    as it is. Items compare by identity, as ``object()`` does.
    """

    request = None


def _ordinary_executor() -> SimpleNamespace:
    return SimpleNamespace(
        dist=SimpleNamespace(world_size=2, tp_size=2, pp_size=1, cp_size=1),
        enable_attention_dp=False,
        _disable_mpi=False,
        _resource_governor_enabled=False,
        enable_kv_pool_rebalance=False,
        is_benchmark_disagg=False,
        kv_cache_transceiver=None,
        kv_connector_manager=None,
        async_transfer_manager=SimpleNamespace(has_any_inflight_requests=lambda: False),
        _pending_response_terminations=[],
        control_requests=[],
        request_accumulated=[],
        is_shutdown=False,
        _has_pending_connector_transfers=lambda: False,
        disagg=SimpleNamespace(
            has_retiring_gen_receives=False,
            has_local_retiring_gen_receives=False,
            requires_gen_cancellation_consensus=False,
        ),
        drafter=None,
        draft_model_engine=None,
        model_engine=SimpleNamespace(
            spec_config=None, _mm_item_scheduler=None, mm_encoder_item_scheduling_enabled=False
        ),
        llm_args=SimpleNamespace(sleep_config=None),
        executor_request_queue=SimpleNamespace(batch_wait_timeout_ms=0),
        _gen_admission=SimpleNamespace(enabled=False),
        request_broadcaster=SimpleNamespace(sync_clock=False),
        _first_token_timer=None,
        _mm_encoder_item_scheduling_enabled=False,
        # Main's fetch: no waiting-queue clock, nothing staged to flush before an idle fetch,
        # no tracked KV transfer to poll.
        _waiting_queue_needs_clock=False,
        _flush_staged_responses=lambda: None,
        _idle_kv_transfer_poll_timeout=lambda: None,
        # Main's newer fetch: no context-side retirement pending and no cancellation held
        # for the loop-head vote.
        _has_pending_context_retirement=lambda: False,
        canceled_req_ids=[],
        # Main's newest fetch: no iteration stats (so no idle heartbeat tick) and no benchmark
        # stage schedule.
        enable_iter_perf_stats=False,
        _benchmark_sweep=False,
        # Main's resident checkpoint mode (#21598), off.
        checkpoint=None,
    )


def test_supported_progress_modes_are_admitted() -> None:
    _validate_progress_modes(_ordinary_executor())


@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("transfer", ["transceiver", "connector", "both"])
def test_disaggregation_and_attention_dp_are_not_topology_exclusions(
    attention_dp, transfer
) -> None:
    executor = _ordinary_executor()
    executor.enable_attention_dp = attention_dp
    executor.is_benchmark_disagg = True
    if transfer in ("transceiver", "both"):
        executor.kv_cache_transceiver = object()
    if transfer in ("connector", "both"):
        executor.kv_connector_manager = object()
    _validate_progress_modes(executor)


class _LanguageModelWrapper:
    """A multimodal wrapper that keeps the selected model's worker on its language model."""

    def __init__(self, language_model: object) -> None:
        self._language_model = language_model

    @property
    def language_model(self) -> object:
        return self._language_model


class _MixinDefaultWrapper:
    """A wrapper whose ``language_model`` is ``MultimodalModelMixin``'s default."""

    @property
    def language_model(self) -> object:
        raise NotImplementedError


def _builtin_mtp(kind: str, draft_len: int) -> tuple[object, object, object]:
    """Return an MTP config with an admission-only built-in worker and metadata.

    The objects avoid allocating CUDA buffers in a CPU test. They do not
    establish model-forward or native MTP correctness.
    """
    from tensorrt_llm._torch.speculative.eagle3 import Eagle3OneModelSpecMetadata, MTPEagleWorker
    from tensorrt_llm._torch.speculative.mtp import MTPSpecMetadata, MTPWorker
    from tensorrt_llm._torch.speculative.mtp_dynamic_tree import MTPEagleDynamicTreeWorker
    from tensorrt_llm.llmapi import MTPDecodingConfig

    config = MTPDecodingConfig(
        max_draft_len=draft_len,
        num_nextn_predict_layers=1,
        use_mtp_vanilla=kind == "vanilla",
        use_dynamic_tree=kind == "dynamic_tree",
        dynamic_tree_max_topK=2 if kind == "dynamic_tree" else None,
    )
    worker_type, metadata_type = {
        "vanilla": (MTPWorker, MTPSpecMetadata),
        "eagle": (MTPEagleWorker, Eagle3OneModelSpecMetadata),
        "dynamic_tree": (MTPEagleDynamicTreeWorker, Eagle3OneModelSpecMetadata),
    }[kind]
    worker = object.__new__(worker_type)
    worker.spec_config = copy.deepcopy(config)
    worker._auxiliary_state_handlers = []
    metadata = object.__new__(metadata_type)
    metadata.spec_dec_mode = config.spec_dec_mode
    return config, worker, metadata


def _mtp_executor(
    config: object, metadata: object, worker: object, model: object
) -> SimpleNamespace:
    """Return an ordinary executor whose engine reports ``worker`` at the top level."""
    executor = _ordinary_executor()
    executor.model_engine.spec_config = config
    executor.model_engine.spec_metadata = metadata
    executor.model_engine._get_spec_worker = lambda: worker
    executor.model_engine.model = model
    return executor


@pytest.mark.parametrize("placement", ["model", "language_model"])
@pytest.mark.parametrize("kind", ["vanilla", "eagle", "dynamic_tree"])
@pytest.mark.parametrize("draft_len", [1, 7, 32])
def test_builtin_mtp_worker_metadata_join_without_draft_length_cap(
    kind, draft_len, placement
) -> None:
    from tensorrt_llm.llmapi import MTPDecodingConfig

    config, worker, metadata = _builtin_mtp(kind, draft_len)
    if placement == "model":
        executor = _mtp_executor(config, metadata, worker, object())
    else:
        wrapper = _LanguageModelWrapper(SimpleNamespace(spec_worker=worker))
        executor = _mtp_executor(config, metadata, None, wrapper)
    _validate_progress_modes(executor)

    for field, value in (
        ("spec_config", MTPDecodingConfig(max_draft_len=draft_len + 1)),
        ("_auxiliary_state_handlers", [object()]),
        ("__class__", type("CustomWorker", (type(worker),), {})),
    ):
        original = getattr(worker, field)
        setattr(worker, field, value)
        with pytest.raises(ValueError, match="built-in MTP worker/metadata"):
            _validate_progress_modes(executor)
        setattr(worker, field, original)
    executor.model_engine.spec_metadata = None
    with pytest.raises(ValueError, match="built-in MTP worker/metadata"):
        _validate_progress_modes(executor)


class _UnreadWrapper:
    @property
    def language_model(self) -> object:
        pytest.fail("language_model read although the top level has the worker")


@pytest.mark.parametrize(
    "top_level, model, expected",
    [
        ("worker", _UnreadWrapper(), "worker"),
        (None, _LanguageModelWrapper(SimpleNamespace(spec_worker="worker")), "worker"),
        (None, _MixinDefaultWrapper(), None),
        (None, SimpleNamespace(), None),
        (None, _LanguageModelWrapper(SimpleNamespace()), None),
        (None, None, None),
    ],
    ids=["top_level", "wrapper", "mixin_default", "no_language_model", "no_worker", "no_model"],
)
def test_one_engine_spec_worker_prefers_the_top_level(top_level, model, expected) -> None:
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _one_engine_spec_worker

    executor = SimpleNamespace(
        model_engine=SimpleNamespace(_get_spec_worker=lambda: top_level, model=model)
    )
    assert _one_engine_spec_worker(executor) == expected


def _builtin_dspark(
    monkeypatch, tmp_path, form: str, draft_len: int, **fields
) -> tuple[object, object, object]:
    """Return a DSpark config, its factory's worker and admission-only metadata.

    The checkpoint's weight index selects the form, as for a served model. The
    worker skips CUDA-dependent base initialization, and the metadata, which
    allocates CUDA buffers when initialized, is not. They do not establish
    model-forward or native DSpark correctness.
    """
    import torch

    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm._torch.speculative.dspark import DSparkSpecMetadata
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
    from tensorrt_llm._torch.speculative.utils import get_spec_worker
    from tensorrt_llm.llmapi import DSparkDecodingConfig

    weight = "mtp.0.ffn.gate.weight" if form == "embedded" else "model.layers.0.mlp.gate.weight"
    index = {"weight_map": {weight: "model-00001-of-00001.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    config = DSparkDecodingConfig(
        max_draft_len=draft_len, speculative_model=str(tmp_path), **fields
    )
    assert config.draft_is_embedded_in_target is (form == "embedded")

    def cpu_base(worker, *args, **kwargs):
        torch.nn.Module.__init__(worker)
        worker._auxiliary_state_handlers = []

    monkeypatch.setattr(SpecWorkerBase, "__init__", cpu_base)
    # Mirrors ModelLoader's copy: the worker holds an equal config of its own.
    worker = get_spec_worker(copy.deepcopy(config), model_config=None, mapping=None)
    metadata = object.__new__(DSparkSpecMetadata if form == "embedded" else DFlashSpecMetadata)
    metadata.spec_dec_mode = config.spec_dec_mode
    return config, worker, metadata


def _dspark_executor(
    config: object, metadata: object, worker: object, model: object
) -> SimpleNamespace:
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager

    executor = _mtp_executor(config, metadata, worker, model)
    executor.resource_manager = ResourceManager({})
    executor._dspark_cost_profiler = None
    return executor


@pytest.mark.parametrize("placement", ["model", "language_model"])
@pytest.mark.parametrize("form", ["embedded", "standalone"])
@pytest.mark.parametrize("draft_len", [1, 7, 32])
def test_builtin_dspark_joins_the_worker_and_metadata_of_its_form(
    monkeypatch, tmp_path, draft_len, form, placement
) -> None:
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
    from tensorrt_llm._torch.speculative.dflash import DFlashSpecMetadata
    from tensorrt_llm._torch.speculative.dspark import (
        DSparkSpecMetadata,
        DSparkWorker,
        DSv4DSparkWorker,
    )
    from tensorrt_llm._torch.speculative.interface import SpeculativeDecodingMode
    from tensorrt_llm.llmapi import DSparkDecodingConfig

    config, worker, metadata = _builtin_dspark(monkeypatch, tmp_path, form, draft_len)
    embedded = form == "embedded"
    assert type(worker) is (DSv4DSparkWorker if embedded else DSparkWorker)
    if placement == "model":
        executor = _dspark_executor(config, metadata, worker, object())
    else:
        wrapper = _LanguageModelWrapper(SimpleNamespace(spec_worker=worker))
        executor = _dspark_executor(config, metadata, None, wrapper)
    _validate_progress_modes(executor)

    unequal = DSparkDecodingConfig(
        max_draft_len=draft_len + 1, speculative_model=config.speculative_model
    )
    spec_manager = ResourceManager({ResourceManagerType.SPEC_RESOURCE_MANAGER: object()})
    for target, field, value in (
        (worker, "spec_config", unequal),
        (worker, "_auxiliary_state_handlers", [object()]),
        (worker, "__class__", type("CustomWorker", (type(worker),), {})),
        (worker, "__class__", DSparkWorker if embedded else DSv4DSparkWorker),
        (metadata, "__class__", DFlashSpecMetadata if embedded else DSparkSpecMetadata),
        (metadata, "spec_dec_mode", SpeculativeDecodingMode.DFLASH),
        (executor, "drafter", object()),
        (executor, "draft_model_engine", object()),
        (executor, "resource_manager", spec_manager),
    ):
        original = getattr(target, field)
        setattr(target, field, value)
        with pytest.raises(ValueError, match="built-in DSpark worker/metadata"):
            _validate_progress_modes(executor)
        setattr(target, field, original)
    _validate_progress_modes(executor)
    executor.model_engine.spec_metadata = None
    with pytest.raises(ValueError, match="built-in DSpark worker/metadata"):
        _validate_progress_modes(executor)


@pytest.mark.parametrize("guarded", ["confidence", "profiler", "subclass", "wrapper"])
def test_dspark_paths_with_other_progress_contracts_keep_the_wait(
    monkeypatch, tmp_path, guarded
) -> None:
    from tensorrt_llm._torch.speculative.dspark import DSparkWorker

    fields = {}
    if guarded == "confidence":
        fields = dict(
            enable_confidence_scheduling=True,
            confidence_cost_table_path=str(tmp_path / "costs.json"),
        )
    form = "standalone" if guarded == "subclass" else "embedded"
    config, worker, metadata = _builtin_dspark(monkeypatch, tmp_path, form, 5, **fields)
    executor = _dspark_executor(config, metadata, worker, object())
    if guarded == "confidence":
        assert config.enable_confidence_scheduling and worker.return_confidence
    elif guarded == "profiler":
        executor._dspark_cost_profiler = object()
    elif guarded == "subclass":
        # Like Kimi K3's model-specific DSpark worker.
        worker.__class__ = type("KimiK3DSparkWorker", (DSparkWorker,), {})
    else:
        # A wrapper that keeps the worker on an inner model it does not expose.
        executor.model_engine._get_spec_worker = lambda: None
        executor.model_engine.model = SimpleNamespace(draft_model=object())
    with pytest.raises(ValueError, match="built-in DSpark worker/metadata"):
        _validate_progress_modes(executor)


@pytest.mark.parametrize(
    "pending",
    [
        "connector",
        "receive",
        "retiring",
        "context_retirement",
        "cancel",
        "response",
        "control",
        "queued",
        "shutdown",
        "requests",
    ],
)
@pytest.mark.parametrize("peer_pending", [False, True])
def test_idle_vote_covers_local_and_remote_progress_owners(pending, peer_pending) -> None:
    executor = _ordinary_executor()
    holds_requests = False
    if pending == "connector":
        executor._has_pending_connector_transfers = lambda: not peer_pending
    elif pending == "receive":
        executor.kv_cache_transceiver = SimpleNamespace(
            check_gen_transfer_complete=lambda: peer_pending
        )
    elif pending == "retiring":
        # A cancelled generation receive that has not finished retiring.
        executor.disagg.has_local_retiring_gen_receives = not peer_pending
    elif pending == "context_retirement":
        # A context source claim that awaits its TP-agreed retirement.
        executor._has_pending_context_retirement = lambda: not peer_pending
    elif pending == "cancel":
        # A cancellation that main's loop-head consensus vote must still clear.
        executor.kv_cache_transceiver = SimpleNamespace(check_gen_transfer_complete=lambda: True)
        executor.disagg.requires_gen_cancellation_consensus = True
        executor.canceled_req_ids = [] if peer_pending else [7]
    elif pending == "response":
        executor._pending_response_terminations = [] if peer_pending else [object()]
    elif pending == "control":
        executor.control_requests = [] if peer_pending else [object()]
    elif pending == "shutdown":
        # A fatal error marks its own rank only (_handle_errors).
        executor.is_shutdown = not peer_pending
    elif pending == "requests":
        # Live or waiting requests that a fatal error on another rank cleared there only.
        holds_requests = not peer_pending
    else:
        executor.request_accumulated = [] if peer_pending else [object()]
    executor.dist.allgather = Mock(return_value=[not peer_pending, peer_pending])
    assert not can_park_idle_requests(executor, holds_requests)
    executor.dist.allgather.assert_called_once_with(not peer_pending)


@pytest.mark.parametrize("connector", [False, True], ids=["transceiver", "connector"])
def test_a_tracked_send_is_busy_only_when_a_connector_tracks_it(connector) -> None:
    """A context send that only the KV cache transceiver tracks does not make the vote busy: the
    idle fetch waits for it no longer than the transfer poll interval, as without notification.
    With a KV connector attached, every tracked send or save is the connector's pending work and
    keeps the group busy. Fail-before ("transceiver"): the vote counted the send as busy."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = _ordinary_executor()
    executor.kv_cache_transceiver = SimpleNamespace(check_gen_transfer_complete=lambda: True)
    executor.async_transfer_manager.has_any_inflight_requests = lambda: True
    if connector:
        executor.kv_connector_manager = SimpleNamespace(has_pending_loads=lambda: False)
    real = PyExecutor._has_pending_connector_transfers
    executor._has_pending_connector_transfers = lambda: real(executor)
    executor.dist.allgather = Mock(side_effect=lambda pending: [pending, False])
    assert can_park_idle_requests(executor) is not connector
    executor.dist.allgather.assert_called_once_with(connector)


@pytest.mark.parametrize("tp_size,cp_size", [(1, 2), (2, 2), (4, 2)])
@pytest.mark.parametrize("rebalance", [False, True])
def test_non_pipelined_context_parallel_and_rebalance_modes_are_admitted(
    tp_size, cp_size, rebalance
) -> None:
    executor = _ordinary_executor()
    executor.dist.tp_size = tp_size
    executor.dist.cp_size = cp_size
    executor.dist.world_size = tp_size * cp_size
    executor.enable_kv_pool_rebalance = rebalance

    _validate_progress_modes(executor)

    assert executor.dist.cp_size == cp_size
    assert executor.enable_kv_pool_rebalance is rebalance


@pytest.mark.parametrize("tp_size,cp_size,pp_size,world_size", [(2, 2, 1, 2), (2, 1, 2, 4)])
def test_context_parallel_mapping_mismatch_and_pipeline_remain_rejected(
    tp_size, cp_size, pp_size, world_size
) -> None:
    executor = _ordinary_executor()
    executor.dist.tp_size = tp_size
    executor.dist.cp_size = cp_size
    executor.dist.pp_size = pp_size
    executor.dist.world_size = world_size

    with pytest.raises(ValueError, match="non-pipelined MPI TP/CP"):
        _validate_progress_modes(executor)


def test_context_parallel_broadcaster_uses_same_idle_count_and_payload_route() -> None:
    """Under TP x CP without PP, the notification's count and the payload go through the
    broadcaster's own route, which takes the world's broadcasts: they reach every TP and CP rank.
    The distribution has no TP-only collective, so a route that took one fails here."""
    dist = SimpleNamespace(
        rank=0,
        world_size=4,
        tp_size=2,
        cp_size=2,
        has_pp=False,
        supports_single_round_broadcast=False,
        broadcast_int64=Mock(side_effect=lambda header, root, prefer_cpu: header),
        broadcast=Mock(side_effect=lambda payloads, root: payloads),
    )
    broadcaster = RequestBroadcaster(dist, SimpleNamespace(pause=nullcontext))
    broadcaster.idle_notification = IdleRequestNotification(Mock(), Mock())
    requests = [_QueueItem()]

    result = broadcaster.broadcast([], prefer_cpu=True, idle_fetch=lambda: requests)

    assert result is requests
    assert [call.args[0] for call in dist.broadcast_int64.call_args_list] == [[-1], [1]]
    assert [call.kwargs for call in dist.broadcast_int64.call_args_list] == [
        {"root": 0, "prefer_cpu": True}
    ] * 2
    dist.broadcast.assert_called_once_with(requests, root=0)


@pytest.mark.parametrize("public_pool", [False, True])
def test_builtin_ngram_is_inline_and_admitted_with_its_original_pool(public_pool) -> None:
    from tensorrt_llm._torch.speculative.ngram import NGramDrafter, NGramPoolManager
    from tensorrt_llm.llmapi import NGramDecodingConfig

    config = NGramDecodingConfig(max_draft_len=3, is_public_pool=public_pool)
    manager = NGramPoolManager(config, max_num_requests=8)
    drafter = NGramDrafter(config, manager)
    executor = _ordinary_executor()
    executor.model_engine.spec_config = config
    executor.drafter = drafter

    _validate_progress_modes(executor)
    drafter.prepare_draft_tokens(SimpleNamespace(generation_requests=[]))
    assert manager.pool == {}
    assert manager.start_index == {}

    request = SimpleNamespace(
        request_id=1,
        py_batch_idx=0,
        py_orig_prompt_len=4,
        py_max_new_tokens=4,
        get_tokens=lambda beam: [1, 2, 1, 2],
    )
    drafter.prepare_draft_tokens(SimpleNamespace(generation_requests=[request]))
    assert isinstance(request.py_draft_tokens, list)
    assert 1 in manager.start_index

    # Admit the real implementation before testing unsupported substitutions.
    executor.draft_model_engine = object()
    with pytest.raises(ValueError, match="built-in NGram"):
        _validate_progress_modes(executor)
    executor.draft_model_engine = None
    drafter.spec_config = NGramDecodingConfig(max_draft_len=3)
    with pytest.raises(ValueError, match="built-in NGram"):
        _validate_progress_modes(executor)
    drafter.spec_config = config

    class CustomPool(NGramPoolManager):
        pass

    drafter.spec_resource_manager = CustomPool(config, max_num_requests=8)
    with pytest.raises(ValueError, match="built-in NGram"):
        _validate_progress_modes(executor)
    drafter.spec_resource_manager = manager

    class CustomDrafter(NGramDrafter):
        pass

    executor.drafter = CustomDrafter(config, manager)
    with pytest.raises(ValueError, match="built-in NGram"):
        _validate_progress_modes(executor)


def _sa_progress_executor_fixture(monkeypatch, global_pool):
    """Real factory/registry objects with native allocation isolated for CPU QA.

    Zero-capacity metadata tests the admission join only. It is not evidence
    of initialized device buffers, native kernels or model correctness.
    """
    import torch

    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManager, ResourceManagerType
    from tensorrt_llm._torch.speculative import suffix_automaton
    from tensorrt_llm._torch.speculative.interface import SpecWorkerBase
    from tensorrt_llm._torch.speculative.sa_worker import SASpecMetadata
    from tensorrt_llm._torch.speculative.utils import get_spec_worker
    from tensorrt_llm.llmapi import SADecodingConfig

    config = SADecodingConfig(max_draft_len=3, enable_global_pool=global_pool)
    selected_config = copy.deepcopy(config)  # Mirrors ModelLoader's normal meta-init path.

    def cpu_base(worker, *args, **kwargs):
        torch.nn.Module.__init__(worker)
        worker._auxiliary_state_handlers = []

    monkeypatch.setattr(SpecWorkerBase, "__init__", cpu_base)
    worker = get_spec_worker(selected_config, model_config=None, mapping=None)
    native = Mock()
    native.get_state_size.return_value = 32
    monkeypatch.setattr(suffix_automaton, "_sa_native", native)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    manager = suffix_automaton.SuffixAutomatonManager(config, max_num_requests=8, max_seq_len=32)
    metadata = SASpecMetadata(
        max_num_requests=0,
        max_draft_len=3,
        max_total_draft_tokens=3,
        spec_dec_mode=config.spec_dec_mode,
        sa_manager=manager,
    )
    executor = _ordinary_executor()
    engine = executor.model_engine
    engine.spec_config = config
    engine.model = SimpleNamespace(
        spec_config=selected_config, spec_worker=worker, draft_model=None
    )
    engine._get_spec_worker = lambda: worker
    engine.spec_metadata = metadata
    executor.resource_manager = ResourceManager(
        {ResourceManagerType.SPEC_RESOURCE_MANAGER: manager}
    )
    return executor, worker, manager, metadata, native


@pytest.mark.parametrize("global_pool", [False, True])
def test_standalone_sa_factory_and_same_manager_metadata_join(monkeypatch, global_pool) -> None:
    executor, worker, manager, metadata, native = _sa_progress_executor_fixture(
        monkeypatch, global_pool
    )
    engine = executor.model_engine
    assert engine.model.spec_config is not engine.spec_config
    assert engine.model.spec_config == engine.spec_config
    assert worker.spec_config is engine.model.spec_config
    _validate_progress_modes(executor)

    # No current request means no host build or independently advancing job.
    manager.prepare_resources(SimpleNamespace(context_requests=[], generation_requests=[]))
    native.build_automaton_host.assert_not_called()
    request = SimpleNamespace(
        request_id=1,
        is_generation_only_request=False,
        is_first_context_chunk=True,
        get_tokens=lambda beam: [1, 2, 3],
    )
    manager.prepare_resources(SimpleNamespace(context_requests=[request], generation_requests=[]))
    assert manager._pending_copies == {1}
    manager.free_resources(request)
    assert not manager._pending_copies
    assert not manager._active_slots
    assert not manager._initialized_requests
    manager.shutdown()


@pytest.mark.parametrize(
    "field",
    [
        "config",
        "worker",
        "pool",
        "metadata",
        "auxiliary",
        "drafter",
        "draft_model",
        "worker_config",
    ],
)
def test_standalone_sa_join_rejects_unreviewed_or_mismatched_state(monkeypatch, field) -> None:
    from tensorrt_llm.llmapi import SADecodingConfig

    executor, worker, manager, metadata, native = _sa_progress_executor_fixture(
        monkeypatch, global_pool=False
    )
    _validate_progress_modes(executor)
    engine = executor.model_engine
    if field == "config":
        engine.model.spec_config = SADecodingConfig(max_draft_len=4)
        worker.spec_config = engine.model.spec_config
    elif field == "worker":
        engine.model.spec_worker = object()
    elif field == "pool":
        metadata.sa_manager = object()
    elif field == "metadata":
        engine.spec_metadata = None
    elif field == "auxiliary":
        worker._auxiliary_state_handlers.append(object())
    elif field == "drafter":
        executor.drafter = object()
    elif field == "draft_model":
        engine.model.draft_model = object()
    else:
        worker.spec_config = copy.deepcopy(engine.model.spec_config)
    with pytest.raises(ValueError, match="built-in SA worker/pool"):
        _validate_progress_modes(executor)


def _real_fetch(
    batch_wait_ms, already_queued, item_id, live_requests, batch=(), readings=(100.0, 100.04)
):
    """The leader's real fetch (``PyExecutor._fetch_and_enqueue_requests``) on a stand-in queue.

    The queue holds the request ``item_id``, already queued or for the blocking get, then
    ``batch``, which the batch wait's timed gets return before the queue is empty; ``readings``
    are the request queue's clock readings.

    Returns:
        ``(item, events, underlying, requests, waiting, broadcaster, dist, clock)``: the request;
        the queue's emptiness checks, gets, notices and headers, in order; the stand-in queue; the
        request queue, its fetch wrapped; the waiting queue; the broadcaster; the world; and the
        clock's patch.
    """
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        ExecutorRequestQueue,
        RequestQueueItem,
    )
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    events = []
    dist = SimpleNamespace(
        rank=0,
        world_size=2,
        tp_size=2,
        cp_size=1,
        pp_size=1,
        has_pp=False,
        supports_single_round_broadcast=False,
        allgather=Mock(return_value=[False, False]),
    )
    requests = ExecutorRequestQueue(
        dist, max_batch_size=8, enable_iter_perf_stats=False, batch_wait_timeout_ms=batch_wait_ms
    )
    item = RequestQueueItem(item_id)
    underlying = Mock()
    underlying.empty.side_effect = lambda: events.append("queue-empty") or not already_queued
    underlying.qsize.side_effect = lambda: 1 if already_queued else 0
    underlying.queue = [object()] if already_queued else []  # what the length snapshot reads
    underlying.get_nowait.side_effect = [item, queue.Empty]

    batched = list(batch)

    def get(timeout=None):
        events.append(("get", timeout))
        if timeout is None:
            return item
        if batched:
            return batched.pop(0)
        raise queue.Empty

    underlying.get.side_effect = get
    requests.request_queue = underlying
    original_fetch = requests.get_from_request_queue
    requests.get_from_request_queue = Mock(wraps=original_fetch)
    broadcaster = RequestBroadcaster(dist, SimpleNamespace(pause=nullcontext))
    broadcaster.idle_notification = IdleRequestNotification(
        lambda notice: events.append(("notice", notice)), Mock()
    )
    broadcaster._broadcast_header = Mock(
        side_effect=lambda header, **kwargs: events.append(("header", header)) or header
    )
    broadcaster._broadcast_requests = Mock()

    class Waiting:
        def __len__(self):
            return 0

        add_requests = Mock()

    waiting = Waiting()
    executor = _ordinary_executor()
    vars(executor).update(
        kv_connector_manager=None,
        control_requests=[],
        is_shutdown=False,
        _has_pending_connector_transfers=lambda: False,
        _idle_notification_runtime=Mock(spec=IdleNotificationRuntime),
        dist=dist,
        request_accumulated=[],
        hang_detector=SimpleNamespace(pause=nullcontext),
        executor_request_queue=requests,
        request_broadcaster=broadcaster,
        _first_token_timer=None,
        _handle_special_queue_items=lambda items: items,
    )
    _validate_progress_modes(executor)
    # By default, the batch wait's remaining-time read comes 40 ms after its deadline was set.
    with patch(
        "tensorrt_llm._torch.pyexecutor.executor_request_queue.time.monotonic",
        side_effect=list(readings),
    ) as clock:
        PyExecutor._fetch_and_enqueue_requests(
            executor, waiting, total_num_live_requests=live_requests
        )
    return item, events, underlying, requests, waiting, broadcaster, dist, clock


@pytest.mark.parametrize("batch_wait_ms", [100, 0])
@pytest.mark.parametrize("already_queued", [False, True])
@pytest.mark.parametrize("item_id", [1, -1, -2])
@pytest.mark.parametrize("live_requests", [0, 1])
def test_real_fetch_has_one_original_batch_deadline_and_parks_only_if_idle(
    batch_wait_ms, already_queued, item_id, live_requests
) -> None:
    item, events, underlying, requests, waiting, broadcaster, dist, clock = _real_fetch(
        batch_wait_ms, already_queued, item_id, live_requests
    )
    requests.get_from_request_queue.assert_called_once_with(
        None if live_requests == 0 else datetime.timedelta(0), wait_for_batch=True
    )
    # With a batch wait: one deadline creation and one remaining-time read.
    assert clock.call_count == (2 if batch_wait_ms else 0)
    # The leader's last check before its proposal takes a queued request only
    # when its fetch would not wait to fill a batch; through a batch wait the
    # followers park, as before.
    if live_requests == 0 and not (already_queued and batch_wait_ms == 0):
        assert events[0] == ("header", [-1])
        # No inline limit here, so the notice carries no count and the count
        # collective resumes as before.
        assert events[-2:] == [("notice", (0, True, None)), ("header", [1])]
    else:
        # Busy, or idle with a request already queued and no batch wait: the
        # leader's last check before its proposal fetched it, so the count goes
        # out and no rank waits for a notice.
        assert events[-1] == ("header", [1])
        assert ("header", [-1]) not in events
        assert not any(event[0] == "notice" for event in events if isinstance(event, tuple))
    timed_gets = [
        event
        for event in events
        if isinstance(event, tuple) and event[0] == "get" and event[1] is not None
    ]
    assert len(timed_gets) == (1 if batch_wait_ms else 0)
    if batch_wait_ms:
        # What is left of the one 100 ms deadline.
        assert timed_gets[0][1] == pytest.approx(0.06)
    # The blocking get of an empty idle queue, then the batch wait's timed get.
    blocking_gets = 1 if live_requests == 0 and not already_queued else 0
    assert underlying.get.call_count == blocking_gets + (1 if batch_wait_ms else 0)
    waiting.add_requests.assert_called_once_with([item])
    broadcaster._broadcast_requests.assert_called_once_with([item])
    # The vote follows the leader's proposal to wait, and only that.
    proposed_wait = live_requests == 0 and not (already_queued and batch_wait_ms == 0)
    assert dist.allgather.call_count == int(proposed_wait)


def test_real_fetch_keeps_its_one_batch_deadline_after_a_timed_get_returns() -> None:
    """The idle leader's fetch of an empty queue with a 100 ms batch wait, as above, whose first
    timed get returns a second request: the next timed get asks for what is left of the same
    deadline, 30 ms (the clock reads 70 ms past it), not for a new batch wait, so the followers
    park no longer than one batch wait. Both requests reach the waiting queue and the followers,
    and the count that follows the notice is two."""
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem

    second = RequestQueueItem(2)
    item, events, _, _, waiting, broadcaster, _, clock = _real_fetch(
        100, False, 1, 0, batch=[second], readings=(100.0, 100.04, 100.07)
    )
    timed_gets = [
        event[1]
        for event in events
        if isinstance(event, tuple) and event[0] == "get" and event[1] is not None
    ]
    assert timed_gets == [pytest.approx(0.06), pytest.approx(0.03)]
    # One deadline creation, then one remaining-time read per timed get.
    assert clock.call_count == 3
    waiting.add_requests.assert_called_once_with([item, second])
    broadcaster._broadcast_requests.assert_called_once_with([item, second])
    assert events[-2:] == [("notice", (0, True, None)), ("header", [2])]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("live_requests,shutdown", [(0, False), (1, False), (0, True)])
def test_real_fetch_does_not_park_while_a_peer_has_pending_work(
    enabled, live_requests, shutdown
) -> None:
    """A peer's pending work parks no rank. With notification an idle leader proposes to wait,
    and the vote that follows finds the peer busy: the leader then fetches without waiting, and
    its count goes out as on the busy path. A busy or shut-down leader proposes no wait, so no
    vote follows, and its count goes out at once."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = _ordinary_executor()
    executor.dist.rank = 0
    executor.dist.has_pp = False
    executor.dist.supports_single_round_broadcast = False
    executor.dist.allgather = Mock(return_value=[False, True])
    executor.is_shutdown = shutdown
    executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime) if enabled else None
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.executor_request_queue = SimpleNamespace(
        get_from_request_queue=Mock(return_value=[]),
        can_fetch_without_waiting=lambda **kwargs: False,
    )
    broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
    headers = []
    broadcaster._broadcast_header = Mock(
        side_effect=lambda header, **kwargs: headers.append(header) or header
    )
    if enabled:
        broadcaster.idle_notification = IdleRequestNotification(
            Mock(side_effect=AssertionError("no rank parks")), Mock()
        )
    executor.request_broadcaster = broadcaster
    executor._handle_special_queue_items = lambda items: items
    waiting = Mock()
    waiting.__len__ = Mock(return_value=0)
    PyExecutor._fetch_and_enqueue_requests(executor, waiting, live_requests)

    should_block = not enabled and not live_requests and not shutdown
    expected_timeout = None if should_block else datetime.timedelta(0)
    executor.executor_request_queue.get_from_request_queue.assert_called_once_with(
        expected_timeout, wait_for_batch=not shutdown
    )
    # Only an idle leader's proposal to wait opens the vote, which the peer's work makes busy.
    proposed_wait = enabled and not live_requests and not shutdown
    assert executor.dist.allgather.call_count == int(proposed_wait)
    assert headers == ([[-1], [0]] if proposed_wait else [[0]])
    waiting.add_requests.assert_called_once_with([])


@pytest.mark.parametrize("enabled", [False, True])
def test_real_fetch_does_not_block_while_a_receive_retires(enabled) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    executor = _ordinary_executor()
    executor.dist.rank = 0
    executor.dist.allgather = Mock(side_effect=lambda pending: [pending, False])
    executor.disagg = SimpleNamespace(
        has_retiring_gen_receives=True, has_local_retiring_gen_receives=True
    )
    executor.is_shutdown = False
    executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime) if enabled else None
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.executor_request_queue = SimpleNamespace(get_from_request_queue=Mock(return_value=[]))
    executor.request_broadcaster = SimpleNamespace(broadcast=Mock(return_value=[]))
    executor._handle_special_queue_items = lambda items: items
    waiting = Mock()
    waiting.__len__ = Mock(return_value=0)
    PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)

    # The loop keeps running for the retirement: no blocking fetch and no batch wait.
    executor.executor_request_queue.get_from_request_queue.assert_called_once_with(
        datetime.timedelta(0), wait_for_batch=False
    )
    broadcast = executor.request_broadcaster.broadcast.call_args
    # The leader is not idle, so it proposes no wait and no vote follows.
    executor.dist.allgather.assert_not_called()
    if enabled:
        # Every rank takes the protocol's route, where this count goes out at once.
        assert broadcast.kwargs["prefer_cpu"] is True
        assert broadcast.kwargs["idle_fetch"] is None
        assert broadcast.kwargs["idle_take"] is None
        assert callable(broadcast.kwargs["idle_vote"])
    else:
        assert broadcast.kwargs["prefer_cpu"] is False


@pytest.mark.parametrize("enabled", [False, True])
def test_a_tracked_send_bounds_the_idle_fetch_by_the_poll_interval(enabled) -> None:
    """A context send that only the transceiver tracks keeps the wait the fetch has without
    notification: at most the transfer poll interval. With notification the fetch is deferred with
    that bound, so the followers park through it instead of every rank running a pass each
    millisecond. Fail-before: the vote counted the send as busy, and the fetch did not wait."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    interval = datetime.timedelta(milliseconds=5000)
    executor = _ordinary_executor()
    executor.dist.rank = 0
    executor.dist.allgather = Mock(side_effect=lambda pending: [pending, False])
    executor.kv_cache_transceiver = SimpleNamespace(check_gen_transfer_complete=lambda: True)
    executor.async_transfer_manager.has_any_inflight_requests = lambda: True
    executor._idle_kv_transfer_poll_timeout = lambda: interval
    executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime) if enabled else None
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.executor_request_queue = SimpleNamespace(get_from_request_queue=Mock(return_value=[]))
    executor.request_broadcaster = SimpleNamespace(broadcast=Mock(return_value=[]))
    executor._handle_special_queue_items = lambda items: items
    waiting = Mock()
    waiting.__len__ = Mock(return_value=0)
    PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)

    fetch = executor.executor_request_queue.get_from_request_queue
    broadcast = executor.request_broadcaster.broadcast.call_args
    assert broadcast.kwargs["prefer_cpu"] is True
    if enabled:
        # The vote that the leader's proposal to wait opens finds every rank idle.
        assert broadcast.kwargs["idle_vote"]() is True
        executor.dist.allgather.assert_called_once_with(False)
        # Deferred until the followers park; the leader's fetch then keeps the bound.
        fetch.assert_not_called()
        assert broadcast.kwargs["idle_fetch"]() == []
    else:
        executor.dist.allgather.assert_not_called()
    fetch.assert_called_once_with(interval, wait_for_batch=True)


@pytest.mark.parametrize("owner", [0, 1])
@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize(
    "pending",
    [
        "none",
        "send",
        "receive",
        "connector",
        "retiring",
        "response",
        # Main's newer fetch: context-side retirement and a cancellation held for its loop-head
        # vote, owned by one rank; the same cancellation and a control request on every rank.
        "context_retirement",
        "cancel",
        "cancel_all",
        "control_all",
    ],
)
def test_two_rank_fetch_preserves_collective_order_and_progress(
    owner, attention_dp, pending
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    # Exercise both real fetch/broadcast/protocol bodies concurrently. This
    # CPU collective models rank ordering; it is not real-MPI validation.
    barrier = threading.Barrier(2, timeout=5)
    values = [None, None]
    notices = queue.Queue()
    interval = datetime.timedelta(milliseconds=5000)

    def gather(rank, value):
        values[rank] = value
        barrier.wait()
        result = list(values)
        barrier.wait()
        return result

    def run(rank):
        executor = _ordinary_executor()
        executor.enable_attention_dp = attention_dp
        executor.dist.rank = rank
        executor.dist.has_pp = False
        executor.dist.supports_single_round_broadcast = False
        executor.dist.allgather = lambda value: gather(rank, value)
        executor.dist.broadcast_int64 = lambda header, **kwargs: gather(rank, header)[0]
        executor.is_shutdown = False
        executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime)
        executor.hang_detector = SimpleNamespace(pause=nullcontext)
        # Nothing is queued at the leader's last check before its proposal.
        executor.executor_request_queue = SimpleNamespace(
            get_from_request_queue=Mock(return_value=[]),
            can_fetch_without_waiting=lambda **kwargs: False,
        )
        executor._handle_special_queue_items = lambda items: items
        if rank == owner:
            if pending == "send":
                executor.async_transfer_manager.has_any_inflight_requests = lambda: True
            elif pending == "receive":
                executor.kv_cache_transceiver = SimpleNamespace(
                    check_gen_transfer_complete=lambda: False
                )
            elif pending == "connector":
                executor._has_pending_connector_transfers = lambda: True
            elif pending == "retiring":
                executor.disagg.has_local_retiring_gen_receives = True
            elif pending == "response":
                executor._pending_response_terminations = [object()]
            elif pending == "context_retirement":
                executor._has_pending_context_retirement = lambda: True
            elif pending == "cancel":
                executor.canceled_req_ids = [7]
        if pending in ("cancel", "cancel_all"):
            # The transceiver and main's consensus rule are configuration: every rank has them.
            executor.kv_cache_transceiver = SimpleNamespace(
                check_gen_transfer_complete=lambda: True
            )
            executor.disagg.requires_gen_cancellation_consensus = True
            if pending == "cancel_all":
                executor.canceled_req_ids = [7]
        if pending == "control_all":
            executor.control_requests = [SimpleNamespace(control_requires_drain=False)]
        if pending == "retiring":
            # The coordinator reports retirement group-wide under attention DP.
            executor.disagg.has_retiring_gen_receives = attention_dp or rank == owner
        if pending == "send":
            # The send's bound, which _idle_kv_transfer_poll_timeout gives every rank: a TP-wide
            # max under attention DP; without it, every rank tracks the same requests.
            executor._idle_kv_transfer_poll_timeout = lambda: interval
        broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
        broadcaster.idle_notification = IdleRequestNotification(
            notices.put, lambda: notices.get(timeout=5)
        )
        executor.request_broadcaster = broadcaster
        waiting = Mock()
        waiting.__len__ = Mock(return_value=0)
        PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)
        fetch = executor.executor_request_queue.get_from_request_queue
        if pending == "control_all":
            # A pending control request skips the queue on every rank; under attention DP,
            # without a drain bridge, every rank leaves before the broadcast.
            fetch.assert_not_called()
            if attention_dp:
                waiting.add_requests.assert_not_called()
            else:
                waiting.add_requests.assert_called_once_with([])
        elif rank == 0:
            waiting.add_requests.assert_called_once_with([])
            # A send that only the transceiver tracks parks the group, bounded by the interval.
            timeout = {"none": None, "send": interval}.get(pending, datetime.timedelta(0))
            retiring = (
                executor.disagg.has_retiring_gen_receives
                or executor._has_pending_context_retirement()
            )
            fetch.assert_called_once_with(timeout, wait_for_batch=not retiring)
        else:
            waiting.add_requests.assert_called_once_with([])
            fetch.assert_not_called()
        return broadcaster.idle_notification._epoch

    with ThreadPoolExecutor(max_workers=2) as workers:
        epochs = list(workers.map(run, (0, 1)))
    assert epochs == ([1, 1] if pending in ("none", "send") else [0, 0])
    assert notices.empty()


@pytest.mark.parametrize("attention_dp", [False, True])
@pytest.mark.parametrize("runtime", ["refused", "prepared"])
def test_a_model_broadcast_without_the_idle_hooks_fetches_the_ordinary_way(
    runtime, attention_dp
) -> None:
    """With the runtime refused, as the progress check leaves it for _OwnBroadcast, the idle fetch
    calls the model's broadcast() with its own arguments only, on every rank. A prepared runtime
    would pass it idle_fetch, which it does not take: the TypeError the check keeps from the
    executor loop."""
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    barrier = threading.Barrier(2, timeout=5)
    values = [None, None]

    def gather(rank, value):
        values[rank] = value
        barrier.wait()
        result = list(values)
        barrier.wait()
        return result

    def run(rank):
        executor = _ordinary_executor()
        executor.enable_attention_dp = attention_dp
        executor.dist.rank = rank
        executor.dist.has_pp = False
        executor.dist.supports_single_round_broadcast = False
        executor.dist.allgather = lambda value: gather(rank, value)
        executor.dist.broadcast_int64 = lambda header, **kwargs: gather(rank, header)[0]
        executor.is_shutdown = False
        executor._idle_notification_runtime = (
            None if runtime == "refused" else Mock(spec=IdleNotificationRuntime)
        )
        executor.hang_detector = SimpleNamespace(pause=nullcontext)
        executor.executor_request_queue = SimpleNamespace(
            get_from_request_queue=Mock(return_value=[]),
            can_fetch_without_waiting=lambda **kwargs: False,
        )
        executor._handle_special_queue_items = lambda items: items
        calls = []
        executor.request_broadcaster = _OwnBroadcast(executor.dist, executor.hang_detector, calls)
        waiting = Mock()
        waiting.__len__ = Mock(return_value=0)
        if runtime == "prepared":
            with pytest.raises(TypeError, match="idle_"):
                PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)
            return calls
        PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)
        waiting.add_requests.assert_called_once_with([])
        return calls

    with ThreadPoolExecutor(max_workers=2) as workers:
        calls = list(workers.map(run, (0, 1)))
    expected = [] if runtime == "prepared" else [{"known_nonempty": False, "prefer_cpu": True}]
    assert calls == [expected, expected]


@pytest.mark.parametrize(
    "field,value",
    [
        ("_resource_governor_enabled", True),
        ("drafter", object()),
        ("checkpoint", object()),
    ],
)
def test_unsupported_progress_modes_are_rejected_without_disabling_them(field, value) -> None:
    executor = _ordinary_executor()
    setattr(executor, field, value)

    with pytest.raises(ValueError):
        _validate_progress_modes(executor)
    assert getattr(executor, field) is value


class _OwnBroadcast(RequestBroadcaster):
    """The shape of main's Kimi K3.1 SM103 broadcaster (RuntimeHooks.request_broadcaster_cls): its
    own broadcast(), which takes none of the idle hooks and returns rank 0's own list."""

    def __init__(self, dist, hang_detector, calls=None):
        super().__init__(dist, hang_detector)
        self.calls = [] if calls is None else calls

    def broadcast(self, new_requests, *, known_nonempty=False, prefer_cpu=False):
        self.calls.append({"known_nonempty": known_nonempty, "prefer_cpu": prefer_cpu})
        received = super().broadcast(
            new_requests, known_nonempty=known_nonempty, prefer_cpu=prefer_cpu
        )
        return new_requests if self.dist.rank == 0 else received


class _OwnPayloads(RequestBroadcaster):
    """A model's broadcaster that changes only the payload encoding, which the idle path leaves."""

    def _root_payloads(self, new_requests):
        return super()._root_payloads(new_requests)


def test_a_model_broadcaster_that_replaces_broadcast_keeps_the_existing_wait() -> None:
    """A broadcaster whose broadcast() is not RequestBroadcaster's own is refused; one that changes
    only the payload encoding is admitted. Fail-before: both were admitted, and the idle fetch then
    passed the idle hooks to a broadcast() that takes none."""
    executor = _ordinary_executor()
    executor.request_broadcaster = object.__new__(_OwnBroadcast)
    executor.request_broadcaster.sync_clock = False
    with pytest.raises(ValueError, match=r"RequestBroadcaster's own broadcast\(\)"):
        _validate_progress_modes(executor)
    executor.request_broadcaster = object.__new__(_OwnPayloads)
    executor.request_broadcaster.sync_clock = False
    _validate_progress_modes(executor)


@pytest.mark.parametrize("attention_dp", [False, True])
def test_a_benchmark_schedule_without_attention_dp_keeps_the_existing_wait(attention_dp) -> None:
    """A staged benchmark schedule without attention DP keeps the existing wait.

    There one rank can reach the idle fetch first (a rank that retires a timed-out request
    alone), so the ranks would not enter the idle vote together. With attention DP the vote
    already covers every rank. Fail-before: the mode was admitted.
    """
    executor = _ordinary_executor()
    executor._benchmark_sweep = True
    executor.is_benchmark_disagg = True
    executor.enable_attention_dp = attention_dp

    if attention_dp:
        _validate_progress_modes(executor)
    else:
        with pytest.raises(ValueError, match="benchmark request schedule"):
            _validate_progress_modes(executor)


@pytest.mark.parametrize("attention_dp", [False, True])
def test_a_two_rank_benchmark_transition_with_different_local_live_counts(attention_dp) -> None:
    """Two ranks of a staged benchmark schedule go idle one iteration apart.

    Rank 1 retires its last request an iteration after rank 0, so the local live counts are
    (0, 1), then (0, 0). With attention DP the fetch reads every rank's live count, so both
    ranks enter the idle vote together, on the second iteration. Without it each rank reads its
    own, and rank 0 would reach the vote alone, so admission keeps the existing wait on both
    ranks. The fetch, vote and broadcast bodies are the real ones. Fail-before: the mode was
    admitted, and rank 0 entered the vote's allgather while rank 1 broadcast the count.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    barrier = threading.Barrier(2, timeout=5)
    slots = [None, None]
    kinds = ([], [])

    def collective(rank, kind, value):
        kinds[rank].append(kind)
        slots[rank] = (kind, value)
        barrier.wait()
        pair = list(slots)
        barrier.wait()
        assert pair[0][0] == pair[1][0], f"collective mismatch: {pair[0][0]} != {pair[1][0]}"
        return [value for _, value in pair]

    item = _QueueItem()
    local_live = [(0, 1), (0, 0)]
    parked = threading.Event()
    notices = queue.Queue()

    def run(rank):
        executor = _ordinary_executor()
        executor._benchmark_sweep = True
        executor.is_benchmark_disagg = True
        executor.enable_attention_dp = attention_dp
        executor.is_warmup = False
        executor._benchmark_stage_draining = False
        executor._benchmark_stage_started = False
        # Admission's progress-mode check, which every rank runs on the same settings.
        try:
            _validate_progress_modes(executor)
            refused = None
        except ValueError as error:
            refused = str(error)
        executor.dist.rank = rank
        executor.dist.has_pp = False
        executor.dist.supports_single_round_broadcast = False
        executor.dist.allgather = lambda value: collective(rank, "allgather", value)
        executor.dist.broadcast_int64 = lambda header, **kw: collective(rank, "count", header)[0]
        executor.dist.broadcast = lambda payload, root=0: collective(rank, "payload", payload)[0]
        executor.is_shutdown = False
        executor._idle_notification_runtime = (
            None if refused else Mock(spec=IdleNotificationRuntime)
        )
        executor.hang_detector = SimpleNamespace(pause=nullcontext)
        batches = iter([[], [item]])

        def get_from_request_queue(timeout, *, wait_for_batch=True):
            batch = next(batches)
            if batch and not refused:
                # The follower already waits on its notice when work arrives.
                assert parked.wait(5)
                parked.clear()
            return batch

        executor.executor_request_queue = SimpleNamespace(
            get_from_request_queue=get_from_request_queue,
            can_fetch_without_waiting=lambda **kwargs: False,
        )
        executor._handle_special_queue_items = lambda items: items

        def receive():
            parked.set()
            return notices.get(timeout=5)

        broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
        if not refused:
            broadcaster.idle_notification = IdleRequestNotification(
                notices.put, receive, runtime.NODE_NOTICE_MAX_COUNT
            )
        executor.request_broadcaster = broadcaster
        added = []
        waiting = Mock()
        waiting.__len__ = Mock(return_value=0)
        waiting.add_requests = added.append
        for live in local_live:
            # The caller's live count: every rank's with attention DP, else this rank's own.
            total = sum(live) if attention_dp else live[rank]
            PyExecutor._fetch_and_enqueue_requests(executor, waiting, total)
        return refused, added

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(run, (0, 1)))

    assert [added for _, added in outcomes] == [[[], [item]]] * 2
    if attention_dp:
        assert [refused for refused, _ in outcomes] == [None, None]
        # Both ranks vote on the second iteration, then park and wake on its notice.
        assert kinds[0] == kinds[1] == ["count", "allgather", "count", "payload"]
    else:
        assert [refused for refused, _ in outcomes] == [
            "Idle notification does not support a benchmark request schedule without attention DP"
        ] * 2
        # The existing wait: no vote and no notice on either rank.
        assert kinds[0] == kinds[1] == ["count", "count", "payload"]
    assert notices.empty()


def _paired_collectives():
    """Two ranks' collectives, one thread per rank: each call meets the other rank's call, which
    must be of the same kind. Returns ``(collective, kinds)``: ``collective(rank, kind, value)``
    returns both ranks' values, and ``kinds`` lists each rank's kinds in order."""
    barrier = threading.Barrier(2, timeout=5)
    slots = [None, None]
    kinds = ([], [])

    def collective(rank, kind, value):
        kinds[rank].append(kind)
        slots[rank] = (kind, value)
        barrier.wait()
        pair = list(slots)
        barrier.wait()
        assert pair[0][0] == pair[1][0], f"collective mismatch: {pair[0][0]} != {pair[1][0]}"
        return [value for _, value in pair]

    return collective, kinds


def _paired_rank(rank: int, collective, notices: list) -> SimpleNamespace:
    """A rank of a two-rank group without attention DP, with idle notification on, whose
    collectives are ``collective``'s; a notice it sends lands in ``notices``, and no rank parks."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor = _ordinary_executor()
    executor.dist.rank = rank
    executor.dist.has_pp = False
    executor.dist.supports_single_round_broadcast = False
    executor.dist.allgather = lambda value: collective(rank, "allgather", value)
    executor.dist.broadcast_int64 = lambda header, **kw: collective(rank, "count", header)[0]
    executor.dist.broadcast = lambda payload, root=0: collective(rank, "payload", payload)[0]
    executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime)
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor._handle_special_queue_items = lambda items: items
    broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
    broadcaster.idle_notification = IdleRequestNotification(
        notices.append,
        Mock(side_effect=AssertionError("no rank parks")),
        runtime.NODE_NOTICE_MAX_COUNT,
    )
    executor.request_broadcaster = broadcaster
    return executor


class _Waiting:
    """A waiting queue: the fatal path drains it (``pop_request``), and the fetch adds to it."""

    def __init__(self, items) -> None:
        self.items = list(items)
        self.added = []

    def __len__(self) -> int:
        return len(self.items)

    def pop_request(self):
        return self.items.pop(0)

    def add_requests(self, requests) -> None:
        self.added.append(requests)


@pytest.mark.parametrize("shutdown", [(True, False), (False, True), (True, True)])
def test_a_rank_local_shutdown_never_parks_the_group(shutdown) -> None:
    """A fatal error sets is_shutdown on its own rank only (_handle_errors), and without
    attention DP nothing tells the other ranks before the next fetch, where rank 0's queue holds
    the shutdown request that its fatal path enqueued. A leader that is shut down proposes no
    wait: its count probe carries that request, and the payload takes it to every rank. A
    follower that is shut down under an idle leader (a fatal follower) votes busy in the vote
    that the leader's proposal to wait opens: no rank parks, and the leader's count follows. The
    fetch, vote and broadcast bodies are the real ones. Fail-before: each rank at the empty
    boundary entered the vote before the count probe."""
    collective, kinds = _paired_collectives()
    request = _QueueItem()  # the shutdown request rank 0's fatal path enqueued
    notices = []

    def run(rank):
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        executor = _paired_rank(rank, collective, notices)
        executor.is_shutdown = shutdown[rank]
        executor.executor_request_queue = SimpleNamespace(
            get_from_request_queue=lambda timeout, **kw: [request] if shutdown[0] else [],
            can_fetch_without_waiting=lambda **kwargs: False,
        )
        waiting = _Waiting([])
        PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)
        return waiting.added

    added = _run_ranks(2, run)
    if shutdown[0]:
        assert kinds[0] == kinds[1] == ["count", "payload"]
    else:
        # Every rank enters the vote, which the follower's shutdown makes busy.
        assert kinds[0] == kinds[1] == ["count", "allgather", "count"]
    assert added == [[[request] if shutdown[0] else []]] * 2
    assert notices == []


@pytest.mark.parametrize("peer", ["holds", "waits", "finished"])
def test_a_fatal_leaders_shutdown_reaches_a_peer_that_holds_or_finished_its_request(peer) -> None:
    """Rank 0 fails while it applies the last sample of a request, and its fatal path
    (_handle_errors) fails that request and clears it on rank 0 alone: a live request ("holds",
    "finished") or a waiting one ("waits", which the path drains from the waiting queue); then it
    queues the shutdown request. Rank 1 still holds the request ("holds", "waits") or has finished
    it ("finished"). Every rank's fetch starts with rank 0's count probe, so both ranks run the
    same collectives, a count and a payload, and the payload takes the shutdown request to rank
    1. The fatal path, rank 0's request queue, and the fetch, vote and broadcast bodies are the
    real ones. Fail-before: with the vote before the probe ("holds", "waits"), rank 0, at no live
    or waiting request after its fatal path, waited in the vote's allgather while rank 1 broadcast
    the count; with the fatal path's record of what it cleared ("finished"), rank 0 broadcast the
    count while rank 1 waited in the vote's allgather."""
    from types import MethodType

    collective, kinds = _paired_collectives()
    notices = []
    queued = _QueueItem()  # the request both ranks hold in their waiting queues ("waits")
    outcome = {}

    def run(rank):
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
        from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

        executor = _paired_rank(rank, collective, notices)
        waiting = _Waiting([queued] if peer == "waits" else [])
        live = 1 if peer in ("holds", "finished") else 0
        if rank == 0:
            request = SimpleNamespace(py_request_id=7, py_client_id=None)
            terminated = []
            vars(executor).update(
                active_requests=[request] if live else [],
                waiting_queue=waiting,
                executor_request_queue=ExecutorRequestQueue(
                    executor.dist,
                    max_batch_size=8,
                    enable_iter_perf_stats=False,
                    batch_wait_timeout_ms=0,
                ),
                # What the fatal path reads besides the fetch's fields. Any error is fatal here.
                _error_budget=SimpleNamespace(consume=lambda message: True, budget=0.0),
                _fatal_error=None,
                gather_all_responses=False,
                _pending_transfer_responses=[],
                _pending_response_terminations=[],
                _postlaunch_items=[],
                _enqueue_responses=lambda responses: None,
                _terminate_request=terminated.append,
            )
            executor.disagg.retain_fatal_gen_receive = lambda request: None
            executor._held_transfer_failures = MethodType(
                PyExecutor._held_transfer_failures, executor
            )
            executor._publish_responses_and_terminate = MethodType(
                PyExecutor._publish_responses_and_terminate, executor
            )
            executor._terminate_requests = MethodType(PyExecutor._terminate_requests, executor)
            PyExecutor._handle_errors(executor, "the device was lost")
            outcome.update(
                shutdown=executor.is_shutdown,
                active=list(executor.active_requests),
                waiting=len(waiting),
                terminated=terminated,
            )
            live = len(executor.active_requests)
        elif peer == "finished":
            live = 0
        if rank != 0:
            # A follower never fetches.
            executor.executor_request_queue = SimpleNamespace()
        PyExecutor._fetch_and_enqueue_requests(executor, waiting, live)
        return waiting.added

    added = _run_ranks(2, run)
    # Rank 0's fatal path failed the request and cleared it there; the real drain emptied its
    # waiting queue.
    assert outcome["shutdown"] is True
    assert outcome["active"] == [] and outcome["waiting"] == 0
    assert len(outcome["terminated"]) == (0 if peer == "waits" else 1)
    assert kinds[0] == kinds[1] == ["count", "payload"]
    assert [len(batches) for batches in added] == [1, 1]
    shutdown = added[1][0]
    assert len(shutdown) == 1 and shutdown[0].is_shutdown_request
    assert added[0] == added[1]
    assert notices == []


@pytest.mark.parametrize("clean", [False, True])
def test_worker_owns_transport_and_never_frees_communicator_on_failure(monkeypatch, clean) -> None:
    import zmq

    queues = []

    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _ZMQ_HELLO

    class Queue:
        def __init__(self, **kwargs):
            _check_queue_limits(kwargs["socket_options"])
            self.address = ("tcp://192.0.2.1:1234", b"test-only-authentication")
            self.socket = Mock()
            self.closed = False
            queues.append(self)

        def get(self, timeout=None):
            return _ZMQ_HELLO

        def close(self) -> None:
            self.closed = True

    _fake_zmq_queue(monkeypatch, Queue)
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(return_value=None),
        Free=Mock(),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=clean,
    )
    runtime = IdleNotificationRuntime(comm, "192.0.2.1")

    with runtime.worker(executor):
        assert isinstance(executor.request_broadcaster.idle_notification, IdleRequestNotification)
        assert not queues[0].closed

    assert executor.request_broadcaster.idle_notification is None
    assert queues[0].closed
    if clean:
        # A completed loop keeps ZeroMqQueue's bounded close linger.
        queues[0].socket.setsockopt.assert_not_called()
    else:
        queues[0].socket.setsockopt.assert_called_once_with(zmq.LINGER, 0)
    comm.Free.assert_not_called()


def _check_queue_limits(socket_options) -> None:
    """A notification queue sets the runtime's ZeroMQ limits before it binds or connects."""
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _zmq_queue_limits

    assert socket_options == _zmq_queue_limits()


def _fake_zmq_queue(monkeypatch, fake) -> None:
    """Put ``fake`` in ZeroMqQueue's place for this test's transport.

    The queues' limits (_zmq_queue_limits) come from ZeroMqQueue's own encoding, which a fake does
    not have, so they are taken from the real class first and kept.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    limits = runtime._zmq_queue_limits()
    monkeypatch.setattr(runtime, "_zmq_queue_limits", lambda: dict(limits))
    monkeypatch.setattr(ipc, "ZeroMqQueue", fake)


def test_a_frame_that_fails_the_hmac_check_does_not_end_a_followers_wait(monkeypatch) -> None:
    """Over real ZeroMqQueues, a frame whose HMAC does not match, ahead of the leader's hello,
    does not end the follower's wait: its bound queue drops the frame, and the follower then
    takes the hello and a notice. Fail-before: with a queue that raised for such a frame, the
    hello wait ended with that error. The runtime waits for a notice without a bound; here each
    wait has one, so a notice that never arrives fails the test with queue.Empty instead of
    holding it. Every send is bounded too: a client that never connects to its peer fails its
    send instead of holding the test."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    get = ipc.ZeroMqQueue.get

    def bounded_get(zmq_queue, timeout=None):
        return get(zmq_queue, 10.0 if timeout is None else timeout)

    monkeypatch.setattr(ipc.ZeroMqQueue, "get", bounded_get)
    leaders = []

    def gather(value, root=0):
        if isinstance(value, tuple):
            # The follower's queue address and key, which rank 0 dials as the leader does: a
            # frame with a broken HMAC, then the hello and a notice.
            leader = ipc.ZeroMqQueue(
                address=value,
                is_server=False,
                name="idle-request-notification",
                socket_options={**runtime._zmq_queue_limits(), zmq.SNDTIMEO: 5000},
            )
            leaders.append(leader)
            forged = bytearray(leader._prepare_data(runtime._ZMQ_HELLO))
            forged[-1] ^= 1
            leader.send_raw(bytes(forged))
            leader.put(runtime._ZMQ_HELLO)
            leader.put((0, True, 2))
        return None

    comm = SimpleNamespace(
        allgather=Mock(side_effect=lambda failure: [None, failure]),
        gather=Mock(side_effect=gather),
        Free=Mock(),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=True,
    )
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            notification = executor.request_broadcaster.idle_notification
            assert notification is not None
            assert notification.count(1, [], Mock(return_value=-1), None) == ([], 2)
    finally:
        for leader in leaders:
            leader.close()
    assert len(leaders) == 1
    assert comm.allgather.call_args.args[0] is None  # the follower took the hello


def test_queue_limits_follow_the_queues_own_encoding(monkeypatch) -> None:
    """The frame limit is the largest frame as ZeroMqQueue itself encodes it for put(), so an
    encoding that grows (a longer signature, a header) moves the limit with it. Fail-before: the
    limit was its own copy of the encoding (the pickled frame and a SHA-256 digest), which did not
    move, so the leader's hello would no longer fit and notification would be off on a ZeroMqQueue
    group."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    before = runtime._zmq_queue_limits()[zmq.MAXMSGSIZE]
    encode = ipc.ZeroMqQueue._prepare_data
    monkeypatch.setattr(
        ipc.ZeroMqQueue, "_prepare_data", lambda self, obj: encode(self, obj) + bytes(16)
    )
    assert runtime._zmq_queue_limits() == {zmq.RCVHWM: 1, zmq.MAXMSGSIZE: before + 16}


@pytest.mark.parametrize("grown", [0, 16])
def test_queue_limits_pass_the_largest_frames_and_refuse_one_byte_more(monkeypatch, grown) -> None:
    """The limits hold the hello and the largest notice the leader sends, over real queues set up
    as the runtime sets them up, and nothing larger: a peer the follower's queue accepts later is
    disconnected for a frame one byte over the largest frame the leader's queue puts on the wire
    (measured by the queue's own framing, not by the limits), before the frame is queued. With an
    encoding that grows by ``grown`` bytes, the limits grow with it and the same frames pass.
    Every send is bounded, and every socket opened so far closes whichever step fails.
    Fail-before: without the limits, that frame reached the follower's queue; with limits copied
    from the encoding ("16"), the leader's frames were over them."""
    from queue import Empty

    import zmq
    from zmq.utils.monitor import recv_monitor_message

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    if grown:
        # ZeroMqQueue's encoding grows: each frame gains a trailer, which the receive drops again
        # before it checks the frame's HMAC and parses it.
        encode, receive = ipc.ZeroMqQueue._prepare_data, ipc.ZeroMqQueue._verify_and_parse
        monkeypatch.setattr(
            ipc.ZeroMqQueue, "_prepare_data", lambda self, obj: encode(self, obj) + bytes(grown)
        )
        monkeypatch.setattr(
            ipc.ZeroMqQueue,
            "_verify_and_parse",
            lambda self, data, *args, **kwargs: receive(self, data[:-grown], *args, **kwargs),
        )

    def close_at_once(end) -> None:
        if end.socket is not None:
            end.socket.setsockopt(zmq.LINGER, 0)
        end.close()

    limits = runtime._zmq_queue_limits()
    assert limits[zmq.RCVHWM] == 1
    largest = (2**64 - 1, True, runtime.NODE_NOTICE_MAX_COUNT)
    with ExitStack() as opened:
        follower = ipc.ZeroMqQueue(
            address=("tcp://127.0.0.1:*", None),
            is_server=True,
            name="idle-request-notification",
            socket_options=limits,
        )
        opened.callback(close_at_once, follower)
        monitor = follower.socket.get_monitor_socket(zmq.EVENT_ACCEPTED | zmq.EVENT_DISCONNECTED)

        def stop_monitor() -> None:
            # Before the follower closes: its socket stops reporting, then the monitor closes.
            follower.socket.disable_monitor()
            monitor.close(linger=0)

        opened.callback(stop_monitor)
        leader = ipc.ZeroMqQueue(
            address=follower.address,
            is_server=False,
            name="idle-request-notification",
            socket_options=limits,
        )
        opened.callback(close_at_once, leader)
        leader.socket.setsockopt(zmq.SNDTIMEO, 5000)
        peer_context = opened.enter_context(zmq.Context())
        peer = peer_context.socket(zmq.PAIR)
        opened.callback(peer.close, linger=0)
        peer.setsockopt(zmq.SNDTIMEO, 5000)

        def wait_for(event: int) -> None:
            while monitor.poll(timeout=5000):
                if recv_monitor_message(monitor)["event"] == event:
                    return
            pytest.fail(f"no socket event {event} within 5 s")

        # What put() sends: the pickled frame and its HMAC, as the queue frames it.
        wire = max(len(leader._prepare_data(frame)) for frame in (runtime._ZMQ_HELLO, largest))
        assert limits[zmq.MAXMSGSIZE] == wire
        for frame in (runtime._ZMQ_HELLO, largest, (0, False, None)):
            leader.put(frame)
            assert follower.get(timeout=5) == frame
        close_at_once(leader)
        wait_for(zmq.EVENT_DISCONNECTED)
        peer.connect(follower.address[0])
        wait_for(zmq.EVENT_ACCEPTED)
        peer.send(b"\0" * (wire + 1))
        wait_for(zmq.EVENT_DISCONNECTED)
        with pytest.raises(Empty):
            follower.get(timeout=0)


class _HeldNoticeQueue:
    """A leader's ZeroMqQueue to one remote follower: the setup's hello reaches it at once, and a
    later notice waits (``pending``) until the follower takes it. close() records itself in
    ``trace`` and sends what still waits only within a linger above zero, as ZeroMqQueue's does."""

    def __init__(self, delivered, trace, address, is_server, name, socket_options):
        import zmq

        from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _ZMQ_HELLO

        assert not is_server
        _check_queue_limits(socket_options)

        class Socket:
            def __init__(self) -> None:
                self.linger = -1

            def getsockopt(self, option) -> int:
                assert option == zmq.LINGER
                return self.linger

            def setsockopt(self, option, value) -> None:
                assert option == zmq.LINGER
                self.linger = value

        self.socket = Socket()
        self._hello = _ZMQ_HELLO
        self._delivered = delivered
        self._trace = trace
        self.pending = []

    def put(self, notice) -> None:
        (self._delivered if notice == self._hello else self.pending).append(notice)

    def close(self) -> None:
        from tensorrt_llm.executor import ipc

        self._trace.append("close")
        # ZeroMqQueue.close(): an unset linger becomes CLOSE_LINGER_MS, and
        # the context sends what is queued before that linger expires.
        if self.socket.linger < 0:
            self.socket.linger = ipc.CLOSE_LINGER_MS
        if self.socket.linger > 0:
            self._delivered.extend(self.pending)
        self.pending.clear()


def _held_notice_group(monkeypatch, met: bool):
    """The leader of a ZeroMqQueue group with one remote follower, whose setup passed.

    If ``met``, the follower takes the notices still waiting on the leader's queues, then arrives
    at the teardown meeting, which completes ("met" in the trace); otherwise it never arrives.
    Returns ``(delivered, trace, queues, comm, executor)``: what reached the follower, the
    meeting's and the queues' closes in order, the leader's queues, its communicator and executor.
    """

    delivered, trace, queues = [], [], []

    def open_queue(address, is_server, name, socket_options):
        queues.append(_HeldNoticeQueue(delivered, trace, address, is_server, name, socket_options))
        return queues[-1]

    def arrived() -> bool:
        if not met:
            return False
        for held in queues:
            delivered.extend(held.pending)
            held.pending.clear()
        trace.append("met")
        return True

    _fake_zmq_queue(monkeypatch, open_queue)
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(return_value=[None, ("tcp://192.0.2.2:1234", b"key")]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(side_effect=arrived))),
        Free=Mock(),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    return delivered, trace, queues, comm, executor


@pytest.mark.parametrize("completed", [True, False])
def test_last_notice_reaches_a_socket_follower_before_close(monkeypatch, completed) -> None:
    """The setup's hello reaches the follower before the group commits; the last notice, which can
    carry the shutdown request, still waits when the leader tears down. A completed loop's ranks
    meet before the queue closes with its linger, and the follower arrives only once it has the
    notice, as a real one does; a failed loop does not meet, and its queue closes at once,
    dropping the notice. One trace holds the meeting and the close, so a teardown that closed the
    queues before the meeting fails. Fail-before: the test's queue held the hello until close too,
    which a real follower would have refused before the group committed."""
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _ZMQ_HELLO
    from tensorrt_llm.executor import ipc

    delivered, trace, queues, comm, executor = _held_notice_group(monkeypatch, met=True)
    with IdleNotificationRuntime(comm, None).worker(executor):
        assert delivered == [_ZMQ_HELLO]
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
        executor._event_loop_completed = completed

    assert delivered == ([_ZMQ_HELLO, (0, True, 1)] if completed else [_ZMQ_HELLO])
    assert trace == (["met", "close"] if completed else ["close"])
    assert [held.socket.linger for held in queues] == [ipc.CLOSE_LINGER_MS if completed else 0]
    assert comm.Ibarrier.call_count == int(completed)
    comm.Free.assert_not_called()


@pytest.mark.parametrize("notice", ["noticed", "fenced", "renoticed", "no_notice"])
@pytest.mark.parametrize("met", [True, False], ids=["met", "unmet"])
def test_a_zeromq_follower_that_misses_teardown_ends_the_world(monkeypatch, met, notice) -> None:
    """ZeroMqQueue reports no delivery, and its close sends a queued notice only within its linger:
    only the meeting shows that a follower had its last notice. So a completed loop's ranks meet
    before any queue closes. If not every rank arrives once a notice went out (here the one that
    carries the shutdown request, still queued at teardown), the leader fails the loop with
    IdleNotificationUndelivered, and the executor's rank-crash kill ends a world in which the
    follower may still wait. A loop that sent no notice (its shutdown came in an ordinary count)
    left no follower waiting for one: the missed meeting is only logged. So did a loop whose last
    notice an idle vote followed ("fenced"): each rank enters the vote's allgather only after it
    took that notice, and here a busy rank ends the vote, so the shutdown request comes in an
    ordinary count. A notice sent after such a vote leaves a follower waiting again
    ("renoticed": the next vote finds every rank idle, and the notice that carries the shutdown
    request is still queued), so a missed meeting then ends the world too. Fail-before: a
    ZeroMqQueue group never met, and its leader's loop ended as completed; then a missed meeting
    ended the world even when no notice had gone out, or when an idle vote had followed the last
    one."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    delivered, _, queues, comm, executor = _held_notice_group(monkeypatch, met=met)
    notifier = IdleNotificationRuntime(comm, None)
    worker = notifier.worker(executor)
    escalates = notice in ("noticed", "renoticed") and not met
    with (
        pytest.raises(runtime.IdleNotificationUndelivered, match=r"followers \[1\]")
        if escalates
        else nullcontext()
    ):
        with worker:
            notification = executor.request_broadcaster.idle_notification
            if notice == "noticed":
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
                assert queues[0].pending == [(0, True, 1)]
            elif notice in ("fenced", "renoticed"):
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
                # The follower takes the notice, then reaches the next vote, which a busy rank
                # ends; the leader takes what is queued without waiting: the shutdown request,
                # or for "renoticed" an ordinary one.
                delivered.extend(queues[0].pending)
                queues[0].pending.clear()
                voter = _ordinary_executor()
                voter._idle_notification_runtime = notifier
                voter.dist.allgather = Mock(return_value=[False, True])
                last = ["shutdown"] if notice == "fenced" else ["request"]
                taken = notification.count(
                    0,
                    [],
                    Mock(side_effect=[-1, 1]),
                    lambda: pytest.fail("a busy vote's leader waited for a request"),
                    vote=lambda: can_park_idle_requests(voter),
                    take=lambda: last,
                )
                assert taken == (last, 1)
                voter.dist.allgather.assert_called_once_with(False)
                if notice == "renoticed":
                    # The next vote finds every rank idle, so the leader waits again: the notice
                    # of epoch 1 carries the shutdown request and is still queued at teardown.
                    voter.dist.allgather = Mock(return_value=[False, False])
                    taken = notification.count(
                        0,
                        [],
                        Mock(side_effect=[-1]),
                        lambda: ["shutdown"],
                        vote=lambda: can_park_idle_requests(voter),
                    )
                    assert taken == (["shutdown"], 1)
                    assert queues[0].pending == [(1, True, 1)]
            elif notice == "no_notice":
                # The shutdown request was already queued: an ordinary count carries it, and no
                # notice goes out.
                broadcast = Mock(side_effect=[1])
                taken = notification.count(
                    0,
                    ["shutdown"],
                    broadcast,
                    lambda: pytest.fail("an ordinary count's leader waited for a request"),
                )
                assert taken == (["shutdown"], 1)
                broadcast.assert_called_once_with(1)
                assert queues[0].pending == []
            executor._event_loop_completed = True
    assert comm.Ibarrier.call_count == 1
    comm.Free.assert_not_called()
    if notice == "renoticed" and met:
        # The meeting comes once the follower has both notices.
        assert delivered[1:] == [(0, True, 1), (1, True, 1)]
    assert len(runtime._UNMET_MEETINGS) == int(not met)
    missed = [call.args[0] for call in warning.call_args_list if "reached teardown" in call.args[0]]
    assert missed == (
        []
        if met
        else [
            "MPI idle notification: not every rank reached teardown within 0.05 s; closing "
            "without waiting further"
        ]
    )


@pytest.mark.parametrize("completed", [True, False], ids=["completed", "failed"])
@pytest.mark.parametrize("met", [True, False], ids=["met", "unmet"])
def test_teardown_never_frees_the_group_communicator(monkeypatch, completed, met) -> None:
    """MPI defines a communicator's free as collective, and the teardown meeting has a deadline:
    one rank's barrier can complete after another rank gave up waiting. So no teardown path frees
    the group's communicator; it stays referenced for the process's life. Fail-before: a completed
    loop whose meeting completed freed it, while a rank whose meeting timed out did not."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    _, _, _, comm, executor = _held_notice_group(monkeypatch, met=met)
    worker = IdleNotificationRuntime(comm, None).worker(executor)
    if completed and not met:
        # After a notice, a missed meeting fails the loop: that path frees nothing either.
        with pytest.raises(runtime.IdleNotificationUndelivered):
            with worker:
                notification = executor.request_broadcaster.idle_notification
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
                executor._event_loop_completed = True
    else:
        with worker:
            executor._event_loop_completed = completed
    comm.Free.assert_not_called()
    assert runtime._RETAINED_COMMS == [comm]


def test_partial_worker_setup_closes_queues_without_collective_cleanup(monkeypatch) -> None:
    receiver = SimpleNamespace(
        address=("tcp://192.0.2.1:1234", b"test-only-authentication"), socket=Mock(), close=Mock()
    )
    _fake_zmq_queue(monkeypatch, Mock(return_value=receiver))
    comm = SimpleNamespace(gather=Mock(side_effect=RuntimeError("setup failed")), Free=Mock())
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )

    with (
        pytest.raises(RuntimeError, match="setup failed"),
        IdleNotificationRuntime(comm, "192.0.2.1").worker(executor),
    ):
        pytest.fail("Failed setup must not enter the executor body")

    receiver.close.assert_called_once()
    assert executor.request_broadcaster.idle_notification is None
    comm.Free.assert_not_called()


@pytest.mark.parametrize("close_fails", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_a_setup_step_that_raises_closes_the_links_set_up_before_it(
    monkeypatch, rank, close_fails
) -> None:
    """RDMA serves followers 1 and 2, then the TCP setup for follower 3 raises (its gather fails,
    say). The links that the setups agreed on are held only by the call until it returns them, so
    the raise closes each one, once, on the leader and on a follower, and the error goes on. A
    close that fails (the first link's, with ``close_fails``) is logged and the next link still
    closes, and the setup's own error is the one that goes on. Fail-before: nothing closed the
    RDMA links; and then a close that failed left the next link open and replaced the error."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    closed = []

    def channel(follower: int) -> SimpleNamespace:
        def close() -> None:
            closed.append(follower)
            if close_fails and len(closed) == 1:
                raise OSError(errno.EIO, "the queue pair's destroy failed")

        return SimpleNamespace(close=close)

    tiers = [runtime.WakeTier.REMOTE] * 4
    worker = IdleNotificationRuntime(SimpleNamespace(), "192.0.2.1", tiers, remote=("rdma", "tcp"))

    def setup_rdma(this_rank, remaining):
        if this_rank == 0:
            return [(1, channel(1), b"key"), (2, channel(2), b"key")], {3: "not-fabric"}
        return (channel(this_rank), b"key"), {3: "not-fabric"}

    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    monkeypatch.setattr(worker, "_setup_rdma", setup_rdma)
    monkeypatch.setattr(
        worker, "_setup_tcp", Mock(side_effect=RuntimeError("the TCP setup's gather failed"))
    )
    with pytest.raises(RuntimeError, match="gather failed"):
        worker._connect_followers(rank, [1, 2, 3])
    assert closed == ([1, 2] if rank == 0 else [1])
    assert [call.args[0] for call in warning.call_args_list] == (
        ["MPI idle notification: a link's close ([Errno 5] the queue pair's destroy failed)"]
        if close_fails
        else []
    )


@pytest.mark.parametrize("raised", [False, True])
def test_closing_the_unagreed_links_goes_on_past_a_close_that_fails(monkeypatch, raised) -> None:
    """A setup's cleanup closes each link whose follower did not agree, then releases each domain.
    The first link's close and the first domain's release raise OSError: each is logged, the
    other links still close, every domain is released, and the call returns, so a setup's own
    error ("raised") is the one that goes on. Fail-before: the first close's OSError left the
    next link and every domain open, and took the place of the setup's error."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    closed, released = [], []

    def channel(follower: int) -> SimpleNamespace:
        def close() -> None:
            closed.append(follower)
            if follower == 1:
                raise OSError(errno.EIO, "the queue pair's destroy failed")

        return SimpleNamespace(close=close)

    def domain(name: str) -> SimpleNamespace:
        def release() -> None:
            released.append(name)
            if name == "first":
                raise OSError(errno.EIO, "the domain's close failed")

        return SimpleNamespace(release=release)

    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    links = [(follower, channel(follower), b"key") for follower in (1, 2, 3)]
    domains = [domain("first"), domain("second")]
    if raised:
        with pytest.raises(RuntimeError, match="^the setup's gather failed$"):
            try:
                raise RuntimeError("the setup's gather failed")
            finally:
                runtime._close_unagreed(links, {3}, domains)
    else:
        runtime._close_unagreed(links, {3}, domains)
    assert closed == [1, 2]
    assert [follower for follower, _, _ in links] == [3]
    assert released == ["first", "second"]
    assert [call.args[0] for call in warning.call_args_list] == [
        "MPI idle notification: a link's close ([Errno 5] the queue pair's destroy failed)",
        "MPI idle notification: a domain's close ([Errno 5] the domain's close failed)",
    ]


@pytest.mark.parametrize("completed", [False, True])
def test_worker_context_exception_uses_actual_loop_completion(monkeypatch, completed) -> None:
    """An exception out of the executor's body tears down as the loop actually ended: a loop
    that completed meets the other ranks and keeps its queue's bounded linger; one that did not
    skips the meeting and drops what its queue holds. Each case checks its own cleanup, so a
    teardown that took the exception for a failed loop, or the reverse, fails."""
    import zmq

    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import _ZMQ_HELLO

    receiver = SimpleNamespace(
        address=("tcp://192.0.2.1:1234", b"test-only-authentication"),
        socket=Mock(),
        close=Mock(),
        get=Mock(return_value=_ZMQ_HELLO),
    )
    _fake_zmq_queue(monkeypatch, Mock(return_value=receiver))
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(return_value=None),
        Free=Mock(),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )

    with (
        pytest.raises(RuntimeError, match="context teardown"),
        IdleNotificationRuntime(comm, "192.0.2.1").worker(executor),
    ):
        executor._event_loop_completed = completed
        raise RuntimeError("context teardown")

    receiver.close.assert_called_once()
    assert comm.Ibarrier.call_count == int(completed)
    if completed:
        receiver.socket.setsockopt.assert_not_called()
    else:
        receiver.socket.setsockopt.assert_called_once_with(zmq.LINGER, 0)
    assert executor.request_broadcaster.idle_notification is None
    comm.Free.assert_not_called()


def test_queue_cleanup_error_does_not_skip_peers_normal_collective(monkeypatch) -> None:
    """A completed loop's ranks meet before any queue closes, and a queue whose close fails does
    not stop the next one's: one trace holds the meeting and both closes, in that order."""
    import zmq

    trace = []

    def failing_close() -> None:
        trace.append("first")
        raise zmq.ZMQError(zmq.EINVAL)

    first = SimpleNamespace(socket=Mock(), put=Mock(), close=Mock(side_effect=failing_close))
    second = SimpleNamespace(
        socket=Mock(), put=Mock(), close=Mock(side_effect=lambda: trace.append("second"))
    )
    _fake_zmq_queue(monkeypatch, Mock(side_effect=[first, second]))
    # Each follower's endpoint as its bound queue reports it (the leader screens its port).
    endpoints = [None, ("tcp://192.0.2.2:41001", b"key"), ("tcp://192.0.2.3:41002", b"key")]
    met = SimpleNamespace(Test=Mock(side_effect=lambda: trace.append("met") or True))
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None, None]),
        gather=Mock(return_value=endpoints),
        Ibarrier=Mock(return_value=met),
        Free=Mock(),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=True,
    )

    with pytest.raises(zmq.ZMQError), IdleNotificationRuntime(comm, "192.0.2.1").worker(executor):
        pass

    assert trace == ["met", "first", "second"]
    assert comm.Ibarrier.call_count == 1
    comm.Free.assert_not_called()
    assert executor.request_broadcaster.idle_notification is None


class _FakeMPIDist(SimpleNamespace):
    """Passes ``prepare_idle_notification``'s ``isinstance(executor.dist, MPIDist)`` check."""


# Every rank's wake switches when unset: front-end sockets.
_WAKE_DEFAULTS = ("0",)


def _fake_mpi_world(monkeypatch, rank: int, answers, rest=None):
    """Patch a two-rank MPI world in which this process is ``rank``, with every switch unset.

    Args:
        monkeypatch: The test's ``monkeypatch``.
        rank: This process's rank.
        answers: The first allgathers' results, in order: the selection, the
            remote transport, and the leader's switches (each rank's front-end
            socket notices). Without the last, every rank has the defaults.
        rest: The result of each later allgather (each rank's setup failure and
            whether it has no socket address) from the value passed; ``None``
            answers ``[(None, False), (None, False)]``.

    Returns:
        ``(executor, comm, mpi)``: an ordinary executor on ``rank``, the
        communicator, and the ``mpi4py.MPI`` that the world imports.
    """
    from tensorrt_llm import _utils
    from tensorrt_llm._torch import distributed

    answers = list(answers)
    if len(answers) == 2:
        answers.append([_WAKE_DEFAULTS, _WAKE_DEFAULTS])
    answers = iter(answers)

    def allgather(value):
        answer = next(answers, None)
        if answer is not None:
            return answer
        return [(None, False)] * 2 if rest is None else rest(value)

    comm = SimpleNamespace(
        Get_size=Mock(return_value=2),
        Get_rank=Mock(return_value=rank),
        Dup=Mock(return_value="duplicate"),
        allgather=Mock(side_effect=allgather),
    )
    mpi = SimpleNamespace(THREAD_MULTIPLE=3, Query_thread=Mock(return_value=3))
    monkeypatch.setattr(distributed, "MPIDist", _FakeMPIDist, raising=False)
    monkeypatch.setattr(_utils, "mpi_comm", lambda: comm, raising=False)
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))
    for name in ("", "_REMOTE", "_ADDRESSES", "_RDMA_DEVICES", "_FRONTEND_TCP"):
        monkeypatch.delenv(f"TLLM_MPI_IDLE_NOTIFICATION{name}", raising=False)
    executor = _ordinary_executor()
    executor.dist = _FakeMPIDist(rank=rank, world_size=2, tp_size=2, cp_size=1, pp_size=1)
    return executor, comm, mpi


def test_one_rank_opt_out_disables_group_before_socket_or_communicator_dup(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import prepare_idle_notification

    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [["0", "1"]])
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION", "0")

    assert prepare_idle_notification(executor) is None
    comm.Dup.assert_not_called()


@pytest.mark.parametrize(
    "scenario",
    [
        "unset",
        "auto",
        "alias",
        "mixed_alias",
        "opt_out",
        "peer_opt_out",
        "non_mpi",
        "map",
        "no_card",
        "card_without_ipv4",
        "bad_map",
        "loopback",
        "thread_capability",
        "world_mismatch",
        "progress_mode",
        "mtp_mixin_default",
        "model_broadcast",
        "peer_unavailable",
        "invalid_selection",
        "vrf",
    ],
)
def test_auto_selection_uses_capabilities_without_force(monkeypatch, scenario) -> None:
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    selection = "1" if scenario == "alias" else "auto"
    if scenario == "opt_out":
        selection = "0"
    elif scenario == "invalid_selection":
        selection = "invalid"
    selections = [selection, selection]
    if scenario == "mixed_alias":
        selections = ["auto", "1"]
    elif scenario == "peer_opt_out":
        selections = ["auto", "0"]
    # Rank 1 is a remote follower: its socket address is its fabric card's,
    # and the address map is only an override; rank 0 never needs one.
    executor, comm, mpi = _fake_mpi_world(
        monkeypatch,
        1,
        [selections, ["auto", "auto"]],
        lambda value: [
            ("peer unavailable" if scenario == "peer_unavailable" else None, False),
            value,
        ],
    )
    socket_factory = MagicMock()
    if scenario == "thread_capability":
        mpi.Query_thread.return_value = 0
    elif scenario == "world_mismatch":
        comm.Get_size.return_value = 3
    elif scenario == "progress_mode":
        executor._resource_governor_enabled = True
    elif scenario == "mtp_mixin_default":
        config, _, metadata = _builtin_mtp("eagle", 3)
        executor.model_engine.spec_config = config
        executor.model_engine.spec_metadata = metadata
        executor.model_engine._get_spec_worker = lambda: None
        executor.model_engine.model = _MixinDefaultWrapper()
    elif scenario == "model_broadcast":
        # Main's Kimi K3.1 SM103 broadcaster's shape (RuntimeHooks.request_broadcaster_cls).
        executor.request_broadcaster = object.__new__(_OwnBroadcast)
        executor.request_broadcaster.sync_clock = False
    elif scenario == "non_mpi":
        executor.dist = object()
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setattr(runtime.socket, "socket", socket_factory)
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    # The host's fabric card, never the machine running the test: a RoCE card
    # whose address is 192.0.2.1 (in a VRF for "vrf"); an InfiniBand card
    # without an IPoIB address; or none, which leaves no RDMA and no socket
    # address.
    roce = dict(link="roce", address="192.0.2.1", netdevs=("eth0",))
    if scenario == "vrf":
        roce["vrf"] = "vrf-rail1-a"
    if scenario == "card_without_ipv4":
        host = _topology(_card("mlx5_0", tier=2, netdevs=("ibp3s0",)), choice="mlx5_0")
    elif scenario == "no_card":
        plain = _card("mlx5_0", fabric=False, tier=0, why="not-fabric", **roce)
        host = _topology(plain, why="not-fabric")
    else:
        host = _topology(_card("mlx5_0", tier=2, **roce), choice="mlx5_0")
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    monkeypatch.setattr(runtime.remote_wake, "topology", Mock(return_value=host))
    _described(monkeypatch, {})
    if scenario != "unset":
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION", selection)
    if scenario == "bad_map":
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", "not JSON")
    elif scenario == "loopback":
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker":"127.0.0.1"}')
    elif scenario == "map":
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker":"192.0.2.1"}')
    if scenario == "invalid_selection":
        with pytest.raises(ValueError, match="selection must be"):
            runtime.prepare_idle_notification(executor)
        comm.Dup.assert_not_called()
        return
    result = runtime.prepare_idle_notification(executor)
    expected = scenario in (
        "unset",
        "auto",
        "alias",
        "mixed_alias",
        "map",
        "card_without_ipv4",
        "bad_map",
        "loopback",
        "vrf",
    )
    assert isinstance(result, IdleNotificationRuntime) is expected
    assert comm.Dup.call_count == int(expected)
    if scenario in ("unset", "auto", "map", "bad_map", "loopback", "vrf"):
        assert result._address == "192.0.2.1"
    if scenario == "card_without_ipv4":
        # No socket address: the follower keeps notification on RDMA alone.
        assert result._address is None
        assert result._address_note.startswith("its card mlx5_0 has no IPv4 address")
    if scenario == "no_card":
        assert (
            comm.allgather.call_args_list[-1]
            .args[0][0]
            .startswith("no fabric card for its GPU (not-fabric)")
        )
    if scenario in ("progress_mode", "mtp_mixin_default", "model_broadcast"):
        # This rank's entry in the group's failure allgather names the failed check.
        failure, _ = comm.allgather.call_args_list[-1].args[0]
        assert failure.startswith("unsupported or incomplete executor progress contract (")
        named = {
            "progress_mode": "resource-governor",
            "mtp_mixin_default": "built-in MTP worker",
            "model_broadcast": "RequestBroadcaster's own broadcast()",
        }[scenario]
        assert named in failure
    if scenario == "vrf":
        # Only the VRF holds the card's address: NIQL binds it there, and ZeroMqQueue, which binds
        # by the main table, cannot carry the follower.
        assert result._card == ("mlx5_0", "roce", "vrf-rail1-a", 1)
        assert comm.allgather.call_args_list[-1].args[0] == (None, True)
    elif scenario == "auto":
        assert result._card == ("mlx5_0", "roce", "", 1)
    # Choosing the address opens no socket: NIQL's TCP channel binds it at setup.
    socket_factory.assert_not_called()


def test_a_communicator_smaller_than_the_executors_world_reaches_the_vote(monkeypatch) -> None:
    """The rank/world check records a communicator that does not match the executor's world as
    this rank's failure, and the setup's collectives still run, so that every rank reaches the
    vote and keeps the existing wait. The wake tiers are the communicator's, one per its rank:
    this rank takes its own by its place there, never by an executor rank the communicator does
    not have. Fail-before: the executor's rank 1 indexed the communicator's one tier, and the
    IndexError left the setup before the vote."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch, 1, [["auto", "auto"], ["auto", "auto"]], lambda value: [(None, False), value]
    )
    comm.Get_size.return_value = 1
    comm.Get_rank.return_value = 0
    select = Mock(
        side_effect=lambda comm_, rank, eligible: (
            [runtime.WakeTier.REMOTE] * comm_.Get_size(),
            None,
        )
    )
    monkeypatch.setattr(runtime, "_select_wake_tiers", select)
    assert runtime.prepare_idle_notification(executor) is None
    assert select.call_args.args[1:] == (0,)
    assert select.call_args.kwargs == {"eligible": False}
    assert comm.allgather.call_args_list[-1].args[0] == (
        "MPI rank/world or thread capability unavailable",
        False,
    )
    comm.Dup.assert_not_called()


def _followers_line(info) -> str:
    """The last remote-followers summary that ``info`` (a patched ``logger.info``) logged.

    The leader logs its send after the summary, and that line depends on whether the
    helper has NIQL's wake group, so tests find the summary by its prefix.
    """
    lines = [
        call.args[0]
        for call in info.call_args_list
        if str(call.args[0]).startswith("MPI idle notification remote followers:")
    ]
    return lines[-1]


class _FakeNodeGroup:
    """Stands in for NodeWakeGroup; records every call in ``operations``."""

    impl: str  # NodeWakeGroup's implementation, which a case sets

    def __init__(self, operations: list, name: str = "trtllm-wake-" + "0" * 32, nonce: int = 7):
        self.name = name
        self.nonce = nonce
        self.operations = operations
        self.values: list[int] = []

    def publish(self, value: int) -> None:
        self.operations.append(("publish", value))

    def wake_word(self) -> tuple[int, int | None]:
        return (0x7000, None)

    @staticmethod
    def check_value(value: int) -> int:
        return value

    def wait(self, last: int) -> int:
        self.operations.append(("wait", last))
        return self.values.pop(0)

    def unlink(self) -> None:
        self.operations.append("unlink")

    def close(self) -> None:
        self.operations.append("close")


class _FakeNodeComm:
    """One rank's node communicator from MPI_COMM_TYPE_SHARED."""

    def __init__(self, members: list[int], offer=None):
        self.members = members
        self.offer = offer
        self.operations: list = []

    def allgather(self, value):
        return list(self.members)

    def Get_size(self) -> int:
        return len(self.members)

    def bcast(self, value, root=0):
        self.operations.append(("bcast", value))
        return value if value is not None else self.offer

    def Barrier(self) -> None:
        self.operations.append("barrier")

    def Free(self) -> None:
        self.operations.append("free")


def _tier_world(node: _FakeNodeComm, attached: list[bool]):
    comm = SimpleNamespace(
        Get_size=Mock(return_value=len(attached)),
        Split_type=Mock(return_value=node),
        allgather=Mock(return_value=attached),
    )
    mpi = SimpleNamespace(COMM_TYPE_SHARED=1)
    return comm, patch.dict(sys.modules, {"mpi4py": SimpleNamespace(MPI=mpi)})


def test_leader_offers_its_node_group_and_unlinks_after_attach() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    operations = []
    created = _FakeNodeGroup(operations)
    node = _FakeNodeComm([0, 1, 2, 3])
    node.operations = operations  # one trace: the node's collectives and the group's calls
    comm, mpi = _tier_world(node, [True, True, True, False, False, False])
    fake_group = SimpleNamespace(create=Mock(return_value=created), attach=Mock())
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=True),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 0, eligible=True)

    node_tier, remote = runtime.WakeTier.NODE, runtime.WakeTier.REMOTE
    comm.allgather.assert_called_once_with(True)
    assert tiers == [remote, node_tier, node_tier, remote, remote, remote]
    assert group is created
    # The offer, every same-node follower attached (the barrier), then the unlink, then the free.
    assert operations == [("bcast", (created.name, created.nonce)), "barrier", "unlink", "free"]
    fake_group.attach.assert_not_called()


def test_a_leader_whose_node_group_has_no_space_gives_every_follower_the_remote_tier() -> None:
    """A full /dev/shm fails rank 0's create with ENOSPC (it backs the segment's page before the
    first write), and every rank still takes the same fallback."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    node = _FakeNodeComm([0, 1, 2, 3])
    comm, mpi = _tier_world(node, [False, False, False, False, False, False])
    full = OSError(errno.ENOSPC, "No space left on device")
    fake_group = SimpleNamespace(create=Mock(side_effect=full), attach=Mock())
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=True),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 0, eligible=True)

    fake_group.create.assert_called_once_with()
    comm.allgather.assert_called_once_with(False)
    assert tiers == [runtime.WakeTier.REMOTE] * 6 and group is None
    assert node.operations[-2:] == ["barrier", "free"]
    fake_group.attach.assert_not_called()


@pytest.mark.parametrize("attach_error", [None, PermissionError("mode"), ValueError("nonce")])
def test_same_node_follower_attaches_or_falls_back_to_its_socket(attach_error) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    attached_group = _FakeNodeGroup([])
    offer = ("trtllm-wake-" + "a" * 32, 11)
    node = _FakeNodeComm([0, 1, 2], offer=offer)
    comm, mpi = _tier_world(node, [True, True, attach_error is None])
    fake_group = SimpleNamespace(
        create=Mock(),
        attach=Mock(side_effect=attach_error, return_value=attached_group),
    )
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=True),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 2, eligible=True)

    fake_group.create.assert_not_called()
    fake_group.attach.assert_called_once_with(*offer)
    comm.allgather.assert_called_once_with(attach_error is None)
    assert group is (attached_group if attach_error is None else None)
    expected = runtime.WakeTier.NODE if attach_error is None else runtime.WakeTier.REMOTE
    assert tiers[2] is expected
    assert node.operations[-2:] == ["barrier", "free"]


@pytest.mark.parametrize("case", ["alone_on_node", "unsupported", "unused", "unused_close_fails"])
def test_node_group_is_skipped_or_released_when_it_cannot_serve(monkeypatch, case) -> None:
    """An unused group is unlinked and closed again. A close that fails (its closing wake) has
    still released the mapping after every rank agreed on the tiers: rank 0 logs it and returns
    the tiers as the others do. Fail-before ("unused_close_fails"): the close's error escaped
    rank 0's selection, after the world allgather."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    unused = case.startswith("unused")
    operations = []
    created = _FakeNodeGroup(operations)
    if case == "unused_close_fails":

        def failing_close() -> None:
            operations.append("close")
            raise OSError(errno.EINVAL, "Invalid argument")

        created.close = failing_close
    node = _FakeNodeComm([0] if case == "alone_on_node" else [0, 1])
    comm, mpi = _tier_world(node, [unused, False])
    fake_group = SimpleNamespace(create=Mock(return_value=created), attach=Mock())
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=case != "unsupported"),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 0, eligible=True)

    assert tiers == [runtime.WakeTier.REMOTE] * 2
    assert group is None
    assert node.operations[-1] == "free"
    # Only an unused group was created, and it is unlinked and closed again.
    assert fake_group.create.call_count == int(unused)
    assert operations == (["unlink", "close"] if unused else [])
    assert warnings == (
        ["MPI idle notification: the node wake group's close ([Errno 22] Invalid argument)"]
        if case == "unused_close_fails"
        else []
    )


@pytest.mark.parametrize("close_error", [None, PermissionError("still cannot remove")])
def test_a_leader_that_cannot_unlink_its_node_group_gives_every_follower_the_remote_tier(
    monkeypatch, close_error
) -> None:
    """Rank 0 cannot remove its node group's name once the followers attached: it closes the
    group, which wakes and releases it even when that close's retried removal fails too, and
    says in the tier agreement that it holds no group, so every follower takes the remote tier.
    Fail-before: the unlink error escaped rank 0's selection before the world allgather that
    the other ranks were in."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    created = _FakeNodeGroup([])
    created.unlink = Mock(side_effect=PermissionError("cannot remove"))
    created.close = Mock(side_effect=close_error)
    node = _FakeNodeComm([0, 1, 2])
    comm, mpi = _tier_world(node, [False, True, True])
    fake_group = SimpleNamespace(create=Mock(return_value=created), attach=Mock())
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=True),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 0, eligible=True)

    comm.allgather.assert_called_once_with(False)
    assert tiers == [runtime.WakeTier.REMOTE] * 3
    assert group is None
    created.close.assert_called_once_with()
    assert node.operations[-2:] == ["barrier", "free"]
    assert len(warnings) == 1 and "cannot remove" in warnings[0]


def test_a_follower_closes_its_attachment_when_rank_0_holds_no_group() -> None:
    """The follower attached, but rank 0 gave its group up (it could not remove the name): the
    agreement gives the follower the remote tier, and it closes its attachment. Fail-before:
    the follower took the node tier from its own attachment alone."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    operations = []
    attached_group = _FakeNodeGroup(operations)
    offer = ("trtllm-wake-" + "a" * 32, 11)
    node = _FakeNodeComm([0, 1], offer=offer)
    comm, mpi = _tier_world(node, [False, True])
    fake_group = SimpleNamespace(create=Mock(), attach=Mock(return_value=attached_group))
    with (
        mpi,
        patch.object(runtime, "NodeWakeGroup", fake_group),
        patch.object(runtime, "node_wake_supported", return_value=True),
    ):
        tiers, group = runtime._select_wake_tiers(comm, 1, eligible=True)

    comm.allgather.assert_called_once_with(True)
    assert tiers == [runtime.WakeTier.REMOTE] * 2
    assert group is None
    assert operations == ["close"]


@pytest.mark.parametrize("failing", ["split", "node_collective"])
def test_only_a_refused_node_split_becomes_a_setup_reason(failing) -> None:
    """MPI refuses the split by node: the selection raises ``_NodeSplitUnavailable`` before any
    other collective. An MPI error in a later collective stays an MPI error, and the node
    communicator is still freed. Fail-before ("split"): the selection raised ``MPI.Exception``."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    class MPIError(Exception):
        pass

    node = _FakeNodeComm([0, 1])
    comm, _ = _tier_world(node, [False, False])
    if failing == "split":
        comm.Split_type = Mock(side_effect=MPIError("MPI_ERR_OTHER"))
    else:
        node.allgather = Mock(side_effect=MPIError("MPI_ERR_OTHER"))
    mpi = SimpleNamespace(COMM_TYPE_SHARED=1, Exception=MPIError)
    raised = runtime._NodeSplitUnavailable if failing == "split" else MPIError
    with patch.dict(sys.modules, {"mpi4py": SimpleNamespace(MPI=mpi)}):
        with pytest.raises(raised, match="MPI_ERR_OTHER"):
            runtime._select_wake_tiers(comm, 1, eligible=True)
    comm.allgather.assert_not_called()
    assert node.operations == ([] if failing == "split" else ["free"])


@pytest.mark.parametrize("rank", [0, 1])
def test_a_runtime_that_cannot_split_by_node_keeps_the_existing_wait(monkeypatch, rank) -> None:
    """The split by node fails on every rank (a runtime without it, as ``local_mpi_comm`` in
    ``tensorrt_llm/_utils.py`` notes): the refused ranks meet, every rank arrives, each votes that
    reason at setup, and the group keeps the existing wait. Fail-before: ``MPI.Exception`` escaped
    ``prepare_idle_notification``."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    class MPIError(Exception):
        pass

    executor, comm, mpi = _fake_mpi_world(
        monkeypatch, rank, [["auto", "auto"]] * 2, lambda value: [value, value]
    )
    mpi.COMM_TYPE_SHARED, mpi.Exception = 1, MPIError
    comm.Split_type = Mock(side_effect=MPIError("MPI_ERR_OTHER"))
    comm.Ibarrier = Mock(return_value=SimpleNamespace(Test=Mock(return_value=True)))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value=None))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)

    assert runtime.prepare_idle_notification(executor) is None
    comm.Ibarrier.assert_called_once_with()  # the refused ranks met: every rank arrived
    comm.Dup.assert_not_called()
    reason = "MPI cannot split by node (MPI_ERR_OTHER)"
    assert comm.allgather.call_args_list[-1].args[0] == (reason, False)
    info.assert_any_call(
        f"MPI idle notification inactive (auto): rank 0: {reason}; keeping existing wait"
    )


def test_a_node_split_refused_on_some_ranks_only_raises_after_the_bound(monkeypatch) -> None:
    """MPI refuses the split by node on this rank only, while the other ranks still wait in it
    (MPI in error). The refused rank meets the others for at most the bound, then raises the
    refusal, as it did at once before setup caught it. It never enters the setup's vote, a
    collective the others would not reach, and it keeps the unmet barrier's request. Fail-before:
    the refused rank went on into the vote, which waited for the others with no bound."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    class MPIError(Exception):
        pass

    executor, comm, mpi = _fake_mpi_world(monkeypatch, 1, [["auto", "auto"]] * 2)
    mpi.COMM_TYPE_SHARED, mpi.Exception = 1, MPIError
    comm.Split_type = Mock(side_effect=MPIError("MPI_ERR_OTHER"))
    unmet = SimpleNamespace(Test=Mock(return_value=False))  # the others never arrive
    comm.Ibarrier = Mock(return_value=unmet)
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value=None))
    monkeypatch.setattr(runtime, "_SPLIT_MEET_S", 0.05)
    error = Mock()
    monkeypatch.setattr(logger, "error", error)

    start = time.monotonic()
    with pytest.raises(runtime._NodeSplitUnavailable, match="MPI_ERR_OTHER"):
        runtime.prepare_idle_notification(executor)
    assert time.monotonic() - start >= 0.05
    # The selection, the remote transport and the switches; not the setup's vote.
    assert comm.allgather.call_count == 3
    assert runtime._UNMET_MEETINGS == [unmet]
    comm.Dup.assert_not_called()
    error.assert_called_once_with(
        "MPI idle notification: MPI refused the split by node on rank 1, but not every rank "
        "arrived within 0.05 s; raising the refusal"
    )


@pytest.mark.parametrize("peer_failure", [False, True])
def test_same_node_follower_needs_no_interface_map(monkeypatch, peer_failure) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"]] * 2,
        lambda value: [("peer unavailable" if peer_failure else None, False), value],
    )
    operations = []
    group = _FakeNodeGroup(operations)
    socket_factory = Mock()
    monkeypatch.setattr(runtime.socket, "socket", socket_factory)
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, group)))
    result = runtime.prepare_idle_notification(executor)

    socket_factory.assert_not_called()
    if peer_failure:
        assert result is None
        assert operations == ["close"]
        comm.Dup.assert_not_called()
    else:
        assert isinstance(result, IdleNotificationRuntime)
        assert result._tiers == tiers and result._node_group is group
        assert result._remote == ("rdma", "tcp")
        assert operations == []


def test_a_leader_whose_node_group_close_fails_after_the_vote_keeps_the_existing_wait(
    monkeypatch,
) -> None:
    """A follower fails setup, so every rank keeps the existing wait, and rank 0's close of its
    node group fails (its closing wake), which still released the mapping: rank 0 logs it and
    returns no runtime, as the other ranks do. Fail-before: the close's error escaped rank 0's
    setup while the other ranks went on to their loops."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm, _ = _fake_mpi_world(
        monkeypatch, 0, [["auto", "auto"]] * 2, lambda value: [value, ("peer unavailable", False)]
    )
    group = _FakeNodeGroup([])
    group.close = Mock(side_effect=OSError(errno.EINVAL, "Invalid argument"))
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, group)))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value=None))
    warning, info = Mock(), Mock()
    monkeypatch.setattr(logger, "warning", warning)
    monkeypatch.setattr(logger, "info", info)

    assert runtime.prepare_idle_notification(executor) is None
    group.close.assert_called_once_with()
    comm.Dup.assert_not_called()
    warning.assert_called_once_with(
        "MPI idle notification: the node wake group's close ([Errno 22] Invalid argument)"
    )
    info.assert_any_call(
        "MPI idle notification inactive (auto): rank 1: peer unavailable; keeping existing wait"
    )


@pytest.mark.parametrize("same_node", [True, False], ids=["same_node", "remote"])
def test_leader_counts_followers_by_tier_without_naming_a_transport(monkeypatch, same_node) -> None:
    """A remote follower's transport is chosen when its channel connects, after this line."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [["auto", "auto"]] * 2)
    group = None
    if same_node:
        group = _FakeNodeGroup([])
        group.impl = "python"
    follower = runtime.WakeTier.NODE if same_node else runtime.WakeTier.REMOTE
    tiers = [runtime.WakeTier.REMOTE, follower]
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, group)))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)

    assert isinstance(runtime.prepare_idle_notification(executor), IdleNotificationRuntime)

    counts = (1, 0) if same_node else (0, 1)
    assert (
        f"MPI idle notification active (auto): {counts[0]} same-node followers wake through "
        f"shared memory, {counts[1]} remote followers through their own channels"
    ) in [call.args[0] for call in info.call_args_list]


def test_leader_sends_socket_notices_then_one_node_wake(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    operations = []
    group = _FakeNodeGroup(operations)

    class Queue:
        def __init__(self, address, is_server, name, socket_options):
            assert not is_server and address == ("tcp://192.0.2.2:1234", b"key")
            _check_queue_limits(socket_options)
            self.socket = Mock()
            operations.append("connect")

        def put(self, notice) -> None:
            operations.append(("put", notice))

        def close(self) -> None:
            operations.append("socket-close")

    _fake_zmq_queue(monkeypatch, Queue)
    node_tier, remote = runtime.WakeTier.NODE, runtime.WakeTier.REMOTE
    # The leader gathers the remote followers' addresses for its route screen, then the
    # endpoints; the screen's verdict is broadcast.
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None, None]),
        gather=Mock(
            side_effect=[[None, None, "192.0.2.2"], [None, None, ("tcp://192.0.2.2:1234", b"key")]]
        ),
        bcast=lambda value, root=0: value,
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
        Free=Mock(),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=True,
    )
    worker = IdleNotificationRuntime(comm, None, [remote, node_tier, remote], group)

    with worker.worker(executor):
        notification = executor.request_broadcaster.idle_notification
        requests, count = notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])

    assert (requests, count) == (["request"], 1)
    assert operations == [
        "connect",
        ("put", runtime._ZMQ_HELLO),
        ("put", (0, True, 1)),
        ("publish", runtime._node_notice(0, True, 1)),
        "socket-close",
        "close",
    ]
    comm.Free.assert_not_called()


def test_node_follower_checks_each_notice_epoch() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    operations = []
    group = _FakeNodeGroup(operations)
    group.values = [
        runtime._node_notice(0, True, 2),
        runtime._node_notice(1, False, None),
    ]
    comm = SimpleNamespace(gather=Mock(return_value=None), Free=Mock())
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]

    with IdleNotificationRuntime(comm, None, tiers, group).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        assert notification.count(1, [], Mock(side_effect=[-1]), None) == ([], 2)
        with pytest.raises(RuntimeError, match="Leader request fetch failed"):
            notification.count(1, [], Mock(side_effect=[-1]), None)

    comm.gather.assert_called_once_with(None, root=0)
    assert operations == [
        ("wait", 0),
        ("wait", runtime._node_notice(0, True, 2)),
        "close",
    ]

    stale = _FakeNodeGroup([])
    stale.values = [runtime._node_notice(5, True, None)]
    with IdleNotificationRuntime(comm, None, tiers, stale).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        with pytest.raises(ValueError, match="Out-of-order"):
            notification.count(1, [], Mock(side_effect=[-1]), None)


class _SharedNodeWord(_FakeNodeGroup):
    """One same-node word that the leader publishes and its follower waits on. A follower
    sleeps until the word differs from the last value it read, so an unchanged word here
    is a follower that stays parked."""

    def __init__(self) -> None:
        super().__init__([])
        self.value = 0

    def publish(self, value: int) -> None:
        self.value = value

    def wait(self, last: int) -> int:
        if self.value == last:
            raise TimeoutError("the same-node word did not change: the follower stays parked")
        return self.value


def test_equal_notices_with_ordinary_counts_between_still_wake_node_followers() -> None:
    """A notice, 255 ordinary counts, then a notice with the same count.

    The same-node word keeps the epoch modulo 256, so the second notice's word differs from
    the first only if the epoch advances once per notice. Fail-before: it advanced on every
    count, the second notice repeated the first word, and same-node followers stayed parked.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    word = _SharedNodeWord()
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]

    def executor(rank: int) -> SimpleNamespace:
        return SimpleNamespace(
            dist=SimpleNamespace(rank=rank),
            request_broadcaster=SimpleNamespace(idle_notification=None),
            _event_loop_completed=False,
        )

    lead, follow = executor(0), executor(1)
    leader_comm = SimpleNamespace(gather=Mock(return_value=[None, None]), Free=Mock())
    follower_comm = SimpleNamespace(gather=Mock(return_value=None), Free=Mock())
    request = object()

    with (
        IdleNotificationRuntime(leader_comm, None, tiers, word).worker(lead),
        IdleNotificationRuntime(follower_comm, None, tiers, word).worker(follow),
    ):
        leader = lead.request_broadcaster.idle_notification
        follower = follow.request_broadcaster.idle_notification

        def notice() -> None:
            # The leader proposes the wait, fetches one request and publishes its notice;
            # the follower takes the same broadcast and reads the notice from the word.
            assert leader.count(0, [], lambda count: count, lambda: [request]) == ([request], 1)
            assert follower.count(1, [], Mock(side_effect=[-1]), None) == ([], 1)

        notice()
        for _ in range(runtime._NODE_NOTICE_EPOCHS - 1):
            # An ordinary count: the leader holds a request, so no rank waits for a notice.
            assert leader.count(0, [request], lambda count: count, None) == ([request], 1)
            assert follower.count(1, [], Mock(return_value=1), None) == ([], 1)
        notice()

    assert leader.epoch == follower.epoch == 2


class _SignalledNodeGroup:
    """A follower's real node wake group that flags each wait as it begins, and records the
    thread that waits (``thread``)."""

    def __init__(self, group, waiting: threading.Event) -> None:
        self._group = group
        self._waiting = waiting
        self.thread: threading.Thread | None = None

    def wait(self, last: int, timeout: float | None = None) -> int:
        self.thread = threading.current_thread()
        self._waiting.set()
        # The runtime waits without a limit. The test gives one, so that a wake
        # regression fails the follower with TimeoutError instead of hanging it.
        return self._group.wait(last, 10.0 if timeout is None else timeout)

    def __getattr__(self, name):
        return getattr(self._group, name)


def _attached_group(impl: str):
    """A node wake group and one attachment to it, its name already unlinked: ``(group, attached)``.

    If a step fails, what it acquired is closed before the error propagates, so a caller's own
    cleanup starts only once both exist.
    """
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    group = cpu_wake.NodeWakeGroup.create(impl=impl)
    attached = None
    acquired = False
    try:
        attached = cpu_wake.NodeWakeGroup.attach(group.name, group.nonce, impl=impl)
        group.unlink()
        acquired = True
    finally:
        if not acquired:
            if attached is not None:
                attached.close()
            group.close()
    return group, attached


def _wait_parked(group, seconds: float = 5.0) -> None:
    """Return once the native node wake group counts a parked waiter, within ``seconds``.

    A native waiter counts itself before it re-reads the word, and the publish
    makes its wake call only for a counted waiter, so a publish after this
    returns must wake the waiter.
    """
    until = time.monotonic() + seconds
    while group._waiters.value == 0:
        assert time.monotonic() < until, "the follower did not park on the word"
        time.sleep(0.0005)


@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize("impl", ["python", "native"])
def test_a_full_notice_cycle_wakes_a_real_node_follower_into_each_payload_broadcast(
    monkeypatch, impl, overflow
) -> None:
    """Every notice through a wrap of the node word's epoch field wakes a real waiter.

    The leader's runtime publishes on a real node wake group and the follower's runtime waits
    on it, both under the real broadcaster, for 260 notices, so the epoch field wraps.
    Count-only rounds sit between some notices (255 between the first two), and most notices
    carry the same count. After each wake the follower must reach the payload broadcast that
    carries the leader's requests; with ``overflow`` no notice carries its count, so every rank
    first runs the resumed count collective. At the wrap, where the epoch field goes from 255 to
    0, the leader publishes only once the follower is seen asleep in its futex wait on its word,
    so only the publish's wake can end that wait in time. Fail-before: the epoch advanced on every
    count, the second notice repeated the first one's word, and the follower went back to sleep
    while the leader waited in the payload broadcast.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _node_wake_or_skip(impl)
    if overflow:
        monkeypatch.setattr(runtime, "NODE_NOTICE_MAX_COUNT", 0)
    notices = runtime._NODE_NOTICE_EPOCHS + 4
    gaps = [runtime._NODE_NOTICE_EPOCHS - 1] + [k % 4 for k in range(notices - 2)] + [0]
    schedule = []
    for k in range(notices):
        schedule.append(("notice", 2 if k % 5 == 4 else 1))
        schedule += [("count", 1 + j % 2) for j in range(gaps[k])]
    expected = []
    for kind, _ in schedule:
        resumed = ["count"] if kind == "notice" and overflow else []
        expected += ["count"] + resumed + ["payload"]
    barrier = threading.Barrier(2, timeout=5)
    slots = [None, None]
    kinds = ([], [])

    def collective(rank, kind, value):
        kinds[rank].append(kind)
        slots[rank] = (kind, value)
        barrier.wait()
        pair = list(slots)
        barrier.wait()
        assert pair[0][0] == pair[1][0], f"collective mismatch: {pair[0][0]} != {pair[1][0]}"
        return pair[0][1]

    leader_group, follower_group = _attached_group(impl)
    try:
        waiting = threading.Event()
        groups = [leader_group, _SignalledNodeGroup(follower_group, waiting)]
        tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]

        def run(rank):
            dist = SimpleNamespace(
                rank=rank,
                world_size=2,
                has_pp=False,
                supports_single_round_broadcast=False,
                broadcast_int64=lambda header, **kwargs: collective(rank, "count", header),
                broadcast=lambda payload, root=0: collective(rank, "payload", payload),
            )
            executor = SimpleNamespace(
                dist=dist,
                request_broadcaster=RequestBroadcaster(dist, SimpleNamespace(pause=nullcontext)),
                _event_loop_completed=False,
            )
            comm = SimpleNamespace(
                gather=Mock(return_value=[None, None] if rank == 0 else None), Free=Mock()
            )
            received = []
            with IdleNotificationRuntime(comm, None, tiers, groups[rank]).worker(executor):
                broadcaster = executor.request_broadcaster
                notification = broadcaster.idle_notification
                for kind, size in schedule:
                    if rank:
                        received.append(broadcaster.broadcast([], prefer_cpu=True))
                        continue
                    requests = [_QueueItem() for _ in range(size)]

                    def fetch(requests=requests, kind=kind):
                        if kind == "notice":
                            # Work arrives once the follower waits on the word,
                            # and with the native group once it is counted there:
                            # each notice must then wake it. At the wrap, only
                            # once the follower sleeps in its futex wait.
                            assert waiting.wait(5)
                            waiting.clear()
                            wrap = notification.epoch == runtime._NODE_NOTICE_EPOCHS
                            if wrap:
                                follower = groups[1]
                                assert _parked_on_word(follower.thread, follower_group._address)
                            elif impl == "native":
                                _wait_parked(leader_group)
                        return requests

                    received.append(
                        broadcaster.broadcast(
                            [],
                            prefer_cpu=True,
                            idle_fetch=fetch,
                            idle_ready=lambda kind=kind: kind == "count",
                        )
                    )
                epoch = broadcaster.idle_notification.epoch
            return received, epoch

        with ThreadPoolExecutor(max_workers=2) as workers:
            (sent, leader_epoch), (got, follower_epoch) = workers.map(run, (0, 1))
    finally:
        follower_group.close()
        leader_group.close()

    assert kinds[0] == kinds[1] == expected
    # Each round's payload broadcast gave the follower the leader's own requests.
    assert got == sent and [len(requests) for requests in sent] == [size for _, size in schedule]
    assert leader_epoch == follower_epoch == notices


def test_leader_rejects_tiers_that_disagree_with_endpoints() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    operations = []
    comm = SimpleNamespace(gather=Mock(return_value=[None, ("tcp://a:1", b"k")]), Free=Mock())
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=0),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]

    with (
        pytest.raises(RuntimeError, match="Inconsistent idle notification wake tiers"),
        IdleNotificationRuntime(comm, None, tiers, _FakeNodeGroup(operations)).worker(executor),
    ):
        pytest.fail("Inconsistent tiers must not enter the executor body")
    assert operations == ["close"]
    assert executor.request_broadcaster.idle_notification is None


def test_notice_values_stay_within_the_node_group_range() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor.cpu_wake import MAX_WAKE_VALUE

    epochs = runtime._NODE_NOTICE_EPOCHS
    limit = runtime.NODE_NOTICE_MAX_COUNT
    values = {
        runtime._node_notice(epoch, ready, count)
        for epoch in (0, 1, epochs - 1, epochs, 2 * epochs + 3)
        for ready in (False, True)
        for count in (None, 0, 1, limit)
    }
    assert min(values) == 1 and max(values) == 1 << 30 <= MAX_WAKE_VALUE
    assert runtime._node_notice(epochs, True, 3) == runtime._node_notice(0, True, 3)
    with pytest.raises(ValueError, match="does not fit"):
        runtime._node_notice(0, True, limit + 1)
    # Consecutive notices always differ, whatever their counts, so a wait for
    # a new value always ends.
    for epoch in (0, epochs - 1):
        for first in (None, 0, limit):
            for second in (None, 0, limit):
                for ready in (False, True):
                    assert runtime._node_notice(epoch, True, first) != runtime._node_notice(
                        epoch + 1, ready, second
                    )


def test_counts_above_the_inline_limit_keep_the_resumed_collective() -> None:
    sent = []
    broadcast = Mock(side_effect=lambda count: count)
    leader = IdleRequestNotification(sent.append, Mock(), 2)

    requests, count = leader.count(0, [], broadcast, lambda: [object()] * 3)

    assert count == len(requests) == 3
    assert sent == [(0, True, None)]
    assert [call.args[0] for call in broadcast.call_args_list] == [-1, 3]


def test_a_count_collective_that_carries_the_clock_is_never_skipped() -> None:
    broadcaster = RequestBroadcaster(
        SimpleNamespace(rank=0, world_size=2, has_pp=False, supports_single_round_broadcast=False),
        SimpleNamespace(pause=nullcontext),
        sync_clock=True,
    )
    send = Mock()
    broadcaster.idle_notification = IdleRequestNotification(send, Mock(), 10)
    broadcaster._broadcast_request_count = Mock(side_effect=lambda count, **kwargs: count)
    broadcaster._broadcast_requests = Mock()
    requests = [object()]

    assert broadcaster.broadcast([], prefer_cpu=True, idle_fetch=lambda: requests) is requests
    send.assert_called_once_with((0, True, None))
    assert [call.args[0] for call in broadcaster._broadcast_request_count.call_args_list] == [-1, 1]


@pytest.mark.parametrize(
    "notice",
    [(0, True, -1), (0, True, True), (0, True, "1"), (0, True, 1.0), (0, True), (0, True, 1, 2)]
    + [[0, True, 1], None],
)
def test_invalid_notices_are_rejected_before_any_count(notice) -> None:
    broadcast = Mock(return_value=-1)
    gate = IdleRequestNotification(Mock(), lambda: notice)

    with pytest.raises(ValueError):
        gate.count(1, [], broadcast, None)
    broadcast.assert_called_once()


def test_a_duplicate_socket_notice_fails_the_next_epoch() -> None:
    notices = iter([(0, True, 1), (0, True, 1)])
    gate = IdleRequestNotification(Mock(), lambda: next(notices))

    assert gate.count(1, [], Mock(return_value=-1), None) == ([], 1)
    with pytest.raises(ValueError, match="Out-of-order"):
        gate.count(1, [], Mock(return_value=-1), None)


@pytest.mark.parametrize("tier", ["socket", "node"])
def test_a_skipped_epoch_fails_on_each_tier(tier) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    if tier == "socket":
        # Epoch 1's notice while epoch 0 waits: the full epoch is checked.
        gate = IdleRequestNotification(Mock(), lambda: (1, True, 1))
        with pytest.raises(ValueError, match="Out-of-order"):
            gate.count(1, [], Mock(return_value=-1), None)
        return
    # The node tier compares the epoch modulo its field, in the one decode helper.
    group = _FakeNodeGroup([])
    group.values = [runtime._node_notice(1, True, 1)]
    comm = SimpleNamespace(gather=Mock(return_value=None), Free=Mock())
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    with IdleNotificationRuntime(comm, None, tiers, group).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        with pytest.raises(ValueError, match="Out-of-order"):
            notification.count(1, [], Mock(side_effect=[-1]), None)


@pytest.mark.parametrize("epoch", [0, 1, 255, 256, 257, 10**9 + 7])
@pytest.mark.parametrize("ready", [False, True])
def test_node_notices_round_trip(epoch, ready) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    for count in (None, 0, 1, 255, runtime.NODE_NOTICE_MAX_COUNT):
        value = runtime._node_notice(epoch, ready, count)
        assert runtime._node_notice_decode(value, epoch) == (epoch, ready, count)
    # Epochs 256 apart share the epoch field (wrap at 256). One outstanding
    # notice at a time means two of them are never in flight together.
    value = runtime._node_notice(epoch, ready, 7)
    assert runtime._node_notice_decode(value, epoch + 256) == (epoch + 256, ready, 7)
    for bad in (0, (1 << 30) + 1, -5):
        with pytest.raises(ValueError, match="Out-of-order"):
            runtime._node_notice_decode(bad, epoch)


@pytest.mark.parametrize("impl", ["python", "native"])
def test_node_notice_count_crosses_a_real_node_group(impl) -> None:
    """A follower parked on the group's word takes the leader's notice and its count. The waiter
    is seen parked in its futex wait (and, natively, counted) before the publish, so only the
    publish's wake can end its wait; a publish before the waiter reads the word would pass with
    no wake at all."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _node_wake_or_skip(impl)
    leader, follower = _attached_group(impl)
    waiter = None
    try:
        received = []
        # The waiter's own bound is far past the join's, so only the publish's wake ends it in
        # time: a missed wake leaves it waiting, and the timeout's recheck cannot pass for it. A
        # daemon: a waiter still parked when the test fails cannot hold the process's exit.
        waiter = threading.Thread(
            target=lambda: received.append(runtime._node_notice_decode(follower.wait(0, 60), 0)),
            daemon=True,
        )
        waiter.start()
        assert _parked_on_word(waiter, follower._address)
        if impl == "native":
            _wait_parked(leader)
        leader.publish(runtime._node_notice(0, True, 7))
        waiter.join(5)
        assert not waiter.is_alive()
        assert received == [(0, True, 7)]
    finally:
        # The wait is on the follower's mapping: the leader's close wakes a waiter that is still
        # there, and the mapping closes only once it has left.
        leader.close()
        if waiter is not None:
            waiter.join(10)
        if waiter is None or not waiter.is_alive():
            follower.close()


class _ThreadedNodeGroup:
    """The latest published value, as NodeWakeGroup keeps it, for two threads."""

    def __init__(self) -> None:
        self.value = 0
        self.publishes = 0
        self.unread = False
        self._condition = threading.Condition()

    def publish(self, value: int) -> None:
        with self._condition:
            # The protocol never publishes again before the follower has read.
            assert not self.unread and value != self.value
            self.value, self.unread = value, True
            self.publishes += 1
            self._condition.notify_all()

    def wait(self, last: int) -> int:
        with self._condition:
            assert self._condition.wait_for(lambda: self.value != last, timeout=5)
            self.unread = False
            return self.value


_COMPOSITION_KINDS = {
    "request": ["count", "allgather", "payload"] * 2,
    # A leader that is shut down proposes no wait, so its second fetch makes only the count.
    "shutdown": ["count", "allgather", "payload", "count"],
    "empty": ["count", "allgather", "count", "allgather", "payload"],
    "overflow": ["count", "allgather", "count", "payload"] * 2,
    # Rank 1 votes busy: no rank parks, and the leader's count follows the vote.
    "busy": ["count", "allgather", "count"] * 2,
    "retiring": ["count", "allgather", "count"] * 2,
}


@pytest.mark.parametrize("tier", ["socket", "node"])
@pytest.mark.parametrize("case", sorted(_COMPOSITION_KINDS))
def test_two_rank_idle_transitions_make_the_same_collectives(tier, case) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    # Two executor iterations per rank on the real fetch, broadcast and
    # protocol bodies. Every collective records its kind, and both ranks must
    # make the same kind at each step. This CPU model is not real-MPI validation.
    barrier = threading.Barrier(2, timeout=5)
    slots = [None, None]
    kinds = ([], [])

    def collective(rank, kind, value):
        kinds[rank].append(kind)
        slots[rank] = (kind, value)
        barrier.wait()
        pair = list(slots)
        barrier.wait()
        assert pair[0][0] == pair[1][0], f"collective mismatch: {pair[0][0]} != {pair[1][0]}"
        return [value for _, value in pair]

    item, shutdown = _QueueItem(), _QueueItem()
    first = {"shutdown": [shutdown], "empty": [], "busy": [], "retiring": []}.get(case, [item])
    parked = threading.Event()
    notices = queue.Queue()
    group = _ThreadedNodeGroup()
    limit = 0 if case == "overflow" else runtime.NODE_NOTICE_MAX_COUNT

    def run(rank):
        executor = _ordinary_executor()
        executor.dist.rank = rank
        executor.dist.has_pp = False
        executor.dist.supports_single_round_broadcast = False
        executor.dist.allgather = lambda value: collective(rank, "allgather", value)
        executor.dist.broadcast_int64 = lambda header, **kw: collective(rank, "count", header)[0]
        executor.dist.broadcast = lambda payload, root=0: collective(rank, "payload", payload)[0]
        executor.is_shutdown = False
        executor._idle_notification_runtime = Mock(spec=IdleNotificationRuntime)
        executor.hang_detector = SimpleNamespace(pause=nullcontext)
        fetched = iter([first, [item]])

        def get_from_request_queue(timeout, *, wait_for_batch=True):
            if timeout is not None:
                return []
            # The follower is already waiting on its notice when work arrives.
            assert parked.wait(5)
            parked.clear()
            return next(fetched)

        def special(items):
            if shutdown in items:
                executor.is_shutdown = True
            return items

        # Work arrives only after the followers park, so the leader's last check
        # before its proposal finds the queue empty.
        executor.executor_request_queue = SimpleNamespace(
            get_from_request_queue=get_from_request_queue,
            can_fetch_without_waiting=lambda **kwargs: False,
        )
        executor._handle_special_queue_items = special
        if case == "busy" and rank == 1:
            # A KV connector's transfer, on rank 1 only.
            executor._has_pending_connector_transfers = lambda: True
        if case == "retiring" and rank == 1:
            executor.disagg = SimpleNamespace(
                has_retiring_gen_receives=True, has_local_retiring_gen_receives=True
            )
        last = [0]

        if tier == "socket":

            def send(notice) -> None:
                notices.put(notice)

            def receive():
                parked.set()
                return notices.get(timeout=5)

        else:

            def send(notice) -> None:
                group.publish(runtime._node_notice(*notice))

            def receive():
                parked.set()
                last[0] = group.wait(last[0])
                return runtime._node_notice_decode(last[0], notification.epoch)

        notification = IdleRequestNotification(send, receive, limit)
        broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
        broadcaster.idle_notification = notification
        executor.request_broadcaster = broadcaster
        added = []
        waiting = Mock()
        waiting.__len__ = Mock(return_value=0)
        waiting.add_requests = added.append
        for _ in range(2):
            PyExecutor._fetch_and_enqueue_requests(executor, waiting, 0)
        return added

    with ThreadPoolExecutor(max_workers=2) as workers:
        added = list(workers.map(run, (0, 1)))

    assert kinds[0] == kinds[1] == _COMPOSITION_KINDS[case]
    expected = {
        "shutdown": [[shutdown], []],
        "empty": [[], [item]],
        "busy": [[], []],
        "retiring": [[], []],
    }.get(case, [[item], [item]])
    assert added[0] == added[1] == expected
    assert notices.empty() and not group.unread
    if tier == "node":
        assert group.publishes == {"shutdown": 1, "busy": 0, "retiring": 0}.get(case, 2)


# ---------------------------------------------------------------------------
# Remote followers that read their own socket (remote_wake).


class _ThreadWorld:
    """Collectives for ranks that run as threads of one process."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.barrier = threading.Barrier(size, timeout=30)
        self.slots = [None] * size
        self.kinds = [[] for _ in range(size)]
        self.lock = threading.Lock()
        # The ranks that have reached each nonblocking barrier, and which ranks
        # retired their communicator.
        self.arrived: list[int] = []
        self.freed = [False] * size

    def comm(self, rank: int) -> "_ThreadComm":
        return _ThreadComm(self, rank)


class _ThreadComm:
    def __init__(self, world: _ThreadWorld, rank: int) -> None:
        self._world = world
        self._rank = rank
        self._meetings = 0

    def _exchange(self, kind: str, value):
        world = self._world
        world.kinds[self._rank].append(kind)
        world.slots[self._rank] = (kind, value)
        world.barrier.wait()
        pairs = list(world.slots)
        world.barrier.wait()
        assert len({k for k, _ in pairs}) == 1, f"collective mismatch: {pairs}"
        return [v for _, v in pairs]

    def gather(self, value, root=0):
        values = self._exchange("gather", value)
        return values if self._rank == root else None

    def allgather(self, value):
        return self._exchange("allgather", value)

    def bcast(self, value, root=0):
        return self._exchange("bcast", value)[root]

    def scatter(self, values, root=0):
        return self._exchange("scatter", values)[root][self._rank]

    def Ibarrier(self) -> SimpleNamespace:
        world = self._world
        world.kinds[self._rank].append("ibarrier")
        with world.lock:
            if self._meetings == len(world.arrived):
                world.arrived.append(0)
            world.arrived[self._meetings] += 1
            meeting = self._meetings
        self._meetings += 1
        return SimpleNamespace(Test=lambda: world.arrived[meeting] == world.size)

    def Free(self) -> None:
        self._world.freed[self._rank] = True


def _run_ranks(size: int, body):
    with ThreadPoolExecutor(max_workers=size) as workers:
        return list(workers.map(body, range(size)))


def _remote_executor(rank: int, completed: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        dist=SimpleNamespace(rank=rank),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=completed,
    )


@pytest.mark.parametrize("epoch", [0, 1, 2**32 - 1, 2**32, 2**32 + 7])
@pytest.mark.parametrize("ready", [False, True])
def test_remote_notices_round_trip(epoch, ready) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    key = remote_wake.new_key()
    for count in (None, 0, 1, runtime.NODE_NOTICE_MAX_COUNT):
        data = remote_wake.seal(key, remote_wake.notice_record(epoch, ready, count))
        assert len(data) == remote_wake.NOTICE_BYTES
        assert remote_wake.open_notice(key, data, epoch) == (epoch, ready, count)
    # Epochs 2**32 apart share the field; only one notice is outstanding at a time.
    data = remote_wake.seal(key, remote_wake.notice_record(epoch, ready, 7))
    assert remote_wake.open_notice(key, data, epoch + 2**32) == (epoch + 2**32, ready, 7)
    with pytest.raises(ValueError, match="does not fit"):
        remote_wake.notice_record(epoch, ready, 2**32 - 1)


def test_a_deadline_converts_to_niqls_clock_by_itself(monkeypatch) -> None:
    """``_deadline_ns`` reads no clock: a delay between two reads cannot move the deadline, and a
    passed deadline stays in the past, never NIQL's no-wait 0. Fail-before: the clock read after
    a stall pushed the deadline out by the stall."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    # A thread stalled for a quarter second between the two reads the old conversion made.
    stalled = SimpleNamespace(monotonic=lambda: 100.0, monotonic_ns=lambda: 100_250_000_000)
    monkeypatch.setattr(remote_wake, "time", stalled)
    assert remote_wake._deadline_ns(100.5) == 100_500_000_000
    assert remote_wake._deadline_ns(-1.0) == 1


@pytest.mark.parametrize(
    "case", ["mac", "record", "key", "short", "long", "magic", "pad", "ready", "epoch"]
)
def test_remote_notices_are_authenticated_before_they_are_read(case) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    key = remote_wake.new_key()
    record = remote_wake.notice_record(3, True, 2)
    data = remote_wake.seal(key, record)
    epoch = 3
    error, match = ValueError, "Invalid idle-request notification"
    if case == "mac":
        data = data[:-1] + bytes([data[-1] ^ 1])
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "record":
        data = bytes([data[0] ^ 1]) + data[1:]
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "key":
        key = remote_wake.new_key()
        error, match = RuntimeError, "HMAC verification failed"
    elif case == "short":
        data = data[:-1]
    elif case == "long":
        data += b"\0"
    elif case == "magic":
        data = remote_wake.seal(key, b"XXXX" + record[4:])
    elif case == "pad":
        data = remote_wake.seal(key, record[:9] + b"\0\0\1" + record[12:])
    elif case == "ready":
        data = remote_wake.seal(key, record[:8] + b"\2" + record[9:])
    elif case == "epoch":
        epoch = 4
        match = "Out-of-order"
    with pytest.raises(error, match=match):
        remote_wake.open_notice(key, data, epoch)


@pytest.mark.parametrize("size", [2, 4])
def test_remote_followers_read_their_own_tcp_channel(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # Every follower is on another node; no ZeroMqQueue may be created.
    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size
    requests = [["first"], ["second", "third"]]

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        seen = []
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            for batch in requests:
                seen.append(
                    notification.count(
                        rank,
                        [],
                        lambda count: comm.bcast(count),
                        (lambda b=batch: b) if rank == 0 else None,
                    )
                )
        return worker.remote_transport, seen

    results = _run_ranks(size, run)
    assert all(transport == "tcp" for transport, _ in results)
    assert results[0][1] == [(["first"], 1), (["second", "third"], 2)]
    for _, seen in results[1:]:
        assert seen == [([], 1), ([], 2)]
    # Setup: offers, whom the leader connects to, the followers' blobs, the leader's, the connect
    # and hello outcomes; then the two count broadcasts.
    setup = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
    assert all(kinds == setup + ["bcast", "bcast"] for kinds in world.kinds)
    # Each follower listens on its address; without a card, the leader's source is the main table's.
    tcp = fabric.tcp_domains
    assert sorted(domain.address for domain in tcp if domain.rank) == ["127.0.0.1"] * (size - 1)
    assert [domain.address for domain in tcp if domain.rank == 0] == [None]
    assert all(channel.closed for channel in fabric.channels)


@pytest.mark.parametrize("completed", [True, False])
def test_last_notice_reaches_a_remote_follower_after_the_leader_closes(
    monkeypatch, completed
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    leader_closed = threading.Event()
    receive = _FakeChannel.receive

    def receive_after_close(self, deadline=None):
        # Past the setup's hello, the follower reads only after the leader's worker closed.
        if leader_closed.wait(0) or deadline is None:
            assert leader_closed.wait(5)
        return receive(self, deadline)

    monkeypatch.setattr(_FakeChannel, "receive", receive_after_close)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank, completed)
        result = None
        try:
            with worker.worker(executor):
                notification = executor.request_broadcaster.idle_notification
                result = notification.count(
                    rank,
                    [],
                    lambda count: comm.bcast(count),
                    (lambda: ["shutdown"]) if rank == 0 else None,
                )
                if rank == 1:
                    # The leader has closed: the next wait ends instead of blocking.
                    with pytest.raises(ConnectionResetError):
                        notification.count(1, [], lambda count: -1, None)
        finally:
            if rank == 0:
                leader_closed.set()
        return result

    leader, follower = _run_ranks(2, run)
    # The notice is never dropped: a TCP channel's close hands it to the kernel,
    # which delivers it after the close, whether or not the loop completed.
    assert leader == (["shutdown"], 1)
    assert follower == ([], 1)


@pytest.mark.parametrize("completed", [True, False])
@pytest.mark.parametrize("remote", [False, True])
@pytest.mark.parametrize("impl", ["python", "native"])
def test_last_notice_reaches_a_same_node_follower_after_the_leader_closes(
    monkeypatch, impl, remote, completed
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _node_wake_or_skip(impl)
    # Rank 1 shares the leader's node; with ``remote``, rank 2 is on another node.
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    if remote:
        tiers.append(runtime.WakeTier.REMOTE)
    world = _ThreadWorld(len(tiers))
    leader_closed = threading.Event()
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    receive = _FakeChannel.receive

    def receive_after_close(self, deadline=None):
        # Past the setup's hello, rank 2 reads only after the leader's worker closed.
        if leader_closed.wait(0) or deadline is None:
            assert leader_closed.wait(5)
        return receive(self, deadline)

    monkeypatch.setattr(_FakeChannel, "receive", receive_after_close)
    group, attached = _attached_group(impl)

    class ReadAfterClose:
        """Rank 1's node wake group; it reads only after the leader's worker has closed it."""

        def wait(self, last: int) -> int:
            assert leader_closed.wait(5)
            return attached.wait(last, timeout=5)

        def close(self) -> None:
            attached.close()

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        node_group = {0: group, 1: ReadAfterClose()}.get(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank == 2 else None, tiers, node_group, remote=("tcp",)
        )
        executor = _remote_executor(rank, completed)
        result = None
        try:
            with worker.worker(executor):
                notification = executor.request_broadcaster.idle_notification
                result = notification.count(
                    rank,
                    [],
                    lambda count: comm.bcast(count),
                    (lambda: ["shutdown"]) if rank == 0 else None,
                )
                if rank != 0:
                    # Nothing is left to read: the next wait ends instead of blocking.
                    with pytest.raises(ConnectionError):
                        notification.count(rank, [], lambda count: -1, None)
        finally:
            if rank == 0:
                leader_closed.set()
        return result

    try:
        results = _run_ranks(len(tiers), run)
    finally:
        group.close()
        attached.close()
    # The leader's worker closed the group right after its last notice and
    # before rank 1 read it; the notice, which carries the count, still arrives.
    assert results == [(["shutdown"], 1)] + [([], 1)] * (len(tiers) - 1)
    setup = (
        ["gather", "bcast", "gather", "scatter", "allgather", "allgather"] if remote else ["gather"]
    )
    assert world.kinds == [setup + ["bcast"]] * len(tiers)


def test_zeromq_queue_screens_the_leaders_route_before_any_queue_opens(monkeypatch) -> None:
    """ZeroMqQueue's leader dials each remote follower by the main table, so the fallback
    screens that route as the TCP path does. A refused route leaves every rank on the
    existing wait before any queue opens. Fail-before: the leader dialled it unscreened."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    screened = []

    def egress(peer, local=None, allow_frontend=False, *args, **kwargs):
        screened.append((peer, local, allow_frontend))
        return "default-route on front0" if peer == "127.0.0.3" else None

    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.2", "127.0.0.3"]

    def run(rank):
        _RANK.value = rank
        executor = _remote_executor(rank)
        # ZeroMqQueue alone (TLLM_MPI_IDLE_NOTIFICATION_REMOTE=zmq): no TCP setup screens first.
        worker = IdleNotificationRuntime(world.comm(rank), addresses[rank], tiers, None, remote=())
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert screened == [("127.0.0.2", None, False), ("127.0.0.3", None, False)]
    line = (
        "MPI idle notification inactive (auto): remote follower 2 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path: default-route on front0); "
        "keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


def test_zeromq_queue_screens_the_leaders_dial_by_the_port_the_queue_took(monkeypatch) -> None:
    """The early screen runs before a follower binds its queue, so its route lookup carries no
    port, and a policy rule by destination port could still send the leader's dial out a never
    device. So the leader screens each queue again by the port it took, before it opens its own
    queue to it. Fail-before: the leader opened a queue to follower 2 and dialed it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes, made = {}, []
    _fake_zmq_queue(
        monkeypatch,
        lambda address, is_server, name, socket_options: _ThreadQueue(
            address, is_server, name, socket_options, boxes=boxes, made=made
        ),
    )
    monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.2)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    screened = []

    def egress(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        screened.append((peer, port))
        # Follower 2's queue took port 2 (_ThreadQueue's), which a rule sends out a storage port.
        return "storage on stor0" if port == 2 else None

    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.2", "127.0.0.3"]

    def run(rank):
        _RANK.value = rank
        executor = _remote_executor(rank)
        worker = IdleNotificationRuntime(world.comm(rank), addresses[rank], tiers, None, remote=())
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert screened == [("127.0.0.2", 0), ("127.0.0.3", 0), ("fake", 1), ("fake", 2)]
    # Both followers' queues and the leader's one to follower 1: none to follower 2, all closed.
    assert [queue.address[0] for queue in made].count("tcp://fake:2") == 1
    assert len(made) == 3 and all(queue.closed == 1 for queue in made)
    line = (
        "MPI idle notification inactive (auto): remote follower 2 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path by the port it listens on "
        "(storage on stor0)); keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


class _ThreadQueue:
    """ZeroMqQueue between thread ranks: a server's address names its box (by its rank), and a
    client puts into that box unless ``lost`` names it. A server on a rank in ``refuse_bind``, or
    a client to an address in ``refuse_dial``, cannot open; a queue whose address is in
    ``fail_close`` raises from its close. ``made`` lists every queue that opened."""

    def __init__(
        self,
        address,
        is_server,
        name,
        socket_options,
        *,
        boxes,
        made,
        lost=(),
        refuse_bind=(),
        refuse_dial=(),
        fail_close=(),
    ):
        import zmq

        _check_queue_limits(socket_options)
        if is_server and _RANK.value in refuse_bind:
            raise zmq.ZMQError(errno.EADDRNOTAVAIL)
        if not is_server and address[0] in refuse_dial:
            raise zmq.ZMQError(errno.EMFILE)
        self.address = (f"tcp://fake:{_RANK.value}", b"key") if is_server else address
        self._box = boxes.setdefault(self.address[0], queue.Queue())
        self._lost = not is_server and self.address[0] in lost
        self._fail_close = is_server and self.address[0] in fail_close
        self.socket = Mock()
        self.closed = 0
        made.append(self)

    def put(self, item) -> None:
        if not self._lost:
            self._box.put(item)

    def get(self, timeout=None):
        return self._box.get(timeout=5 if timeout is None else timeout)

    def close(self) -> None:
        import zmq

        self.closed += 1
        if self._fail_close:
            raise zmq.ZMQError(errno.ENOTSOCK)


@pytest.mark.parametrize("case", ["bind", "hello", "dial", "close"])
def test_a_zeromq_queue_that_is_not_proven_keeps_every_rank_on_the_existing_wait(
    monkeypatch, case
) -> None:
    """The leader's TCP connection to follower 1 is refused, so the group falls back to
    ZeroMqQueue. Then follower 2 cannot bind its queue ("bind"); the route that refused the TCP
    connection also loses the leader's hello to follower 1 ("hello"); or the leader cannot open its
    queue to follower 2 after its hello to follower 1 went out ("dial"). Every rank learns it
    before the group commits and keeps the existing wait, with the reason logged, and every queue
    that opened is closed. A queue that fails to close on the way ("close": follower 1's, after a
    lost hello) is logged, and the others still close and every rank's loop still starts.
    Fail-before: "bind" ended rank 2's worker before the endpoint gather, where the other ranks
    waited; "hello" installed a queue that no notice could reach; "dial" ended the leader's worker
    before the vote, where the followers waited; "close" ended follower 1's worker before its
    loop."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes, made = {}, []
    _fake_zmq_queue(
        monkeypatch,
        lambda address, is_server, name, socket_options: _ThreadQueue(
            address,
            is_server,
            name,
            socket_options,
            boxes=boxes,
            made=made,
            lost=("tcp://fake:1",) if case in ("hello", "close") else (),
            refuse_bind=(2,) if case == "bind" else (),
            refuse_dial=("tcp://fake:2",) if case == "dial" else (),
            fail_close=("tcp://fake:1",) if case == "close" else (),
        ),
    )
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    # A hello that never comes ends a follower's wait at this bound. Where every hello is sent,
    # the follower's get returns at the leader's put, and the default bound only protects.
    if case != "bind":
        monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.2)
    info, warning = Mock(), Mock()
    monkeypatch.setattr(logger, "info", info)
    monkeypatch.setattr(logger, "warning", warning)
    _use_fake_niql(monkeypatch, _FakeNiql(tcp_unreached=(1,)))
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.1", "127.0.0.1"]

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), addresses[rank], tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    # Each follower's queue that bound and the leader's dials that opened, all closed once.
    assert len(made) == {"bind": 2, "hello": 4, "dial": 3, "close": 4}[case]
    assert all(queue.closed == 1 for queue in made)
    reason = {
        "bind": (
            f"remote follower 2 cannot bind its ZeroMqQueue ({zmq.ZMQError(errno.EADDRNOTAVAIL)})"
        ),
        "hello": "remote follower 1 got no ZeroMqQueue hello within 0.2 s",
        "dial": (
            f"the leader cannot open a queue to remote follower 2 ({zmq.ZMQError(errno.EMFILE)})"
        ),
        "close": "remote follower 1 got no ZeroMqQueue hello within 0.2 s",
    }[case]
    line = f"MPI idle notification inactive (auto): {reason}; keeping existing wait"
    assert [call.args[0] for call in info.call_args_list].count(line) == 3
    assert [call.args[0] for call in warning.call_args_list] == (
        [f"MPI idle notification: a queue's close ({zmq.ZMQError(errno.ENOTSOCK)})"]
        if case == "close"
        else []
    )


def test_a_failed_key_draw_in_a_followers_zeromq_queue_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """The leader's TCP connection to follower 1 is refused, so the group falls back to
    ZeroMqQueue, here the real class. A follower's queue draws its HMAC key (os.urandom) once it
    is bound, and the draw fails in follower 2's queue alone: the fallback votes on it as on a
    failed bind, so every rank makes the same collectives and keeps the existing wait, with the
    reason logged. Every other draw, the followers' TCP keys among them, reads as usual.
    Fail-before: the draw's OSError left follower 2's worker before the endpoint gather, where
    the other ranks waited for it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc
    from tensorrt_llm.logger import logger

    construct, read, failed = ipc.ZeroMqQueue.__init__.__code__, os.urandom, []

    def urandom(size: int) -> bytes:
        # Only the draw that follower 2's ZeroMqQueue makes in its constructor fails.
        if getattr(_RANK, "value", None) == 2 and sys._getframe(1).f_code is construct:
            failed.append(size)
            raise OSError(errno.EMFILE, "Too many open files")
        return read(size)

    monkeypatch.setattr(os, "urandom", urandom)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    _use_fake_niql(monkeypatch, _FakeNiql(tcp_unreached=(1,)))
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    addresses = [None, "127.0.0.1", "127.0.0.1"]

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), addresses[rank], tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            installed = executor.request_broadcaster.idle_notification
        return worker.remote_transport, installed, executor._idle_notification_runtime

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert len(failed) == 1
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    line = (
        "MPI idle notification inactive (auto): remote follower 2 cannot open its ZeroMqQueue "
        "(key: EMFILE); keeping existing wait"
    )
    assert [call.args[0] for call in info.call_args_list].count(line) == 3


@pytest.mark.parametrize("failure", ["listen", "connect"])
def test_one_remote_setup_failure_keeps_zeromq_queue_on_every_rank(monkeypatch, failure) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes = {}
    made = []

    class Queue:
        """ZeroMqQueue between threads: a server's address names its box, by its rank."""

        def __init__(self, address, is_server, name, socket_options):
            _check_queue_limits(socket_options)
            if is_server:
                self.address = (f"tcp://fake:{_RANK.value}", b"key")
                boxes[self.address[0]] = queue.Queue()
                self._box = boxes[self.address[0]]
            else:
                self._box = boxes[address[0]]
            self.socket = Mock()
            made.append(is_server)

        def put(self, notice) -> None:
            self._box.put(notice)

        def get(self, timeout=None):
            return self._box.get(timeout=5 if timeout is None else timeout)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    addresses = ["", "127.0.0.1", "127.0.0.1"]
    if failure == "listen":
        # NIQL's own listen fails (its pin's device is gone) on an address that ZeroMQ, which
        # binds by address alone, can still bind: 127.0.0.2 is this host's, as all of 127/8 is.
        addresses[2] = "127.0.0.2"
        fabric = _FakeNiql(tcp_refused={"127.0.0.2": OSError(errno.ENODEV, "no such device")})
    else:
        fabric = _FakeNiql(tcp_unreached=(1,))  # the leader's connection to rank 1 is refused
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, addresses[rank] or None, tiers, None, remote=("tcp",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["zmq"] * 3
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    assert made.count(True) == 2 and made.count(False) == 2
    message = info.call_args_list[-1].args[0]
    # Every follower's transport and why; the leader's reason where both sides failed.
    expected = (
        "zmq 2 (rank 2 has no tcp path); rank 1: zmq (the group's fallback); "
        "rank 2: zmq (tcp: listen: ENODEV)"
        if failure == "listen"
        else "zmq 2 (rank 1 has no tcp path); rank 1: zmq (tcp: connect: ECONNREFUSED); "
        "rank 2: zmq (the group's fallback)"
    )
    assert message == f"MPI idle notification remote followers: {expected}"


def test_a_failed_close_of_a_discarded_link_still_reaches_the_zeromq_fallback(monkeypatch) -> None:
    """Followers 1 and 2 have TCP and follower 3 has none, so every rank discards its links and the
    group falls back to ZeroMqQueue. The leader's first close fails: it is logged, the other link
    still closes, and every rank reaches the fallback together. Fail-before: the close's OSError
    left the leader's setup, its other link open, while the followers waited in the fallback's
    first collective."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    boxes = {}

    class Queue:
        """ZeroMqQueue between threads: a server's address names its box, by its rank."""

        def __init__(self, address, is_server, name, socket_options):
            _check_queue_limits(socket_options)
            if is_server:
                self.address = (f"tcp://fake:{_RANK.value}", b"key")
                boxes[self.address[0]] = queue.Queue()
            self._box = boxes[self.address[0] if is_server else address[0]]
            self.socket = Mock()

        def put(self, notice) -> None:
            self._box.put(notice)

        def get(self, timeout=None):
            return self._box.get(timeout=5 if timeout is None else timeout)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 1.0)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    fabric = _FakeNiql(
        # NIQL's own listen fails on an address that ZeroMQ can still bind.
        tcp_refused={"127.0.0.2": OSError(errno.ENODEV, "no such device")},
        close_fails={0: OSError(errno.EIO, "the socket's close failed")},
    )
    _use_fake_niql(monkeypatch, fabric)
    addresses = [None, "127.0.0.1", "127.0.0.1", "127.0.0.2"]
    world = _ThreadWorld(4)
    tiers = [runtime.WakeTier.REMOTE] * 4

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(comm, addresses[rank], tiers, None, remote=("tcp",))
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(4, run)
    assert [transport for transport, _ in results] == ["zmq"] * 4
    assert [result for _, result in results] == [(["request"], 1)] + [([], 1)] * 3
    assert len(fabric.channels) == 4 and all(channel.closed for channel in fabric.channels)
    assert [
        call.args[0] for call in warning.call_args_list if "a link's close" in call.args[0]
    ] == ["MPI idle notification: a link's close ([Errno 5] the socket's close failed)"]


@pytest.mark.parametrize(
    "values,expected",
    [
        (["auto", "auto"], ("rdma", "tcp")),
        (["auto", "rdma"], ("rdma",)),
        (["auto", "tcp"], ("tcp",)),
        (["rdma", "tcp"], ()),
        (["tcp", "zmq"], ()),
        (["zmq", "zmq"], ()),
    ],
)
def test_each_rank_can_only_narrow_the_remote_transports(values, expected) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    assert runtime._remote_candidates(values) == expected


@pytest.mark.parametrize("value", ["", "rdma0", "socket", "0"])
def test_invalid_remote_transport_is_rejected_on_every_rank(monkeypatch, value) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [["auto", "auto"], ["auto", value]])

    with pytest.raises(ValueError, match="remote transport must be"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()


def test_remote_zmq_selection_keeps_zeromq_queue(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    endpoint = ("tcp://192.0.2.2:1234", b"key")
    puts = []

    class Queue:
        def __init__(self, address, is_server, name, socket_options):
            assert not is_server and address == endpoint
            _check_queue_limits(socket_options)
            self.socket = Mock()

        def put(self, notice) -> None:
            puts.append(notice)

        def close(self) -> None:
            pass

    _fake_zmq_queue(monkeypatch, Queue)
    comm = SimpleNamespace(
        allgather=Mock(return_value=[None, None]),
        gather=Mock(side_effect=[[None, "192.0.2.2"], [None, endpoint]]),
        bcast=lambda value, root=0: value,
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
        Free=Mock(),
    )
    worker = IdleNotificationRuntime(comm, None, [runtime.WakeTier.REMOTE] * 2, None, remote=())
    executor = _remote_executor(0)
    with worker.worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert worker.remote_transport == "zmq"
    assert puts == [runtime._ZMQ_HELLO, (0, True, 1)]


# ---------------------------------------------------------------------------
# Remote followers on NIQL's endpoints (remote_wake.Channel over niql_remote), RDMA or TCP.

_RANK = threading.local()


class _FakeNiql:
    """Stands in for NIQL's RdmaDomain, TcpDomain and Channel between threads.

    A blob names a channel; a send lands in the peer's box at once, or is held
    until a flush when ``hold`` is set (a NIC that has not finished it yet).
    RDMA: a follower receives on ``devices[rank]`` (``mlx5_0`` by default),
    at port ``ports[rank]`` (1 by default);
    the leader opens the device it names unless the device has no GID for its
    address (``no_gid``) or it fails (``fail_devices``), and ``mlx5_0`` when
    it names none, at the port it names, else the first (1), as NIQL takes a
    device's first active port. Every rank's topology lists each of these
    devices as a fabric card on port 1, or is ``cards`` when given, but the
    leader's cannot be read with ``no_leader_topology``.
    Each device name is a rail: a send reaches only a peer on the same one,
    unless ``one_fabric``. TCP: a domain opens on any address but those in
    ``tcp_refused`` (mapped to the error), a follower in ``tcp_unreached``
    is never connected, and ``pins`` gives a rank's TCP channels their pin
    outcome (``tcp_pin`` and its reason; by default as asked). A receiving TCP channel reports
    listener ports from its rank, none for a rank in ``no_ports``. A dialing TCP
    channel whose pin outcome is -1 took the plain path (``plain_dials``),
    unless it is strict: its connect then fails, as NIQL's does. A channel's
    blob read raises ``blob_fails[(rank, device)]``, by the rank that opened
    it and its RDMA device, or ``"tcp"``; ``(rank, "tcp", n)`` fails that
    rank's n-th TCP channel alone (the leader opens one per follower, in rank
    order). The first channel close of a rank in ``close_fails`` closes it,
    then raises that rank's error.
    """

    def __init__(
        self,
        unavailable_rank=None,
        undelivered=False,
        hold=False,
        devices=None,
        no_leader_topology=False,
        no_gid=(),
        fail_devices=None,
        one_fabric=False,
        reasons=None,
        tiers=None,
        tcp_refused=None,
        tcp_unreached=(),
        pins=None,
        no_ports=(),
        ports=None,
        cards=None,
        blob_fails=None,
        close_fails=None,
    ) -> None:
        self.ports = ports or {}
        self.cards = cards
        self.blob_fails = blob_fails or {}
        self.close_fails = dict(close_fails or {})
        self.tcp_refused = tcp_refused or {}
        self.tcp_unreached = tcp_unreached
        self.pins = pins or {}
        self.no_ports = no_ports
        self.plain_dials: list[int] = []
        self.unavailable_rank = unavailable_rank
        self.reasons = reasons or {}
        self.tiers = tiers or {}
        self.undelivered = undelivered
        self.hold = hold
        self.devices = devices or {}
        self.no_leader_topology = no_leader_topology
        self.no_gid = no_gid
        self.fail_devices = fail_devices or {}
        self.one_fabric = one_fabric
        self.channels: list = []
        self.domains: list = []  # RDMA's
        self.tcp_domains: list = []
        self.lock = threading.Lock()
        # Flushes that met a closed peer: the marker's retries run out.
        self.peer_dead = 0

    def domain(self, address, *, receiver, device=None, **options):
        from tensorrt_llm._torch.pyexecutor import remote_wake

        rank = getattr(_RANK, "value", None)
        if self.unavailable_rank is not None and rank == self.unavailable_rank:
            raise remote_wake.RdmaUnavailable("not-numa")
        if receiver and rank in self.reasons:
            raise remote_wake.RdmaUnavailable(self.reasons[rank])
        if receiver:
            name = self.devices.get(rank, "mlx5_0")
        elif device is None:
            name = "mlx5_0"
        elif device in self.fail_devices:
            raise remote_wake.RdmaUnavailable(self.fail_devices[device])
        elif device in self.no_gid and address is not None:
            raise remote_wake.RdmaUnavailable("no-gid")
        else:
            name = device
        domain = SimpleNamespace(
            address=address,
            receiver=receiver,
            device=name,
            port=self.ports.get(rank, 1) if receiver else options.get("port") or 1,
            closed=False,
            options=options,
            tier=self.tiers.get(rank, 0) if receiver else 0,
            channels=0,
        )
        domain.close = lambda: setattr(domain, "closed", True)
        domain.release = lambda: domain.channels == 0 and domain.close()
        with self.lock:
            self.domains.append(domain)
        return domain

    def topology(self, *args, **options):
        """A rank's cards: every device of this fabric, as an up fabric card with an address."""
        from tensorrt_llm._torch.pyexecutor import remote_wake

        if self.no_leader_topology and getattr(_RANK, "value", None) == 0:
            raise OSError("the leader's cards cannot be read")
        names = sorted({"mlx5_0", *self.devices.values(), *self.fail_devices, *self.no_gid})
        cards = self.cards if self.cards is not None else tuple(_card(name) for name in names)
        return remote_wake.Topology(numa=0, gpu=None, cards=cards, choice=None, why="ok", line="")

    def tcp_domain(self, address, device=None, port=None):
        if address in self.tcp_refused:
            raise self.tcp_refused[address]
        domain = SimpleNamespace(
            address=address,
            card=None if device is None else (device, port),
            device="",
            tcp=True,
            rank=getattr(_RANK, "value", None),
            closed=False,
            channels=0,
        )
        domain.close = lambda: setattr(domain, "closed", True)
        domain.release = lambda: domain.channels == 0 and domain.close()
        with self.lock:
            self.tcp_domains.append(domain)
        return domain

    def channel(self, domain, *, receive, bind_device=None, pinned=False, strict=False):
        return _FakeChannel(self, domain, receive, bind_device, pinned, strict)


class _FakeChannel:
    def __init__(
        self, fabric: _FakeNiql, domain, receive: bool, bind_device=None, pinned=False, strict=False
    ) -> None:
        self.fabric = fabric
        self.domain = domain
        self.receive_end = receive
        self.bind_device = bind_device
        self.pinned = pinned
        self.strict = strict
        self.rank = getattr(_RANK, "value", None)
        self.tcp = getattr(domain, "tcp", False)
        self.box: queue.Queue = queue.Queue()
        self.held: list = []
        self.peer = None
        self.closed = False
        self.flushes = 0
        with fabric.lock:
            self.index = len(fabric.channels)
            # This rank's TCP channels so far, this one included.
            self.tcp_count = self.tcp + sum(
                channel.tcp and channel.rank == self.rank for channel in fabric.channels
            )
            fabric.channels.append(self)
            domain.channels += 1

    def blob(self) -> bytes:
        key = (self.rank, "tcp" if self.tcp else self.domain.device)
        failure = self.fabric.blob_fails.get(key)
        if failure is None and self.tcp:
            failure = self.fabric.blob_fails.get((*key, self.tcp_count))
        if failure is not None:
            raise failure
        return f"{'tc' if self.tcp else 'qp'}{self.index}".encode()

    def connect(self, peer: bytes, deadline: float) -> None:
        peer_channel = self.fabric.channels[int(peer[2:])]
        if self.tcp and getattr(_RANK, "value", None) in self.fabric.tcp_unreached:
            raise TimeoutError(errno.ETIMEDOUT, "no connection")
        if self.tcp and peer_channel.domain.rank in self.fabric.tcp_unreached:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "refused")
        if self.tcp and not self.receive_end and self._pin()[0] == -1:
            # The pinned dial failed: NIQL dials the plain listener, unless the end is strict.
            if self.strict:
                raise ConnectionRefusedError(errno.ECONNREFUSED, "pinned connect failed")
            with self.fabric.lock:
                self.fabric.plain_dials.append(self.domain.rank)
        self.peer = peer_channel

    def _pin(self) -> tuple[int, str]:
        # NIQL pins an end that asks with a device or, in a VRF, with the flag alone.
        asked = bool(self.bind_device) or self.pinned
        return self.fabric.pins.get(self.domain.rank, (1 if asked else 0, "ok" if asked else "off"))

    def _reaches(self) -> bool:
        if self.tcp:
            return True
        return self.fabric.one_fabric or self.domain.device == self.peer.domain.device

    def send(self, data: bytes) -> None:
        # A NIC that has not finished (``hold``) or a rail that does not reach holds an RDMA send;
        # a TCP send is the kernel's at once.
        if not self.tcp and (self.fabric.hold or not self._reaches()):
            self.held.append(data)
        else:
            self.peer.box.put(data)

    def flush(self, deadline: float) -> bool:
        self.flushes += 1
        if self.tcp:
            return True  # NIQL's TCP flush only finishes a torn frame; the close delivers the rest
        if self.peer is not None and self.peer.closed:
            with self.fabric.lock:
                self.fabric.peer_dead += 1
            return False
        if self.fabric.undelivered or not self._reaches():
            return False
        for data in self.held:
            self.peer.box.put(data)
        self.held.clear()
        return True

    def receive(self, deadline=None) -> bytes:
        import time

        until = time.monotonic() + (5 if deadline is None else max(deadline - time.monotonic(), 0))
        while True:
            try:
                return self.box.get(timeout=0.01)
            except queue.Empty:
                # TCP: what the peer wrote before it closed still arrives, then the end of the
                # stream (NIQL's -ECONNRESET). RDMA sees no close: the receive waits on.
                if self.tcp and self.peer is not None and self.peer.closed:
                    raise ConnectionResetError(errno.ECONNRESET, "the peer closed") from None
                if time.monotonic() >= until:
                    raise TimeoutError(errno.ETIMEDOUT, "no message") from None

    def info(self) -> dict:
        if self.tcp:
            pin, why = self._pin()
            # A receiving end's listeners: the plain one, and the pinned one where it asked for the
            # pin (NIQL's tcp_port and tcp_pin_port), at ports this fake derives from the rank.
            asked = bool(self.bind_device) or self.pinned
            listening = self.receive_end and self.domain.rank not in self.fabric.no_ports
            return {
                "tcp_port": 40000 + self.domain.rank if listening else 0,
                "tcp_pin_port": 50000 + self.domain.rank if listening and asked else 0,
                "transport": "tcp",
                "device": "",
                "park_cpu": -1,
                "irq_cpu": -1,
                "affine": False,
                "fabric_tier": 0,
                "tcp_pin": pin,
                "tcp_pin_why": why,
                "tcp_dev": self.bind_device or "",
            }
        return {
            "transport": "verbs",
            "device": self.domain.device,
            "port": self.domain.port,
            "park_cpu": 3,
            "irq_cpu": 3,
            "affine": True,
            "fabric_tier": self.domain.tier,
            "tcp_pin": 0,
            "tcp_pin_why": "off",
            "tcp_dev": "",
        }

    def close(self) -> None:
        # Closing a queue pair drops what the NIC has not finished; as Channel,
        # the domain closes with its last channel.
        self.held.clear()
        if not self.closed:
            self.closed = True
            with self.fabric.lock:
                self.domain.channels -= 1
                last = self.domain.channels == 0
                failure = self.fabric.close_fails.pop(self.rank, None)
            if last:
                self.domain.close()
            if failure is not None:
                raise failure


def _use_fake_niql(monkeypatch, fabric: _FakeNiql) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(remote_wake, "RdmaDomain", fabric.domain)
    monkeypatch.setattr(remote_wake, "TcpDomain", fabric.tcp_domain)
    monkeypatch.setattr(remote_wake, "Channel", fabric.channel)
    # The fake fabric's own cards, never this host's, which a loadable helper would otherwise
    # read from sysfs: each rank's rail is its card of the same name.
    monkeypatch.setattr(remote_wake, "topology", fabric.topology, raising=False)
    # NIQL's wake group sends on NIQL's own endpoints, which the fake fabric has none of: the
    # leader sends in a loop, as with a helper that has no group.
    monkeypatch.setattr(
        remote_wake, "group_library", Mock(side_effect=OSError("the fake fabric has no wake group"))
    )


@pytest.mark.parametrize("size", [2, 4])
def test_remote_followers_prefer_rdma(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        seen = []
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            for batch in (["first"], ["second", "third"]):
                seen.append(
                    notification.count(
                        rank,
                        [],
                        lambda count: comm.bcast(count),
                        (lambda b=batch: b) if rank == 0 else None,
                    )
                )
        return worker.remote_transport, worker.remote_info, seen

    results = _run_ranks(size, run)
    assert {transport for transport, _, _ in results} == {"rdma"}
    assert results[0][1] is None
    assert all(info["park_cpu"] == 3 for _, info, _ in results[1:])
    assert results[0][2] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for _, _, seen in results[1:])
    # Setup: offers, peer blobs, connect outcomes, hello outcomes; then the
    # counts, and the completed loop's meeting before any rank closes.
    expected = ["gather", "scatter", "allgather", "allgather", "bcast", "bcast", "ibarrier"]
    assert all(kinds == expected for kinds in world.kinds)
    assert all(channel.closed for channel in fabric.channels)
    # No rank frees the group's communicator at teardown.
    assert fabric.peer_dead == 0 and world.freed == [False] * size


def test_each_ranks_card_line_is_at_debug_and_rank_zeros_group_line_at_info(monkeypatch) -> None:
    """Every rank's card line, its descriptor, is at DEBUG; rank zero's line about its remote
    followers, the group's summary, stays at INFO."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    found = remote_wake.Topology(
        numa=0,
        gpu=None,
        cards=(_card("mlx5_0", tier=2),),
        choice=_card("mlx5_0", tier=2),
        why="ok",
        line="choice mlx5_0 (tier 2)",
    )
    monkeypatch.setattr(remote_wake, "topology", Mock(return_value=found))
    monkeypatch.setattr(
        remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    log = _log_levels(monkeypatch)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport

    assert _run_ranks(2, run) == ["rdma", "rdma"]
    host = runtime.socket.gethostname().split(".")[0]
    assert sorted(
        (name, args[0]) for name, args, _ in log.mock_calls if "RDMA cards, rank" in str(args[0])
    ) == [
        (
            "debug",
            f"MPI idle notification RDMA cards, rank {rank} on {host}: choice mlx5_0 (tier 2)",
        )
        for rank in (0, 1)
    ]
    assert [
        name
        for name, args, _ in log.mock_calls
        if str(args[0]).startswith("MPI idle notification remote followers: rdma 1")
    ] == ["info"]


@pytest.mark.parametrize("failure", ["not-fabric", "hello"])
def test_a_follower_without_rdma_reads_its_own_socket_alone(monkeypatch, failure) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql(
        reasons={2: "not-fabric"} if failure == "not-fabric" else None,
        undelivered=failure == "hello",
        hold=failure == "hello",
    )
    _use_fake_niql(monkeypatch, fabric)
    if failure == "hello":
        # Only this case waits out the hello's bound, since its RDMA hellos never come: keep the
        # bound short here alone, so that elsewhere a slow leader is not taken for a lost hello.
        monkeypatch.setattr(runtime, "_REMOTE_HELLO_S", 0.1)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    assert all(channel.closed for channel in fabric.channels)
    if failure == "not-fabric":
        # Follower 1 keeps RDMA; only follower 2, with no fabric card, reads its socket.
        assert [transport for transport, _ in results] == ["rdma+tcp", "rdma", "tcp"]
        assert _followers_line(info) == (
            "MPI idle notification remote followers: rdma 1 (the leader sends from mlx5_0 (1)), "
            "tcp 1; rank 1: rdma on mlx5_0; rank 2: tcp (rdma: not-fabric: no fabric evidence "
            "found)"
        )
    else:
        # Neither hello arrives, so neither follower keeps RDMA.
        assert [transport for transport, _ in results] == ["tcp"] * 3
        assert _followers_line(info) == (
            "MPI idle notification remote followers: tcp 2; "
            "rank 1: tcp (rdma: hello not delivered); rank 2: tcp (rdma: hello not delivered)"
        )


def test_a_group_without_a_transport_for_a_follower_keeps_the_existing_wait(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    # Follower 1 has RDMA but no socket address; follower 2 has neither, so
    # ZeroMqQueue cannot carry the group either.
    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        runtime.remote_wake, "TcpDomain", Mock(side_effect=AssertionError("a TCP channel used"))
    )
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    note = "peer-reachable local interface unavailable (no route)"

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            address_note=note if rank else None,
            addressless=(1, 2),
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = (
                executor.request_broadcaster.idle_notification,
                executor._idle_notification_runtime,
                worker.remote_transport,
            )
        return seen

    assert _run_ranks(3, run) == [(None, None, None)] * 3
    assert all(channel.closed for channel in fabric.channels)
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(rdma: not-fabric: no fabric evidence found; "
            f"tcp: {note}), and follower 1 has no socket address for ZeroMqQueue; "
            "keeping existing wait"
        ]
        * 3
    )


@pytest.mark.parametrize("completed", [True, False])
def test_last_rdma_notice_is_flushed_before_its_queue_pair_closes(monkeypatch, completed) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    # The NIC finishes a send only when the leader flushes, and closing the
    # queue pair drops what it has not finished.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
        executor._event_loop_completed = completed

    delivered = []
    while not follower.box.empty():
        delivered.append(follower.box.get())
    remote_wake.open_hello(key, delivered.pop(0))
    # Only a failed loop may drop the last notice; a completed one delivers it.
    assert [remote_wake.open_notice(key, data, 0) for data in delivered] == (
        [(0, True, 1)] if completed else []
    )
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == (2 if completed else 1)
    assert comm.Ibarrier.call_count == int(completed)
    comm.Free.assert_not_called()


@pytest.mark.parametrize("size", [2, 4])
def test_a_completed_rdma_group_closes_only_after_the_leaders_flush(monkeypatch, size) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # A follower that closes its queue pair while the leader's last flush is
    # under way fails that flush. Here the leader's flush waits until each
    # follower has either closed or reached the ranks' meeting.
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size
    ended = threading.Event()
    flush = _FakeChannel.flush

    def flush_when_followers_leave(self, deadline):
        if ended.is_set():
            followers = [channel.peer for channel in fabric.channels if not channel.domain.receiver]
            until = time.monotonic() + 10
            while not (
                all(follower.closed for follower in followers)
                or (world.arrived and world.arrived[0] == size - 1)
            ):
                assert time.monotonic() < until
                time.sleep(0.001)
        return flush(self, deadline)

    monkeypatch.setattr(_FakeChannel, "flush", flush_when_followers_leave)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma",)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["shutdown"]) if rank == 0 else None,
            )
            if rank == 0:
                ended.set()
        return result

    assert _run_ranks(size, run) == [(["shutdown"], 1)] + [([], 1)] * (size - 1)
    assert fabric.peer_dead == 0
    assert all(channel.closed for channel in fabric.channels)
    # No rank frees the group's communicator at teardown.
    assert world.freed == [False] * size


def test_ranks_stop_waiting_for_a_rank_whose_loop_failed(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.2)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    # Rank 2 closes its queue pair only once the leader's last flush of its link has returned. A
    # flush that meets a closed peer fails even for a delivered notice, as NIQL's flush marker
    # does, and the leader then rightly fails its loop: that is another test's case.
    leader_done, flushed = threading.Event(), threading.Event()
    flush, close = _FakeChannel.flush, _FakeChannel.close

    def flush_then_release_rank_2(self, deadline):
        confirmed = flush(self, deadline)
        if leader_done.is_set() and self.peer is not None and self.peer.rank == 2:
            flushed.set()
        return confirmed

    def close_after_the_leaders_flush(self):
        if self.rank == 2:
            assert flushed.wait(10), "the leader's last flush of rank 2's link never returned"
        close(self)

    monkeypatch.setattr(_FakeChannel, "flush", flush_then_release_rank_2)
    monkeypatch.setattr(_FakeChannel, "close", close_after_the_leaders_flush)
    # Each meeting's time left at its start, by rank.
    meet, left = runtime._meet, {}

    def timed_meet(comm, until):
        left[_RANK.value] = until - time.monotonic()
        return meet(comm, until)

    monkeypatch.setattr(runtime, "_meet", timed_meet)

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "192.0.2.1" if rank else None, tiers, None, remote=("rdma",)
        )
        # Follower 2's loop fails after the last notice; the others complete.
        executor = _remote_executor(rank, completed=rank != 2)
        with worker.worker(executor):
            executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["shutdown"]) if rank == 0 else None,
            )
            if rank == 0:
                leader_done.set()
            ended = time.monotonic()
        return time.monotonic() - ended

    waits = _run_ranks(3, run)
    # The failed rank closes without the meeting: its last collective is the notice's bcast.
    # The others close once the bound passes and log it; no rank frees the communicator.
    assert [kinds[-1] for kinds in world.kinds] == ["ibarrier", "ibarrier", "bcast"]
    assert world.freed == [False, False, False]
    assert all(channel.closed for channel in fabric.channels)
    assert fabric.peer_dead == 0
    assert waits[0] >= 0.2 and waits[1] >= 0.2
    # Only the two ranks that meet call the meeting, each with no more than the bound left.
    assert sorted(left) == [0, 1] and all(bound <= 0.2 for bound in left.values())
    assert len(runtime._UNMET_MEETINGS) == 2
    assert [call.args[0] for call in warning.call_args_list] == [
        "MPI idle notification: not every rank reached teardown within 0.2 s; "
        "closing without waiting further"
    ] * 2


def test_a_meeting_returns_at_the_first_reading_at_or_past_its_deadline(monkeypatch) -> None:
    """_meet tests its barrier between sleeps and, on a test clock, returns the barrier's request at
    the first reading at or past its deadline: no sleep after it. A meeting that waited past its
    deadline, or doubled it, would read the clock later."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    now, sleeps = [100.0], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
    monkeypatch.setattr(runtime, "_REMOTE_MEET_POLL_S", 0.25)  # exact in binary: no rounding
    request = Mock()
    request.Test.return_value = False
    comm = Mock()
    comm.Ibarrier.return_value = request
    assert runtime._meet(comm, 101.25) is request
    assert now[0] == 101.25 and sleeps == [0.25] * 5 and request.Test.call_count == 6


@pytest.mark.parametrize("confirmed, met", [(False, False), (False, True), (True, False)])
def test_a_leader_that_cannot_confirm_its_last_notices_fails_only_if_a_rank_is_missing(
    monkeypatch, confirmed, met
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    # The NIC finishes a send only when the leader flushes. At shutdown the
    # leader's last flush is confirmed or not, and the ranks' meeting completes
    # or a rank never arrives.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=met))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    def serve() -> None:
        with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
            fabric.undelivered = not confirmed
            executor._event_loop_completed = True

    if confirmed or met:
        serve()
    else:
        # Follower 1 may still be waiting for the shutdown notice.
        with pytest.raises(runtime.IdleNotificationUndelivered, match=r"followers \[1\]"):
            serve()
    assert fabric.channels[1].closed
    # No teardown frees the group's communicator, met or not.
    comm.Free.assert_not_called()
    assert len(runtime._UNMET_MEETINGS) == int(not met)
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == (
        []
        if met
        else [
            "MPI idle notification: not every rank reached teardown within 0.05 s; "
            "closing without waiting further"
        ]
    )


@pytest.mark.parametrize("notice", ["noticed", "fenced", "no_notice"])
def test_an_rdma_follower_that_closed_first_ends_the_world_only_after_an_unfenced_notice(
    monkeypatch, notice
) -> None:
    """A follower whose teardown meeting timed out closes its queue pair before the leader's last
    flush, and the leader's meeting misses it too. NIQL's flush puts a marker behind the last send,
    which fails once the peer has closed, so it cannot confirm even a delivered notice. That ends
    the world only where the follower may still wait for a notice: one went out after the last idle
    vote ("noticed": the one that carries the shutdown request). After a notice that a later vote
    fenced ("fenced": the follower took it before it entered the vote, and the shutdown request came
    in an ordinary count), or with no notice at all, the leader makes no flush and logs the missed
    meeting. Fail-before: the leader flushed every link, so in all three cases the failed flush and
    the missed meeting ended the world."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()
    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=False))),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2
    notifier = IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",))

    def serve() -> None:
        with notifier.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            if notice == "noticed":
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
            elif notice == "fenced":
                notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
                # The follower took that notice, then entered the next vote, which a busy rank
                # ended; the shutdown request comes in an ordinary count.
                notifier.vote_completed()
                taken = notification.count(
                    0,
                    ["shutdown"],
                    Mock(side_effect=[1]),
                    lambda: pytest.fail("an ordinary count's leader waited for a request"),
                )
                assert taken == (["shutdown"], 1)
            # The follower's meeting timed out first, and it closed its queue pair.
            follower.close()
            executor._event_loop_completed = True

    if notice == "noticed":
        with pytest.raises(runtime.IdleNotificationUndelivered, match=r"followers \[1\]"):
            serve()
    else:
        serve()
    # The hello's flush at setup; after an unfenced notice also the last flush and the look after
    # the meeting, both against the closed peer.
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == (3 if notice == "noticed" else 1)
    assert fabric.peer_dead == (2 if notice == "noticed" else 0)
    comm.Free.assert_not_called()
    assert len(runtime._UNMET_MEETINGS) == 1
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == [
        "MPI idle notification: not every rank reached teardown within 0.05 s; "
        "closing without waiting further"
    ]


def test_a_last_notice_that_lands_during_the_meeting_does_not_fail_the_leader(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    # The leader's last flush times out, the NIC finishes that send while the
    # ranks meet, and a rank still misses the meeting. The notice arrived, so
    # the leader warns and closes without failing.
    fabric = _FakeNiql(hold=True)
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(runtime, "_REMOTE_MEET_S", 0.05)
    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
    key = remote_wake.new_key()

    def lands() -> bool:
        fabric.undelivered = False  # the send completes; the missing rank stays missing
        return False

    comm = SimpleNamespace(
        gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
        scatter=Mock(return_value=None),
        allgather=Mock(return_value=[(None, {}), (None, {})]),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=lands)),
        Free=Mock(),
    )
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.REMOTE] * 2

    with IdleNotificationRuntime(comm, None, tiers, None, remote=("rdma",)).worker(executor):
        notification = executor.request_broadcaster.idle_notification
        notification.count(0, [], Mock(side_effect=[-1]), lambda: ["shutdown"])
        fabric.undelivered = True
        executor._event_loop_completed = True

    # The hello's flush at setup, the last flush, and the look after the meeting.
    leader = fabric.channels[1]
    assert leader.closed and leader.flushes == 3
    delivered = []
    while not follower.box.empty():
        delivered.append(follower.box.get())
    remote_wake.open_hello(key, delivered.pop(0))
    assert [remote_wake.open_notice(key, data, 0) for data in delivered] == [(0, True, 1)]
    assert comm.Free.call_count == 0 and len(runtime._UNMET_MEETINGS) == 1
    assert [call.args[0] for call in warning.call_args_list if "teardown" in call.args[0]] == [
        "MPI idle notification: not every rank reached teardown within 0.05 s; "
        "closing without waiting further"
    ]


@pytest.mark.parametrize("case", ["unconfirmed", "unsent", "teardown", "crash"])
def test_the_executor_contains_the_job_only_for_undelivered_notices(monkeypatch, case) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    # unconfirmed: idle notification's teardown raises after the loop completed,
    # for unconfirmed last notices. unsent: the loop raises before it completes,
    # for a notice it could not send. teardown: another teardown error after the
    # loop completed, which the wrapper logs without escalating. crash: the loop
    # raises before it completes.
    error = {
        "unconfirmed": runtime.IdleNotificationUndelivered("not confirmed"),
        "unsent": runtime.IdleNotificationUndelivered("not sent"),
        "teardown": OSError(errno.EIO, "close failed"),
        "crash": ValueError("the loop failed"),
    }[case]
    events = []
    gates = []

    class Notification:
        @contextmanager
        def worker(self, executor):
            yield
            raise error

    def watchdog(world_size, *, error_delivered):
        events.append("watchdog")
        gates.append(error_delivered)

    def kill(world_size, deadline=None, *, error_delivered):
        events.append("kill")
        gates.append(error_delivered)

    monkeypatch.setattr(pe, "host_profiler_context", lambda enable: nullcontext())
    monkeypatch.setattr(pe, "customized_gc_thresholds", lambda threshold: nullcontext())
    monkeypatch.setattr(
        pe,
        "start_rank_crash_kill_watchdog",
        watchdog,
    )
    monkeypatch.setattr(
        pe,
        "hard_kill_on_rank_crash",
        kill,
    )
    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.dist = SimpleNamespace(world_size=2)
    executor.garbage_collection_gen0_threshold = None
    executor.is_warmup = False
    executor.enable_batch_waiting = False
    executor._event_loop_error_delivered = threading.Event()
    executor._idle_notification_runtime = Notification()
    executor._release_memory_monitor = lambda: events.append("release")

    def cleanup() -> None:
        # A client takes the stashed error while cleanup wakes it (the
        # worker's broadcast, or a waiter on one request), marking it delivered.
        events.append("cleanup")
        executor._event_loop_error_delivered.set()

    def event_loop() -> None:
        if case in ("unsent", "crash"):
            raise error
        executor._event_loop_completed = True

    executor._executor_loop_cleanup = cleanup
    executor.event_loop = event_loop
    with pytest.raises(type(error)):
        executor._event_loop_wrapper()
    assert executor._event_loop_error is error
    if case == "teardown":
        assert events == ["cleanup", "release"] and gates == []
    else:
        assert events == ["watchdog", "cleanup", "kill"]
        # A crash's kill paths stand down once the error is delivered. For an
        # undelivered notice they get no gate: the parked follower never sees
        # that error.
        gate = None if case in ("unconfirmed", "unsent") else executor._event_loop_error_delivered
        assert gates == [gate, gate]


@pytest.mark.parametrize("path", ["fanout", "channel", "node", "queue", "queue-close"])
def test_a_notice_the_leader_cannot_send_fails_its_loop_as_undelivered(monkeypatch, path) -> None:
    """A remote follower parks until the leader's notice reaches it: its receive has no bound, and
    its hang detector is paused. When the leader's send of that notice fails (the wake group's
    send, a channel's send or a ZeroMqQueue's put), the error that ends the leader's loop never
    reaches the follower, so the leader raises IdleNotificationUndelivered from it, which keeps
    the executor's rank-crash kill armed once a client has the error. Fail-before: the send's own
    error ended the loop, and the kill stood down once a client had it. A same-node wake that
    fails after the channel took the notice ("node") counts as a failed send. Fail-before
    ("node"): the wake's own error ended the loop. Teardown logs a close that fails after the put
    ("queue-close") and still closes the other queue. Fail-before ("queue-close"): the close's
    error replaced the loop's."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    error = {
        "fanout": OSError(errno.EIO, "the wake group's send failed"),
        "channel": OSError(errno.ECONNRESET, "the peer reset the connection"),
        "node": OSError(errno.EFAULT, "the same-node wake failed"),
        "queue": zmq.ZMQError(errno.ENOTSOCK),
        "queue-close": zmq.ZMQError(errno.ENOTSOCK),
    }[path]
    # Rank 0's node wake group, whose wake fails ("node").
    group = SimpleNamespace(publish=Mock(side_effect=error), close=Mock())
    # "queue-close": the first queue's close fails after its put; the second queue closes.
    closing = zmq.ZMQError(errno.ENOTSOCK)
    failed_close, other_close, warning = Mock(side_effect=closing), Mock(), Mock()
    monkeypatch.setattr(logger, "warning", warning)
    if path in ("queue", "queue-close"):
        _, _, queues, comm, executor = _held_notice_group(monkeypatch, met=False)
        if path == "queue-close":  # a second follower's queue
            comm.gather.return_value.append(("tcp://192.0.2.3:1234", b"key"))
        worker = IdleNotificationRuntime(comm, None).worker(executor)

        def fail_the_send() -> None:
            queues[0].put = Mock(side_effect=error)
            if path == "queue-close":
                queues[0].close, queues[1].close = failed_close, other_close

    else:
        fabric = _FakeNiql()
        _use_fake_niql(monkeypatch, fabric)
        if path == "fanout":

            class FailingGroup:
                def __init__(self, library, followers, word) -> None:
                    pass

                def prepare(self, records) -> None:
                    pass

                def send(self, record, value=0) -> None:
                    raise error

                def close(self) -> None:
                    pass

            monkeypatch.setattr(remote_wake, "NoticeFanout", FailingGroup)
            monkeypatch.setattr(remote_wake, "group_library", lambda: SimpleNamespace())
        follower = fabric.channel(fabric.domain(None, receiver=True), receive=True)
        key = remote_wake.new_key()
        comm = SimpleNamespace(
            gather=Mock(return_value=[None, (follower.blob(), key, "mlx5_0", 1, "ib", "", 1)]),
            scatter=Mock(return_value=None),
            allgather=Mock(return_value=[(None, {}), (None, {})]),
            Ibarrier=Mock(),
            Free=Mock(),
        )
        executor = _remote_executor(0, completed=False)
        tiers = [runtime.WakeTier.REMOTE] * 2
        worker = IdleNotificationRuntime(
            comm, None, tiers, group if path == "node" else None, remote=("rdma",)
        ).worker(executor)

        def fail_the_send() -> None:
            if path == "channel":  # the leader's channel to the follower, with no wake group
                fabric.channels[1].send = Mock(side_effect=error)

    match = (
        "could not wake the same-node followers after a notice went to remote followers"
        if path == "node"
        else "could not send a notice to remote followers"
    )
    with pytest.raises(runtime.IdleNotificationUndelivered, match=match) as raised:
        with worker:
            fail_the_send()
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert raised.value.__cause__ is error
    if path == "node":  # teardown still closes the group
        group.close.assert_called_once_with()
    if path == "queue-close":
        failed_close.assert_called_once_with()
        other_close.assert_called_once_with()
        assert [call.args[0] for call in warning.call_args_list] == [
            f"MPI idle notification: a teardown close failed ({closing}); "
            "keeping the undelivered notice's error"
        ]
    # The loop failed: its ranks do not meet, and no teardown frees the communicator.
    comm.Ibarrier.assert_not_called()
    comm.Free.assert_not_called()


def test_a_failed_same_node_wake_without_remote_followers_keeps_its_error(monkeypatch) -> None:
    """With same-node followers alone, a failed wake ends the loop with its own error. No notice
    went to a remote follower, and the group's close at teardown wakes the same-node ones."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    error = OSError(errno.EFAULT, "the same-node wake failed")
    group = SimpleNamespace(publish=Mock(side_effect=error), close=Mock())
    comm = SimpleNamespace(gather=Mock(return_value=[None, None]), Ibarrier=Mock(), Free=Mock())
    executor = _remote_executor(0, completed=False)
    tiers = [runtime.WakeTier.NODE] * 2
    worker = IdleNotificationRuntime(comm, None, tiers, group).worker(executor)
    with pytest.raises(OSError) as raised:
        with worker:
            notification = executor.request_broadcaster.idle_notification
            notification.count(0, [], Mock(side_effect=[-1]), lambda: ["request"])
    assert raised.value is error
    group.close.assert_called_once_with()


@pytest.mark.parametrize(
    "failing", ["checkpoint", "thread", None], ids=["checkpoint", "thread", "started"]
)
def test_a_start_that_fails_after_setup_releases_the_prepared_runtime(monkeypatch, failing) -> None:
    """Setup leaves the runtime holding this rank's node wake group, which only the worker's
    teardown closes. A start that fails after setup, from its first step (the checkpoint's start)
    to the worker thread's own start, closes the group with no collective and drops the runtime
    before the error goes on; a worker thread that started owns both. The communicator is never
    freed: MPI defines its free as a collective. Fail-before: the failed start left the group open
    and the runtime on the executor."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    operations = []
    tiers = [runtime.WakeTier.REMOTE, runtime.WakeTier.NODE]
    # A communicator without collectives: any collective would fail the test.
    comm = SimpleNamespace(Free=Mock())
    prepared = IdleNotificationRuntime(comm, None, tiers, _FakeNodeGroup(operations))
    monkeypatch.setattr(pe, "prepare_idle_notification", lambda executor: prepared)
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
    started = []

    class Thread:
        def __init__(self, target, daemon):
            self.target = target

        def start(self) -> None:
            if failing == "thread":
                raise RuntimeError("can't start new thread")
            started.append(self.target)

    monkeypatch.setattr(pe, "threading", SimpleNamespace(Thread=Thread))

    def checkpoint_start() -> None:
        if failing == "checkpoint":
            raise RuntimeError("checkpoint failed")

    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.worker_lock = threading.Lock()
    executor.worker_started = False
    executor.checkpoint = SimpleNamespace(start=checkpoint_start)
    executor.dist = SimpleNamespace(rank=1, world_size=2, pp_size=1)
    executor._disable_mpi = False
    executor.llm_args = SimpleNamespace(sleep_config=None)
    executor._start_rank_reporter = Mock()
    executor._event_loop_wrapper = Mock()
    executor.sampler = object()
    executor._idle_notification_runtime = None
    if failing is None:
        executor.start_worker()
        assert started == [executor._event_loop_wrapper] and executor.worker_started
        assert executor._idle_notification_runtime is prepared
        assert operations == []
        comm.Free.assert_not_called()
        return
    error = {"checkpoint": "checkpoint failed", "thread": "can't start new thread"}[failing]
    with pytest.raises(RuntimeError, match=error):
        executor.start_worker()
    assert started == [] and not executor.worker_started
    assert executor._idle_notification_runtime is None
    assert operations == ["close"] and prepared._node_group is None
    comm.Free.assert_not_called()


def test_the_worker_thread_enters_the_runtime_before_anything_that_can_raise(monkeypatch) -> None:
    """Once start_worker's thread runs, its loop wrapper enters the runtime's worker before the
    Dynamo recompile limit it applies on that thread, so a raise there still runs the worker's
    teardown, which closes the node wake group. Fail-before: the limit came first, and its raise
    left the runtime and its group unreleased."""
    from tensorrt_llm._torch.pyexecutor import py_executor as pe

    events = []

    class Notification:
        @contextmanager
        def worker(self, executor):
            events.append("enter")
            try:
                yield
            finally:
                events.append("teardown")

    def limit() -> None:
        events.append("limit")
        raise RuntimeError("the limit failed")

    monkeypatch.setattr(pe, "host_profiler_context", lambda enable: nullcontext())
    monkeypatch.setattr(pe, "customized_gc_thresholds", lambda threshold: nullcontext())
    monkeypatch.setattr(
        pe, "start_rank_crash_kill_watchdog", lambda world_size, *, error_delivered: None
    )
    monkeypatch.setattr(
        pe, "hard_kill_on_rank_crash", lambda world_size, deadline=None, *, error_delivered: None
    )
    executor = pe.PyExecutor.__new__(pe.PyExecutor)
    executor.dist = SimpleNamespace(world_size=2)
    executor.garbage_collection_gen0_threshold = None
    executor.is_warmup = False
    executor.enable_batch_waiting = False
    executor._event_loop_error_delivered = threading.Event()
    executor._idle_notification_runtime = Notification()
    executor._release_memory_monitor = lambda: None
    executor._executor_loop_cleanup = lambda: events.append("cleanup")
    executor._apply_dynamo_recompile_limit = limit
    executor.event_loop = lambda: events.append("loop")
    with pytest.raises(RuntimeError, match="the limit failed"):
        executor._event_loop_wrapper()
    assert events == ["enter", "limit", "teardown", "cleanup"]


def _run_rdma_world(monkeypatch, fabric: _FakeNiql, size: int):
    """Run one idle notice through ``size`` ranks on ``fabric``; return each rank's
    transport, remote info and count, and rank zero's last log line. Every follower that is
    sent a hello gets it, so the hellos keep the runtime's bound."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    _use_fake_niql(monkeypatch, fabric)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(comm, "127.0.0.1", tiers, None, remote=("rdma", "tcp"))
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, worker.remote_info, result

    results = _run_ranks(size, run)
    assert [result for _, _, result in results] == [(["request"], 1)] + [([], 1)] * (size - 1)
    assert all(channel.closed for channel in fabric.channels)
    return results, _followers_line(info)


def test_rdma_leader_sends_to_each_follower_from_its_rail(monkeypatch) -> None:
    # Followers 1 and 3 receive on mlx5_0 and follower 2 on mlx5_11, as on the
    # two sockets of a multi-rail host; only a device of the same name reaches
    # each. The leader's mlx5_11 has no GID for its address (a RoCE port), so
    # it opens that device without one.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11", 3: "mlx5_0"}, no_gid=("mlx5_11",))
    results, message = _run_rdma_world(monkeypatch, fabric, 4)
    assert [transport for transport, _, _ in results] == ["rdma"] * 4
    assert [info["device"] for _, info, _ in results[1:]] == ["mlx5_0", "mlx5_11", "mlx5_0"]
    # One sending domain per device, opened once each.
    assert [(d.device, d.address) for d in fabric.domains if not d.receiver] == [
        ("mlx5_0", "127.0.0.1"),
        ("mlx5_11", None),
    ]
    assert message == (
        "MPI idle notification remote followers: rdma 3 (the leader sends from mlx5_0 (2), "
        "mlx5_11 (1)); rank 1: rdma on mlx5_0; rank 2: rdma on mlx5_11; rank 3: rdma on mlx5_0"
    )


@pytest.mark.parametrize(
    "first_port, second_port",
    [
        ({"fabric": False, "tier": 0, "why": "lnet"}, {}),
        (
            {
                "fabric": False,
                "tier": 0,
                "link": "roce",
                "vrf": "vrf_s",
                "why": "storage",
                "address": "10.1.0.5",
            },
            {},
        ),
        ({"link": "roce", "vrf": "vrf_r1"}, {"link": "roce", "vrf": "vrf_r2"}),
        ({}, {}),
    ],
    ids=["same_link_layer", "other_link_layer", "other_vrf", "two_fabric_ports"],
)
def test_rdma_ends_open_the_port_their_card_names(monkeypatch, first_port, second_port) -> None:
    # mlx5_0's first port serves LNet or a file system's server, and its second is the fabric
    # card; or both are fabric cards on two rails, each in its own VRF, or both InfiniBand ports
    # with no VRF. The follower receives on port 2 (NIQL's fabric pick), and its offer describes
    # that port's card, not the first one of its device's name, and names the port. The leader
    # checks port 2, the port of that name in the follower's VRF and of its port, and opens port
    # 2: by device name alone, NIQL would open the first active port, the excluded one or the one
    # on the other rail. Fail-before ("other_vrf"): the leader took the first port of the name,
    # in the other VRF; ("two_fabric_ports"): with no VRF to tell the ports apart, it took port 1.
    cards = (
        _card("mlx5_0", port=1, **first_port),
        _card("mlx5_0", port=2, **second_port),
    )
    fabric = _FakeNiql(devices={1: "mlx5_0"}, ports={1: 2}, cards=cards)
    results, _ = _run_rdma_world(monkeypatch, fabric, 2)
    assert [transport for transport, _, _ in results] == ["rdma"] * 2
    assert results[1][1]["port"] == 2
    assert [(d.device, d.options.get("port")) for d in fabric.domains if not d.receiver] == [
        ("mlx5_0", 2)
    ]


def test_rdma_domain_opens_the_port_it_names(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened = []
    results = iter([0, 0, -errno.ENOTSUP, 0])

    def domain_open(options, handle):
        opened.append((options._obj.device, options._obj.port))
        return next(results)

    helper = SimpleNamespace(
        domain_open=domain_open,
        domain_info=lambda handle, info: 0,
        reason_name=lambda reason: b"ok",
        domain_close=lambda handle: None,
    )
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0", port=2)
    # No port: NIQL's 0, the device's first active port.
    remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0")
    # The open that only reads why VERBS is unavailable names the same port.
    with pytest.raises(remote_wake.RdmaUnavailable):
        remote_wake.RdmaDomain(None, receiver=False, device="mlx5_0", port=2)
    assert opened == [(b"mlx5_0", 2), (b"mlx5_0", 0), (b"mlx5_0", 2), (b"mlx5_0", 2)]
    # A port means nothing without its device, and ports count from 1: refused before NIQL.
    for options in ({"port": 2}, {"device": "mlx5_0", "port": 0}):
        with pytest.raises(ValueError, match="needs its device and a number from 1"):
            remote_wake.RdmaDomain(None, receiver=False, **options)
    assert len(opened) == 4


@pytest.mark.parametrize(
    "probe, reason",
    [(b"not-numa", "not-numa"), (b"ok", "unavailable"), (None, "unavailable")],
    ids=["named", "not_again", "probe_failed"],
)
def test_rdma_domain_says_why_its_verbs_open_failed(monkeypatch, probe, reason) -> None:
    """A VERBS-only open that NIQL refuses for want of a transport (ENOTSUP) is opened once more,
    with TCP allowed, only to read NIQL's reason for VERBS, and that domain is closed. The reason
    is NIQL's; where the reopen finds VERBS ok (the first open's failure did not recur), or the
    reopen fails, NIQL names none: "unavailable". Fail-before ("not_again"): the reason read
    "ok"."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened, closed = [], []

    def domain_open(options, handle):
        opened.append(options._obj.transports)
        if len(opened) == 1:
            return -errno.ENOTSUP
        if probe is None:
            return -errno.ENOMEM
        handle._obj.value = 0x5EED
        return 0

    helper = SimpleNamespace(
        domain_open=domain_open,
        domain_info=lambda handle, info: 0,
        reason_name=lambda code: probe,
        domain_close=lambda handle: closed.append(handle.value),
    )
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain("10.0.0.5", receiver=True, device="mlx5_0")
    assert raised.value.reason == reason
    assert opened == [remote_wake._VERBS, remote_wake._VERBS | remote_wake._TCP]
    assert closed == ([] if probe is None else [0x5EED])


def test_rdma_leader_that_cannot_read_its_cards_sends_from_none(monkeypatch) -> None:
    # The leader cannot read its cards, so it cannot tell a fabric card from a storage or
    # front-end card of the same name. It opens none for RDMA, not even mlx5_0, which
    # follower 1 receives on and NIQL would open by name: each follower reads its own socket.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"}, no_leader_topology=True)
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [domain for domain in fabric.domains if not domain.receiver] == []
    assert [transport for transport, _, _ in results] == ["tcp"] * 3
    assert message == (
        "MPI idle notification remote followers: tcp 2; "
        "rank 1: tcp (rdma: the leader cannot read its cards); "
        "rank 2: tcp (rdma: the leader cannot read its cards)"
    )
    assert all(domain.closed for domain in fabric.domains)


def test_rdma_leader_failure_on_one_card_moves_only_its_followers(monkeypatch) -> None:
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"}, fail_devices={"mlx5_11": "memlock"})
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert message.endswith("; rank 2: tcp (rdma: the leader's mlx5_11 port 1: memlock)")
    # Follower 2's receiving domain closed with its failed path; the rest at the end.
    assert len(fabric.domains) == 3 and all(domain.closed for domain in fabric.domains)


@pytest.mark.parametrize("end", [2, 0], ids=["follower", "leader"])
def test_a_failed_rdma_blob_read_moves_only_its_follower_to_tcp(monkeypatch, end) -> None:
    """A channel's blob read can fail after the channel opened. The rank that read it reports the
    failure in the setup's vote, as for a channel that failed to open: follower 2 its own read, or
    the leader its read of the blob it sends follower 2 from mlx5_11. Every rank takes the same
    outcome: follower 2 moves to TCP, follower 1 keeps RDMA, and every channel closes.
    Fail-before: the read's OSError left that rank's setup while the other ranks waited in its
    next collective."""
    fabric = _FakeNiql(
        devices={1: "mlx5_0", 2: "mlx5_11"},
        blob_fails={(end, "mlx5_11"): OSError(errno.EIO, "the local info failed")},
    )
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    why = "blob: EIO" if end else "the leader's blob on mlx5_11 port 1: EIO"
    assert message.endswith(f"; rank 2: tcp (rdma: {why})")


def test_a_failed_tcp_blob_read_on_the_leader_fails_only_that_pair(monkeypatch) -> None:
    """The TCP leader's blob read can fail after its channel opened. As the follower's own read
    does, it goes into the setup's vote, for that follower only: every rank makes the same
    collectives and agrees that follower 2's pair failed, whose channels close at both ends, while
    follower 1's pair connects and stays open. Fail-before: the leader's OSError left its setup
    while the followers waited in the scatter."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    # The leader's second TCP channel: follower 2's, since it dials in rank order.
    fabric = _FakeNiql(blob_fails={(0, "tcp", 2): OSError(errno.EIO, "the local info failed")})
    _use_fake_niql(monkeypatch, fabric)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        _, failed, connected, _ = worker._setup_tcp(rank, [1, 2])
        return failed, connected

    assert _run_ranks(3, run) == [({2: "the leader's blob: EIO"}, {1})] * 3
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    # Each end's channel, the leader's in the order it dials: follower 1's pair is open.
    ends = {(channel.rank, channel.tcp_count): channel.closed for channel in fabric.channels}
    assert ends == {(0, 1): False, (0, 2): True, (1, 1): False, (2, 1): True}


def _tcp_setup_on_the_loopback(monkeypatch, failure=None, target=None):
    """Every rank's ``_setup_tcp`` on NIQL's real TCP over the loopback: a leader and three
    followers, the setup's bound 3 s and each dial's 0.4 s. With ``failure``, the leader's dial to
    follower ``target`` (its ``target``-th, in rank order) never reaches it: ``"refused"`` fails
    at once, ``"unreachable"`` runs into the dial's bound. Returns each rank's ``(failed,
    connected)``, every channel connect as ``(rank, start, end, budget)`` (the leader's dials and
    the followers' takes), and each rank's collectives. The tests check timing by those budgets,
    not by each rank's wall time, which also counts the hello and the final allgather. A stuck
    rank fails the others at the world's barrier, which waits at most 30 s."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    monkeypatch.setattr(runtime, "_REMOTE_SETUP_S", 3.0)
    monkeypatch.setattr(runtime, "_REMOTE_DIAL_S", 0.4)
    connect, lock, calls = remote_wake.Channel.connect, threading.Lock(), []

    def traced(channel, peer, deadline):
        rank, start = _RANK.value, time.monotonic()
        with lock:  # the leader dials one follower at a time: this is its n-th dial
            dial = 1 + sum(1 for call in calls if call[0] == 0) if rank == 0 else None
        try:
            if dial == target and failure == "refused":
                raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
            if dial == target and failure == "unreachable":
                time.sleep(max(deadline - time.monotonic(), 0))
                raise TimeoutError(errno.ETIMEDOUT, "Connection timed out")
            return connect(channel, peer, deadline)
        finally:
            with lock:
                calls.append((rank, start, time.monotonic(), deadline - start))

    monkeypatch.setattr(remote_wake.Channel, "connect", traced)
    world = _ThreadWorld(4)
    tiers = [runtime.WakeTier.REMOTE] * 4

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        state, failed, connected, _ = worker._setup_tcp(rank, [1, 2, 3])
        # The links this rank kept: the leader's (follower, channel, key) each, a follower's
        # (channel, key).
        if rank == 0:
            channels = [channel for _, channel, _ in state or []]
        else:
            channels = [state[0]] if state else []
        for channel in channels:
            channel.close()
        return failed, connected

    return _run_ranks(4, run), calls, world.kinds


@pytest.mark.parametrize("target", [1, 2, 3])
@pytest.mark.parametrize("failure", ["refused", "unreachable"])
def test_a_failed_tcp_dial_ends_every_ranks_setup_within_that_dials_time(
    monkeypatch, failure, target
) -> None:
    """The leader's dial to one of three followers is refused, or runs into its 0.4 s bound,
    wherever it falls in the leader's rank order. The setup's outcome allgather tells every rank,
    so each ends its setup with the one outcome: that follower failed, the others connected. The
    follower the leader did not reach never takes a connection, and each of the others takes its
    connection with at most a dial's bound as its budget, so no rank waits for the setup's bound.
    Fail-before: that follower waited for its connection until the setup's 3 s bound, and every
    rank with it in the allgather."""
    results, calls, kinds = _tcp_setup_on_the_loopback(monkeypatch, failure, target)
    reason = {"refused": "connect: ECONNREFUSED", "unreachable": "connect: ETIMEDOUT"}[failure]
    assert results == [({target: reason}, {1, 2, 3} - {target})] * 4
    # The contract, from the recorded budgets: the leader dials with at most a dial's bound, and
    # no follower waits longer than a dial.
    assert all(0 < budget <= 0.4 for rank, _, _, budget in calls if rank == 0), calls
    assert all(budget <= 0.4 for rank, _, _, budget in calls if rank != 0), calls
    assert not [call for call in calls if call[0] == target]
    assert kinds[1] == kinds[2] == kinds[3] == kinds[0]


def test_every_tcp_follower_takes_its_connection_after_the_leaders_last_dial(monkeypatch) -> None:
    """With every dial answered the setup is as before: each follower connected, the leader's
    three dials each with at most the dial's bound (0.4 s here) as its budget, and the same
    collectives on every rank. Each follower takes its connection after the leader's last dial,
    from its listener, where NIQL's dial left it with its admission token, with at most a dial's
    bound as its budget too, so no follower waits on a dial in flight. Fail-before: each follower
    waited for its connection while the leader dialed, with the setup's whole bound."""
    results, calls, kinds = _tcp_setup_on_the_loopback(monkeypatch)
    assert results == [({}, {1, 2, 3})] * 4
    dials = [call for call in calls if call[0] == 0]
    assert len(dials) == 3 and all(0 < budget <= 0.4 for *_, budget in dials), dials
    takes = [call for call in calls if call[0] != 0]
    assert sorted(call[0] for call in takes) == [1, 2, 3]
    assert all(budget <= 0.4 for *_, budget in takes), takes
    last_dial = max(end for _, _, end, _ in dials)
    assert all(start >= last_dial for _, start, _, _ in takes), calls
    assert kinds[1] == kinds[2] == kinds[3] == kinds[0]


def _fail_the_first_entropy_read(monkeypatch, rank: int) -> None:
    """Make ``rank``'s first ``os.urandom`` call raise, as where the entropy read fails (EMFILE: no
    file descriptor left for /dev/urandom); every later call reads as usual."""
    read, failed = os.urandom, []

    def urandom(size: int) -> bytes:
        if getattr(_RANK, "value", None) == rank and not failed:
            failed.append(size)
            raise OSError(errno.EMFILE, "Too many open files")
        return read(size)

    monkeypatch.setattr(os, "urandom", urandom)


def test_a_failed_key_draw_moves_only_its_rdma_follower_to_tcp(monkeypatch) -> None:
    """A follower draws its MAC key (os.urandom) before it opens anything. A draw that raises fails
    that follower in the setup's vote, as a channel that failed to open does: every rank takes the
    same outcome, follower 2 moves to TCP with no RDMA domain or channel of its own opened, and
    follower 1 keeps RDMA. Fail-before: follower 2 drew its key after its channel opened, outside
    the guard, so its OSError left the setup with that channel and its domain open, while the
    other ranks waited for it in the offers' gather."""
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_11"})
    _fail_the_first_entropy_read(monkeypatch, 2)
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert message.endswith("; rank 2: tcp (rdma: key: EMFILE)")
    # Follower 1's receiving domain and the leader's on its rail: none for follower 2, all closed.
    assert [(domain.device, domain.receiver) for domain in fabric.domains] == [
        ("mlx5_0", True),
        ("mlx5_0", False),
    ]
    assert all(domain.closed for domain in fabric.domains)


def test_a_failed_key_draw_fails_only_its_tcp_pair_with_nothing_open(monkeypatch) -> None:
    """A TCP follower draws its MAC key before it opens anything too. A draw that raises goes into
    the setup's vote for that follower only: every rank makes the same collectives and agrees that
    follower 2's pair failed, for which no rank opened a domain or a channel, while follower 1's
    pair connects and stays open. Fail-before: follower 2's OSError left the setup with its
    listener and its domain open, while the other ranks waited for it in the listeners' gather."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    _fail_the_first_entropy_read(monkeypatch, 2)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("tcp",)
        )
        _, failed, connected, _ = worker._setup_tcp(rank, [1, 2])
        return failed, connected

    assert _run_ranks(3, run) == [({2: "key: EMFILE"}, {1})] * 3
    assert world.kinds[0] == world.kinds[1] == world.kinds[2]
    # Follower 1's listener, then the leader's channel to it, each in a domain of its own.
    assert [(channel.rank, channel.closed) for channel in fabric.channels] == [
        (1, False),
        (0, False),
    ]
    assert [domain.rank for domain in fabric.tcp_domains] == [1, 0]


def test_rdma_followers_receive_on_their_fabric_card_and_the_summary_counts_tiers(
    monkeypatch,
) -> None:
    # Each remote follower opens its receiver with NIQL's fabric pick for its GPU
    # (never a storage or front-end card), and the summary counts their tiers.
    fabric = _FakeNiql(devices={1: "mlx5_0", 2: "mlx5_0"}, tiers={1: 1, 2: 2})
    results, message = _run_rdma_world(monkeypatch, fabric, 3)
    assert [transport for transport, _, _ in results] == ["rdma"] * 3
    receivers = [domain for domain in fabric.domains if domain.receiver]
    assert [domain.options for domain in receivers] == [
        {"fabric": True, "gpu_pci": None, "devices": None}
    ] * 2
    assert message == (
        "MPI idle notification remote followers: rdma 2 (tier 1: 1; tier 2: 1; the leader sends "
        "from mlx5_0 (2)); rank 1: rdma on mlx5_0 (tier 1); rank 2: rdma on mlx5_0 (tier 2)"
    )


def _card(
    device,
    *,
    port=1,
    link="ib",
    vrf="",
    fabric=True,
    tier=1,
    why="ok",
    address="fe80::1",
    numa=0,
    netdevs=(),
):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.Card(
        device=device,
        port=port,
        pci="",
        link=link,
        rate_gbps=400,
        numa=numa,
        fabric=fabric,
        dist="PIX",
        tier=tier,
        why=why,
        address=address,
        netdev="",
        vrf=vrf,
        netdevs=tuple(netdevs),
    )


def test_rank_zeros_line_names_every_followers_transport_and_why() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    line = runtime._remote_followers_line
    prefix = "MPI idle notification remote followers: "
    # RDMA on two tiers and a follower with no tier, and TCP with its reason.
    assert line(
        [1, 2, 3, 4],
        ("rdma", "tcp"),
        {1: "rdma", 2: "rdma", 3: "tcp", 4: "rdma"},
        {3: ["rdma: not-fabric"]},
        {1: "mlx5_0", 2: "mlx5_6", 4: "mlx5_1"},
        {1: 1, 2: 2},
        {1: "mlx5_0", 2: "mlx5_6", 4: "mlx5_1"},
    ) == prefix + (
        "rdma 3 (tier 1: 1; tier 2: 1; the leader sends from mlx5_0 (1), mlx5_1 (1), "
        "mlx5_6 (1)), tcp 1; rank 1: rdma on mlx5_0 (tier 1); rank 2: rdma on mlx5_6 (tier 2); "
        "rank 3: tcp (rdma: not-fabric); rank 4: rdma on mlx5_1"
    )
    # TCP only by the setting.
    assert line([1], ("tcp",), {1: "tcp"}, {}, {}, {}, {}) == prefix + (
        "tcp 1; rank 1: tcp (rdma not selected)"
    )
    # ZeroMQ by the setting, and because two followers have no other path.
    assert line([1, 2], (), {}, {}, {}, {}, {}) == prefix + (
        "zmq 2 (TLLM_MPI_IDLE_NOTIFICATION_REMOTE=zmq); rank 1: zmq; rank 2: zmq"
    )
    reasons = {2: ["rdma: down", "tcp: listen: EADDRNOTAVAIL"], 3: ["rdma: x", "tcp: y"]}
    assert line([1, 2, 3], ("rdma", "tcp"), {}, reasons, {}, {}, {}) == prefix + (
        "zmq 3 (ranks 2, 3 have no rdma or tcp path); rank 1: zmq (the group's fallback); "
        "rank 2: zmq (rdma: down; tcp: listen: EADDRNOTAVAIL); rank 3: zmq (rdma: x; tcp: y)"
    )


def test_the_leader_sends_from_its_card_on_the_followers_rail() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def topology(*cards):
        return remote_wake.Topology(numa=0, gpu=None, cards=cards, choice=None, why="ok", line="")

    rails = topology(
        _card("mlx5_0"),
        _card("mlx5_11", tier=0, why="other-socket"),
        _card("mlx5_4", link="roce", fabric=False, tier=0, why="not-fabric"),
        _card("roce_vf0_r3", link="roce", vrf="vrf_p0", tier=0, why="other-socket"),
        _card("roce_vf1_r3", link="roce", vrf="vrf_p1", tier=0, why="other-socket"),
        _card("mlx5_9", tier=0, why="down", address=None),
        # Never rules and a job's list (NIQL rc8.7): the front end, storage, and a card the
        # job's NCCL_IB_HCA leaves out.
        _card("mlx5_3", link="roce", fabric=False, tier=0, why="default-route", address="10.0.0.5"),
        _card("mlx5_10", link="roce", fabric=False, tier=0, why="storage", address="10.1.0.5"),
        _card("mlx5_8", link="roce", fabric=False, tier=0, why="lnet", address="10.2.0.5"),
        _card("mlx5_6", tier=0, why="not-job-listed"),
        # More network device names than NIQL can check against the never rules.
        _card("mlx5_12", tier=0, why="names-full"),
        # Each port of a device is its own card: mlx5_2's first port serves LNet.
        _card("mlx5_2", port=1, fabric=False, tier=0, why="lnet"),
        _card("mlx5_2", port=2),
    )
    # The card of the same name and link layer, wherever it is on the leader's host.
    assert runtime._leader_card(rails, "mlx5_11", "ib", "") == ("mlx5_11", 1)
    # Never a storage or front-end card, even of the same name.
    assert runtime._leader_card(rails, "mlx5_4", "roce", "") is None
    # A follower's card the leader lacks: a fabric card of its link layer in its VRF.
    assert runtime._leader_card(rails, "roce_vf1_r2", "roce", "vrf_p1") == ("roce_vf1_r3", 1)
    assert runtime._leader_card(rails, "eth_x", "roce", "vrf_p9") is None
    # Never a card that is down or has no address: the leader's mlx5_9 is down, so a
    # fabric card of its link layer in its VRF (the hello then proves the path).
    assert runtime._leader_card(rails, "mlx5_9", "ib", "") == ("mlx5_0", 1)
    # Never a card a never rule excludes (a default route, a file system's server, LNet),
    # even of the follower's card's name, and no other card of its link layer and VRF is one.
    assert runtime._leader_card(rails, "mlx5_3", "roce", "") is None
    assert runtime._leader_card(rails, "mlx5_10", "roce", "") is None
    assert runtime._leader_card(rails, "mlx5_8", "roce", "") is None
    # Not a card the job's list leaves out, though it is a fabric card: the rail's other one.
    assert runtime._leader_card(rails, "mlx5_6", "ib", "") == ("mlx5_0", 1)
    # Nor one whose device names NIQL could not all check, even of the follower's card's name.
    assert runtime._leader_card(rails, "mlx5_12", "ib", "") == ("mlx5_0", 1)
    # A device whose first port a never rule excludes: its other port, by number, since the
    # device's first active port is the excluded one.
    assert runtime._leader_card(rails, "mlx5_2", "ib", "") == ("mlx5_2", 2)
    # Without the leader's topology (it could not be read): no card, since none is checked.
    assert runtime._leader_card(None, "mlx5_7", "ib", "") is None


def test_a_follower_without_a_fabric_card_names_the_nearest_miss() -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def topology(why):
        return remote_wake.Topology(numa=0, gpu=None, cards=(), choice=None, why=why, line="")

    failure = runtime._setup_failure
    unavailable = remote_wake.RdmaUnavailable
    # The card that came closest carries the default route, or the job's list left every card
    # out: rank 0's line says which.
    assert failure(unavailable("not-fabric"), topology("default-route")) == (
        "not-fabric (default-route)"
    )
    assert failure(unavailable("not-fabric"), topology("not-job-listed")) == (
        "not-fabric (not-job-listed)"
    )
    # Without a topology (it could not be read), or with nothing nearer: in an operator's words.
    assert failure(unavailable("not-fabric"), None) == "not-fabric: no fabric evidence found"
    assert failure(unavailable("not-fabric"), topology("not-fabric")) == (
        "not-fabric: no fabric evidence found"
    )
    # Another reason: as before.
    assert failure(unavailable("not-affine"), topology("default-route")) == "not-affine"


@pytest.mark.parametrize("fabric", [True, False])
def test_only_a_follower_without_rdma_needs_a_socket_address(monkeypatch, fabric) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    # A loopback entry is no address it may use, and the InfiniBand card has no IPoIB address.
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker": "127.0.0.1"}')
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    _described(monkeypatch, {})
    card = _card("mlx5_0", tier=2 if fabric else 0, why="ok" if fabric else "other-socket")
    host = _topology(card, choice="mlx5_0" if fabric else None, why="other-socket")
    topology = Mock(return_value=host)
    monkeypatch.setattr(runtime.remote_wake, "topology", topology)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    note = (
        "its address-map entry 127.0.0.1 is refused (not a card's GID or its IPoIB interface's "
        "first address); "
        + (
            "its card mlx5_0 has no IPv4 address"
            if fabric
            else "no fabric card for its GPU (other-socket)"
        )
        + "; TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    result = runtime.prepare_idle_notification(executor)
    topology.assert_called_once_with("0002:81:00.0", local_ip="127.0.0.1", devices=None)
    lines = [call.args[0] for call in info.call_args_list]
    if fabric:
        # On its fabric card it keeps notification, without a socket.
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._address_note) == (None, note)
        assert (
            f"MPI idle notification: rank 1 has no socket address ({note}); it needs RDMA on its "
            "fabric card" in lines
        )
    else:
        assert result is None
        assert comm.allgather.call_args_list[-1].args[0] == (note, False)
        # A follower logs the group's reason too, not only the leader.
        assert lines[-1] == (
            f"MPI idle notification inactive (auto): rank 1: {note}; keeping existing wait"
        )
        comm.Dup.assert_not_called()


@pytest.mark.parametrize("value", ["mlx5_0, mlx5_1", "mlx5_0,,mlx5_1"])
def test_a_malformed_rdma_device_list_keeps_the_existing_wait(monkeypatch, value) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda failure: [(None, False), failure],
    )
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES", value)
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    assert runtime.prepare_idle_notification(executor) is None
    failure, _ = comm.allgather.call_args_list[-1].args[0]
    assert failure.startswith("TLLM_MPI_IDLE_NOTIFICATION_RDMA_DEVICES must name devices")
    comm.Dup.assert_not_called()


def test_a_setup_failure_with_an_empty_message_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """A rank's setup failure goes into the vote apart from its socket answer, so it counts
    whatever its text: an error with an empty message keeps every rank on the existing wait. The
    peer answers in this rank's own shape. Fail-before: the vote read the empty failure as the
    no-socket answer, and the group went on."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"]],
        lambda mine: [(None, False) if isinstance(mine, tuple) else None, mine],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime, "_rdma_devices", Mock(side_effect=ValueError()))
    assert runtime.prepare_idle_notification(executor) is None
    comm.Dup.assert_not_called()
    assert comm.allgather.call_args_list[-1].args[0] == ("", False)


def test_the_leader_takes_its_own_map_entry_for_rdma_and_tcp(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))

    def leader(host: str, remote: str):
        executor, _, _ = _fake_mpi_world(monkeypatch, 0, [["auto", "auto"], [remote, remote]])
        monkeypatch.setattr(runtime.socket, "gethostname", lambda: host)
        monkeypatch.setenv(
            "TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"leader": "192.0.2.10", "other": 3221225994}'
        )
        monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_REMOTE", remote)
        result = runtime.prepare_idle_notification(executor)
        return result._address, result._remote

    # RDMA takes its device by it; TCP the VRF it dials from, if only a VRF
    # holds it. ZeroMqQueue's leader only connects, by the main table.
    assert leader("leader.example", "auto") == ("192.0.2.10", ("rdma", "tcp"))
    assert leader("leader.example", "tcp") == ("192.0.2.10", ("tcp",))
    assert leader("leader.example", "zmq") == (None, ())
    # An entry that is not a string is no address: the leader then takes the first RoCE v2 GID.
    assert leader("other.example", "auto")[0] is None


# ---------------------------------------------------------------------------
# Socket addresses: a remote follower's TCP address comes from the card verdict that gives it its
# RDMA card, each rank its own GPU's card; the address map is an override, and the front end is used
# only by the operator's opt-in. The hosts are fakes of NIQL's topology, with no helper or sysfs.

_GPU_NODE0 = "0000:01:00.0"
_GPU_NODE1 = "0000:81:00.0"


def _topology(*cards, choice=None, why="no-card"):
    """NIQL's view of a host's cards for one GPU (``remote_wake.topology``), choosing ``choice``."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    chosen = next(card for card in cards if card.device == choice) if choice else None
    return remote_wake.Topology(
        numa=0, gpu=None, cards=tuple(cards), choice=chosen, why="ok" if chosen else why, line=""
    )


def _described(monkeypatch, addresses: dict, vrfs: dict | None = None) -> list:
    """NIQL's description of each card's port as ``remote_wake.card_socket`` asks for it, with no
    ``local_ip``: ``addresses`` maps ``(device, port)`` to the address NIQL describes that port
    with, none where absent, and ``vrfs`` an address to the VRF of the network device that holds
    it, none where absent. A channel's own descriptor, asked with its ``local_ip``, is left to the
    ``remote_wake.describe`` in place before. Returns the ``(device, port)`` asked, in order."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    before, asked = remote_wake.describe, []

    def describe(gpu_pci, device, *, port=None, local_ip=None, **kwargs):
        if local_ip is not None:
            return before(gpu_pci, device, port=port, local_ip=local_ip, **kwargs)
        asked.append((device, port))
        address = addresses.get((device, port), "")
        vrf = (vrfs or {}).get(address, "")
        return _endpoint("host", device, "", address, port=port or 1, vrf=vrf)

    monkeypatch.setattr(remote_wake, "describe", describe)
    return asked


# A front end whose RDMA function carries the default route (and reaches the file servers).
_FRONT_END = dict(link="roce", fabric=False, tier=0, why="default-route", address="198.51.100.5")


def _fabric(shape: str):
    """A two-socket host's topology per GPU, its interfaces' IPv4 addresses and VRF-held addresses.

    - "ib": InfiniBand rails with IPoIB interfaces: mlx5_0 and mlx5_1 on node 0 (both fabric cards
      there; the rule chooses mlx5_0), mlx5_11 on node 1, and the front end mlx5_3.
    - "ib-vrf": as "ib", with each rail's IPoIB interface in a VRF of its own, which holds its
      address; the cards' GIDs, which are no IP addresses, name no VRF.
    - "roce-vrf": RoCE rail functions in per-plane VRFs, whose addresses only their VRFs hold:
      roce_vf0_r1 on node 0, roce_vf0_r3 on node 1, and the front end.
    - "plain-roce": a RoCE port with no fabric evidence, and the front end: no card.
    - "front-end-only": only the front end is up.
    """
    front = _card("mlx5_3", netdevs=("front0",), **_FRONT_END)
    interfaces = {"front0": "198.51.100.5"}
    vrfs = {}
    if shape in ("ib", "ib-vrf"):
        interfaces.update(ibp3s0="172.16.1.5", ibp4s0="172.16.2.5", ibp131s0="172.16.12.5")
        if shape == "ib-vrf":
            vrfs = {
                "172.16.1.5": "vrf_ib_r1",
                "172.16.2.5": "vrf_ib_r2",
                "172.16.12.5": "vrf_ib_r12",
            }

        def cards(node):
            here, there = ((2, "ok"), (0, "other-socket"))[:: 1 if node == 0 else -1]
            return (
                _card("mlx5_0", tier=here[0], why=here[1], netdevs=("ibp3s0",)),
                _card("mlx5_1", tier=here[0], why=here[1], netdevs=("ibp4s0",)),
                _card("mlx5_11", tier=there[0], why=there[1], numa=1, netdevs=("ibp131s0",)),
                front,
            )

        topologies = {
            _GPU_NODE0: _topology(*cards(0), choice="mlx5_0"),
            _GPU_NODE1: _topology(*cards(1), choice="mlx5_11"),
        }
    elif shape == "roce-vrf":
        interfaces.update(eth_vf0_r1="10.40.1.2", eth_vf0_r3="10.40.3.2")
        vrfs = {"10.40.1.2": "vrf_r1", "10.40.3.2": "vrf_r3"}

        def cards(node):
            here, there = ((2, "ok"), (0, "other-socket"))[:: 1 if node == 0 else -1]

            def rail(device, address, vrf, numa, tier):
                netdev = device.replace("roce_", "eth_")
                return _card(
                    device,
                    link="roce",
                    vrf=vrf,
                    address=address,
                    numa=numa,
                    tier=tier[0],
                    why=tier[1],
                    netdevs=(netdev,),
                )

            return (
                rail("roce_vf0_r1", "10.40.1.2", "vrf_r1", 0, here),
                rail("roce_vf0_r3", "10.40.3.2", "vrf_r3", 1, there),
                front,
            )

        topologies = {
            _GPU_NODE0: _topology(*cards(0), choice="roce_vf0_r1"),
            _GPU_NODE1: _topology(*cards(1), choice="roce_vf0_r3"),
        }
    elif shape == "plain-roce":
        interfaces.update(eth2="10.10.0.5")
        plain = _card(
            "mlx5_0",
            link="roce",
            fabric=False,
            tier=0,
            why="not-fabric",
            address="10.10.0.5",
            netdevs=("eth2",),
        )
        topologies = {
            gpu: _topology(plain, front, why="not-fabric") for gpu in (_GPU_NODE0, _GPU_NODE1)
        }
    else:
        topologies = {
            gpu: _topology(front, why="default-route") for gpu in (_GPU_NODE0, _GPU_NODE1)
        }
    return topologies, interfaces, vrfs


def _on_host(monkeypatch, shape: str, gpu: str = _GPU_NODE0) -> None:
    """Pin the follower's host to a :func:`_fabric` shape, as ``gpu``.

    Its GPU, NIQL's topology per GPU (recorded as ``remote_wake.topology_calls``) and its
    interfaces' IPv4 addresses. Choosing an address opens no socket: any that does fails the test.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    topologies, interfaces, vrfs = _fabric(shape)
    calls = []

    def topology(gpu_pci=None, **options):
        calls.append((gpu_pci, options))
        return topologies[gpu_pci]

    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value=gpu))
    monkeypatch.setattr(runtime.remote_wake, "topology", topology)
    monkeypatch.setattr(runtime.remote_wake, "topology_calls", calls, raising=False)
    # NIQL describes each card's port with the address of the card's one interface, and the VRF
    # that holds that address.
    _described(
        monkeypatch,
        {
            (card.device, card.port): next(
                (interfaces[name] for name in card.netdevs if name in interfaces), ""
            )
            for found in topologies.values()
            for card in found.cards
        },
        vrfs,
    )
    monkeypatch.setattr(runtime.socket, "socket", Mock(side_effect=AssertionError("a socket")))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))


def _follower_world(monkeypatch, remote="auto", frontend="0"):
    """A two-rank world in which this process is remote follower 1; the leader runs on "leader"."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    wakes = [
        (frontend, "leader"),
        (*_WAKE_DEFAULTS, "worker"),
    ]
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], [remote, remote], wakes],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    return executor, comm


def _log_levels(monkeypatch) -> Mock:
    """Record idle notification's INFO and DEBUG lines in their order: one Mock whose ``info`` and
    ``debug`` stand in for the logger's (a pair's line is at DEBUG, unless something fell back)."""
    from tensorrt_llm.logger import logger

    log = Mock()
    monkeypatch.setattr(logger, "info", log.info)
    monkeypatch.setattr(logger, "debug", log.debug)
    return log


def _address_lines(log) -> list:
    """Rank 1's socket-address lines, as ``(level, line)``."""
    return [
        (name, args[0])
        for name, args, _ in log.mock_calls
        if name in ("info", "debug")
        and str(args[0]).startswith("MPI idle notification: rank 1's socket address is ")
    ]


def test_a_cards_socket_address_is_its_roce_gids_or_niqls_for_its_port(monkeypatch) -> None:
    """A RoCE card's sockets use the address of the GID its endpoint uses. Any other card's use the
    address NIQL describes the card's port with: an InfiniBand card's IPoIB interface, that port's
    own. A function with two ports lists both ports' interfaces for each, and their names need not
    follow the ports: here ib1 is port 1's and ib0 port 2's. Fail-before (every card described as
    its function's port 1, as the lookup by name was blind to the port): port 2 took port 1's."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    asked = _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    # RoCE: the address of the GID its endpoint uses; NIQL is not asked.
    roce = _card("mlx5_4", link="roce", address="10.40.1.2", netdevs=("eth4",))
    assert remote_wake.card_address(roce) == "10.40.1.2"
    assert asked == []
    # InfiniBand: its GID is no IP address, so the address NIQL describes its port with.
    port1 = _card("mlx5_0", netdevs=("ib0", "ib1"))
    port2 = _card("mlx5_0", port=2, address="fe80::2", netdevs=("ib0", "ib1"))
    assert remote_wake.card_address(port1) == "172.16.2.5"
    assert remote_wake.card_address(port2) == "172.16.1.5"
    assert asked == [("mlx5_0", 1), ("mlx5_0", 2)]
    # NIQL describes the port with no address; a RoCE card with only IPv6 GIDs likewise.
    assert remote_wake.card_address(_card("mlx5_1", netdevs=("ib1",))) is None
    assert remote_wake.card_address(_card("mlx5_5", link="roce", address="fd00::5")) is None


def test_the_card_holding_an_address_is_found_by_gid_or_niqls_description(monkeypatch) -> None:
    """An address-map entry names the card that holds it: a RoCE card by its GID, any other by the
    address NIQL describes its port with. Port 2 holds its own address and not port 1's, although
    both ports' interfaces are in its list. Fail-before (every card described as port 1): port 2
    held port 1's address and not its own."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    port2 = _card("mlx5_0", port=2, netdevs=("ib0", "ib1"))
    roce = _card("mlx5_4", link="roce", address="10.40.1.2", netdevs=("eth4",))
    found = _topology(port2, roce)
    assert remote_wake.card_holding(found, "10.40.1.2") == (roce, "")
    assert remote_wake.card_holding(found, "172.16.1.5") == (port2, "")
    # Port 1's address: port 2 does not hold it, and port 1 is not in this view.
    assert remote_wake.card_holding(found, "172.16.2.5") is None
    assert remote_wake.card_holding(found, "203.0.113.9") is None


def test_a_port_description_that_cannot_be_read_leaves_no_socket_address(monkeypatch) -> None:
    """NIQL's description of a card's port can fail: a helper without the pair verdict, or EMFILE
    or ENFILE while NIQL reads the host. That card then has no socket address and holds none, and
    the setup goes on to the group's vote; an OSError that left card_address or card_holding would
    fail that rank's startup while the others waited in the vote."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def no_description(*args, **kwargs):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(remote_wake, "describe", no_description)
    ib = _card("mlx5_0", netdevs=("ib0",))
    assert remote_wake.card_address(ib) is None
    assert remote_wake.card_holding(_topology(ib), "172.16.1.5") is None


def test_a_cards_socket_address_comes_with_the_vrf_that_holds_it(monkeypatch) -> None:
    """The VRF that holds a card's socket address comes from the lookup that gives the address: a
    RoCE card's from its GID, and any other card's from NIQL's description of its port, the VRF of
    its network device (an InfiniBand card's IPoIB interface), which its GID, no IP address, does
    not name. An address outside a VRF has none, and a card with no address none either. The card
    that holds an address comes with that VRF too. Fail-before: the address came alone, and the
    callers took the VRF from the GID, which on InfiniBand names none."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _described(
        monkeypatch,
        {("mlx5_0", 1): "172.16.1.5", ("mlx5_1", 1): "172.16.2.5"},
        {"172.16.1.5": "vrf_ib_r1"},
    )
    roce = _card("roce_vf0_r1", link="roce", vrf="vrf_r1", address="10.40.1.2")
    assert remote_wake.card_socket(roce) == ("10.40.1.2", "vrf_r1")
    ib0, ib1 = _card("mlx5_0", netdevs=("ib0",)), _card("mlx5_1", netdevs=("ib1",))
    assert remote_wake.card_socket(ib0) == ("172.16.1.5", "vrf_ib_r1")
    assert remote_wake.card_socket(ib1) == ("172.16.2.5", "")
    assert remote_wake.card_socket(_card("mlx5_2", netdevs=("ib2",))) == (None, "")
    found = _topology(ib1, ib0, roce)
    assert remote_wake.card_holding(found, "172.16.1.5") == (ib0, "vrf_ib_r1")
    assert remote_wake.card_holding(found, "10.40.1.2") == (roce, "vrf_r1")


def test_a_card_whose_vrf_niql_could_not_read_has_no_socket_address(monkeypatch) -> None:
    """NIQL keeps an address whose VRF it could not read, with no VRF, and skips its bind probe
    (bind_ok -1). That VRF is unknown, not none, so the card gives and holds no socket address;
    a reread gives the address in its VRF. A VRF read as none keeps the address, also where the
    kernel refused the bind probe. Fail-before: the unread VRF read as none."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    unread = set()

    def describe(gpu_pci, device, *, port=None, local_ip=None, **kwargs):
        if device == "mlx5_1":  # no VRF, its bind probe refused (as without privilege)
            return _endpoint("host", device, "ib1", "172.16.2.5", port=port, bind_ok=0)
        if device in unread:  # this read keeps the address, but not its VRF
            unread.discard(device)
            return _endpoint("host", device, "ib0", "172.16.1.5", port=port, bind_ok=-1)
        return _endpoint("host", device, "ib0", "172.16.1.5", port=port, vrf="vrf_ib_r1")

    monkeypatch.setattr(remote_wake, "describe", describe)
    ib0, ib1 = _card("mlx5_0", netdevs=("ib0",)), _card("mlx5_1", netdevs=("ib1",))
    unread.add("mlx5_0")
    assert remote_wake.card_socket(ib0) == (None, "")
    assert remote_wake.card_socket(ib0) == ("172.16.1.5", "vrf_ib_r1")
    unread.add("mlx5_0")
    assert remote_wake.card_holding(_topology(ib1, ib0), "172.16.1.5") is None
    assert remote_wake.card_holding(_topology(ib1, ib0), "172.16.1.5") == (ib0, "vrf_ib_r1")
    assert remote_wake.card_socket(ib1) == ("172.16.2.5", "")


def test_each_port_of_a_two_port_function_has_its_own_socket_address(monkeypatch) -> None:
    """One InfiniBand function with two ports lists both ports' IPoIB interfaces for each: ib1 is
    port 1's and ib0 port 2's. The rank's card is port 1, so its socket address is ib1's, as NIQL
    describes port 1. A map entry with ib0's address names port 2, which the rule does not admit
    for the rank: refused, and port 1's address serves. Fail-before (every card described as port
    1): port 2 had no address of its own, so the entry was on no card."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    port1 = _card("mlx5_0", tier=2, netdevs=("ib0", "ib1"))
    port2 = _card("mlx5_0", port=2, tier=0, why="not-fabric", netdevs=("ib0", "ib1"))
    monkeypatch.setattr(
        runtime.remote_wake,
        "topology",
        Mock(return_value=_topology(port1, port2, choice="mlx5_0")),
    )
    _described(monkeypatch, {("mlx5_0", 1): "172.16.2.5", ("mlx5_0", 2): "172.16.1.5"})
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": "172.16.1.5"}))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._address, result._card[0]) == ("172.16.2.5", "mlx5_0")
    assert _address_lines(log) == [
        (
            "info",
            "MPI idle notification: rank 1's socket address is 172.16.2.5, from its card mlx5_0 "
            "(tier 2); its address-map entry 172.16.1.5 is refused (on mlx5_0, not this rank's "
            "card: not-fabric)",
        )
    ]


@pytest.mark.parametrize("failing", [False, True], ids=["read", "second_gpu_unreadable"])
def test_the_probe_prints_each_gpus_view_or_only_why_it_cannot(monkeypatch, failing) -> None:
    """``remote_wake --probe`` reads the host's cards, then each GPU's view of them, and prints a
    line per GPU, then one JSON line with every card and each GPU's choice, why and card tiers. A
    read that fails, the second GPU's too, prints only its diagnostic and returns 1: no GPU's
    line and no JSON line. Fail-before ("second_gpu_unreadable"): the error escaped the probe
    with a traceback, after the first GPU's line."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    from tensorrt_llm._torch.pyexecutor import remote_wake

    gpus = [_GPU_NODE0, _GPU_NODE1]
    near, far = dict(tier=1), dict(tier=0, why="other-socket")
    views = {
        None: _topology(_card("mlx5_0"), _card("mlx5_1", numa=1)),
        _GPU_NODE0: replace(
            _topology(_card("mlx5_0", **near), _card("mlx5_1", numa=1, **far), choice="mlx5_0"),
            line="mlx5_0 (tier 1)",
        ),
        _GPU_NODE1: replace(
            _topology(_card("mlx5_0", **far), _card("mlx5_1", numa=1, **near), choice="mlx5_1"),
            numa=1,
            line="mlx5_1 (tier 1)",
        ),
    }
    read = []

    def topology(gpu_pci=None, **options):
        read.append(gpu_pci)
        if failing and gpu_pci == _GPU_NODE1:
            raise OSError(errno.EIO, "Input/output error")
        return views[gpu_pci]

    monkeypatch.setattr(remote_wake, "topology", topology)
    monkeypatch.setattr(remote_wake, "_topology_gpus", lambda sys_root: list(gpus))
    monkeypatch.setattr(remote_wake.socket, "gethostname", lambda: "host0.example")
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        status = remote_wake.probe(["--probe"])

    assert read == [None, *gpus]
    if failing:
        assert (status, out.getvalue()) == (1, "")
        assert err.getvalue() == "remote_wake --probe: [Errno 5] Input/output error\n"
        return
    assert (status, err.getvalue()) == (0, "")
    *lines, last = out.getvalue().splitlines()
    assert lines == [
        f"host0 GPU {_GPU_NODE0}: mlx5_0 (tier 1)",
        f"host0 GPU {_GPU_NODE1}: mlx5_1 (tier 1)",
    ]
    assert last.startswith("JSON ")
    found = json.loads(last[len("JSON ") :])
    assert found["host"] == "host0"
    assert [card["device"] for card in found["cards"]] == ["mlx5_0", "mlx5_1"]
    assert found["gpus"] == [
        {
            "gpu": _GPU_NODE0,
            "numa": 0,
            "choice": "mlx5_0",
            "why": "ok",
            "tiers": {"mlx5_0:1": 1, "mlx5_1:1": "other-socket"},
        },
        {
            "gpu": _GPU_NODE1,
            "numa": 1,
            "choice": "mlx5_1",
            "why": "ok",
            "tiers": {"mlx5_0:1": "other-socket", "mlx5_1:1": 1},
        },
    ]


@pytest.mark.parametrize("shape", ["ib", "ib-vrf", "roce-vrf"])
def test_two_ranks_on_one_host_take_their_own_cards_addresses(monkeypatch, shape) -> None:
    """With no address map, each rank's socket address is its own GPU's card's: ranks whose GPUs
    sit on the two sockets of one host get their own cards' addresses, as for RDMA. The VRF that
    holds the address comes with it: its RoCE GID's, or ("ib-vrf") its IPoIB interface's, which
    NIQL's description of the card's port gives, since an InfiniBand GID names none. Fail-before
    ("ib-vrf"): the VRF came from the GID, so a follower whose address only a VRF holds counted as
    one that ZeroMqQueue could carry."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    expected = {
        "ib": [
            (_GPU_NODE0, ("mlx5_0", "ib", "", 1), "172.16.1.5", None),
            (_GPU_NODE1, ("mlx5_11", "ib", "", 1), "172.16.12.5", None),
        ],
        # Its card's VRF is its GID's, none: the rail the leader matches its own card to.
        "ib-vrf": [
            (_GPU_NODE0, ("mlx5_0", "ib", "", 1), "172.16.1.5", "vrf_ib_r1"),
            (_GPU_NODE1, ("mlx5_11", "ib", "", 1), "172.16.12.5", "vrf_ib_r12"),
        ],
        "roce-vrf": [
            (_GPU_NODE0, ("roce_vf0_r1", "roce", "vrf_r1", 1), "10.40.1.2", "vrf_r1"),
            (_GPU_NODE1, ("roce_vf0_r3", "roce", "vrf_r3", 1), "10.40.3.2", "vrf_r3"),
        ],
    }[shape]
    for gpu, card, address, vrf in expected:
        executor, comm = _follower_world(monkeypatch)
        _on_host(monkeypatch, shape, gpu)
        log = _log_levels(monkeypatch)
        result = runtime.prepare_idle_notification(executor)
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._card, result._gpu_pci) == (address, card, gpu)
        assert cast(Any, runtime.remote_wake).topology_calls == [
            (gpu, {"local_ip": None, "devices": None})
        ]
        # Its own card, and nothing fell back: DEBUG.
        assert _address_lines(log) == [
            (
                "debug",
                f"MPI idle notification: rank 1's socket address is {address}, from its card "
                f"{card[0]} (tier 2)" + (f"; its card is in VRF {vrf}" if vrf else ""),
            )
        ]
        # ZeroMqQueue binds by the main table, so it cannot carry a follower whose address only a
        # VRF holds; every rank learns that from the follower's answer.
        assert comm.allgather.call_args_list[-1].args[0] == (None, bool(vrf))
        assert result._addressless == ({1} if vrf else set())


@pytest.mark.parametrize(
    "entry, address, source, refused",
    [
        # On the rank's own card: the operator's choice.
        ("172.16.1.5", "172.16.1.5", "its address-map entry, on its card mlx5_0 (tier 2)", None),
        # On another fabric card on the GPU's socket, which the rule admits but did not choose.
        ("172.16.2.5", "172.16.2.5", "its address-map entry, on its card mlx5_1 (tier 2)", None),
        # On the other socket's card, as a per-host map gives a rank on node 1: refused.
        (
            "172.16.12.5",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 172.16.12.5 is refused (on mlx5_11, not this rank's card: "
            "other-socket)",
        ),
        # The front end, also when an RDMA function holds it: refused.
        (
            "198.51.100.5",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 198.51.100.5 is refused (on mlx5_3, not this rank's card: "
            "default-route)",
        ),
        # ibp3s0's second address (after 172.16.1.5, which the interfaces' read gives): a card's
        # IPoIB address is its interface's first, the one NIQL describes the card with. Refused.
        (
            "172.16.1.6",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 172.16.1.6 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        # On no card at all, loopback included: refused.
        (
            "203.0.113.9",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 203.0.113.9 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        (
            "127.0.0.1",
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry 127.0.0.1 is refused (not a card's GID or its IPoIB "
            "interface's first address)",
        ),
        # Not an address: refused, and the card's address serves.
        (
            3221225994,
            "172.16.1.5",
            "its card mlx5_0 (tier 2)",
            "its address-map entry is unusable (The address map's entry is not a string)",
        ),
    ],
)
def test_an_address_map_entry_wins_only_on_a_card_the_rule_admits_for_the_rank(
    monkeypatch, entry, address, source, refused
) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": entry}))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert result._address == address
    # NIQL's GID preference follows a well-formed entry.
    options = cast(Any, runtime.remote_wake).topology_calls[0][1]
    assert options["local_ip"] == (entry if isinstance(entry, str) else None)
    # A refused entry is a fallback, logged at INFO with its reason; an honoured one at DEBUG.
    assert _address_lines(log) == [
        (
            "info" if refused else "debug",
            f"MPI idle notification: rank 1's socket address is {address}, from {source}"
            + (f"; {refused}" if refused else ""),
        )
    ]


def test_a_malformed_address_map_is_refused_and_the_cards_address_serves(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", "not JSON")
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert result._address == "172.16.1.5"
    [(level, line)] = _address_lines(log)
    assert level == "info"
    assert line.startswith(
        "MPI idle notification: rank 1's socket address is 172.16.1.5, from its card mlx5_0 "
        "(tier 2); its address-map entry is unusable ("
    )


@pytest.mark.parametrize("gpu, card", [(_GPU_NODE0, "roce_vf0_r1"), (_GPU_NODE1, "roce_vf0_r3")])
def test_a_per_host_rail_map_is_an_override_only_on_its_own_socket(monkeypatch, gpu, card) -> None:
    """A map whose host entry is the card of the host's first GPU (one address per host, as a
    bench's rail map gives): a rank on that socket keeps it, a rank on the other socket refuses it
    and takes its own card's address, so no rank's socket crosses sockets."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "roce-vrf", gpu)
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", '{"worker": "10.40.1.2"}')
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    vrf = card.replace("roce_vf0_", "vrf_")
    address = {"roce_vf0_r1": "10.40.1.2", "roce_vf0_r3": "10.40.3.2"}[card]
    assert (result._address, result._card) == (address, (card, "roce", vrf, 1))
    bound = f"; its card is in VRF {vrf}"
    assert _address_lines(log) == [
        (
            "debug",
            "MPI idle notification: rank 1's socket address is 10.40.1.2, from its address-map "
            f"entry, on its card roce_vf0_r1 (tier 2){bound}",
        )
        if card == "roce_vf0_r1"
        else (
            "info",
            "MPI idle notification: rank 1's socket address is 10.40.3.2, from its card "
            f"roce_vf0_r3 (tier 2){bound}; its address-map entry 10.40.1.2 is refused (on "
            "roce_vf0_r1, not this rank's card: other-socket)",
        )
    ]


@pytest.mark.parametrize(
    "shape, why", [("plain-roce", "not-fabric"), ("front-end-only", "default-route")]
)
@pytest.mark.parametrize("remote", ["auto", "tcp"])
def test_no_card_means_no_socket_address_and_never_the_front_end(
    monkeypatch, shape, why, remote
) -> None:
    """No fabric card for the GPU: no RDMA, and no socket address either. The follower does not
    look for a route to the leader's host, so the group keeps the existing wait."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm = _follower_world(monkeypatch, remote)
    _on_host(monkeypatch, shape)
    monkeypatch.setattr(
        runtime.socket, "gethostbyname", Mock(side_effect=AssertionError("resolved"))
    )
    monkeypatch.setattr(runtime, "_route_source", Mock(side_effect=AssertionError("routed")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    assert runtime.prepare_idle_notification(executor) is None
    note = (
        f"no fabric card for its GPU ({why}); "
        "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    assert comm.allgather.call_args_list[-1].args[0] == (note, False)
    assert info.call_args_list[-1].args[0] == (
        f"MPI idle notification inactive (auto): rank 1: {note}; keeping existing wait"
    )
    comm.Dup.assert_not_called()


@pytest.mark.parametrize("case", ["no_card", "card", "lnet"])
def test_the_front_end_opt_in_routes_only_a_follower_without_a_card(monkeypatch, case) -> None:
    """With TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 (the leader's value), a follower without a
    card takes the address its host routes to the leader's host from; a follower with a card keeps
    its card's; and a front end that LNet's networks name stays refused."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm = _follower_world(monkeypatch, frontend="1")
    _on_host(monkeypatch, "ib" if case == "card" else "plain-roce")
    resolve = Mock(return_value="198.51.100.1")
    monkeypatch.setattr(runtime.socket, "gethostbyname", resolve)
    monkeypatch.setattr(runtime, "_route_source", Mock(return_value="198.51.100.7"))
    screens = []

    def refused_path(address, allow_frontend=False, sys_root=None):
        screens.append((address, allow_frontend))
        return "lnet on front0.160" if case == "lnet" and address == "198.51.100.7" else None

    monkeypatch.setattr(runtime.remote_wake, "refused_path", refused_path)
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    route = "its route to the leader's host leader (198.51.100.1)"
    if case == "card":
        assert (result._address, result._card) == ("172.16.1.5", ("mlx5_0", "ib", "", 1))
        resolve.assert_not_called()
        assert screens == [("172.16.1.5", False)]
        # Its card, even with the opt-in set: nothing fell back, so DEBUG.
        assert [level for level, _ in _address_lines(log)] == ["debug"]
    elif case == "no_card":
        assert (result._address, result._card, result._allow_frontend) == (
            "198.51.100.7",
            None,
            True,
        )
        resolve.assert_called_once_with("leader")
        runtime._route_source.assert_called_once_with("198.51.100.1")
        assert screens == [("198.51.100.7", True)]
        # The front end instead of a card: off its tier, so INFO with the reason.
        assert _address_lines(log) == [
            (
                "info",
                f"MPI idle notification: rank 1's socket address is 198.51.100.7, from {route}, "
                "under TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1; no fabric card for its GPU "
                "(not-fabric)",
            )
        ]
    else:
        assert result is None
        assert comm.allgather.call_args_list[-1].args[0] == (
            f"no fabric card for its GPU (not-fabric); {route} leaves from 198.51.100.7, which is "
            "on a never path: lnet on front0.160",
            False,
        )


def test_a_follower_whose_card_has_no_ipv4_address_keeps_rdma_alone(monkeypatch) -> None:
    """An InfiniBand card without an IPoIB address gives no socket address; the follower keeps
    notification on RDMA, and ZeroMqQueue cannot carry it."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    executor, comm = _follower_world(monkeypatch)
    _on_host(monkeypatch, "ib")
    _described(monkeypatch, {})
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    result = runtime.prepare_idle_notification(executor)
    note = (
        "its card mlx5_0 has no IPv4 address; "
        "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end"
    )
    assert (result._address, result._address_note, result._card) == (None, note, None)
    assert result._addressless == {1}
    assert (
        f"MPI idle notification: rank 1 has no socket address ({note}); it needs RDMA on its "
        "fabric card" in [call.args[0] for call in info.call_args_list]
    )


def _rail_cards():
    """The leader's host: a card on each of two rails, each in its plane's VRF."""
    return _topology(
        _card("roce_vf0_r1", link="roce", vrf="vrf_r1", address="10.40.1.1", tier=2),
        _card(
            "roce_vf0_r3",
            link="roce",
            vrf="vrf_r3",
            address="10.40.3.1",
            numa=1,
            tier=0,
            why="other-socket",
        ),
        choice="roce_vf0_r1",
    )


@pytest.mark.parametrize("leader_bind", ["vrf", "plain"])
def test_the_leader_connects_to_each_tcp_follower_from_its_own_card_on_its_rail(
    monkeypatch, leader_bind
) -> None:
    """Followers 1 and 2 listen on cards of two rails. The leader connects to each from its own
    card on that rail: bound to that card's address when only its VRF holds it (NIQL binds it in
    the VRF), else from the source the main routing table picks, which the screen judges."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    rails = _rail_cards()
    if leader_bind == "plain":
        rails = _topology(
            *(replace(card, vrf="") for card in rails.cards), choice=rails.choice.device
        )
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: rails)
    egress = Mock(return_value=None)
    monkeypatch.setattr(remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    vrf = leader_bind == "vrf"
    cards = {
        1: ("roce_vf0_r1", "roce", "vrf_r1" if vrf else "", 1),
        2: ("roce_vf0_r3", "roce", "vrf_r3" if vrf else "", 1),
    }

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm, "127.0.0.1" if rank else None, tiers, None, remote=("tcp",), card=cards.get(rank)
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["tcp"] * 3
    assert results[0][1] == (["request"], 1)
    leader = [domain.address for domain in fabric.tcp_domains if domain.rank == 0]
    if vrf:
        assert leader == ["10.40.1.1", "10.40.3.1"]
        sources = ["10.40.1.1", "10.40.3.1"]
        # A source bound inside its VRF takes the VRF's route, which the screen asks through it.
        routes = [{"oif": "vrf_r1"}, {"oif": "vrf_r3"}]
    else:
        # One domain for both: the main table's source.
        assert leader == [None]
        sources = [None, None]
        routes = [{}, {}]
    # Each follower's route is screened before its listener exists, then with the port it took.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", source, False), route) for source, route in zip(sources, routes)
    ] + [
        (("127.0.0.1", source, False), {**route, "port": 40000 + rank})
        for rank, source, route in zip((1, 2), sources, routes)
    ]


def test_a_leader_without_a_card_on_a_followers_rail_never_dials_it(monkeypatch) -> None:
    """Follower 2's card is on a rail and VRF the leader has no card on: the leader never dials it
    from another card. Its address is local only in its VRF, so ZeroMqQueue cannot carry it either,
    and the group keeps the existing wait."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm.logger import logger

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: _rail_cards())
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3
    cards = {1: ("roce_vf0_r1", "roce", "vrf_r1", 1), 2: ("roce_vf1_r9", "roce", "vrf_p9", 1)}

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            addressless=(2,),
            card=cards.get(rank),
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = executor.request_broadcaster.idle_notification
        return seen, worker.remote_transport

    assert _run_ranks(3, run) == [(None, None)] * 3
    # The leader opened one channel, to follower 1, from its card on that rail.
    assert [domain.address for domain in fabric.tcp_domains if domain.rank == 0] == ["10.40.1.1"]
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(tcp: the leader has no fabric card on its rail (roce_vf1_r9, roce, vrf vrf_p9)); "
            "keeping existing wait"
        ]
        * 3
    )


# ---------------------------------------------------------------------------
# Socket paths: NIQL's never rules (niql_remote_path_rules) for a socket follower's address and the
# leader's connection, on host shapes NIQL reads from a fake tree.

# Host shapes: main-table routes (netdev, destination, mask, gateway), mounts, LNet's networks and each
# netdev's IPv4 address.
# - "ib-rails": InfiniBand rails, each with an IPoIB device (ib0); an Ethernet front end (front0) that
#   carries the default route and reaches the NFS server; a storage port (stor1) for Lustre, which LNet's
#   networks name together with the front end's VLAN front0.160.
# - "roce-vrf": RoCE rails whose virtual functions sit in per-plane VRFs (rail1v0), the front end and the
#   storage port.
# - "front-end-only": one front end, which also reaches the NFS and CIFS servers.
# - "storage-nic": a file server on its own network, behind a device without the default route.
_HOSTS = {
    "ib-rails": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
            ("front0.160", "10.20.2.0", "255.255.255.0", None),
            ("stor1", "10.30.3.0", "255.255.255.0", None),
            ("stor1", "10.30.0.0", "255.255.254.0", "10.30.3.1"),
            ("ib0", "172.16.1.0", "255.255.255.0", None),
        ],
        mounts=[
            "30 1 0:77 / /lustre rw - lustre 10.30.0.100@o2ib:/fs0 rw,flock",
            "31 1 0:78 / /home rw - nfs4 files:/home rw,vers=4.1,addr=203.0.113.72,"
            "clientaddr=198.51.100.5",
        ],
        lnet="o2ib(stor1,front0.160)",
        addresses={
            "front0": "198.51.100.5",
            "front0.160": "10.20.2.5",
            "stor1": "10.30.3.5",
            "ib0": "172.16.1.5",
        },
    ),
    "roce-vrf": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
            ("stor1", "10.30.3.0", "255.255.255.0", None),
            ("stor1", "10.30.0.0", "255.255.254.0", "10.30.3.1"),
        ],
        mounts=[
            "30 1 0:77 / /lustre rw - lustre 10.30.0.120@o2ib:/fs0 rw",
            "31 1 0:78 / /home rw - nfs4 files:/home rw,addr=203.0.113.80",
        ],
        lnet="o2ib(stor1)",
        addresses={"front0": "198.51.100.41", "stor1": "10.30.3.41", "rail1v0": "10.40.3.222"},
    ),
    "front-end-only": SimpleNamespace(
        routes=[
            ("front0", "0.0.0.0", "0.0.0.0", "198.51.100.1"),
            ("front0", "198.51.100.0", "255.255.255.0", None),
        ],
        mounts=[
            "31 1 0:78 / /home rw - nfs4 nfs:/home rw,addr=203.0.113.20,clientaddr=198.51.100.103",
            "32 1 0:79 / /data rw - cifs //files/data rw,addr=203.0.113.5",
        ],
        lnet=None,
        addresses={"front0": "198.51.100.103"},
    ),
    # A file server on its own network, behind a device without the default route.
    "storage-nic": SimpleNamespace(
        routes=[
            ("eth0", "0.0.0.0", "0.0.0.0", "10.0.0.1"),
            ("eth0", "10.0.0.0", "255.255.255.0", None),
            ("stor0", "192.168.50.0", "255.255.255.0", None),
        ],
        mounts=["31 1 0:78 / /data rw - nfs4 nas:/data rw,addr=192.168.50.10"],
        lnet=None,
        addresses={"eth0": "10.0.0.5", "stor0": "192.168.50.5"},
    ),
}


def _host(tmp_path, shape: str):
    """The shape's /proc and /sys files under tmp_path; returns (sys_root, its interfaces' addresses).

    NIQL reads the interfaces' addresses from the tree's niql-ifaddrs file.
    """
    import socket
    import struct

    def word(ip: str) -> str:
        return f"{struct.unpack('=I', socket.inet_aton(ip))[0]:08X}"

    host = _HOSTS[shape]
    root = tmp_path / shape
    lines = ["Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT"]
    for netdev, dest, mask, gateway in host.routes:
        flags = 0x3 if gateway else 0x1  # RTF_UP, plus RTF_GATEWAY
        lines.append(
            f"{netdev}\t{word(dest)}\t{word(gateway or '0.0.0.0')}\t{flags:04X}\t0\t0\t0\t"
            f"{word(mask)}\t0\t0\t0"
        )
    (root / "proc/net").mkdir(parents=True)
    (root / "proc/net/route").write_text("\n".join(lines) + "\n")
    (root / "proc/self").mkdir(parents=True)
    (root / "proc/self/mountinfo").write_text("".join(line + "\n" for line in host.mounts))
    if host.lnet:
        (root / "sys/module/lnet/parameters").mkdir(parents=True)
        (root / "sys/module/lnet/parameters/networks").write_text(host.lnet + "\n")
    (root / "niql-ifaddrs").write_text(
        "".join(f"{netdev} {ip}\n" for netdev, ip in host.addresses.items())
    )
    return str(root), host.addresses


def _helper_or_skip(load, needs: str):
    """``load()`` from NIQL's helper, skipping only where there is no helper to load.

    The helper is ``TLLM_REMOTE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``, which
    the Linux build always links NIQL's objects into. A helper that is there but cannot be
    loaded, lacks an export or lays a struct out otherwise fails the test: a skip would hide
    the broken binding that these tests check.
    """
    if not os.environ.get(_remote_wake._LIBRARY_ENV) and not os.path.exists(
        _remote_wake._TH_COMMON_LIBRARY
    ):
        pytest.skip(f"needs {needs} (libth_common.so or TLLM_REMOTE_WAKE_LIBRARY)")
    return load()


@pytest.fixture
def niql_path_rules():
    """NIQL's path rules, in the helper (libth_common.so or TLLM_REMOTE_WAKE_LIBRARY)."""
    _helper_or_skip(_remote_wake.remote_library, "NIQL's path rules in the helper")


_RULES = {
    ("ib-rails", "front0"): ("default-route", "storage"),
    ("ib-rails", "front0.160"): ("lnet",),
    ("ib-rails", "stor1"): ("storage", "lnet"),
    ("ib-rails", "ib0"): (),
    ("roce-vrf", "front0"): ("default-route", "storage"),
    ("roce-vrf", "stor1"): ("storage", "lnet"),
    ("roce-vrf", "rail1v0"): (),
    ("front-end-only", "front0"): ("default-route", "storage"),
    ("storage-nic", "eth0"): ("default-route",),
    ("storage-nic", "stor0"): ("storage",),
}


@pytest.mark.parametrize("shape, netdev", sorted(_RULES))
def test_never_rules_name_the_front_end_storage_and_lnet(
    niql_path_rules, tmp_path, shape, netdev
) -> None:
    root, addresses = _host(tmp_path, shape)
    assert _remote_wake.path_rules(addresses[netdev], root) == (netdev, _RULES[(shape, netdev)])


def test_an_ipv6_default_route_is_a_default_route(niql_path_rules, tmp_path) -> None:
    root, addresses = _host(tmp_path, "storage-nic")
    with open(os.path.join(root, "niql-ifaddrs"), "a") as handle:
        handle.write("lo 127.0.0.1\n")
    zeros = "0" * 32
    with open(os.path.join(root, "proc/net/ipv6_route"), "w") as handle:
        # stor0's IPv6 default route; lo's reject route, which never counts.
        handle.write(
            f"{zeros} 00 {zeros} 00 fe80{'0' * 27}1 00000400 00000001 00000000 00000003  stor0\n"
        )
        handle.write(
            f"{zeros} 00 {zeros} 00 {zeros} ffffffff 00000001 00000000 00200200       lo\n"
        )
    assert _remote_wake.path_rules(addresses["stor0"], root) == (
        "stor0",
        ("default-route", "storage"),
    )
    assert _remote_wake.path_rules("127.0.0.1", root) == ("lo", ())


@pytest.mark.parametrize(
    "shape, netdev, frontend, refused",
    [
        ("ib-rails", "front0", False, "default-route, storage on front0"),
        ("ib-rails", "front0", True, None),
        ("ib-rails", "front0.160", True, "lnet on front0.160"),
        ("ib-rails", "stor1", True, "storage, lnet on stor1"),
        ("ib-rails", "ib0", False, None),
        ("roce-vrf", "front0", False, "default-route, storage on front0"),
        ("roce-vrf", "rail1v0", False, None),
        ("front-end-only", "front0", False, "default-route, storage on front0"),
        ("front-end-only", "front0", True, None),
        ("storage-nic", "stor0", True, "storage on stor0"),
    ],
)
def test_socket_addresses_keep_off_never_paths_unless_the_front_end_is_allowed(
    niql_path_rules, tmp_path, shape, netdev, frontend, refused
) -> None:
    root, addresses = _host(tmp_path, shape)
    assert _REFUSED_PATH(addresses[netdev], frontend, root) == refused


@pytest.mark.parametrize(
    "flags, rules, refused, frontend_refused",
    [
        (0x0, (), None, None),
        (0x10, ("default-route",), "default-route on dev0", None),
        # A storage check that could not run: never admitted, even as the front end.
        (0x10000, ("unchecked",), "unchecked on dev0", "unchecked on dev0"),
        (
            0x10010,
            ("default-route", "unchecked"),
            "default-route, unchecked on dev0",
            "default-route, unchecked on dev0",
        ),
    ],
)
def test_a_path_whose_storage_check_could_not_run_is_refused(
    monkeypatch, flags, rules, refused, frontend_refused
) -> None:
    def path_rules(root, address, netdev, size, out):
        netdev.value = b"dev0"
        out._obj.value = flags
        return 0

    helper = SimpleNamespace(path_rules=path_rules)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: helper)
    assert _remote_wake.path_rules("10.9.0.5") == ("dev0", rules)
    assert _REFUSED_PATH("10.9.0.5") == refused
    assert _REFUSED_PATH("10.9.0.5", allow_frontend=True) == frontend_refused


def test_paths_a_storage_scan_could_not_hold_are_refused(niql_path_rules, tmp_path) -> None:
    """NIQL's scan holds 256 file system servers; with one more, a path it did not find on its
    way to a server is unchecked, never clean, and no socket uses it."""
    root, addresses = _host(tmp_path, "ib-rails")
    with open(os.path.join(root, "proc/self/mountinfo"), "a") as handle:
        for i in range(257):
            handle.write(
                f"{40 + i} 1 0:{100 + i} / /m{i} rw - nfs4 s{i}:/x rw,"
                f"addr=10.50.{i // 200}.{i % 200 + 1}\n"
            )
    assert _remote_wake.path_rules(addresses["ib0"], root) == ("ib0", ("unchecked",))
    assert _REFUSED_PATH(addresses["ib0"], True, root) == "unchecked on ib0"
    # The servers' path itself was found: the front end, which the switch still admits.
    assert _REFUSED_PATH(addresses["front0"], True, root) is None


def test_an_address_no_device_holds_or_routes_is_refused(niql_path_rules, tmp_path) -> None:
    root = tmp_path / "empty"
    root.mkdir()
    (root / "niql-ifaddrs").write_text("")
    assert _REFUSED_PATH("192.0.2.9", True, str(root)) == "no network device holds or routes it"


def test_the_leaders_connection_leaves_from_the_kernels_source_or_its_vrf(
    niql_path_rules, tmp_path
) -> None:
    def source(netdev):
        # The kernel's route: its source address, and the device it leaves through, here the one
        # that holds that address.
        return lambda peer, **route: (addresses[netdev], netdev)

    root, addresses = _host(tmp_path, "ib-rails")
    # The kernel's source towards a peer on the IPoIB rail is ib0's; towards one only the default
    # route reaches, the front end's.
    assert _REFUSED_EGRESS("172.16.1.9", None, False, root, source("ib0")) is None
    assert _REFUSED_EGRESS("10.70.0.5", None, False, root, source("front0")) == (
        "default-route, storage on front0"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, source("front0")) is None
    # A connection bound inside its VRF leaves from its rail VF's address, whatever the kernel
    # would pick for an unbound one.
    root, addresses = _host(tmp_path, "roce-vrf")
    front_end = source("front0")
    assert _REFUSED_EGRESS("10.40.4.1", "10.40.3.222", False, root, front_end) is None
    assert _REFUSED_EGRESS("10.40.4.1", None, False, root, front_end) == (
        "default-route, storage on front0"
    )

    # Its VRF's table routes it, through any device of the VRF, and so does a rule that selects by
    # its source: the screen asks for that route through the VRF device, from the bound address,
    # and judges the device it leaves through by NIQL's rules too.
    def vrf_route(netdev, from_bound=None):
        def route(peer, *, port=0, oif=None, src=None):
            assert oif == "plane1"
            if from_bound is not None and src == "10.40.3.222":
                return addresses["rail1v0"], from_bound  # a rule for the bound source
            return addresses["rail1v0"], netdev

        return route

    bound = ("10.40.4.1", "10.40.3.222", False, root)
    assert _REFUSED_EGRESS(*bound, vrf_route("rail1v0"), oif="plane1") is None
    assert _REFUSED_EGRESS(*bound, vrf_route("stor1"), oif="plane1") == "storage, lnet on stor1"
    # A rule for the bound source, ahead of the VRF's own, sends the connection out the storage
    # port, though the VRF's table alone would take the rail. Fail-before: the route was asked
    # without the source, so the screen judged the rail.
    assert _REFUSED_EGRESS(*bound, vrf_route("rail1v0", from_bound="stor1"), oif="plane1") == (
        "storage, lnet on stor1"
    )


def test_the_kernels_source_for_a_connection(niql_path_rules) -> None:
    assert _remote_wake.egress_address("127.0.0.1") == ("127.0.0.1", "lo")
    # The same lookup asked with a bound source (the helper's niql_remote_egress_route_from).
    assert _remote_wake.egress_address("127.0.0.1", src="127.0.0.1") == ("127.0.0.1", "lo")


class _EgressLib:
    """NIQL's TCP route query (``niql_remote_egress_route``): records each query, and answers
    ``result``, the source address and the device the route leaves through. The same query with
    a bound source (``niql_remote_egress_route_from``) is recorded with that source. Its earlier
    form, ``niql_remote_egress_tcp``, answers the source alone."""

    # NIQL's card rules (niql_remote_path_rules, niql_remote_netdev_rules), which a case sets.
    path_rules: Callable[..., int]
    netdev_rules: Callable[..., int]

    def __init__(
        self, result: int = 0, source: bytes = b"10.0.0.7", device: bytes = b"rail0"
    ) -> None:
        self.result, self.source, self.device = result, source, device
        self.queries: list = []

    def egress_route(self, peer, port, oif, out):
        self.queries.append((peer, port, oif))
        if self.result >= 0:
            out._obj.src, out._obj.dev = self.source, self.device
        return self.result

    def egress_route_from(self, peer, port, oif, src, out):
        self.queries.append((peer, port, oif, src))
        if self.result >= 0:
            out._obj.src, out._obj.dev = self.source, self.device
        return self.result

    def egress_tcp(self, peer, port, oif, src, cap):
        self.queries.append((peer, port, oif))
        if self.result >= 0:
            src.value = self.source
        return self.result


def test_the_route_query_asks_for_tcp_with_the_port_and_device(monkeypatch) -> None:
    """The source and the device the route leaves through come from NIQL's TCP route query, with
    the destination port and the device to leave through when the caller has them (0 and none
    otherwise), and the route screen passes them on. Fail-before: the screen asked by address
    alone, with a connected UDP socket."""
    lib = _EgressLib()
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    route = ("10.0.0.7", "rail0")
    assert _remote_wake.egress_address("10.0.0.9", port=4791, oif="rail0") == route
    assert _remote_wake.egress_address("10.0.0.9") == route
    assert lib.queries == [(b"10.0.0.9", 4791, b"rail0"), (b"10.0.0.9", 0, None)]
    monkeypatch.setattr(_remote_wake, "path_rules", Mock(return_value=("rail0", ())))
    assert _REFUSED_EGRESS("10.0.0.9", port=4791, oif="rail0") is None
    assert lib.queries[-1] == (b"10.0.0.9", 4791, b"rail0")
    _remote_wake.path_rules.assert_called_once_with("10.0.0.7", None)


def test_a_bound_connections_route_query_carries_its_source(monkeypatch) -> None:
    """A socket bound inside its VRF is routed from the address it binds, so a policy rule that
    selects by source applies to it: the screen asks NIQL's TCP route query with that source
    (``niql_remote_egress_route_from``), through the VRF device and by the port, and judges the
    bound address's own device. An unbound one is asked as before, without a source. Fail-before:
    the bound connection's route was asked without its source."""
    lib = _EgressLib(source=b"10.0.0.7", device=b"rail0")
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _remote_wake.egress_address("10.0.0.9", port=4791, oif="vrf_r1", src="10.0.0.7") == (
        "10.0.0.7",
        "rail0",
    )
    assert lib.queries == [(b"10.0.0.9", 4791, b"vrf_r1", b"10.0.0.7")]
    monkeypatch.setattr(_remote_wake, "path_rules", Mock(return_value=("rail0", ())))
    assert _REFUSED_EGRESS("10.0.0.9", "10.0.0.7", port=4791, oif="vrf_r1") is None
    assert lib.queries[-1] == (b"10.0.0.9", 4791, b"vrf_r1", b"10.0.0.7")
    _remote_wake.path_rules.assert_called_once_with("10.0.0.7", None)


@pytest.mark.parametrize(
    "code, refused",
    [
        (errno.ENETUNREACH, f"no path to 10.70.0.5 ({os.strerror(errno.ENETUNREACH)})"),
        (errno.ENODEV, "no network device holds or routes it"),
        (
            errno.EINVAL,
            f"not screened (niql_remote_egress_route_from: {os.strerror(errno.EINVAL)})",
        ),
    ],
    ids=["no_route", "not_a_device", "no_answer"],
)
def test_a_bound_connections_failed_route_query_refuses_it(monkeypatch, code, refused) -> None:
    """The route query of a connection bound inside its VRF fails: the screen refuses the
    connection as it refuses an unbound one's, and an unscreened answer names the query with the
    source. Fail-before: the bound connection's route was asked without its source."""
    lib = _EgressLib(result=-code)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", oif="vrf_r1") == refused
    assert lib.queries == [(b"10.70.0.5", 0, b"vrf_r1", b"172.16.1.5")]


def test_a_kernel_without_the_tcp_route_query_logs_the_udp_answer_once(monkeypatch) -> None:
    """A kernel before 4.17 cannot look up a TCP route by port: NIQL answers with the route for
    the destination alone (1), which a connected UDP socket's source follows; the screen uses
    that answer, and the process says so once. Fail-before: there was no TCP query to fall back
    from, and nothing said which query answered."""
    from tensorrt_llm.logger import logger

    lib = _EgressLib(result=1)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    _remote_wake._udp_route_query_noted.cache_clear()
    try:
        assert [_remote_wake.egress_address("10.0.0.9") for _ in range(2)] == [
            ("10.0.0.7", "rail0")
        ] * 2
    finally:
        _remote_wake._udp_route_query_noted.cache_clear()
    info.assert_called_once_with(
        "MPI idle notification: this kernel cannot route by TCP port (before 4.17); "
        "the route screen used the route for the destination alone"
    )


@pytest.mark.parametrize(
    "device, frontend, refused",
    [
        ("ib0", False, None),
        ("stor1", False, "storage, lnet on stor1"),
        ("front0", False, "default-route on front0"),
        ("front0", True, None),
        ("stor1", True, "storage, lnet on stor1"),
    ],
)
def test_an_unpinned_route_is_judged_by_the_device_it_leaves_through(
    monkeypatch, device, frontend, refused
) -> None:
    """A route's source address can sit on an allowed card while the route leaves through another
    device, such as a storage port: a rule or a route's preferred source names that address, or a
    VRF's table routes a connection bound inside it through another of its devices. The screen
    judges the device the route leaves through by the same rules, and refuses the route, naming
    that device; the front-end switch admits a front end there as it does for a source address.
    Fail-before ("stor1", "front0" without the switch): the screen judged the source's device
    alone and admitted the route; then it still did so for a connection bound inside its VRF."""
    flags = {"ib0": 0x0, "stor1": 0x60, "front0": 0x10}
    lib = _EgressLib(source=b"172.16.1.5", device=device.encode())

    def path_rules(root, address, netdev, size, out):
        netdev.value, out._obj.value = b"ib0", flags["ib0"]
        return 0

    def netdev_rules(root, netdev, out):
        out._obj.value = flags[netdev.decode()]
        return 0

    lib.path_rules, lib.netdev_rules = path_rules, netdev_rules
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", None, frontend) == refused
    # Bound inside its VRF, the connection takes the VRF's route from the address it binds, asked
    # through the VRF device with that source.
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", frontend, oif="vrf_r1") == refused
    assert lib.queries[-1] == (b"10.70.0.5", 0, b"vrf_r1", b"172.16.1.5")
    # A bound source without its VRF is judged by its own device alone: no route is asked for.
    asked = len(lib.queries)
    assert _REFUSED_EGRESS("10.70.0.5", "172.16.1.5", frontend) is None
    assert len(lib.queries) == asked


def test_a_route_device_whose_name_is_not_utf8_is_judged_by_its_own_bytes(monkeypatch) -> None:
    """NIQL names the device a route leaves through in bytes. Decoded with the file-system codec,
    the name reaches NIQL's rules as the same bytes, so a storage port with such a name is still
    refused, by its name. Fail-before: the device's name was decoded as UTF-8, and a name that is
    not raised UnicodeDecodeError out of the screen."""
    odd = b"stor\xff1"
    lib = _EgressLib(source=b"172.16.1.5", device=odd)
    judged = []

    def path_rules(root, address, netdev, size, out):
        netdev.value, out._obj.value = b"ib0", 0x0
        return 0

    def netdev_rules(root, netdev, out):
        judged.append(netdev)
        out._obj.value = 0x60 if netdev == odd else 0x0
        return 0

    lib.path_rules, lib.netdev_rules = path_rules, netdev_rules
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", None, False) == f"storage, lnet on {os.fsdecode(odd)}"
    assert judged == [odd]


@pytest.mark.parametrize("shape, netdev", sorted(_RULES))
def test_never_rules_by_device_name_agree_with_the_rules_by_address(
    niql_path_rules, tmp_path, shape, netdev
) -> None:
    """NIQL judges a device named directly, such as the one a route leaves through, as it judges
    the device that holds an address."""
    root, _ = _host(tmp_path, shape)
    assert _remote_wake.netdev_rules(netdev, root) == _RULES[(shape, netdev)]


def test_a_route_through_a_never_device_is_refused_by_that_devices_name(
    niql_path_rules, tmp_path
) -> None:
    """Over NIQL's own rules on a host shape: a route whose source is ib0's address but which
    leaves through the storage port, or LNet's VLAN even with the front end allowed, is refused,
    naming that device; a device this host does not have cannot be judged, and is refused too."""
    root, addresses = _host(tmp_path, "ib-rails")

    def route(device):
        return lambda peer, **query: (addresses["ib0"], device)

    assert _REFUSED_EGRESS("172.16.1.9", None, False, root, route("ib0")) is None
    assert _REFUSED_EGRESS("10.30.0.9", None, False, root, route("stor1")) == (
        "storage, lnet on stor1"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, route("front0")) is None
    assert _REFUSED_EGRESS("10.70.0.5", None, True, root, route("front0.160")) == (
        "lnet on front0.160"
    )
    assert _REFUSED_EGRESS("10.70.0.5", None, False, root, route("eth9")).startswith(
        "the route's device eth9 is not screened (niql_remote_netdev_rules: "
    )


def _unscreened_answer(code: int) -> str:
    return f"not screened (niql_remote_egress_route: {os.strerror(code)})"


@pytest.mark.parametrize(
    "code, oif, refused",
    [
        (errno.ENETUNREACH, None, f"no path to 10.70.0.5 ({os.strerror(errno.ENETUNREACH)})"),
        (errno.ENODEV, "rail9", "no network device holds or routes it"),
        (errno.EADDRNOTAVAIL, None, _unscreened_answer(errno.EADDRNOTAVAIL)),
        (errno.EPROTO, None, _unscreened_answer(errno.EPROTO)),
    ],
    ids=["no_route", "not_a_device", "no_source_address", "no_answer"],
)
def test_a_failed_route_query_refuses_the_connection(monkeypatch, code, oif, refused) -> None:
    """NIQL's TCP route query fails: the screen refuses the connection as before. A peer without
    a route is named; a device that is not one, a route without a source address and a reply
    that is not an answer are unscreened. Fail-before: the screen took no device and asked
    NIQL's UDP query."""
    lib = _EgressLib(result=-code)
    monkeypatch.setattr(_remote_wake, "remote_library", lambda: lib)
    assert _REFUSED_EGRESS("10.70.0.5", oif=oif) == refused
    assert lib.queries == [(b"10.70.0.5", 0, None if oif is None else oif.encode())]


def test_what_niql_cannot_judge_is_refused(niql_path_rules, tmp_path, monkeypatch) -> None:
    root, addresses = _host(tmp_path, "ib-rails")
    assert _REFUSED_PATH("fe80::1", True, root) == "not IPv4, so not screened"


@pytest.mark.parametrize("code", [errno.ENETUNREACH, errno.EHOSTUNREACH])
def test_a_peer_without_a_path_is_refused_with_its_errno(code) -> None:
    """The leader's connection to a peer it has no path to is refused, naming the peer."""

    def unreachable(peer, **route):
        raise OSError(code, f"niql_remote_egress_tcp: {os.strerror(code)}")

    assert _REFUSED_EGRESS("10.70.0.5", egress=unreachable) == (
        f"no path to 10.70.0.5 ({os.strerror(code)})"
    )


def test_a_helper_that_cannot_load_refuses_every_socket(tmp_path, monkeypatch) -> None:
    """A helper that cannot load screens nothing, so no socket path is allowed."""

    def unloadable(path):
        raise OSError(f"{path}: undefined symbol: niql_remote_path_rules")

    monkeypatch.setattr(_remote_wake, "_load", unloadable)
    root, addresses = _host(tmp_path, "ib-rails")
    refused = _REFUSED_PATH(addresses["ib0"], True, root)
    assert refused.startswith("not screened (") and "niql_remote_path_rules" in refused
    assert (
        _REFUSED_EGRESS(
            "172.16.1.9", None, True, root, lambda peer, **route: (addresses["ib0"], "ib0")
        )
        == refused
    )


@pytest.mark.parametrize(
    "shape, front_end, card, address",
    [
        ("ib-rails", "198.51.100.5", "mlx5_0", "172.16.1.5"),
        ("roce-vrf", "198.51.100.41", "mlx5_8", "10.40.3.222"),
    ],
)
@pytest.mark.parametrize("remote", ["auto", "tcp"])
def test_a_front_end_map_entry_is_refused_and_tcp_takes_the_fabric_cards_address(
    niql_path_rules, monkeypatch, tmp_path, shape, front_end, card, address, remote
) -> None:
    """A follower on InfiniBand or RoCE rails whose map entry is the front end.

    The entry is refused: the card that holds it is the front end's, which the
    rule never admits. The follower's socket address is its fabric card's (its
    IPoIB address, or its rail function's), which NIQL's never rules pass on
    this host, so TCP has a fabric address too, also where every remote
    follower needs its socket (``TLLM_MPI_IDLE_NOTIFICATION_REMOTE=tcp``).
    """
    import functools
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    root, addresses = _host(tmp_path, shape)
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], [remote, remote]],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": front_end}))
    monkeypatch.setattr(
        runtime.remote_wake,
        "refused_path",
        functools.partial(_REFUSED_PATH, sys_root=root),
    )
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    if shape == "ib-rails":
        fabric = _card(card, tier=2, netdevs=("ib0",))
    else:
        fabric = _card(card, link="roce", tier=2, address=address, netdevs=("rail1v0",))
    front = _card("mlx5_3", netdevs=("front0",), **dict(_FRONT_END, address=front_end))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(fabric, front, choice=card))
    )
    # NIQL describes the InfiniBand rail's port with its IPoIB interface's address.
    _described(monkeypatch, {(fabric.device, fabric.port): addresses.get("ib0", "")})
    sockets = MagicMock()
    monkeypatch.setattr(runtime.socket, "socket", sockets)
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._address, result._card[0]) == (address, card)
    # Nothing is bound here (NIQL's TCP endpoint binds the card's address at setup), and a refused
    # entry never is.
    sockets.return_value.__enter__.return_value.bind.assert_not_called()
    assert _address_lines(log) == [
        (
            "info",
            f"MPI idle notification: rank 1's socket address is {address}, from its card {card} "
            f"(tier 2); its address-map entry {front_end} is refused (on mlx5_3, not this rank's "
            "card: default-route)",
        )
    ]


@pytest.mark.parametrize("frontend", ["0", "1"])
def test_a_front_end_only_host_needs_the_operators_opt_in(
    niql_path_rules, monkeypatch, tmp_path, frontend
) -> None:
    """No fabric card, and one front end that also reaches the NFS and CIFS servers.

    A map entry that names the front end is refused, as without the opt-in.
    With it, the follower takes its route to the leader's host, which NIQL's
    never rules allow only because the opt-in allows the front end.
    """
    import functools

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    root, addresses = _host(tmp_path, "front-end-only")
    # The leader's value counts: this follower leaves the switch unset.
    wakes = [
        (frontend, "leader"),
        (*_WAKE_DEFAULTS, "worker"),
    ]
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"], wakes],
        lambda failure: [(None, False), failure],
    )
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setenv(
        "TLLM_MPI_IDLE_NOTIFICATION_ADDRESSES", json.dumps({"worker": "198.51.100.103"})
    )
    monkeypatch.setattr(
        runtime.remote_wake,
        "refused_path",
        functools.partial(_REFUSED_PATH, sys_root=root),
    )
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    # The host's one RDMA function is the front end's.
    front = _card("mlx5_0", netdevs=("front0",), **dict(_FRONT_END, address="198.51.100.103"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(front, why="default-route"))
    )
    _described(monkeypatch, {})
    monkeypatch.setattr(runtime.socket, "socket", Mock(side_effect=AssertionError("a socket")))
    monkeypatch.setattr(runtime.socket, "gethostbyname", Mock(return_value="198.51.100.1"))
    monkeypatch.setattr(runtime, "_route_source", Mock(return_value="198.51.100.103"))
    log = _log_levels(monkeypatch)
    result = runtime.prepare_idle_notification(executor)
    refused = (
        "its address-map entry 198.51.100.103 is refused (on mlx5_0, not this rank's card: "
        "default-route); no fabric card for its GPU (default-route)"
    )
    if frontend == "1":
        assert isinstance(result, IdleNotificationRuntime)
        assert (result._address, result._allow_frontend, result._card) == (
            "198.51.100.103",
            True,
            None,
        )
        assert _address_lines(log) == [
            (
                "info",
                "MPI idle notification: rank 1's socket address is 198.51.100.103, from its route "
                "to the leader's host leader (198.51.100.1), under "
                f"TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1; {refused}",
            )
        ]
    else:
        assert result is None
        runtime._route_source.assert_not_called()
        assert log.info.call_args_list[-1].args[0] == (
            f"MPI idle notification inactive (auto): rank 1: {refused}; "
            "TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP=1 allows the front end; keeping existing wait"
        )


def test_one_rdma_follower_and_one_tcp_follower_share_a_group(monkeypatch) -> None:
    """Follower 1's map entry was refused, so it has no socket address and receives over RDMA;
    follower 2 has no fabric card and reads its TCP channel on an allowed address."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    egress = Mock(return_value=None)
    monkeypatch.setattr(runtime.remote_wake, "refused_egress", egress)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank == 2 else None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            address_note="its socket address is on a never path (default-route on front0)"
            if rank == 1
            else None,
            addressless=(1,),
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(3, run)
    assert [transport for transport, _ in results] == ["rdma+tcp", "rdma", "tcp"]
    assert [result for _, result in results] == [(["request"], 1), ([], 1), ([], 1)]
    # The leader checked its connection to follower 2's address, then the port its listener took,
    # before it dialed.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", None, False), {}),
        (("127.0.0.1", None, False), {"port": 40002}),
    ]
    assert all(channel.closed for channel in fabric.channels)


def test_a_refused_leader_path_keeps_the_existing_wait_not_zeromq_queue(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.logger import logger

    fabric = _FakeNiql(reasons={2: "not-fabric"})
    _use_fake_niql(monkeypatch, fabric)
    monkeypatch.setattr(
        runtime.remote_wake, "refused_egress", Mock(return_value="default-route on front0")
    )
    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    world = _ThreadWorld(3)
    tiers = [runtime.WakeTier.REMOTE] * 3

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank), "127.0.0.1" if rank else None, tiers, None, remote=("rdma", "tcp")
        )
        executor = _remote_executor(rank)
        executor._idle_notification_runtime = worker
        with worker.worker(executor):
            seen = (
                executor.request_broadcaster.idle_notification,
                executor._idle_notification_runtime,
            )
        return seen

    assert _run_ranks(3, run) == [(None, None)] * 3
    inactive = [call.args[0] for call in info.call_args_list if "inactive" in call.args[0]]
    # The screen by the port follower 2's listener took refuses it; the one without a port is
    # only logged.
    assert (
        inactive
        == [
            "MPI idle notification inactive (auto): remote follower 2 has neither RDMA nor a socket "
            "(rdma: not-fabric: no fabric evidence found; tcp: the leader's path to it is a never "
            "path by the port it listens on (default-route on front0)); keeping existing wait"
        ]
        * 3
    )


def test_the_front_end_switch_is_checked_on_every_rank_and_without_mpi(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        0,
        [["auto", "auto"], ["auto", "auto"], [_WAKE_DEFAULTS, ("yes",)]],
    )
    with pytest.raises(ValueError, match="front-end socket notices must be 0 or 1 on every rank"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()
    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [])
    executor.dist = object()
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION_FRONTEND_TCP", "on")
    with pytest.raises(ValueError, match="front-end socket notices must be 0 or 1"):
        runtime.prepare_idle_notification(executor)
    comm.allgather.assert_not_called()


def _remote_library_or_skip():
    return _helper_or_skip(_remote_wake.remote_library, "NIQL's helper")


def test_rdma_binding_structures_match_the_helper() -> None:
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    lib = _remote_library_or_skip()
    assert lib.reason_name(0) == b"ok" and lib.transport_name(1) == b"verbs"
    # A TCP-only sending endpoint opens on any host; the helper reports the
    # sizes it copied, which equal its own structures' when they match ours.
    # Each buffer really has the 64 spare bytes its size claims, so a helper
    # whose structure has grown past ours writes into them, not past the end.
    options = remote_wake._DomainOptions(
        size=ctypes.sizeof(remote_wake._DomainOptions),
        transports=remote_wake._TCP,
        cpu=-1,
        comp_vector=-1,
        gid_index=-1,
        rnr_retry=-1,
        ack_timeout=-1,
        retry_cnt=-1,
    )
    domain, endpoint = ctypes.c_void_p(), ctypes.c_void_p()
    assert lib.domain_open(ctypes.byref(options), ctypes.byref(domain)) == 0
    try:
        info_buffer = (ctypes.c_uint8 * (ctypes.sizeof(remote_wake._Info) + 64))()
        info = remote_wake._Info.from_buffer(info_buffer)
        info.size = ctypes.sizeof(info_buffer)
        assert lib.domain_info(domain, ctypes.byref(info)) == 0
        assert info.size == ctypes.sizeof(remote_wake._Info), info.size
        assert lib.open_ep(domain, remote_wake._ROLE_SEND, None, ctypes.byref(endpoint)) == 0
        stats_buffer = (ctypes.c_uint8 * (ctypes.sizeof(remote_wake._Stats) + 64))()
        stats = remote_wake._Stats.from_buffer(stats_buffer)
        stats.size = ctypes.sizeof(stats_buffer)
        assert lib.stats_get(endpoint, ctypes.byref(stats)) == 0
        assert stats.size == ctypes.sizeof(remote_wake._Stats), stats.size
        assert lib.flush(endpoint, 0) == -errno.ENOTCONN
    finally:
        if endpoint.value is not None:
            lib.close(endpoint)
        lib.domain_close(domain)


def test_rdma_domain_without_its_helper_says_so(monkeypatch, tmp_path) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setenv("TLLM_REMOTE_WAKE_LIBRARY", str(tmp_path / "missing.so"))
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain("127.0.0.1", receiver=True)
    assert raised.value.reason == "no-helper"


def test_rdma_domain_says_why_verbs_cannot_serve(tmp_path) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    with pytest.raises(remote_wake.RdmaUnavailable) as raised:
        remote_wake.RdmaDomain(
            "127.0.0.1", receiver=True, verbs_lib=str(tmp_path / "libibverbs.so.1")
        )
    # The memlock check comes first; without the header at build time the
    # helper has no VERBS backend at all.
    assert raised.value.reason in ("library", "memlock", "not-built")


class _SendLib:
    """NIQL's send for one channel: ``send_nowait`` returns ``result``, ``send_by`` returns
    ``finish`` (an RDMA queue that is still full returns -EAGAIN again), and ``send_complete``
    returns ``complete`` (by default ``finish``)."""

    def __init__(self, result: int, finish: int = 0, complete: int | None = None) -> None:
        self.result, self.finish = result, finish
        self.complete = finish if complete is None else complete
        self.calls: list = []

    def send_nowait(self, ep, data, length):
        self.calls.append(("send_nowait", bytes(data)))
        return self.result

    def send_complete(self, ep, deadline):
        self.calls.append(("send_complete", deadline))
        return self.complete

    def send_by(self, ep, data, length, deadline):
        self.calls.append(("send_by", bytes(data), deadline))
        return self.finish


def _channel_on(lib):
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    channel = object.__new__(remote_wake.Channel)
    channel._lib, channel._ep = lib, ctypes.c_void_p(1)
    return channel


@pytest.mark.parametrize(
    "result, finish, calls",
    [
        (0, 0, []),
        (20, 0, ["send_complete"]),
        (-errno.EAGAIN, 0, ["send_by"]),
        (-errno.EAGAIN, 20, ["send_by", "send_complete"]),
    ],
    ids=["whole", "torn", "refused", "refused_then_torn"],
)
def test_a_channel_sends_without_waiting_then_finishes_what_is_left(
    monkeypatch, result, finish, calls
) -> None:
    """D-4: one send that never waits; a TCP frame the kernel took none of goes by
    niql_remote_send_by, and one left torn by either send is finished by niql_remote_send_complete,
    the rest before anything else. Every call that can wait has the one deadline, _FINISH_S away.
    Fail-before: they waited with no deadline."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    monkeypatch.setattr(remote_wake, "time", SimpleNamespace(monotonic=lambda: 100.0))
    lib = _SendLib(result, finish, complete=0)
    _channel_on(lib).send(b"sealed notice")
    assert [call[0] for call in lib.calls] == ["send_nowait", *calls]
    assert lib.calls[0][1] == b"sealed notice"
    deadline = int((100.0 + remote_wake._FINISH_S) * 1e9)
    assert [call[-1] for call in lib.calls[1:]] == [deadline] * len(calls)
    if "send_by" in calls:
        assert lib.calls[1][1] == b"sealed notice"  # the whole frame, on the path that can wait


@pytest.mark.parametrize(
    "result, finish, complete, error",
    [
        (-errno.ECONNRESET, 0, 0, ConnectionResetError),
        (-errno.EAGAIN, -errno.EAGAIN, 0, BlockingIOError),
        (20, 0, -errno.ETIMEDOUT, TimeoutError),
        (-errno.EAGAIN, -errno.ETIMEDOUT, 0, TimeoutError),
        (-errno.EAGAIN, 20, -errno.ETIMEDOUT, TimeoutError),
    ],
    ids=[
        "failed",
        "rdma_queue_full",
        "torn_past_deadline",
        "refused_past_deadline",
        "refused_then_torn_past_deadline",
    ],
)
def test_a_channel_send_raises_what_it_cannot_send(result, finish, complete, error) -> None:
    """A failed endpoint raises at once; an RDMA send queue that is still full raises too, since
    niql_remote_send_by returns -EAGAIN again (VERBS never waits). A TCP frame not sent whole by
    its deadline raises TimeoutError: one torn, one with nothing of it written, or one that
    niql_remote_send_by left torn and niql_remote_send_complete could not finish by then."""
    lib = _SendLib(result, finish, complete)
    with pytest.raises(error):
        _channel_on(lib).send(b"sealed notice")


def test_the_send_keeps_the_gil_and_what_finishes_it_releases_it() -> None:
    """niql_remote_send_nowait never waits, so it keeps the GIL (ctypes.PyDLL), as the node
    publish does; niql_remote_send_by and niql_remote_send_complete can wait, so they release it.
    niql_remote_send_by returns an int64, as niql_remote_send_nowait does (> 0: bytes of a torn
    frame). niql_remote_send, which waits with no deadline, is not bound."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    releases = {name: entry[2] for name, entry in remote_wake._SIGNATURES.items()}
    assert releases["niql_remote_send_nowait"] is False
    assert releases["niql_remote_send_by"] is True
    assert releases["niql_remote_send_complete"] is True
    assert "niql_remote_send" not in releases
    assert remote_wake._SIGNATURES["niql_remote_send_by"][0] is ctypes.c_int64


class _InfoLib:
    """NIQL's ``niql_remote_info`` for one channel: an RDMA endpoint when ``tcp_pin`` is 0, else a
    TCP endpoint whose pin is ``tcp_pin`` for the reason ``why``."""

    def __init__(self, tcp_pin: int, why: int) -> None:
        self.tcp_pin, self.why = tcp_pin, why

    def info_get(self, ep, out) -> int:
        info = out._obj
        info.transport = 2 if self.tcp_pin else 1
        info.tcp_pin, info.tcp_pin_why = self.tcp_pin, self.why
        return 0

    def transport_name(self, transport: int) -> bytes:
        return {1: b"verbs", 2: b"tcp"}[transport]


@pytest.mark.parametrize("pair", ["loads", "refused"])
@pytest.mark.parametrize(
    "tcp_pin, why, name",
    [(0, 0, ""), (1, 0, "ok"), (-1, 10, "connect")],
    ids=["rdma", "pinned", "fell_back"],
)
def test_channel_info_reads_the_pin_reason_only_when_a_pin_was_asked(
    monkeypatch, pair, tcp_pin, why, name
) -> None:
    """An endpoint that asked for no pin, every RDMA endpoint among them, never loads the pair
    library, so a helper whose pair library this build refuses still opens RDMA followers. An
    asked pin's reason is best-effort: its number when the pair library is refused."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    names = {0: b"ok", 10: b"connect"}
    library = (
        Mock(return_value=SimpleNamespace(pair_pin_why_name=names.__getitem__))
        if pair == "loads"
        else Mock(side_effect=OSError("the helper's pair library is refused"))
    )
    monkeypatch.setattr(remote_wake, "pair_library", library)

    info = _channel_on(_InfoLib(tcp_pin, why)).info()

    assert info["transport"] == ("tcp" if tcp_pin else "verbs")
    assert info["tcp_pin"] == tcp_pin
    if tcp_pin:
        assert info["tcp_pin_why"] == (name if pair == "loads" else str(why))
    else:
        assert info["tcp_pin_why"] == "" and library.call_count == 0


# ---------------------------------------------------------------------------
# The leader's notices sealed ahead and sent in one wake group call.


def test_open_epoch_runs_on_the_leader_right_before_its_fetch() -> None:
    calls = []
    notification = IdleRequestNotification(
        lambda notice: calls.append(("send", notice)),
        None,
        4,
        open_epoch=lambda epoch: calls.append(("open", epoch)),
    )

    def fetch():
        calls.append(("fetch",))
        return ["request"]

    for _ in range(2):
        assert notification.count(0, [], lambda count: count, fetch) == (["request"], 1)
    assert calls == [
        ("open", 0),
        ("fetch",),
        ("send", (0, True, 1)),
        ("open", 1),
        ("fetch",),
        ("send", (1, True, 1)),
    ]


def test_open_epoch_does_not_run_on_a_follower_or_a_busy_leader() -> None:
    opened = []
    follower = IdleRequestNotification(
        None, lambda: (0, True, 2), 4, open_epoch=lambda epoch: opened.append(epoch)
    )
    assert follower.count(1, [], lambda count: -1, None) == ([], 2)
    leader = IdleRequestNotification(Mock(), None, 4, open_epoch=lambda epoch: opened.append(epoch))
    assert leader.count(0, ["queued"], lambda count: count, Mock()) == (["queued"], 1)
    assert opened == []


def test_a_failed_open_epoch_fails_the_fetch_and_tells_the_followers() -> None:
    sent = []
    fetch = Mock()

    def open_epoch(epoch):
        raise OSError(errno.EIO, "sealing failed")

    notification = IdleRequestNotification(sent.append, None, 4, open_epoch=open_epoch)
    with pytest.raises(OSError, match="sealing failed"):
        notification.count(0, [], lambda count: count, fetch)
    fetch.assert_not_called()
    assert sent == [(0, False, None)]


class _GroupLibrary:
    """Stands in for NIQL's wake group (``niql_wake_group_*``).

    ``create`` records the members; ``send`` reads each frame through its
    pointer, as the native call does, and records each endpoint's post, its
    result (``results``: endpoint index to the native result, 0 by default)
    and the word's value. It returns what the native call does: how many
    members did not take their frame whole, or failed their wake.
    """

    def __init__(self, results=None, woken=0) -> None:
        self.results = results or {}
        self.woken = woken
        self.calls = []
        self.members = None
        self.freed = 0

    def create(self, options, out):
        o = options._obj
        self.members = SimpleNamespace(
            eps=[o.eps[i] for i in range(o.n_eps)],
            fds=o.n_fds,
            words=[
                (o.words[i].word, o.words[i].waiters, o.words[i].flags) for i in range(o.n_words)
            ],
        )
        out._obj.value = 0x5000
        return 0

    def _word(self, value, results):
        if self.members.words:
            results[len(self.members.eps)] = self.woken
            return value
        return None

    def send(self, group, bufs, lens, value, results):
        import ctypes

        posted = []
        for i, endpoint in enumerate(self.members.eps):
            posted.append((endpoint, ctypes.string_at(bufs[i], lens[i])))
            results[i] = self.results.get(i, 0)
        self.calls.append(
            SimpleNamespace(kind="send", posted=posted, value=self._word(value, results))
        )
        failed_wake = bool(self.members.words) and self.woken < 0
        return sum(results[i] != 0 for i in range(len(self.members.eps))) + failed_wake

    def free(self, group):
        self.freed += 1


def _channel(endpoint: int, lib=None):
    """A follower's channel as the group sees it: its endpoint, and the calls that finish a send."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    channel = object.__new__(remote_wake.Channel)
    channel._ep = ctypes.c_void_p(endpoint)
    channel._lib = lib if lib is not None else _SendLib(0)
    return channel


@pytest.mark.parametrize("waiters", [0x64, None])
def test_group_sends_every_notice_and_the_node_value_in_one_call(monkeypatch, waiters) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    keys = [remote_wake.new_key() for _ in range(3)]
    followers = [(rank, _channel(0x1000 + rank), keys[rank - 1]) for rank in (1, 2, 3)]
    library = _GroupLibrary(woken=1)
    # A native node group's word has a waiter count; a Python group's has none.
    fanout = remote_wake.NoticeFanout(library, followers, (0x20, waiters))
    assert library.members.words == [(0x20, waiters, remote_wake._WAKE_STORE)]
    assert library.members.fds == 0
    prepared = remote_wake.notice_record(2, True, 0)
    fanout.prepare([prepared, remote_wake.notice_record(2, True, None)])
    # Every record sealed from here on: the prepared one goes out as it was sealed ahead.
    seal, sealed = remote_wake.seal, []

    def counted(key: bytes, record: bytes) -> bytes:
        sealed.append(record)
        return seal(key, record)

    monkeypatch.setattr(remote_wake, "seal", counted)
    fanout.send(prepared, 5)
    assert sealed == [], sealed
    # A record that was not prepared is sealed when it is sent, once for each follower.
    unprepared = remote_wake.notice_record(2, True, 7)
    fanout.send(unprepared, 6)
    assert sealed == [unprepared] * 3, sealed
    for call, record in zip(library.calls, (prepared, unprepared)):
        assert call.posted == [(0x1000 + rank, seal(keys[rank - 1], record)) for rank in (1, 2, 3)]
    assert [call.value for call in library.calls] == [5, 6]
    assert (fanout.publishes, fanout.wakes) == (2, 2)


def test_group_members_are_every_follower_in_rank_order() -> None:
    """RDMA and TCP followers alike are the group's endpoints, in rank order, and each endpoint
    gets its own follower's record. The order NIQL sends in within its one call (RDMA posts before
    TCP sends) is NIQL's own and is not checked here: this stand-in visits members in order."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    keys = [remote_wake.new_key() for _ in range(4)]
    followers = [(rank, _channel(0x1000 + rank), keys[rank - 1]) for rank in (1, 2, 3, 4)]
    library = _GroupLibrary()
    fanout = remote_wake.NoticeFanout(library, followers, None)
    assert library.members.eps == [0x1001, 0x1002, 0x1003, 0x1004]
    record = remote_wake.notice_record(4, True, 2)
    fanout.prepare([record])
    fanout.send(record)
    (call,) = library.calls
    assert [
        remote_wake.open_notice(keys[k], data, 4) for k, (_, data) in enumerate(call.posted)
    ] == [(4, True, 2)] * 4


@pytest.mark.parametrize(
    "result, finish",
    [(10, ["send_complete"]), (-errno.EAGAIN, ["send_by"])],
    ids=["torn", "refused"],
)
def test_group_finishes_a_torn_or_refused_tcp_frame(result, finish) -> None:
    """A TCP follower's frame the kernel took in part is finished by niql_remote_send_complete; one
    it took none of goes by niql_remote_send_by, the whole sealed notice. The others are
    untouched."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    libs = [_SendLib(0), _SendLib(0)]
    keys = [remote_wake.new_key() for _ in libs]
    followers = [
        (rank, _channel(0x1000 + rank, lib), key)
        for rank, (lib, key) in enumerate(zip(libs, keys), start=1)
    ]
    fanout = remote_wake.NoticeFanout(_GroupLibrary(results={1: result}), followers, None)
    record = remote_wake.notice_record(0, True, 1)
    fanout.send(record)
    assert libs[0].calls == []
    assert [call[0] for call in libs[1].calls] == finish
    if finish == ["send_by"]:
        assert libs[1].calls[0][1] == remote_wake.seal(keys[1], record)


def test_group_finishes_every_follower_by_one_deadline(monkeypatch) -> None:
    """The finishes of one fanout share one deadline, _FINISH_S from when they start: the call
    waits at most that long, however many followers need one. Fail-before: each waited with no
    deadline."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    clock = iter([100.0, 107.0])
    monkeypatch.setattr(remote_wake, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    libs = [_SendLib(0), _SendLib(0)]
    followers = [
        (rank, _channel(0x1000 + rank, lib), remote_wake.new_key())
        for rank, lib in enumerate(libs, start=1)
    ]
    library = _GroupLibrary(results={0: 10, 1: -errno.EAGAIN})
    remote_wake.NoticeFanout(library, followers, None).send(remote_wake.notice_record(0, True, 1))
    deadline = int((100.0 + remote_wake._FINISH_S) * 1e9)
    assert libs[0].calls == [("send_complete", deadline)]
    assert [call[0::2] for call in libs[1].calls] == [("send_by", deadline)]


def test_group_raises_a_failed_send_or_publish() -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    followers = [(rank, _channel(0x1000 + rank), remote_wake.new_key()) for rank in (1, 2)]
    record = remote_wake.notice_record(0, True, 1)
    library = _GroupLibrary(results={1: -errno.ECONNRESET})
    with pytest.raises(ConnectionResetError, match="niql_remote_send_nowait"):
        remote_wake.NoticeFanout(library, followers, None).send(record)
    # Every follower was still tried in the one call.
    assert len(library.calls[0].posted) == 2
    library = _GroupLibrary(woken=-errno.EFAULT)
    with pytest.raises(OSError) as raised:
        remote_wake.NoticeFanout(library, followers, (1, 2)).send(record, 3)
    assert raised.value.errno == errno.EFAULT


def test_group_finishes_every_follower_before_it_raises() -> None:
    """A follower whose send failed stops neither a later follower's torn frame nor the publish's
    count: the first failure is raised after them."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    libs = [_SendLib(0), _SendLib(0), _SendLib(0)]
    followers = [
        (rank, _channel(0x1000 + rank, lib), remote_wake.new_key())
        for rank, lib in enumerate(libs, start=1)
    ]
    library = _GroupLibrary(results={0: -errno.ECONNRESET, 1: 10}, woken=1)
    fanout = remote_wake.NoticeFanout(library, followers, (1, 2))
    with pytest.raises(ConnectionResetError, match="niql_remote_send_nowait"):
        fanout.send(remote_wake.notice_record(0, True, 1), 3)
    assert [call[0] for call in libs[1].calls] == ["send_complete"]
    assert libs[0].calls == libs[2].calls == []
    assert (fanout.publishes, fanout.wakes) == (1, 1)


def test_group_runs_no_python_per_follower_when_every_frame_went_whole(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    finished = []
    monkeypatch.setattr(remote_wake, "_finish_send", lambda *args: finished.append(args[2]))
    followers = [(rank, _channel(0x1000 + rank), remote_wake.new_key()) for rank in (1, 2, 3)]
    record = remote_wake.notice_record(0, True, 1)
    remote_wake.NoticeFanout(_GroupLibrary(), followers, None).send(record)
    assert finished == []
    # One torn frame: each follower's result is then looked at, the whole ones' doing nothing.
    remote_wake.NoticeFanout(_GroupLibrary(results={2: 10}), followers, None).send(record)
    assert finished == [0, 0, 10]


def test_group_closes_once() -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    library = _GroupLibrary()
    fanout = remote_wake.NoticeFanout(library, [(1, _channel(0x1001), b"k" * 32)], None)
    fanout.close()
    fanout.close()
    assert library.freed == 1


def test_group_binding_keeps_the_gil(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import remote_wake

    bound = []

    def bind(path, signatures, prefix):
        bound.append((path, signatures, prefix))
        return SimpleNamespace()

    monkeypatch.setattr(remote_wake, "bind_native", bind)
    monkeypatch.setenv("TLLM_REMOTE_WAKE_LIBRARY", "/opt/helper/libwake.so")
    remote_wake._load_group.cache_clear()
    try:
        remote_wake.group_library()
    finally:
        remote_wake._load_group.cache_clear()
    assert {path for path, _, _ in bound} == {"/opt/helper/libwake.so"}
    (group,) = bound
    # The third field is "releases the GIL".
    assert group[2] == "niql_wake_group_"
    assert all(spec[2] is False for spec in group[1].values())


def test_a_helper_that_lacks_a_bound_function_does_not_load(monkeypatch) -> None:
    """The remote tier binds every NIQL function it calls when it loads the helper, the TCP route
    query by source address (NIQL ABI 2.7, 1.0.0-rc8.32) among them: a helper that lacks one, as
    an older one does, is refused whole, and the error names the function."""
    from tensorrt_llm._torch.pyexecutor import cpu_wake, remote_wake

    missing = "niql_remote_egress_route_from"
    bound = {
        **remote_wake._SIGNATURES,
        **remote_wake._PATH_SIGNATURES,
        **remote_wake._TOPOLOGY_SIGNATURES,
    }
    assert missing in bound

    class Helper:
        """A library that exports every function the remote tier binds but ``missing``."""

        def __init__(self, path):
            for name in bound:
                if name != missing:
                    setattr(self, name, SimpleNamespace())

    # As bind_native reaches them: its own CDLL and PyDLL loads.
    monkeypatch.setattr(cpu_wake.ctypes, "CDLL", Helper)
    monkeypatch.setattr(cpu_wake.ctypes, "PyDLL", Helper)
    remote_wake._load.cache_clear()
    try:
        with pytest.raises(OSError, match=f"/x/libniql.so does not export {missing}"):
            remote_wake._load("/x/libniql.so")
    finally:
        remote_wake._load.cache_clear()


def _group_send_world(monkeypatch, send, library):
    """A three-rank RDMA world on the fake fabric whose leader's send is ``send``.

    Returns:
        The ranks' results and the groups the leader made, each with its log
        of ``prepare``, ``send`` and ``close`` calls.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    fabric = _FakeNiql()
    _use_fake_niql(monkeypatch, fabric)
    made = []

    class RecordingGroup:
        def __init__(self, library, followers, word):
            self.followers = followers
            self.word = word
            self.log = []
            made.append(self)

        def prepare(self, records):
            self.log.append(("prepare", list(records)))

        def send(self, record, value=0):
            self.log.append(("send", record))
            for _, channel, key in self.followers:
                channel.send(remote_wake.seal(key, record))

        def close(self):
            self.log.append(("close",))

    monkeypatch.setattr(remote_wake, "NoticeFanout", RecordingGroup)
    monkeypatch.setattr(remote_wake, "group_library", library)
    size = 3
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "192.0.2.1" if rank else None,
            tiers,
            None,
            remote=("rdma",),
            send=send,
        )
        executor = _remote_executor(rank)
        seen = []
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            for batch in (["first"], ["second", "third"]):
                seen.append(
                    notification.count(
                        rank,
                        [],
                        lambda count: comm.bcast(count),
                        (lambda b=batch: b) if rank == 0 else None,
                    )
                )
        return seen

    return _run_ranks(size, run), made


def test_auto_send_seals_ahead_and_sends_once_per_notice(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    results, made = _group_send_world(monkeypatch, "auto", lambda: SimpleNamespace())
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])
    (group,) = made
    assert group.word is None
    assert [rank for rank, _, _ in group.followers] == [1, 2]

    def presealed(epoch):
        return [remote_wake.notice_record(epoch, True, c) for c in runtime._PRESEALED_COUNTS]

    assert group.log == [
        ("prepare", presealed(0)),
        ("send", remote_wake.notice_record(0, True, 1)),
        ("prepare", presealed(1)),
        ("send", remote_wake.notice_record(1, True, 2)),
        ("close",),
    ]


def test_auto_send_without_the_group_keeps_the_loop(monkeypatch) -> None:
    from tensorrt_llm.logger import logger

    def missing():
        raise OSError(errno.ENOENT, "libth_common.so does not export niql_wake_group_create")

    with patch.object(logger, "info") as info:
        results, made = _group_send_world(monkeypatch, "auto", missing)
    assert made == []
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])
    assert any(
        "leader's send: loop (wake group unavailable" in str(call.args[0])
        for call in info.call_args_list
    )


def test_loop_send_makes_no_group(monkeypatch) -> None:
    """The loop sends each follower's notice in turn, with no wake group, and every follower takes
    the leader's counts from its notices."""
    results, made = _group_send_world(
        monkeypatch, "loop", Mock(side_effect=AssertionError("group loaded"))
    )
    assert made == []
    assert results[0] == [(["first"], 1), (["second", "third"], 2)]
    assert all(seen == [([], 1), ([], 2)] for seen in results[1:])


def test_every_rank_takes_the_leaders_wake_switches(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        1,
        [["auto", "auto"], ["auto", "auto"], [("1",), _WAKE_DEFAULTS]],
        lambda value: [(None, False), value],
    )
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setattr(runtime.socket, "socket", MagicMock())
    tiers = [runtime.WakeTier.REMOTE] * 2
    monkeypatch.setattr(runtime, "_select_wake_tiers", Mock(return_value=(tiers, None)))
    # The follower's fabric card holds its socket address.
    card = _card("mlx5_0", link="roce", tier=2, address="192.0.2.1", netdevs=("eth0",))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(card, choice="mlx5_0"))
    )
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert result._address == "192.0.2.1"
    # This follower offers its own (unset) value, with its short host name, and takes the
    # leader's: the front end allowed. The send and the measure take no switch.
    assert comm.allgather.call_args_list[2].args[0] == (*_WAKE_DEFAULTS, "worker")
    assert result._allow_frontend is True
    assert (result._send, result._measure) == ("auto", True)


def test_removed_switches_are_not_read(monkeypatch) -> None:
    """The release dropped the fan-out, send and measure switches: whatever the environment holds,
    no rank gathers or checks them, the tiers come from the node, and the group takes the wake
    group's send and the measure."""
    from unittest.mock import MagicMock

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    executor, comm, _ = _fake_mpi_world(
        monkeypatch, 1, [["auto", "auto"], ["auto", "auto"]], lambda value: [(None, False), value]
    )
    for name, value in (("_FANOUT", "socket"), ("_SEND", "loop"), ("_MEASURE", "on")):
        monkeypatch.setenv(f"TLLM_MPI_IDLE_NOTIFICATION{name}", value)
    monkeypatch.setattr(runtime.socket, "gethostname", Mock(return_value="worker.example"))
    monkeypatch.setattr(runtime.socket, "socket", MagicMock())
    select = Mock(return_value=([runtime.WakeTier.REMOTE] * 2, None))
    monkeypatch.setattr(runtime, "_select_wake_tiers", select)
    card = _card("mlx5_0", link="roce", tier=2, address="192.0.2.1", netdevs=("eth0",))
    monkeypatch.setattr(runtime.remote_wake, "gpu_pci_address", Mock(return_value="0002:81:00.0"))
    monkeypatch.setattr(
        runtime.remote_wake, "topology", Mock(return_value=_topology(card, choice="mlx5_0"))
    )
    result = runtime.prepare_idle_notification(executor)
    assert isinstance(result, IdleNotificationRuntime)
    assert (result._send, result._measure) == ("auto", True)
    select.assert_called_once_with(comm, 1, eligible=True)
    # The wake allgather sends this rank's wake switches and its short host name, and nothing more.
    wake = comm.allgather.call_args_list[2].args[0]
    assert wake == (*_WAKE_DEFAULTS, "worker"), wake
    assert all(
        not str(call.args[0]).startswith(("socket", "loop", "on"))
        for call in comm.allgather.call_args_list
    )


def _measured(choice="rdma", why="faster", status=0, rdma_ns=905_000, tcp_ns=812_000):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.Measured(
        choice=choice, why=why, status=status, rdma_ns=rdma_ns, tcp_ns=tcp_ns, line="niql's line"
    )


def test_a_measured_pairs_line_has_both_medians_the_choice_and_why() -> None:
    """The verdict at DEBUG with both medians; no verdict at INFO, with why, as the pair is then set
    up again on RDMA alone."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    assert runtime._measure_state(_measured(choice="tcp")) == (
        False,
        "measured rdma 905 µs vs tcp 812 µs, chose tcp",
    )
    tie = _measured(choice="rdma", why="tie", rdma_ns=520_400, tcp_ns=514_000)
    assert runtime._measure_state(tie) == (
        False,
        "measured rdma 520 µs vs tcp 514 µs, chose rdma (within the tie band, which rdma keeps)",
    )
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    assert runtime._measure_state(failed) == (
        True,
        f"no measure verdict ({os.strerror(errno.ETIMEDOUT)}); set up again on rdma alone",
    )


def test_each_pair_keeps_a_verdict_only_when_both_its_ends_hold_it() -> None:
    """One allgather of the leader's verdicts and each measured follower's answer: a pair whose
    ends agree keeps its verdict; one whose ends disagree (an answer failed where the leader has a
    verdict) has none, with the failing end's status. Every rank ends with the same view."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    world = _ThreadWorld(5)
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    leader = {
        1: _measured(choice="tcp"),
        2: _measured(choice="rdma"),
        3: _measured(choice="rdma"),
        4: failed,
    }
    answers = {1: _measured(choice="tcp"), 2: _measured(choice="rdma"), 3: failed, 4: failed}

    def run(rank):
        mine = leader if rank == 0 else answers[rank]
        return runtime._agree_measures(world.comm(rank), rank, [1, 2, 3, 4], mine)

    results = _run_ranks(5, run)
    assert all(result == results[0] for result in results)
    agreed = results[0]
    assert [agreed[rank].choice for rank in (1, 2, 3, 4)] == ["tcp", "rdma", None, None]
    assert agreed[3].status == agreed[4].status == -errno.ETIMEDOUT
    assert world.kinds == [["allgather"]] * 5


@pytest.mark.parametrize(
    "index, value, message",
    [
        (0, "2", "front-end socket notices must be 0 or 1"),
        (0, "on", "front-end socket notices must be 0 or 1"),
    ],
)
def test_wake_switches_are_checked_on_every_rank(monkeypatch, index, value, message) -> None:
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    wake = list(_WAKE_DEFAULTS)
    wake[index] = value
    executor, comm, _ = _fake_mpi_world(
        monkeypatch,
        0,
        [["auto", "auto"], ["auto", "auto"], [_WAKE_DEFAULTS, tuple(wake)]],
    )
    with pytest.raises(ValueError, match=f"{message} on every rank"):
        runtime.prepare_idle_notification(executor)
    comm.Dup.assert_not_called()


def _group_library_or_skip():
    return _helper_or_skip(_remote_wake.group_library, "the helper's NIQL wake group")


def _node_wake_or_skip(impl: str) -> None:
    """Skip where this host cannot run the ``impl`` node wake; a native helper that is there but
    broken fails, as in test_cpu_wake.

    Both implementations need Linux futexes and ``/dev/shm``. ``native`` also needs its helper
    (``TLLM_NODE_WAKE_LIBRARY`` or TensorRT-LLM's ``libth_common.so``), and is skipped only where
    neither is there: a helper that cannot be loaded or lacks an export fails the test, since a
    skip would hide the broken helper.
    """
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    if not cpu_wake.node_wake_supported("python"):
        pytest.skip("needs Linux futexes and /dev/shm")
    if impl != "native":
        return
    if not os.environ.get(cpu_wake._LIBRARY_ENV) and not os.path.exists(cpu_wake._DEFAULT_LIBRARY):
        pytest.skip("needs the node wake helper (libth_common.so or TLLM_NODE_WAKE_LIBRARY)")
    cpu_wake._native_library()


def test_a_broken_node_wake_helper_fails_rather_than_skips(monkeypatch, tmp_path) -> None:
    """A native node wake helper that is there but cannot be loaded fails the native cases; only
    a host without futexes or /dev/shm, or without any helper, skips them. Fail-before: the native
    cases asked node_wake_supported, which answers False for a broken helper, and skipped."""
    from tensorrt_llm._torch.pyexecutor import cpu_wake

    if not cpu_wake.node_wake_supported("python"):
        pytest.skip("needs Linux futexes and /dev/shm")
    broken = tmp_path / "libth_common.so"
    broken.write_text("not a library\n")
    monkeypatch.setenv(cpu_wake._LIBRARY_ENV, str(broken))
    assert not cpu_wake.node_wake_supported("native")
    with pytest.raises(OSError):
        _node_wake_or_skip("native")
    _node_wake_or_skip("python")


def _parked_on_word(thread: threading.Thread, address: int) -> bool:
    """Wait up to 5 s for ``thread`` to sleep in its futex wait on ``address``.

    A sleeping state alone does not tell (the thread may wait for the GIL), so its system call is
    read; where it cannot be for a live thread, the test is skipped. A thread that has exited
    never parked: that fails the test.
    """
    import os
    import platform
    import time

    from tensorrt_llm._torch.pyexecutor import cpu_wake

    path = f"/proc/{os.getpid()}/task/{thread.native_id}/syscall"
    expected = [str(cpu_wake._SYS_FUTEX[platform.machine()]), hex(address)]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            with open(path) as syscall_file:
                fields = syscall_file.read().split()
        except OSError:
            if not thread.is_alive():
                pytest.fail("The waiter exited before it parked")
            pytest.skip("cannot see the waiter park: its system call is unreadable")
        if fields[:2] == expected:
            return True
        time.sleep(0.001)
    return False


@pytest.mark.skipif(sys.platform != "linux", reason="reads the waiter's system call in /proc")
def test_a_waiter_that_exits_before_it_parks_on_its_word_fails() -> None:
    # A wait that returns at once (a regression) leaves no system call to read: a failure, not
    # an unreadable park. Fail-before: it skipped.
    thread = threading.Thread(target=lambda: None)
    thread.start()
    thread.join()
    with pytest.raises(pytest.fail.Exception, match="exited before it parked"):
        try:
            _parked_on_word(thread, 0)
        except pytest.skip.Exception as skipped:
            pytest.fail(f"skipped, not failed: {skipped}")


def _parked(thread: threading.Thread) -> bool:
    """Wait up to 5 s for ``thread`` to sleep in a system call."""
    import os
    import time

    stat_path = f"/proc/{os.getpid()}/task/{thread.native_id}/stat"
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with open(stat_path) as stat_file:
            if stat_file.read().rsplit(")", 1)[1].split()[0] == "S":
                return True
        time.sleep(0.001)
    return False


@pytest.mark.parametrize(
    "bind_device, pinned, strict, options",
    [
        (None, False, False, None),
        ("ib_p1r1", True, False, (1, b"ib_p1r1")),
        ("", True, False, (1, None)),
        ("ib_p1r1", True, True, (3, b"ib_p1r1")),
    ],
    ids=["unpinned", "pinned", "vrf_end", "strict"],
)
def test_a_channel_passes_niql_the_pairs_pin(bind_device, pinned, strict, options) -> None:
    """An end of a pinned pair passes NIQL_REMOTE_EP_PIN with its device, or, in a VRF, with no
    device to bind; a strict dialing end adds NIQL_REMOTE_EP_PIN_STRICT; an unpinned end passes
    no options. Fail-before: there was no flag, an end in a VRF passed nothing, and there was no
    strict end."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    opened = []

    def open_ep(handle, role, opts, out):
        opened.append(None if opts is None else (opts._obj.flags, opts._obj.bind_device))
        return 0

    domain = SimpleNamespace(
        _lib=SimpleNamespace(open_ep=open_ep), _handle=ctypes.c_void_p(1), _channels=0
    )
    remote_wake.Channel(
        domain, receive=not strict, bind_device=bind_device, pinned=pinned, strict=strict
    )
    assert opened == [options]
    assert domain._channels == 1


def test_a_channel_allocates_its_buffers_before_niql_opens_its_endpoint(monkeypatch) -> None:
    """A channel's receive buffers are allocated before NIQL opens its endpoint: an allocation
    that fails leaves no open endpoint, which nothing would close, and its domain counts no
    channel, so the domain still closes when released. Fail-before: NIQL had opened the
    endpoint, and the domain had counted it, when the allocation failed."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    open_ep = Mock(return_value=0)
    domain = SimpleNamespace(
        _lib=SimpleNamespace(open_ep=open_ep), _handle=ctypes.c_void_p(1), _channels=0
    )
    monkeypatch.setattr(ctypes, "create_string_buffer", Mock(side_effect=MemoryError))
    with pytest.raises(MemoryError):
        remote_wake.Channel(domain, receive=True)
    open_ep.assert_not_called()
    assert domain._channels == 0


def _niql_tcp_pairs(
    count: int, bind_device: str | None = None, plain_follower=False, strict=False
) -> list:
    """``count`` connected NIQL TCP channel pairs on loopback: (the leader's, the follower's).

    With ``bind_device`` both ends pin to it, telling NIQL the pair pins, as a pinned pair's
    ends do; with ``plain_follower`` only the leader does, and the follower offers only its
    plain listener. With ``strict`` the leader's end is strict, and the connects get 1 s, not 5:
    a strict end may refuse to dial at all, and the follower's admit then waits out its deadline.
    If a channel fails to open or connect, every channel opened so far closes.
    """
    from tensorrt_llm._torch.pyexecutor import remote_wake

    pin = {} if bind_device is None else {"bind_device": bind_device, "pinned": True}
    pairs = []
    opened = []  # each channel as it opens, the ends of a pair not yet complete among them
    busy = None  # a pair whose admit thread is still in NIQL: never closed under it

    def open_channel(receive, **options):
        domain = remote_wake.TcpDomain("127.0.0.1")
        try:
            channel = remote_wake.Channel(domain, receive=receive, **options)
        except BaseException:
            domain.release()
            raise
        opened.append(channel)
        return channel

    try:
        for _ in range(count):
            follower = open_channel(True, **({} if plain_follower else pin))
            leader = open_channel(False, **pin, **({"strict": True} if strict else {}))
            pairs.append((leader, follower))
            deadline = time.monotonic() + (1 if strict else 5)
            admitted = []

            def admit_one(leader=leader, follower=follower, deadline=deadline):
                try:
                    admitted.append(follower.connect(leader.blob(), deadline))
                except OSError as error:
                    admitted.append(error)

            # A daemon: a connect stuck past its join fails the test but cannot hold the
            # process's exit.
            admit = threading.Thread(target=admit_one, daemon=True)
            admit.start()
            try:
                leader.connect(follower.blob(), deadline)
            finally:
                # The admit thread's connect runs on ``follower`` with the GIL released, until
                # its deadline: nothing closes before it returns.
                admit.join(10)
                if admit.is_alive():
                    busy = pairs[-1]
            assert admitted == [None]
    except BaseException:
        for channel in opened:
            if busy is None or all(channel is not end for end in busy):
                channel.close()
        raise
    return pairs


@pytest.mark.parametrize("impl", ["native", "python"])
def test_the_wake_group_notifies_every_tcp_follower_and_wakes_the_node(impl) -> None:
    """NIQL for real: each follower's sealed notice on its TCP channel, then the node value, which
    wakes the same-node waiter parked on its word. The waiter's own bound is far past the join's,
    so only the group's wake ends it in time, and the group reports the wake. Fail-before: the
    waiter's bound ran out within the join, so a fanout that stored the value without the wake
    passed too."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake
    from tensorrt_llm._torch.pyexecutor.cpu_wake import NodeWakeGroup

    library = _group_library_or_skip()
    _node_wake_or_skip(impl)
    pairs = _niql_tcp_pairs(3)
    keys = [remote_wake.new_key() for _ in pairs]
    followers = [
        (rank, leader, key) for rank, ((leader, _), key) in enumerate(zip(pairs, keys), start=1)
    ]
    group = fanout = waiter = None
    try:
        group = NodeWakeGroup.create(impl=impl)
        # The native group's word carries its waiter count; the Python group's does not.
        fanout = remote_wake.NoticeFanout(library, followers, group.wake_word())
        notice = remote_wake.notice_record(6, True, 2)
        fanout.prepare([notice])
        seen = []
        # A daemon: a waiter still parked when the test fails cannot hold the process's exit.
        waiter = threading.Thread(target=lambda: seen.append(group.wait(0, 60.0)), daemon=True)
        waiter.start()
        assert _parked_on_word(waiter, group._address)
        fanout.send(notice, runtime._node_notice(6, True, 2))
        waiter.join(5)
        assert not waiter.is_alive() and seen == [runtime._node_notice(6, True, 2)]
        for (_, follower), key in zip(pairs, keys):
            data = follower.receive(time.monotonic() + 5)
            assert remote_wake.open_notice(key, data, 6) == (6, True, 2)
        assert (fanout.publishes, fanout.wakes) == (1, 1)
    finally:
        if fanout is not None:
            fanout.close()
        # The waiter's wait is on this group's mapping: release it if it still waits, and close
        # after it.
        if waiter is not None and waiter.ident is not None:
            if waiter.is_alive() and group is not None:
                group.publish(runtime._node_notice(7, True, 0))
            waiter.join(10)
        if group is not None and (waiter is None or not waiter.is_alive()):
            group.close()
        for leader, follower in pairs:
            leader.close()
            follower.close()


# --------------------------------------------------------------------------- the TCP pin
# Each end describes the card that holds its socket address, both take NIQL's verdict for the pair
# from the two descriptors, and a pinned pair's TCP channels bind to their cards' network devices
# (NIQL's endpoints, which fall back to the plain path if the pinned one fails at setup, never half
# pinned).


def _endpoint(host, device, netdev, address, *, port=1, vrf="", wanted=True, idle_us=0, **pin):
    """A descriptor's bytes as NIQL lays them out, read back as ``remote_wake.Endpoint``.

    ``idle_us`` is the deepest idle state's target residency (0 unknown). ``pin`` sets the card's
    socket facts (``niql_pair_pin``): bind_ok, holders, prefix_len, route_first, rp_filter, arp_ok
    and route_dev.
    """
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    desc = remote_wake._EndpointDesc(size=ctypes.sizeof(remote_wake._EndpointDesc))
    desc.host = host.encode()
    desc.idle_residency_us = idle_us
    desc.card.device = device.encode()
    desc.card.netdev = netdev.encode()
    desc.card.ipv4 = address.encode()
    desc.card.vrf = vrf.encode()
    desc.card.port = port
    desc.card.tier = 1
    desc.card.link_layer = 1
    desc.card.nvectors = -errno.ENOENT
    desc.pin.wanted = int(wanted)
    facts = dict(
        bind_ok=1, holders=1, prefix_len=20, route_first=1, rp_filter=2, arp_ok=1, route_dev=""
    )
    facts.update(pin)
    for name, value in facts.items():
        setattr(desc.pin, name, value.encode() if isinstance(value, str) else value)
    return remote_wake.Endpoint.from_bytes(
        ctypes.string_at(ctypes.addressof(desc), ctypes.sizeof(desc))
    )


def _pin_choice(
    pin=1,
    why="ok",
    end="both ends",
    off_card=False,
    src="",
    dst="",
    note="",
    measure=False,
    gap_ns=6_000_000,
):
    from tensorrt_llm._torch.pyexecutor import remote_wake

    return remote_wake.PairChoice(
        measure=measure,
        pin=pin,
        why=why,
        end=end,
        off_card=off_card,
        src_bind=src,
        dst_bind=dst,
        note=note,
        line=f"niql pair host0 -> host1: T7 (rack unknown): tcp 127.0.0.1 (mlx5_0), {note}",
        measure_gap_ns=gap_ns if measure else 0,
    )


# The plane-crossing case: each end's card is on ib_p1r1, while its subnet's first route leaves by
# ib_p2r1, the same rail's other plane. NIQL's gates hold, and it pins both ends to their cards.
_PINNED = dict(
    pin=1,
    src="ib_p1r1",
    dst="ib_p1r1",
    note="pinned: the source to ib_p1r1, the destination to ib_p1r1",
)


def _run_pin_pair(
    monkeypatch,
    choice,
    *,
    vrf="",
    leader_vrf=None,
    describe=None,
    followers=None,
    rails=None,
    pins=None,
    egress=None,
    no_ports=(),
    ipoib=False,
):
    """A leader and remote followers on TCP channels (the fake NIQL); by default one follower, both
    on ``mlx5_0``.

    ``followers`` maps each follower's rank to its card and netdev, and ``rails`` lists the
    leader's cards (device, netdev, address), one per rail. Every card is in ``vrf``, or the
    leader's in ``leader_vrf`` where it is given, or in its own VRF where its entry names one (a
    follower's third field, a rail's fourth). NIQL's descriptions (``describe``:
    (rank, device) or rank -> Endpoint, OSError, or a function of the ``local_ip`` asked for;
    by default each card above) and its verdict
    (``choice``: a PairChoice, or a function of the two endpoints) are stubbed and recorded.
    ``pins``: each rank's pin outcome as NIQL reports it (``_FakeNiql``'s). ``egress`` stands in
    for the leader's route screen (``remote_wake.refused_egress``; by default it refuses nothing).
    ``no_ports``: ranks whose listeners report no port. With ``ipoib``, the leader's cards'
    GIDs name no IPv4 address and no VRF, as an InfiniBand card's: its socket address and the VRF
    that holds it come from NIQL's description of the card's port.
    Returns a namespace with the transports, the first notice's result (``None`` where the group
    keeps the existing wait), every TCP channel's ``(rank, bind device, domain address)`` in the
    order they opened, every TCP domain's ``(rank, card, address)`` (the card it names: device and
    port), each channel's ``(rank, pinned)`` (NIQL's pin flag) and ``(rank, strict)``, the ranks
    that dialed the plain listener after a failed pin (``plain_dials``), the verdict's calls (rank,
    source bytes, destination bytes), the descriptions, the pin lines, the route and inactive
    lines, and the collectives.
    """
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql(pins=pins, no_ports=no_ports)
    _use_fake_niql(monkeypatch, fabric)
    followers = followers or {1: ("mlx5_0", "ib_p1r1")}
    rails = rails or [("mlx5_0", "ib_p1r1", "127.0.0.1")]
    leader_vrf = vrf if leader_vrf is None else leader_vrf
    rail_vrf = [rail[3] if len(rail) > 3 else leader_vrf for rail in rails]
    follower_vrf = {rank: entry[2] if len(entry) > 2 else vrf for rank, entry in followers.items()}
    cards = [
        _card(
            device,
            link="ib",
            vrf="" if ipoib else rail_vrf[k],
            address="fe80::1" if ipoib else address,
            netdevs=(netdev,),
            tier=1 if k == 0 else 0,
        )
        for k, (device, netdev, address, *_) in enumerate(rails)
    ]
    monkeypatch.setattr(
        remote_wake, "topology", lambda *args, **kwargs: _topology(*cards, choice=rails[0][0])
    )
    monkeypatch.setattr(remote_wake, "refused_egress", egress or Mock(return_value=None))
    if describe is None:
        describe = {
            (0, device): _endpoint("host0", device, netdev, address, vrf=rail_vrf[k])
            for k, (device, netdev, address, *_) in enumerate(rails)
        }
        for rank, (device, netdev, *_) in followers.items():
            describe[(rank, device)] = _endpoint(
                f"host{rank}", device, netdev, "127.0.0.1", vrf=follower_vrf[rank]
            )
    described = []

    def fake_describe(gpu_pci, device, **kwargs):
        described.append((_RANK.value, device))
        found = describe.get((_RANK.value, device), describe.get(_RANK.value))
        if isinstance(found, Exception):
            raise found
        # A function stands for a card that holds several addresses: it gets local_ip.
        return found(kwargs.get("local_ip")) if callable(found) else found

    monkeypatch.setattr(remote_wake, "describe", fake_describe)
    verdicts = []

    def fake_choice(source, destination):
        verdicts.append((_RANK.value, source.data, destination.data))
        return choice(source, destination) if callable(choice) else choice

    monkeypatch.setattr(remote_wake, "pair_choice", fake_choice)
    log = _log_levels(monkeypatch)
    size = 1 + len(followers)
    world = _ThreadWorld(size)
    tiers = [runtime.WakeTier.REMOTE] * size

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            card=(followers[rank][0], "ib", follower_vrf[rank], 1) if rank else None,
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            notification = executor.request_broadcaster.idle_notification
            if notification is None:
                return worker.remote_transport, None
            result = notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(size, run)

    def logged(start):
        return [
            (name, args[0])
            for name, args, _ in log.mock_calls
            if name in ("info", "debug") and str(args[0]).startswith(start)
        ]

    lines = logged("MPI idle notification TCP pin")
    return SimpleNamespace(
        results=results,
        binds=[
            (channel.domain.rank, channel.bind_device, channel.domain.address)
            for channel in fabric.channels
            if channel.tcp
        ],
        domains=[(domain.rank, domain.card, domain.address) for domain in fabric.tcp_domains],
        pinned=[
            (channel.domain.rank, channel.pinned) for channel in fabric.channels if channel.tcp
        ],
        strict=[
            (channel.domain.rank, channel.strict) for channel in fabric.channels if channel.tcp
        ],
        plain_dials=fabric.plain_dials,
        verdicts=verdicts,
        described=described,
        lines=lines,
        routes=logged("MPI idle notification TCP route"),
        inactive=logged("MPI idle notification inactive"),
        kinds=world.kinds,
    )


def _from_the_front_end(local, oif):
    """The front end's refusal of a route through ``ib_p1r1`` asked without a source, else None.

    That route names the front end's address as its preferred source, which a lookup without a
    source takes; a socket bound to the card's address and ``ib_p1r1`` never sends from it.
    """
    return "default-route on front0" if oif == "ib_p1r1" and local is None else None


def test_a_pinned_pair_takes_one_verdict_and_opens_both_ends_on_their_cards(monkeypatch) -> None:
    """Two planes of a rail in one subnet: each card's subnet routes out of the other plane's port
    first. Both ends describe their cards, take the same verdict from the same two descriptors, and
    open their TCP channels with their cards' devices to bind: the follower's, then the leader's,
    which also binds its card's address. NIQL then reports the pair pinned at both ends. The
    leader screens the pinned listener as its socket binds, from the card's address through the
    pin's device, so a route there whose preferred source is the front end's address does not
    unpin the pair. Fail-before (that route): the pinned listener was screened with no source, so
    from the front end, and the pair was dialed unpinned."""
    egress = Mock(
        side_effect=lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
            _from_the_front_end(local, oif)
        )
    )
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    assert run.described == [(1, "mlx5_0"), (0, "mlx5_0")]
    # One verdict: the leader's descriptor and the follower's, the same bytes at both ends.
    (leader, *pair), (follower, *seen) = sorted(run.verdicts, key=lambda call: call[0])
    assert (leader, follower) == (0, 1) and pair == seen
    assert pair[0] != pair[1]
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    # Both ends tell NIQL the pair pins.
    assert run.pinned == [(1, True), (0, True)]
    line = _pin_choice(**_PINNED).line
    assert sorted(run.lines) == [
        ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {line}"),
        ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {line}"),
    ]
    # The early screen, then each listener by its port: the pinned one from the card's address.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(None)
    # The setup's collectives are the same as without the pin.
    setup = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
    assert all(kinds[: len(setup)] == setup for kinds in run.kinds)


@pytest.mark.parametrize(
    "outcome",
    [
        {0: (-1, "eperm"), 1: (-1, "peer")},
        {0: (-1, "peer"), 1: (-1, "eperm")},
        {0: (-1, "connect"), 1: (-1, "peer")},
    ],
    ids=["leader_refused", "follower_refused", "pinned_connect"],
)
def test_a_pin_that_fails_at_setup_leaves_the_pair_unpinned_and_says_why(
    monkeypatch, outcome
) -> None:
    """The verdict pins, but NIQL's pinned path fails at setup (a refused bind at an end, or a
    pinned connect that does not complete): NIQL connects the pair on its plain path, never half
    pinned, and both ends log its reason at INFO."""
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), pins=outcome)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # Both ends asked for the pin.
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    line = _pin_choice(**_PINNED).line
    assert sorted(run.lines) == sorted(
        [
            (
                "info",
                f"MPI idle notification TCP pin for rank 1: unpinned (fell back: {outcome[0][1]}); "
                f"{line}",
            ),
            (
                "info",
                f"MPI idle notification TCP pin at rank 1: unpinned (fell back: {outcome[1][1]}); "
                f"{line}",
            ),
        ]
    )


def _plain_route_refused(peer, local=None, allow_frontend=False, *, port=0, oif=None):
    """The leader's screen where the main table's route to a follower leaves by the front end's
    default route, while the route through ``ib_p1r1`` (the pinned card's device) does not from
    the card's address, which the pinned socket binds. That route names the front end's address
    as its preferred source, so asked without a source, it is judged from front0."""
    return None if oif == "ib_p1r1" and local is not None else "default-route on front0"


@pytest.mark.parametrize(
    "outcome, failure",
    [
        (None, None),
        ({0: (-1, "connect"), 1: (-1, "peer")}, "its pinned connect failed (ECONNREFUSED)"),
        ({0: (1, "ok"), 1: (-1, "peer")}, "its pin fell back (peer)"),
    ],
    ids=["pinned", "pinned_connect_failed", "fell_back_at_the_follower"],
)
def test_a_pinned_pair_whose_plain_route_is_refused_is_served_only_pinned(
    monkeypatch, outcome, failure
) -> None:
    """The main table's route to the follower leaves by a never device, but NIQL's verdict pins the
    pair to its cards. The leader judges the pinned route instead (the kernel's TCP route through
    the pin's device, from the card's address that the pinned socket binds, though the route
    names the front end's address as its preferred source) and keeps the pair, which may then use
    only that path, so the leader dials it strict: where the pinned connection fails, the connect
    fails and no plain dial is made. Where NIQL reports the pair unpinned at the follower, the
    pair fails too. With no other transport the group keeps the existing wait. Fail-before: the
    leader's dial fell back to the refused plain route, and only the pin check after it failed
    the pair; then the pinned route was asked with no source, judged from the front end, and the
    pair was refused."""
    screen = Mock(side_effect=_plain_route_refused)
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), pins=outcome, egress=screen)
    # Only the dialing end is strict, and no end ever dials the plain listener.
    assert run.strict == [(1, False), (0, True)]
    assert run.plain_dials == []
    # The early screens, then the pinned listener's own port through the pin's device: the pinned
    # route's from the card's address.
    assert [(call.args, call.kwargs) for call in screen.call_args_list] == [
        (("127.0.0.1", None, False), {}),
        (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1"}),
        (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1", "port": 50001}),
    ]
    # Both ends asked for the pin, the leader with its card's address.
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "ib_p1r1", "127.0.0.1")]
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the main table's route is a never path "
            "(default-route on front0), the pinned route through ib_p1r1 is not; the pair is "
            "served only while it stays pinned",
        )
    ]
    if failure is None:
        assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
        assert run.results[0][1] == (["request"], 1)
        assert run.inactive == []
    else:
        assert run.results == [(None, None), (None, None)]
        line = (
            "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a "
            f"socket (tcp: {failure}, and the leader's path to it is a never path "
            "(default-route on front0)); keeping existing wait"
        )
        assert run.inactive == [("info", line)] * 2


_UNPINNED = dict(pin=0, why="off", end="the source", note="unpinned")


@pytest.mark.parametrize(
    "choice, screen, no_ports, why",
    [
        (
            _UNPINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
                "storage on ib_p1r1" if port == 40001 else None
            ),
            (),
            "by the port it listens on (storage on ib_p1r1)",
        ),
        (
            _PINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: (
                "default-route on front0"
                if oif is None
                else ("storage on ib_p1r1" if port == 50001 else None)
            ),
            (),
            "by the port it listens on (storage on ib_p1r1)",
        ),
        (
            _UNPINNED,
            lambda peer, local=None, allow_frontend=False, *, port=0, oif=None: None,
            (1,),
            "(its listener's port is unknown)",
        ),
    ],
    ids=["plain", "strict", "no_port"],
)
def test_the_leader_screens_its_dial_by_the_port_the_listener_took(
    monkeypatch, choice, screen, no_ports, why
) -> None:
    """The early screen runs before the follower's socket has a port, so its route lookup carries
    none, and a policy rule that routes by destination port could still send the connection out
    a never device. So the leader screens the listener it would dial again with the port that
    listener took, before it dials: the plain one, or for a pair that may use only its pinned
    path, the pinned one through the pin's device. A listener whose port is unknown is refused.
    Each case refuses the pair before any dial. Fail-before: the portless screen passed (for the
    strict case, the pinned route's portless screen) and the leader dialed the follower."""
    run = _run_pin_pair(
        monkeypatch, _pin_choice(**choice), egress=Mock(side_effect=screen), no_ports=no_ports
    )
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened no channel and dialed nothing.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.plain_dials == []
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        f"(tcp: the leader's path to it is a never path {why}); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


@pytest.mark.parametrize(
    "choice, pinned_route",
    [
        (_pin_choice(pin=0, why="off", end="the source", note="unpinned"), None),
        (_pin_choice(**_PINNED), "storage on ib_p1r1"),
    ],
    ids=["unpinned", "pinned_route_refused"],
)
def test_a_refused_plain_route_still_refuses_a_pair_the_pin_does_not_clear(
    monkeypatch, choice, pinned_route
) -> None:
    """Where the verdict does not pin the pair, or the pinned route is refused too, the main table's
    refusal stands once the follower's listeners have their ports: the route by each port the
    leader would dial is refused too, so the leader opens no channel and the group keeps the
    existing wait."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return pinned_route if oif else "default-route on front0"

    run = _run_pin_pair(monkeypatch, choice, egress=Mock(side_effect=screen))
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened no channel and dialed nothing.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.plain_dials == []
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the route without a port is a never path "
            "(default-route on front0); the leader screens its listeners by their ports",
        )
    ]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        "(tcp: the leader's path to it is a never path by the port it listens on "
        "(default-route on front0)); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


# A pair whose leader's card is in a VRF and whose follower's is not: NIQL pins the leader's end by
# its VRF, with no device to bind, and the follower's to its card's device.
_LEADER_VRF_PINNED = dict(
    pin=1, dst="ib_p1r1", note="pinned: the source by its VRF, the destination to ib_p1r1"
)


def _port_screens(vrf):
    """The leader's route screens of one follower (``refused_egress``'s calls): the early one, then
    each listener by the port it took. Inside the leader's ``vrf`` each is bound to its card's
    address there, the pinned one too, as NIQL dials it; without one, the plain listener's leave
    the source to the main table, and the pinned listener's binds the card's address and the
    pin's device."""
    if not vrf:
        return [
            (("127.0.0.1", None, False), {}),
            (("127.0.0.1", None, False), {"port": 40001}),
            (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1", "port": 50001}),
        ]
    bound = ("127.0.0.1", "127.0.0.1", False)
    return [
        (bound, {"oif": vrf}),
        (bound, {"oif": vrf, "port": 40001}),
        (bound, {"oif": vrf, "port": 50001}),
    ]


@pytest.mark.parametrize("leader_vrf", [None, "vrf_r1"], ids=["device", "vrf"])
def test_a_pinned_listener_refused_by_its_port_is_dialed_unpinned(monkeypatch, leader_vrf) -> None:
    """A pair that may fall back to its plain path, whose plain listener's route passes by its port
    and whose pinned listener's does not (a policy rule by destination port), is dialed on its
    plain listener alone, from the source that listener's screen judged: none, so the main table
    picks it, or the card's address inside its VRF where a VRF holds the leader's card (the VRF
    pins the leader's end, and the follower's end is pinned to its device). NIQL would otherwise
    dial the pinned one first, and fail. A device pin's listener is screened from the card's
    address that its socket binds, though the route through ``ib_p1r1`` names the front end's
    address as its preferred source. Fail-before: the leader's channel bound its card's address,
    a source no screen judged (a policy rule by source could steer it); with the leader's VRF, the
    pinned listener was never screened, and the leader's channel stayed pinned; with a device
    pin, the pinned listener was screened with no source, so from the front end."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        if oif is not None and port == 50001:
            return "storage on ib_p2r1"
        return _from_the_front_end(local, oif)

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**(_LEADER_VRF_PINNED if leader_vrf else _PINNED))
    run = _run_pin_pair(monkeypatch, choice, leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # The follower still offers its pinned listener; the leader's channel binds no device, and its
    # card's address only inside its VRF.
    bound = "127.0.0.1" if leader_vrf else None
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, None, bound)]
    assert run.pinned == [(1, True), (0, False)]
    assert run.plain_dials == []
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(leader_vrf)
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the pinned listener's route: storage on "
            "ib_p2r1; the leader dials its plain listener alone",
        )
    ]


@pytest.mark.parametrize("leader_vrf", [None, "vrf_r1"], ids=["device", "vrf"])
def test_a_plain_listener_refused_by_its_port_is_dialed_pinned_only(
    monkeypatch, leader_vrf
) -> None:
    """The mirror of the case above: the plain listener's route is refused by the port it took (a
    policy rule by destination port), and the pinned listener's route through the pin's device,
    from the card's address that its socket binds (the route's preferred source is the front
    end's address), or inside the VRF that pins the leader's end, is not. As for a refused
    main-table route, the leader dials the pinned listener alone, strict, and the pair is served
    only while it stays pinned. Fail-before: the refused plain listener refused the whole pair, and
    with no other transport the group kept the existing wait (with the leader's VRF too, whose
    pinned listener was never screened, and with a device pin, whose pinned listener was screened
    with no source, so from the front end)."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "storage on ib_p2r1" if port == 40001 else _from_the_front_end(local, oif)

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**(_LEADER_VRF_PINNED if leader_vrf else _PINNED))
    run = _run_pin_pair(monkeypatch, choice, leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # Only the dialing end is strict, on the pin's device or in its VRF, and no end dials the plain
    # listener.
    assert run.strict == [(1, False), (0, True)]
    pin = "" if leader_vrf else "ib_p1r1"
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, pin, "127.0.0.1")]
    assert run.plain_dials == []
    # The early screen, then each listener by its port: the plain one refused, the pinned one not.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens(leader_vrf)
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the plain listener's route is a never "
            "path by the port it listens on (storage on ib_p2r1), the pinned listener's route "
            f"through {leader_vrf or 'ib_p1r1'} is not; the pair is served only while it stays "
            "pinned",
        )
    ]


@pytest.mark.parametrize("case", ["unpinned", "pinned", "pinned_only", "vrf"])
def test_a_route_refused_without_a_port_is_judged_by_its_listeners_ports(monkeypatch, case) -> None:
    """A policy rule by destination port refuses every route looked up without a port, and passes
    the routes by the ports the follower's listeners took. The early screen runs before those
    ports exist, so its refusal is only logged: the follower opens its listeners, the leader screens
    each one it would dial by its port, and the group installs TCP. An unpinned pair dials its plain
    listener alone. A pinned pair, whose pinned route without a port is refused too, dials both
    listeners, or for "pinned_only", where the rule also refuses the plain listener's port, its
    pinned listener alone, strict. Where the leader's VRF pins its end, the route is the VRF's, and
    the leader takes NIQL's verdict for the pair as for any other. Fail-before: the refusal without
    a port refused every case before its follower opened a listener (for "vrf", without the
    verdict), and the group kept the existing wait."""
    leader_vrf = "vrf_r1" if case == "vrf" else None
    verdict = {"unpinned": _UNPINNED, "vrf": _LEADER_VRF_PINNED}.get(case, _PINNED)
    refused_ports = (0, 40001) if case == "pinned_only" else (0,)

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "default-route on front0" if port in refused_ports else None

    egress = Mock(side_effect=screen)
    run = _run_pin_pair(monkeypatch, _pin_choice(**verdict), leader_vrf=leader_vrf, egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.results[0][1] == (["request"], 1)
    # The early lookups, then each listener the leader dials by its port: the plain one, and the
    # pinned one where the pair pins. A pin by a device has an early lookup of its own, from the
    # card's address through the device.
    screens = _port_screens(leader_vrf)
    if case == "unpinned":
        screens = screens[:2]
    elif case != "vrf":
        screens.insert(1, (("127.0.0.1", "127.0.0.1", False), {"oif": "ib_p1r1"}))
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == screens
    if case == "unpinned":
        assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    else:
        pin = "" if leader_vrf else "ib_p1r1"
        assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, pin, "127.0.0.1")]
    assert run.strict == [(1, False), (0, case == "pinned_only")]
    assert run.plain_dials == []
    routes = [
        "MPI idle notification TCP route for rank 1: the route without a port is a never path "
        "(default-route on front0); the leader screens its listeners by their ports"
    ]
    if case == "pinned_only":
        routes.append(
            "MPI idle notification TCP route for rank 1: the plain listener's route is a never "
            "path by the port it listens on (default-route on front0), the pinned listener's "
            "route through ib_p1r1 is not; the pair is served only while it stays pinned"
        )
    assert run.routes == [("info", route) for route in routes]


@pytest.mark.parametrize(
    "verdict, level",
    [
        (
            dict(
                pin=-1,
                why="strict reverse-path filter",
                end="the destination",
                off_card=True,
                note="not pinned: strict reverse-path filter at the destination (rp_filter 1 on "
                "ib_p1r1, ib_p2r1's route first); the source leaves by ib_p2r1",
            ),
            "info",
        ),
        (
            dict(
                pin=0,
                why="pin off",
                end="the source",
                off_card=True,
                note="unpinned: pin off at the source; the source leaves by ib_p2r1",
            ),
            "info",
        ),
        (
            dict(pin=0, why="pin off", end="the source", note="unpinned: off"),
            "debug",
        ),
    ],
)
def test_a_verdict_that_does_not_pin_opens_plain_channels_and_says_why(
    monkeypatch, verdict, level
) -> None:
    """A gate that declines (INFO), or the pin off at an end (INFO only when an end's TCP leaves by
    another port than its card's): neither end asks NIQL for a device, and the leader connects from
    the source the main routing table picks."""
    choice = _pin_choice(**verdict)
    run = _run_pin_pair(monkeypatch, choice)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    # Neither end tells NIQL that the pair pins.
    assert run.pinned == [(1, False), (0, False)]
    what = "declined" if verdict["pin"] < 0 else "off"
    words = f"unpinned ({what}: {verdict['why']} at {verdict['end']})"
    assert sorted(run.lines) == sorted(
        [
            (level, f"MPI idle notification TCP pin for rank 1: {words}; {choice.line}"),
            (level, f"MPI idle notification TCP pin at rank 1: {words}; {choice.line}"),
        ]
    )


def test_cards_in_vrfs_are_pinned_by_their_vrfs(monkeypatch) -> None:
    """Rails in per-plane VRFs: both cards' addresses are local only in their VRFs, which pin the
    channels already. The verdict pins with no device to bind, and both ends still tell NIQL the
    pair pins (NIQL_REMOTE_EP_PIN); the leader's channel binds its card's address (NIQL binds it
    in the VRF), and NIQL reports both ends pinned. Fail-before: neither end passed the flag."""
    choice = _pin_choice(pin=1, note="pinned: the source to vrf_r1, the destination to vrf_r1")
    run = _run_pin_pair(monkeypatch, choice, vrf="vrf_r1", pins={0: (1, "ok"), 1: (1, "ok")})
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, "", "127.0.0.1"), (0, "", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    assert sorted(run.lines) == sorted(
        [
            ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {choice.line}"),
            ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {choice.line}"),
        ]
    )


@pytest.mark.parametrize("case", ["vrf", "pinned", "unpinned"])
def test_each_end_names_the_card_that_holds_its_tcp_address(monkeypatch, case) -> None:
    """Each end's TCP domain names the card whose address it binds, its descriptor's dev:port, so
    NIQL binds in the VRF where that card holds the address. The follower names its card. The
    leader names its card on the follower's rail where it binds that card's address: in a VRF
    ("vrf"), or where the pair pins ("pinned"). Unpinned outside a VRF ("unpinned"), the main
    table picks the leader's source, and its domain names no card. Fail-before: no domain named a
    card, so where two VRFs held the address, NIQL bound by its holders alone."""
    if case == "vrf":
        choice = _pin_choice(pin=1, note="pinned: the source to vrf_r1, the destination to vrf_r1")
        run = _run_pin_pair(monkeypatch, choice, vrf="vrf_r1", pins={0: (1, "ok"), 1: (1, "ok")})
    else:
        run = _run_pin_pair(
            monkeypatch, _pin_choice(**(_PINNED if case == "pinned" else _UNPINNED))
        )
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    leader = None if case == "unpinned" else "127.0.0.1"
    assert run.domains == [
        (1, ("mlx5_0", 1), "127.0.0.1"),
        (0, None if leader is None else ("mlx5_0", 1), leader),
    ]


def test_two_leader_cards_holding_one_address_in_two_vrfs_bind_their_own(monkeypatch) -> None:
    """The leader's cards on two rails hold one address, 127.0.0.1, each in its own plane's VRF,
    and a follower is on each rail. The leader opens a domain for each card, named by it, so NIQL
    binds each dial in its own card's VRF; one domain per address would have bound both in one
    VRF. Fail-before: the leader opened one domain on that address and named no card."""
    choice = _pin_choice(pin=1, note="pinned by the VRFs")
    run = _run_pin_pair(
        monkeypatch,
        choice,
        followers={1: ("mlx5_0", "ib_p1r1", "vrf_r1"), 2: ("mlx5_1", "ib_p1r2", "vrf_r2")},
        rails=[
            ("mlx5_0", "ib_p1r1", "127.0.0.1", "vrf_r1"),
            ("mlx5_1", "ib_p1r2", "127.0.0.1", "vrf_r2"),
        ],
        pins={0: (1, "ok"), 1: (1, "ok"), 2: (1, "ok")},
    )
    assert [transport for transport, _ in run.results] == ["tcp"] * 3
    assert sorted(domain for domain in run.domains if domain[0] == 0) == [
        (0, ("mlx5_0", 1), "127.0.0.1"),
        (0, ("mlx5_1", 1), "127.0.0.1"),
    ]
    assert sorted(domain for domain in run.domains if domain[0] != 0) == [
        (1, ("mlx5_0", 1), "127.0.0.1"),
        (2, ("mlx5_1", 1), "127.0.0.1"),
    ]


def test_a_pair_with_a_vrf_at_one_end_tells_niql_at_both(monkeypatch) -> None:
    """The leader's card is in a VRF and the follower's is not: the verdict pins with no device for
    the source (its VRF pins it) and the follower's card's device for the destination. The leader
    still tells NIQL the pair pins, with no device to bind, so NIQL pins the pair at both ends
    rather than at the follower's alone, and it screens each route as it dials it, from its card's
    address inside the VRF. Fail-before: the leader's end passed neither a device nor the flag."""
    egress = Mock(return_value=None)
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, leader_vrf="vrf_r1", egress=egress)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "", "127.0.0.1")]
    assert run.pinned == [(1, True), (0, True)]
    assert sorted(run.lines) == [
        ("debug", f"MPI idle notification TCP pin at rank 1: pinned; {choice.line}"),
        ("debug", f"MPI idle notification TCP pin for rank 1: pinned; {choice.line}"),
    ]
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens("vrf_r1")


@pytest.mark.parametrize("refused", [False, True], ids=["vrf_route_passes", "vrf_route_refused"])
def test_a_leader_whose_ipoib_address_only_a_vrf_holds_screens_that_vrfs_route(
    monkeypatch, refused
) -> None:
    """The leader's card is an InfiniBand one whose IPoIB interface sits in vrf_r1: NIQL's
    description of the card's port gives its address and that VRF, while its GID, no IP address,
    names neither. NIQL binds the leader's connection inside vrf_r1, so the leader screens each
    route there, from its card's address, as for a RoCE card in a VRF: it connects where vrf_r1's
    route passes, and not where that route is a never path, though the main table's passes.
    Fail-before: the leader took the VRF from the GID, so it screened the main table's route,
    from no source, and connected over vrf_r1's refused route."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return "default-route on front0" if refused and oif == "vrf_r1" else None

    egress = Mock(side_effect=screen)
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, leader_vrf="vrf_r1", egress=egress, ipoib=True)
    # The early screen, then each listener by its port, each inside vrf_r1 from the card's address.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == _port_screens("vrf_r1")
    if not refused:
        assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
        assert run.binds == [(1, "ib_p1r1", "127.0.0.1"), (0, "", "127.0.0.1")]
        assert run.inactive == []
        return
    assert run.results == [(None, None), (None, None)]
    # The follower opened its listening channel; the leader opened none.
    assert [bind[0] for bind in run.binds] == [1]
    assert run.routes == [
        (
            "info",
            "MPI idle notification TCP route for rank 1: the route without a port is a never path "
            "(default-route on front0); the leader screens its listeners by their ports",
        )
    ]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has neither RDMA nor a socket "
        "(tcp: the leader's path to it is a never path by the port it listens on "
        "(default-route on front0)); keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


def test_a_leader_whose_card_vrf_niql_could_not_read_dials_no_unscreened_route(monkeypatch) -> None:
    """The leader's IPoIB interface sits in vrf_r1. NIQL's first read of its card cannot read
    that VRF; a later one reads it, and the verdict pins the pair by it. vrf_r1's route and the
    main table's are never paths. The leader declines the card's address and dials nothing, and
    the group keeps the existing wait. Fail-before: the leader screened the main table's routes,
    then dialed inside vrf_r1 by a route it never screened."""

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        # A lookup from the card's address with no device judges only that address's device.
        return "default-route on front0" if oif == "vrf_r1" or local is None else None

    reads = []

    def leader(local_ip):
        reads.append(local_ip)
        if len(reads) == 1:  # the address kept, its VRF unread: no bind probe
            return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1", bind_ok=-1)
        return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1", vrf="vrf_r1")

    egress = Mock(side_effect=screen)
    describe = {0: leader, 1: _endpoint("host1", "mlx5_0", "ib_p1r1", "127.0.0.1")}
    choice = _pin_choice(**_LEADER_VRF_PINNED)
    run = _run_pin_pair(monkeypatch, choice, describe=describe, egress=egress, ipoib=True)
    assert reads == [None]
    assert run.binds == []
    # Only ZeroMqQueue's screen of the main table's route.
    assert [(call.args, call.kwargs) for call in egress.call_args_list] == [
        (("127.0.0.1", None, False), {})
    ]
    assert run.results == [(None, None), (None, None)]
    line = (
        "MPI idle notification inactive (auto): remote follower 1 has no socket path for "
        "ZeroMqQueue (the leader's path to it is a never path: default-route on front0); "
        "keeping existing wait"
    )
    assert run.inactive == [("info", line)] * 2


@pytest.mark.skipif(sys.platform != "linux", reason="NIQL binds into a VRF on Linux only")
def test_a_dial_from_a_vrf_card_enters_the_screened_vrf_before_binding_its_address(
    monkeypatch, tmp_path
) -> None:
    """NIQL for real, on a host where only lo, a port of the VRF vrf_r1, holds the cards' address
    127.0.0.1, a plain bind of that address succeeds (as under net.ipv4.ip_nonlocal_bind=1), and
    the main table's route is a never path while vrf_r1's is not. The leader screens its dial
    inside vrf_r1 alone, from its card's address, and NIQL keeps the dial there: the follower's
    listener and the leader's dial each enter vrf_r1 before they bind the address, and the dial
    connects and proves the pair. NIQL reads the host from a tree (its sys_root); its test hooks
    record each bind and stand in for the device bind and for the kernel's answer that vrf_r1 is
    a VRF, since a real VRF needs privileges to create. Fail-before: NIQL bound each address
    plainly first and entered its VRF only when that bind failed, so both sockets bound outside
    vrf_r1, and the dial left by the main table's route, which the screen refuses."""
    import ctypes
    import struct
    from unittest.mock import ANY

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    lib = _remote_library_or_skip()
    hooks = ctypes.CDLL(os.environ.get(remote_wake._LIBRARY_ENV) or remote_wake._TH_COMMON_LIBRARY)
    if not all(hasattr(hooks, f"niql_test_set_{name}") for name in ("tcp_bind", "bindtodevice")):
        pytest.skip("needs NIQL's test hooks in the helper (a NIQL_TEST_HOOKS=1 build)")
    (tmp_path / "sys/class/net/lo").mkdir(parents=True)
    (tmp_path / "sys/class/net/vrf_r1").mkdir()
    (tmp_path / "sys/class/net/lo/master").symlink_to("../../../devices/virtual/net/vrf_r1")
    (tmp_path / "niql-ifaddrs").write_text("lo 127.0.0.1/8\n")
    (tmp_path / "proc/sys/net/ipv4").mkdir(parents=True)
    (tmp_path / "proc/sys/net/ipv4/ip_nonlocal_bind").write_text("1\n")
    open_domain = lib.domain_open

    def domain_open(options, handle):
        options._obj.sys_root = str(tmp_path).encode()  # NIQL's /sys, /proc and addresses
        return open_domain(options, handle)

    helper = SimpleNamespace(**{**vars(lib), "domain_open": domain_open})
    monkeypatch.setattr(remote_wake, "remote_library", lambda: helper)
    card = _card("mlx5_0", link="roce", vrf="vrf_r1", address="127.0.0.1", netdevs=("lo",))
    monkeypatch.setattr(
        remote_wake, "topology", lambda *args, **kwargs: _topology(card, choice="mlx5_0")
    )

    def describe(*args, **kwargs):
        raise OSError(errno.ENODEV, "no RDMA device")  # no verdict: the pair does not pin

    monkeypatch.setattr(remote_wake, "describe", describe)

    def screen(peer, local=None, allow_frontend=False, *, port=0, oif=None):
        return None if oif == "vrf_r1" else "default-route on front0"

    egress = Mock(side_effect=screen)
    monkeypatch.setattr(remote_wake, "refused_egress", egress)
    binds = {}

    def record(what):
        binds.setdefault(getattr(_RANK, "value", None), []).append(what)
        return 0  # a bind goes on to the real one; a device bind stops here

    def link_kind(request, length, reply, capacity, arg):
        # RTM_GETLINK by IFLA_IFNAME, after the netlink header and struct ifinfomsg; the answer,
        # RTM_NEWLINK, gives vrf_r1 an IFLA_LINKINFO (nested) whose IFLA_INFO_KIND is "vrf".
        data = ctypes.string_at(request, length)
        at, name = 32, b""
        while at + 4 <= length and not name:
            size, kind = struct.unpack_from("=HH", data, at)
            name = data[at + 4 : at + size].rstrip(b"\0") if kind == 3 else b""
            at += max(4, (size + 3) & ~3)
        info = struct.pack("=HHHH", 12, 18 | 0x8000, 8, 1) + b"vrf\0" if name == b"vrf_r1" else b""
        seq = struct.unpack_from("=I", data, 8)[0]
        answer = struct.pack("=IHHII", 32 + len(info), 16, 0, seq, 0) + bytes(16) + info
        ctypes.memmove(reply, answer, len(answer))
        return len(answer)

    # NIQL's hooks: fn(fd, attempt, arg) for each bind (attempt 1 inside a VRF), fn(fd, dev, arg)
    # for SO_BINDTODEVICE, and fn(req, len, reply, cap, arg) for a link query.
    c_int, c_ptr, c_size = ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t
    bind_hook = ctypes.CFUNCTYPE(c_int, c_int, c_int, c_ptr)(
        lambda fd, attempt, arg: record("bind inside the VRF" if attempt else "plain bind")
    )
    device_hook = ctypes.CFUNCTYPE(c_int, c_int, ctypes.c_char_p, c_ptr)(
        lambda fd, device, arg: record(f"SO_BINDTODEVICE {device.decode()}")
    )
    kind_hook = ctypes.CFUNCTYPE(c_int, c_ptr, c_size, c_ptr, c_size, c_ptr)(link_kind)
    # A library that asks the kernel for a master's kind takes vrf_r1's from this stand-in; one that
    # takes any master for a VRF has no such hook.
    set_kinds = getattr(hooks, "niql_test_set_rtnl_link", None)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    channels = []

    def run(rank):
        _RANK.value = rank
        worker = IdleNotificationRuntime(
            world.comm(rank),
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("tcp",),
            card=("mlx5_0", "roce", "vrf_r1", 1) if rank else None,
        )
        # The leader's links, (follower, channel, key) each, or the follower's (channel, key).
        state, failed, connected, _ = worker._setup_tcp(rank, [1])
        channel = (state[0][1] if rank == 0 else state[0]) if state else None
        if channel is not None:
            channels.append(channel)
        return failed, connected, channel

    hooks.niql_test_set_tcp_bind(bind_hook, None)
    hooks.niql_test_set_bindtodevice(device_hook, None)
    if set_kinds is not None:
        set_kinds(kind_hook, None)
    try:
        results = _run_ranks(2, run)
        assert [result[:2] for result in results] == [({}, {1}), ({}, {1})]
        entered = ["SO_BINDTODEVICE vrf_r1", "bind inside the VRF"]
        assert binds == {1: entered, 0: entered}, (
            f"each socket must enter vrf_r1 before it binds its address; NIQL's binds by rank: "
            f"{binds}"
        )
        (_, _, dial), (_, _, listener) = results
        for channel in (dial, listener):
            info = channel.info()
            assert (info["tcp_pin"], info["tcp_dev"]) == (1, "vrf_r1"), info
        # The early screen, then the plain listener's by the port it took (NIQL closes the
        # listener once it admits the dial): inside vrf_r1, from the card's address, and never the
        # main table's route, which the screen refuses.
        bound = ("127.0.0.1", "127.0.0.1", False)
        calls = [(call.args, call.kwargs) for call in egress.call_args_list]
        assert calls == [(bound, {"oif": "vrf_r1"}), (bound, {"oif": "vrf_r1", "port": ANY})], calls
        assert calls[1][1]["port"] > 0
    finally:
        for channel in channels:
            channel.close()
        hooks.niql_test_set_tcp_bind(None, None)
        hooks.niql_test_set_bindtodevice(None, None)
        if set_kinds is not None:
            set_kinds(None, None)


def test_each_rail_pair_takes_the_leaders_card_on_that_rail(monkeypatch) -> None:
    """Followers on two rails, two of them on one: the leader describes each of its rail cards
    once, each follower takes its verdict from the leader's descriptor for its own rail (the same
    bytes as the leader's call for that follower), and each of the leader's pinned channels binds
    that rail's device and address."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    def choose(source, destination):
        note = f"pinned: the source to {source.netdev}, the destination to {destination.netdev}"
        return _pin_choice(pin=1, src=source.netdev, dst=destination.netdev, note=note)

    followers = {1: ("mlx5_0", "ib_p1r1"), 2: ("mlx5_3", "ib_p1r3"), 3: ("mlx5_0", "ib_p1r1")}
    rails = [("mlx5_0", "ib_p1r1", "127.0.0.1"), ("mlx5_3", "ib_p1r3", "127.0.0.3")]
    run = _run_pin_pair(monkeypatch, choose, followers=followers, rails=rails)
    assert [transport for transport, _ in run.results] == ["tcp"] * 4
    # Each rail card of the leader's is described once, whatever the number of its followers.
    assert [call for call in run.described if call[0] == 0] == [(0, "mlx5_0"), (0, "mlx5_3")]
    leader = {destination: source for rank, source, destination in run.verdicts if rank == 0}
    followed = [(rank, source, dest) for rank, source, dest in run.verdicts if rank != 0]
    assert sorted(rank for rank, _, _ in followed) == [1, 2, 3] and len(leader) == 3
    for rank, source, destination in followed:
        # The same bytes as the leader's call for this follower, from its card on this rail.
        assert leader[destination] == source
        assert remote_wake.Endpoint.from_bytes(source).device == followers[rank][0]
        assert remote_wake.Endpoint.from_bytes(destination).device == followers[rank][0]
    # The leader's channels, in rank order: each rail's device and address.
    assert [bind for bind in run.binds if bind[0] == 0] == [
        (0, "ib_p1r1", "127.0.0.1"),
        (0, "ib_p1r3", "127.0.0.3"),
        (0, "ib_p1r1", "127.0.0.1"),
    ]
    assert sorted(bind for bind in run.binds if bind[0] != 0) == [
        (1, "ib_p1r1", "127.0.0.1"),
        (2, "ib_p1r3", "127.0.0.1"),
        (3, "ib_p1r1", "127.0.0.1"),
    ]
    assert sorted(text.split(";")[0] for _, text in run.lines) == [
        f"MPI idle notification TCP pin {where} rank {rank}: pinned"
        for where in ("at", "for")
        for rank in (1, 2, 3)
    ]


def test_the_leader_describes_each_port_of_a_device_at_its_own_address(monkeypatch) -> None:
    """The leader's mlx5_0 has an InfiniBand port on one rail and a RoCE port on another, each
    with its own address, and followers on both rails, as _setup_tcp takes them: the leader's
    source on each follower's rail, then its side of the verdict. The leader describes each port
    at its own address, once however many followers it serves, and each pair's verdict takes its
    own port's descriptor. Fail-before: the leader kept one descriptor per device name, so the
    RoCE pair's verdict took the InfiniBand port's, which holds another address, unchecked."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    topology = _topology(
        _card("mlx5_0", port=1, address="127.0.0.1", netdevs=("ib_p1r1",)),
        _card("mlx5_0", port=2, link="roce", address="127.0.0.2", netdevs=("roce_p2r2",)),
    )
    ports = {
        "127.0.0.1": _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"),
        "127.0.0.2": _endpoint("host0", "mlx5_0", "roce_p2r2", "127.0.0.2", port=2),
    }
    described = []

    def describe(gpu_pci, device, *, port=None, local_ip=None):
        described.append((device, port, local_ip))
        return ports[local_ip]

    monkeypatch.setattr(remote_wake, "describe", describe)
    monkeypatch.setattr(
        remote_wake,
        "pair_choice",
        lambda source, destination: _pin_choice(src=source.netdev, dst=destination.netdev),
    )
    cache = {}
    sources = []
    for card, netdev in [
        (("mlx5_0", "ib", "", 1), "ib_p1r1"),
        (("mlx5_0", "roce", "", 2), "roce_p2r2"),
        (("mlx5_0", "ib", "", 1), "ib_p1r1"),
    ]:
        local, _, named, refusal = runtime._leader_socket_source(topology, *card)
        assert refusal is None and named == ("mlx5_0", card[3])
        follower = _endpoint("host1", card[0], netdev, "127.0.0.9", port=card[3]).data
        source, choice, note = runtime._leader_choice(topology, None, card, follower, local, cache)
        assert note is None
        sources.append((local, source.address, choice.src_bind))
    assert described == [("mlx5_0", 1, "127.0.0.1"), ("mlx5_0", 2, "127.0.0.2")]
    assert sources == [
        ("127.0.0.1", "127.0.0.1", "ib_p1r1"),
        ("127.0.0.2", "127.0.0.2", "roce_p2r2"),
        ("127.0.0.1", "127.0.0.1", "ib_p1r1"),
    ]


def test_the_leader_looks_up_its_cards_socket_address_once_per_setup(monkeypatch) -> None:
    """Three followers on one InfiniBand card of the leader's, whose socket address NIQL
    describes. The leader looks it up once per setup, by device and port, and the next worker's
    setup looks again. Fail-before: the leader described its card again for each follower."""
    reads = []

    def leader(local_ip):
        reads.append(local_ip)
        return _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1")

    followers = {rank: ("mlx5_0", "ib_p1r1") for rank in (1, 2, 3)}
    describe = {
        rank: _endpoint(f"host{rank}", "mlx5_0", "ib_p1r1", "127.0.0.1") for rank in followers
    }
    describe[0] = leader
    for _ in range(2):  # two workers
        reads.clear()
        run = _run_pin_pair(
            monkeypatch, _pin_choice(**_PINNED), describe=describe, followers=followers, ipoib=True
        )
        assert [transport for transport, _ in run.results] == ["tcp"] * 4
        # Its socket address (no local_ip) once, then its descriptor for the pairs.
        assert reads == [None, "127.0.0.1"]


def _two_port_roce_host(tmp_path) -> str:
    """A host tree NIQL reads (its ``sys_root``): GPU 0000:03:00.0 and a RoCE card, mlx5_0, behind
    one PCIe switch on NUMA node 0, whose two ports each hold an IPv4 GID on their own network
    device: port 1 10.66.1.11 on eth_p1, port 2 10.66.2.11 on eth_p2. No route, mount or LNet
    network marks either device."""
    root = tmp_path / "two-port-roce"

    def put(path, text):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def pci(bridges, bdf, vendor, cls):
        function = root / "sys/devices/pci0000:00" / bridges / bdf
        put(function.relative_to(root) / "numa_node", "0\n")
        put(function.relative_to(root) / "vendor", vendor + "\n")
        put(function.relative_to(root) / "class", cls + "\n")
        (root / "sys/bus/pci/devices").mkdir(parents=True, exist_ok=True)
        (root / "sys/bus/pci/devices" / bdf).symlink_to(
            f"../../../devices/pci0000:00/{bridges}/{bdf}"
        )

    def gid(words):
        return ":".join(f"{word:04x}" for word in words) + "\n"

    for cpu in range(8):
        (root / f"sys/devices/system/cpu/cpu{cpu}/node{cpu // 4}").mkdir(parents=True)
    pci("0000:00:01.0/0000:01:00.0/0000:02:00.0", "0000:03:00.0", "0x10de", "0x030200")
    card = "0000:00:01.0/0000:01:00.0/0000:02:01.0"
    pci(card, "0000:04:00.0", "0x15b3", "0x020000")
    device = root / "sys/class/infiniband/mlx5_0"
    device.mkdir(parents=True)
    (device / "device").symlink_to(f"../../../devices/pci0000:00/{card}/0000:04:00.0")
    for port, (ip, netdev) in {1: ("10.66.1.11", "eth_p1"), 2: ("10.66.2.11", "eth_p2")}.items():
        base = f"sys/class/infiniband/mlx5_0/ports/{port}"
        put(f"{base}/state", "4: ACTIVE\n")
        put(f"{base}/link_layer", "Ethernet\n")
        put(f"{base}/rate", "400 Gb/sec (4X)\n")
        a, b, c, d = (int(part) for part in ip.split("."))
        for k in range(4):
            words = (
                (0, 0, 0, 0, 0, 0xFFFF, a << 8 | b, c << 8 | d)
                if k == 3
                else (0xFE80, 0, 0, 0, 0x0200, 0, 0, 0x0300 + port)
            )
            put(f"{base}/gids/{k}", gid(words))
            put(f"{base}/gid_attrs/types/{k}", "RoCE v2\n" if k >= 2 else "IB/RoCE v1\n")
            put(f"{base}/gid_attrs/ndevs/{k}", f"{netdev}\n")
        put(f"sys/class/net/{netdev}/type", "1\n")
    put(
        "proc/net/route",
        "Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\t\tMTU\tWindow\tIRTT\n",
    )
    put("proc/self/mountinfo", "")
    put("niql-ifaddrs", "eth_p1 10.66.1.11\neth_p2 10.66.2.11\n")
    return str(root)


def test_the_leader_describes_the_port_of_its_card_on_the_followers_rail(
    monkeypatch, tmp_path
) -> None:
    """In NIQL's own reading of a host tree, the leader's card on a follower's rail is port 2 of a
    RoCE card whose two ports each hold an address on their own network device. The leader's
    descriptor for the pair names that port (NIQL's device:port entry): port 2, its address and
    its network device. Fail-before: the lookup named the device alone, NIQL described its first
    port, which holds another address, and the leader had no descriptor for the pair."""
    import functools

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    _helper_or_skip(_remote_wake.pair_library, "NIQL's pair verdict in the helper")
    # Only the tree's cards count, not a job list of the host running the test: NIQL reads the
    # lists in its environment, and NCCL's configuration files under the tree.
    for name in ("NCCL_IB_HCA", "NCCL_CONF_FILE", "UCX_NET_DEVICES", "NIXL_UCX_NET_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    root = _two_port_roce_host(tmp_path)
    gpu = "0000:03:00.0"
    topology = _remote_wake.topology(gpu, sys_root=root)
    assert [(card.device, card.port, card.address) for card in topology.cards] == [
        ("mlx5_0", 1, "10.66.1.11"),
        ("mlx5_0", 2, "10.66.2.11"),
    ]
    monkeypatch.setattr(
        _remote_wake, "describe", functools.partial(_remote_wake.describe, sys_root=root)
    )
    monkeypatch.setattr(_remote_wake, "pair_choice", lambda source, destination: "verdict")
    follower = _endpoint("host1", "mlx5_0", "eth_p2", "10.66.2.9", port=2).data
    source, choice, note = runtime._leader_choice(
        topology, gpu, ("mlx5_0", "roce", "", 2), follower, "10.66.2.11", {}
    )
    assert (note, choice) == (None, "verdict")
    assert (source.device, source.port, source.address, source.netdev) == (
        "mlx5_0",
        2,
        "10.66.2.11",
        "eth_p2",
    )
    # A follower on port 1 of the same card gets port 1's descriptor.
    own, note = runtime._own_endpoint(gpu, "mlx5_0", 1, "10.66.1.11")
    assert note is None and (own.port, own.address, own.netdev) == (1, "10.66.1.11", "eth_p1")


def test_an_end_refuses_a_descriptor_of_another_port(monkeypatch) -> None:
    """NIQL describes the port the end names; a descriptor of another port of the device, which
    is a card of its own, is refused, as is one with another address."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    asked = []

    def describe(gpu_pci, device, **kwargs):
        asked.append((device, kwargs))
        return _endpoint("host0", device, "eth_p1", "10.66.2.11", port=1)

    monkeypatch.setattr(_remote_wake, "describe", describe)
    assert runtime._own_endpoint(None, "mlx5_0", 2, "10.66.2.11") == (
        None,
        "its descriptor's card mlx5_0 is port 1, not its card's port 2",
    )
    assert asked == [("mlx5_0", {"port": 2, "local_ip": "10.66.2.11"})]


@pytest.mark.parametrize("who", ["follower", "leader", "address"])
def test_an_end_without_a_matching_descriptor_keeps_the_pair_unpinned(monkeypatch, who) -> None:
    """The follower or the leader cannot describe its card, or NIQL describes the follower's with
    another address than its channel's: there is no verdict, neither end asks for a device, and
    both ends say why at INFO."""
    describe = {
        0: _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"),
        1: _endpoint("host1", "mlx5_0", "ib_p1r1", "127.0.0.1"),
    }
    if who == "address":
        describe[1] = _endpoint("host1", "mlx5_0", "ib_p1r1", "192.0.2.7")
        why = "its descriptor's card mlx5_0 holds 192.0.2.7, not its socket address 127.0.0.1"
    else:
        describe[0 if who == "leader" else 1] = OSError(errno.ENOENT, "no pair verdict")
        why = "no descriptor ([Errno 2] no pair verdict)"
    run = _run_pin_pair(monkeypatch, AssertionError("no verdict"), describe=describe)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.verdicts == []
    assert run.binds == [(1, None, "127.0.0.1"), (0, None, None)]
    assert run.pinned == [(1, False), (0, False)]
    if who == "leader":
        leader = follower = f"the leader: {why}"
    else:
        leader, follower = f"the follower: {why}", why
    assert sorted(run.lines) == [
        ("info", f"MPI idle notification TCP pin at rank 1: unpinned (no verdict: {follower})"),
        ("info", f"MPI idle notification TCP pin for rank 1: unpinned (no verdict: {leader})"),
    ]


def test_an_end_describes_its_card_with_its_socket_address(monkeypatch) -> None:
    """A RoCE card holds two IPv4 GIDs, and the follower's socket address is the second, which its
    address-map entry chose. NIQL describes the card with the address it is asked for, or else
    with its first GID, so each end asks for its channel's address: the descriptor then matches
    and the pair pins. Fail-before: the follower's descriptor carried the first GID, so the pair
    had no verdict and stayed unpinned."""

    def two_gids(local_ip):
        return _endpoint("host1", "mlx5_0", "ib_p1r1", local_ip or "192.0.2.7")

    describe = {0: _endpoint("host0", "mlx5_0", "ib_p1r1", "127.0.0.1"), 1: two_gids}
    run = _run_pin_pair(monkeypatch, _pin_choice(**_PINNED), describe=describe)
    assert [transport for transport, _ in run.results] == ["tcp", "tcp"]
    assert run.described == [(1, "mlx5_0"), (0, "mlx5_0")]
    assert len(run.verdicts) == 2
    assert run.pinned == [(1, True), (0, True)]


def test_describe_passes_its_address_to_niql(monkeypatch) -> None:
    """``describe`` hands NIQL the address it is given as the options' ``local_ip``, and none when
    it is given none (NIQL's own pick)."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    asked = []

    def endpoint_describe(options, rack_id, out):
        asked.append(options._obj.local_ip)
        return 0

    library = SimpleNamespace(endpoint_describe=endpoint_describe)
    monkeypatch.setattr(remote_wake, "pair_library", lambda: library)
    remote_wake.describe(None, "mlx5_0", local_ip="192.0.2.9")
    remote_wake.describe(None, "mlx5_0")
    assert asked == [b"192.0.2.9", None]


def test_an_endpoint_reads_its_descriptor_and_refuses_a_short_one() -> None:
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    endpoint = _endpoint("host1", "mlx5_11", "ib_p2r4", "172.16.112.64", vrf="")
    assert (endpoint.host, endpoint.device, endpoint.netdev, endpoint.address, endpoint.vrf) == (
        "host1",
        "mlx5_11",
        "ib_p2r4",
        "172.16.112.64",
        "",
    )
    size = ctypes.sizeof(remote_wake._EndpointDesc)
    assert len(endpoint.data) == size
    # A longer descriptor (fields appended) reads as this one.
    longer = bytearray(endpoint.data) + bytes(8)
    longer[:4] = (size + 8).to_bytes(4, sys.byteorder)
    assert remote_wake.Endpoint.from_bytes(bytes(longer)).device == "mlx5_11"
    # A shorter one is refused, as NIQL refuses it.
    with pytest.raises(ValueError, match="too short"):
        remote_wake.Endpoint.from_bytes(endpoint.data[:-1])
    declared = bytearray(endpoint.data)
    declared[:4] = (size - 1).to_bytes(4, sys.byteorder)
    with pytest.raises(ValueError, match="declares"):
        remote_wake.Endpoint.from_bytes(bytes(declared))


# --------------------------------------------------------------------------- the measure
# Where NIQL's verdict says RDMA and TCP are both safe for a pair, the follower gets both channels,
# the leader times them against each other (NIQL's measure), and the follower keeps the faster.


def _run_measured_pair(
    monkeypatch,
    verdict,
    *,
    answer=None,
    measure=True,
    safe=True,
    tcp_refused=None,
    close_fails=None,
):
    """A leader and one remote follower whose pair NIQL finds safe on both transports (``safe``),
    on the fake NIQL, with a 6 ms measure gap. The measure's verdict is scripted: ``verdict`` at the
    leader, ``answer`` at the follower (by default the same). Returns a namespace with the
    transports, the first notice's result, the measure calls, each end's gap and time left to its
    deadline at its call, the channels by transport, the leader's followers line, the pairs' measure
    lines, the leader's cost line, the collectives, and each rank's channels as (tcp, closed) when
    it starts to serve. ``tcp_refused`` refuses TCP domains on those addresses, and
    ``close_fails`` fails a rank's first channel close (the fake's)."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _fake_zmq_queue(monkeypatch, Mock(side_effect=AssertionError("ZeroMqQueue used")))
    fabric = _FakeNiql(tcp_refused=tcp_refused, close_fails=close_fails)
    _use_fake_niql(monkeypatch, fabric)
    rails = _topology(_card("mlx5_0", address="127.0.0.1", netdevs=("ib0",)), choice="mlx5_0")
    monkeypatch.setattr(remote_wake, "topology", lambda *args, **kwargs: rails)
    monkeypatch.setattr(remote_wake, "refused_egress", Mock(return_value=None))
    monkeypatch.setattr(
        remote_wake,
        "describe",
        lambda gpu_pci, device, **kwargs: _endpoint(
            f"host{_RANK.value}", device, "ib0", "127.0.0.1"
        ),
    )
    choice = _pin_choice(pin=0, why="off", end="the source", note="unpinned", measure=safe)
    monkeypatch.setattr(remote_wake, "pair_choice", lambda source, destination: choice)
    calls = []
    bounds = {}
    entered = {}
    measure_step = runtime.IdleNotificationRuntime._measure_pairs

    def timed_measure_step(self, rank, *args, **kwargs):
        # The clock just before the step reads its own to set its deadline.
        entered[rank] = time.monotonic()
        return measure_step(self, rank, *args, **kwargs)

    def measure_pairs(pairs, gap_ns, deadline):
        calls.append(("time", [(rdma.domain.device, tcp.tcp) for rdma, tcp in pairs]))
        bounds["leader"] = (gap_ns, deadline, time.monotonic())
        return [verdict] * len(pairs)

    def measure_answer(channel, tcp_channel, deadline):
        calls.append(("answer", (channel.tcp, tcp_channel.tcp)))
        bounds["follower"] = (deadline, time.monotonic())
        return verdict if answer is None else answer

    monkeypatch.setattr(runtime.IdleNotificationRuntime, "_measure_pairs", timed_measure_step)
    monkeypatch.setattr(remote_wake, "measure", measure_pairs)
    monkeypatch.setattr(remote_wake, "measure_answer", measure_answer)
    log = _log_levels(monkeypatch)
    world = _ThreadWorld(2)
    tiers = [runtime.WakeTier.REMOTE] * 2
    ends = [None, None]

    def run(rank):
        _RANK.value = rank
        comm = world.comm(rank)
        worker = IdleNotificationRuntime(
            comm,
            "127.0.0.1" if rank else None,
            tiers,
            None,
            remote=("rdma", "tcp"),
            card=("mlx5_0", "ib", "", 1) if rank else None,
            measure=measure,
        )
        executor = _remote_executor(rank)
        with worker.worker(executor):
            # This rank's channels as it starts to serve: (tcp, closed) for each.
            with fabric.lock:
                mine = [channel for channel in fabric.channels if channel.rank == rank]
            ends[rank] = sorted((channel.tcp, channel.closed) for channel in mine)
            result = executor.request_broadcaster.idle_notification.count(
                rank,
                [],
                lambda count: comm.bcast(count),
                (lambda: ["request"]) if rank == 0 else None,
            )
        return worker.remote_transport, result

    results = _run_ranks(2, run)
    messages = [(name, str(args[0])) for name, args, _ in log.mock_calls if args]
    cost = "MPI idle notification measure: "
    return SimpleNamespace(
        results=results,
        calls=calls,
        bounds=bounds,
        entered=entered,
        rdma=[channel for channel in fabric.channels if not channel.tcp],
        tcp=[channel for channel in fabric.channels if channel.tcp],
        followers=[text for _, text in messages if text.startswith("MPI idle notification remote")],
        lines=sorted(
            item
            for item in messages
            if item[1].startswith("MPI idle notification measure") and not item[1].startswith(cost)
        ),
        costs=[item for item in messages if item[1].startswith(cost)],
        kinds=world.kinds,
        ends=ends,
    )


_RDMA_SETUP = ["gather", "scatter", "allgather", "allgather"]
_TCP_SETUP = ["gather", "bcast", "gather", "scatter", "allgather", "allgather"]
# The count, and with an RDMA follower the completed loop's meeting before any rank closes.
_RDMA_COUNT = ["bcast", "ibarrier"]


def _assert_measure_cost(run, *, pairs, gap_ms) -> None:
    """Both ends bound the measure alike: NIQL's round trips (``_REMOTE_MEASURE_S``) plus
    ``MEASURE_STEPS`` probe gaps of the leader's ``gap_ms``; the leader times it with that gap and
    logs its cost once, at INFO."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm._torch.pyexecutor import remote_wake

    gap_ns, *leader = run.bounds["leader"]
    assert gap_ns == gap_ms * 1_000_000
    bound = runtime._REMOTE_MEASURE_S + remote_wake.MEASURE_STEPS * gap_ms / 1e3
    # Each end's deadline is the bound past its own clock read in the measure step: between
    # the test's reads on entering the step and in the measure call (1 µs is float rounding).
    for rank, (deadline, called) in ((0, leader), (1, run.bounds["follower"])):
        assert run.entered[rank] + bound - 1e-6 <= deadline <= called + bound + 1e-6
    ((level, text),) = run.costs
    noun = "pair" if pairs == 1 else "pairs"
    assert level == "info"
    assert re.fullmatch(
        rf"MPI idle notification measure: {pairs} {noun} timed in \d+ ms, probes {gap_ms} ms apart",
        text,
    ), text


@pytest.mark.parametrize("choice", ["rdma", "tcp"])
def test_a_pair_safe_on_both_keeps_the_faster_and_closes_the_other(monkeypatch, choice) -> None:
    """The follower gets an RDMA and a TCP channel; the leader times them (one call for its
    pairs) while the follower answers; both ends keep the verdict's channel and close the other,
    and the notice comes on the one kept. The pair's line has both medians and the choice."""
    verdict = _measured(choice=choice, rdma_ns=905_000, tcp_ns=812_000)
    run = _run_measured_pair(monkeypatch, verdict)
    assert [transport for transport, _ in run.results] == [choice, choice]
    assert run.results[0][1] == (["request"], 1)
    assert sorted(run.calls) == [("answer", (False, True)), ("time", [("mlx5_0", True)])]
    # RDMA's setup, TCP's for the measure, the measure's agreement; then the count.
    count = _RDMA_COUNT if choice == "rdma" else ["bcast"]
    assert all(kinds == _RDMA_SETUP + _TCP_SETUP + ["allgather"] + count for kinds in run.kinds)
    # The loser is closed before either end serves, and the one kept is open; all close at the end.
    kept = [(False, False), (True, True)] if choice == "rdma" else [(False, True), (True, False)]
    assert run.ends == [kept, kept]
    assert all(channel.closed for channel in run.rdma + run.tcp)
    words = f"measured rdma 905 µs vs tcp 812 µs, chose {choice}; niql's line"
    assert run.lines == [
        ("debug", f"MPI idle notification measure at rank 1: {words}"),
        ("debug", f"MPI idle notification measure for rank 1: {words}"),
    ]
    _assert_measure_cost(run, pairs=1, gap_ms=6)
    expected = (
        "rdma 1 (the leader sends from mlx5_0 (1)); rank 1: rdma on mlx5_0"
        if choice == "rdma"
        else "tcp 1; rank 1: tcp (measure: tcp faster)"
    )
    assert run.followers == [f"MPI idle notification remote followers: {expected}"]


@pytest.mark.parametrize(
    "which, close_fails",
    [("both", None), ("follower", None), ("both", 0), ("both", 1)],
    ids=["both", "follower", "both-leader_close_fails", "both-follower_close_fails"],
)
def test_a_pair_the_measure_gives_no_verdict_is_set_up_again_on_rdma_alone(
    monkeypatch, which, close_fails
) -> None:
    """No verdict, at both ends or at the follower alone (where the leader had one): neither
    channel's stream is known, so both close at both ends and the pair is set up again on RDMA,
    with no second measure. Where a rank's first close fails, it is logged once, that rank's other
    channel still closes, and every rank sets the pair up again together. Fail-before
    ("close_fails"): the close's OSError left that rank's setup, while the other rank waited in
    the setup's first collective."""
    from tensorrt_llm.logger import logger

    warning = Mock()
    monkeypatch.setattr(logger, "warning", warning)
    failed = _measured(choice=None, why="failed", status=-errno.ETIMEDOUT, rdma_ns=0, tcp_ns=0)
    verdict = failed if which == "both" else _measured(choice="tcp")
    errors = None if close_fails is None else {close_fails: OSError(errno.EIO, "the close failed")}
    run = _run_measured_pair(monkeypatch, verdict, answer=failed, close_fails=errors)
    assert [transport for transport, _ in run.results] == ["rdma", "rdma"]
    assert run.results[0][1] == (["request"], 1)
    expected = _RDMA_SETUP + _TCP_SETUP + ["allgather"] + _RDMA_SETUP + _RDMA_COUNT
    assert all(kinds == expected for kinds in run.kinds)
    assert len(run.rdma) == 4 and len(run.tcp) == 2
    # Both measured channels are closed before either end serves; the new RDMA one is open.
    assert run.ends == [[(False, False), (False, True), (True, True)]] * 2
    assert all(channel.closed for channel in run.rdma + run.tcp)
    why = os.strerror(errno.ETIMEDOUT)
    assert [level for level, text in run.lines if f"no measure verdict ({why})" in text] == [
        "info",
        "info",
    ]
    _assert_measure_cost(run, pairs=1, gap_ms=6)
    closes = [call.args[0] for call in warning.call_args_list if "close" in call.args[0]]
    assert closes == (
        []
        if close_fails is None
        else ["MPI idle notification: a link's close ([Errno 5] the close failed)"]
    )


@pytest.mark.parametrize("case", ["off", "unsafe", "refused"])
def test_without_the_measure_or_a_safe_tcp_path_the_follower_keeps_rdma_alone(
    monkeypatch, case
) -> None:
    """With the measure off (the runtime's static order), no TCP channel
    is set up for an RDMA follower. Where NIQL finds TCP not safe for the pair, or the follower's TCP
    channel cannot open, nothing is measured, and the leader says why at INFO: NIQL's verdict in its
    own words, or the setup's failure."""
    refused = {"127.0.0.1": OSError(errno.EADDRNOTAVAIL, "no such address")}
    run = _run_measured_pair(
        monkeypatch,
        _measured(choice="tcp"),
        measure=case != "off",
        safe=case != "unsafe",
        tcp_refused=refused if case == "refused" else None,
    )
    assert [transport for transport, _ in run.results] == ["rdma", "rdma"]
    assert run.calls == [] and run.tcp == []
    why = {
        "off": None,
        "unsafe": "niql pair host0 -> host1: T7 (rack unknown): tcp 127.0.0.1 (mlx5_0), unpinned",
        "refused": "listen: EADDRNOTAVAIL",
    }[case]
    want = f"MPI idle notification measure for rank 1: not measured ({why}); it keeps rdma alone"
    assert run.lines == ([] if why is None else [("info", want)])
    assert run.costs == [] and run.bounds == {}
    setup = _RDMA_SETUP if case == "off" else _RDMA_SETUP + _TCP_SETUP
    assert all(kinds == setup + _RDMA_COUNT for kinds in run.kinds)


def test_native_measure_times_two_endpoints_and_leaves_both_clean() -> None:
    """NIQL for real, over two TCP pairs on loopback (the first stands in for RDMA, whose probes
    NIQL times the same way): both ends get one verdict with both medians, and afterwards each pair
    carries a sealed notice at once, since nothing of the measure is left on either. The verdict
    is NIQL's rule (``niql_remote_measure_choose``) on the medians it reports, under the names
    the binding gives it."""
    import ctypes

    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    first, second = _niql_tcp_pairs(2)
    answer = None
    try:
        deadline = time.monotonic() + 10
        answers = []
        # A daemon, as the pairs' admit threads are: an answer stuck past its join cannot hold the
        # process's exit.
        answer = threading.Thread(
            target=lambda: answers.append(
                remote_wake.measure_answer(first[1], second[1], deadline)
            ),
            daemon=True,
        )
        answer.start()
        # 5 ms probe gaps: the call pauses after every step but its last, so it takes at least
        # MEASURE_STEPS - 1 gaps, where NIQL's 1 ms default would take about a fifth of that.
        start = time.monotonic()
        (verdict,) = remote_wake.measure([(first[0], second[0])], 5_000_000, deadline)
        took = time.monotonic() - start
        answer.join(10)
        assert took >= (remote_wake.MEASURE_STEPS - 1) * 0.005, took
        (answered,) = answers
        assert verdict.status == 0 and verdict.rdma_ns > 0 and verdict.tcp_ns > 0, verdict
        # NIQL's own rule on the two medians, not a copy of it: the first leg (RDMA's) unless the
        # TCP median is lower by more than the tie band.
        choose = remote_wake.bind_native(
            os.environ.get(remote_wake._LIBRARY_ENV) or remote_wake._TH_COMMON_LIBRARY,
            {
                "niql_remote_measure_choose": (
                    ctypes.c_int32,
                    [ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32)],
                    False,
                )
            },
            "niql_remote_",
        ).measure_choose
        why = ctypes.c_int32()
        leg = choose(verdict.rdma_ns, verdict.tcp_ns, ctypes.byref(why))
        # NIQL_REMOTE_MEASURE_EP (1) or _FD (2); NIQL_REMOTE_M_FASTER (1) or _TIE (2).
        assert (verdict.choice, verdict.why) == (
            {1: "rdma", 2: "tcp"}[leg],
            {1: "faster", 2: "tie"}[why.value],
        )
        assert (answered.choice, answered.why, answered.rdma_ns, answered.tcp_ns) == (
            verdict.choice,
            verdict.why,
            verdict.rdma_ns,
            verdict.tcp_ns,
        )
        assert "replies on tcp" in verdict.line
        key = remote_wake.new_key()
        for leader, follower in (first, second):
            leader.send(remote_wake.seal(key, remote_wake.notice_record(3, True, 1)))
            data = follower.receive(time.monotonic() + 5)
            assert remote_wake.open_notice(key, data, 3) == (3, True, 1)
    finally:
        # The answer runs in NIQL on the follower ends until its deadline: close after it.
        if answer is not None and answer.ident is not None:
            answer.join(15)
        if answer is None or not answer.is_alive():
            for leader, follower in (first, second):
                leader.close()
                follower.close()


def _pair_library_or_skip():
    return _helper_or_skip(_remote_wake.pair_library, "NIQL's pair verdict in the helper")


def test_native_pair_verdict_takes_the_gates_at_both_ends() -> None:
    """NIQL's own verdict over descriptors as this binding lays them out: a pure function of the two
    descriptors, so both ends agree; each gate's reason names its end."""
    from tensorrt_llm._torch.pyexecutor import remote_wake

    _pair_library_or_skip()
    crossed = dict(route_first=0, route_dev="ib_p2r1")
    src = _endpoint("host0", "mlx5_0", "ib_p1r1", "172.16.64.61", **crossed)
    dst = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", **crossed)
    pinned = remote_wake.pair_choice(src, dst)
    assert pinned == remote_wake.pair_choice(src, dst)
    assert (pinned.pin, pinned.why, pinned.src_bind, pinned.dst_bind) == (
        1,
        "ok",
        "ib_p1r1",
        "ib_p1r1",
    )
    # RDMA and TCP are both safe on these cards, so the auto request asks for the measure; the
    # line keeps TCP's pin with TCP, the next transport.
    assert pinned.measure is True
    assert pinned.note == "pinned: the source to ib_p1r1, the destination to ib_p1r1"
    assert (
        "rdma and tcp both safe: measure; then tcp (pinned: the source to ib_p1r1, the destination to "
        "ib_p1r1)" in pinned.line
    )
    # The measure's probe gap comes from the destination's deepest idle state: twice its target
    # residency, at least 1 ms (also when it is unknown, as here); the source's does not count.
    assert pinned.measure_gap_ns == 1_000_000
    deep = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", idle_us=3000, **crossed)
    assert remote_wake.pair_choice(src, deep).measure_gap_ns == 6_000_000
    assert remote_wake.pair_choice(deep, dst).measure_gap_ns == 1_000_000
    # A card without an IPv4 address carries no TCP: RDMA alone, nothing to measure, no pin.
    rdma_only = remote_wake.pair_choice(src, _endpoint("host1", "mlx5_0", "ib_p1r1", ""))
    assert (rdma_only.measure, rdma_only.pin, rdma_only.measure_gap_ns) == (False, 0, 0)
    assert "excluded: tcp (destination: no IPv4 address on the card)" in rdma_only.line
    # Strict rp_filter with another port's route first, at the destination.
    strict = _endpoint("host1", "mlx5_0", "ib_p1r1", "172.16.64.63", rp_filter=1, **crossed)
    declined = remote_wake.pair_choice(src, strict)
    assert (declined.pin, declined.why, declined.end, declined.off_card) == (
        -1,
        "strict reverse-path filter",
        "the destination",
        True,
    )
    assert declined.src_bind == declined.dst_bind == ""
    assert declined.note == (
        "not pinned: strict reverse-path filter at the destination (rp_filter 1 on ib_p1r1, "
        "ib_p2r1's route first); the source leaves by ib_p2r1"
    )
    # Off at an end, and two cards in different subnets.
    off = _endpoint("host0", "mlx5_0", "ib_p1r1", "172.16.64.61", wanted=False, **crossed)
    unasked = remote_wake.pair_choice(off, dst)
    assert (unasked.pin, unasked.why, unasked.end) == (0, "pin off", "the source")
    far = _endpoint("host1", "mlx5_11", "ib_p2r4", "172.16.112.64")
    apart = remote_wake.pair_choice(src, far)
    assert (apart.pin, apart.why, apart.end) == (-1, "not one subnet", "both ends")
    # Cards in VRFs: pinned by their VRFs, with no device to bind.
    vrf_src = _endpoint("host0", "roce_vf0_r1", "roce_vf0_r1", "240.0.0.144", vrf="vrf_r1_n0")
    vrf_dst = _endpoint("host1", "roce_vf0_r1", "roce_vf0_r1", "240.0.0.145", vrf="vrf_r1_n0")
    in_vrfs = remote_wake.pair_choice(vrf_src, vrf_dst)
    assert (in_vrfs.pin, in_vrfs.src_bind, in_vrfs.dst_bind) == (1, "", "")
    assert in_vrfs.note == "pinned: the source to vrf_r1_n0, the destination to vrf_r1_n0"


@pytest.mark.parametrize(
    "plain_follower, strict",
    [(False, False), (True, False), (True, True)],
    ids=["pinned", "plain", "strict"],
)
def test_native_pin_binds_both_ends_of_a_loopback_pair_to_the_device(
    plain_follower, strict
) -> None:
    """NIQL's TCP pin for real: a TCP channel pair whose ends both bind lo connects pinned, each end
    reports lo as its device, and a sealed notice goes through. A leader that binds lo while the
    follower offers only its plain listener connects to that listener: the leader's pin falls back
    (-1), the follower asked none (0), and the notice still goes through. A strict leader facing
    that follower dials nothing: its connect is refused (``ECONNREFUSED``), as the runtime's
    strict pairs need, whose plain route a screen refused."""
    import socket

    from tensorrt_llm._torch.pyexecutor import remote_wake

    _remote_library_or_skip()
    if not sys.platform.startswith("linux"):
        pytest.skip("SO_BINDTODEVICE is Linux's")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, b"lo")
        except PermissionError as error:
            pytest.skip(f"this kernel refuses an unprivileged SO_BINDTODEVICE: {error}")
    if strict:
        with pytest.raises(OSError) as refused:
            _niql_tcp_pairs(1, bind_device="lo", plain_follower=True, strict=True)
        assert refused.value.errno == errno.ECONNREFUSED
        return
    ((leader, follower),) = _niql_tcp_pairs(1, bind_device="lo", plain_follower=plain_follower)
    try:
        infos = [end.info() for end in (leader, follower)]
        if plain_follower:
            assert [(info["transport"], info["tcp_pin"]) for info in infos] == [
                ("tcp", -1),
                ("tcp", 0),
            ]
        else:
            for info in infos:
                assert (info["transport"], info["tcp_pin"], info["tcp_dev"]) == ("tcp", 1, "lo")
        key = remote_wake.new_key()
        leader.send(remote_wake.seal(key, remote_wake.notice_record(0, True, 1)))
        data = follower.receive(time.monotonic() + 5)
        assert remote_wake.open_notice(key, data, 0) == (0, True, 1)
    finally:
        leader.close()
        follower.close()
