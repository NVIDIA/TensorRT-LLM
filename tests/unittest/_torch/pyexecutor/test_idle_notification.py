# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only ordering tests for request-arrival notification."""

import copy
import datetime
import errno
import json
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

# _socket_paths_allowed and _own_retained_lists are autouse fixtures: importing them applies them here.
from _torch.pyexecutor.idle_notification_test_utils import (  # noqa: F401
    _attached_group,
    _card,
    _check_queue_options,
    _described,
    _fake_mpi_world,
    _fake_zmq_queue,
    _FakeNodeGroup,
    _held_notice_group,
    _node_wake_or_skip,
    _ordinary_executor,
    _own_retained_lists,
    _parked_on_word,
    _run_ranks,
    _socket_paths_allowed,
    _topology,
)

from tensorrt_llm._torch.pyexecutor.idle_notification import IdleRequestNotification
from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import (
    IdleNotificationRuntime,
    _validate_progress_modes,
    can_park_idle_requests,
)
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

pytestmark = pytest.mark.cpu_only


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
            _check_queue_options(kwargs["socket_options"])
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


def _close_zmq_at_once(end) -> None:
    """Close a real ZeroMqQueue without its linger, as a failed loop closes its queues."""
    import zmq

    if end.socket is not None:
        end.socket.setsockopt(zmq.LINGER, 0)
    end.close()


class _ZmqLeaderEnd:
    """The leader's end of one real ZeroMqQueue follower, on a thread of its own, since a ZeroMQ
    socket belongs to one thread. The follower's setup gather hands it the follower's address: the
    thread opens a queue to it, as the runtime's leader does, runs ``before_hello`` with that
    address, puts the hello, then runs each step the test queues with the queue, in order, until
    None. A step that does not come within 30 s ends the thread. Each send is bounded too."""

    def __init__(self, before_hello=None) -> None:
        self.steps: queue.Queue = queue.Queue()
        self.address = None
        self.error: BaseException | None = None
        self._before_hello = before_hello
        self._thread: threading.Thread | None = None

    def gather(self, value, root=0):
        if isinstance(value, tuple):
            self.address = value
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return None

    def _run(self) -> None:
        import zmq

        from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
        from tensorrt_llm.executor import ipc

        leader = ipc.ZeroMqQueue(
            address=self.address,
            is_server=False,
            name="idle-request-notification",
            socket_options={**runtime._zmq_queue_limits(), zmq.SNDTIMEO: 5000},
        )
        try:
            if self._before_hello is not None:
                self._before_hello(self.address)
            leader.put(runtime._ZMQ_HELLO)
            while (step := self.steps.get(timeout=30)) is not None:
                step(leader)
        except BaseException as error:  # raised again by join()
            self.error = error
        finally:
            _close_zmq_at_once(leader)

    def join(self) -> None:
        self.steps.put(None)
        if self._thread is not None:
            self._thread.join(timeout=30)
            assert not self._thread.is_alive()
        if self.error is not None:
            raise self.error


def _zmq_follower(leader: _ZmqLeaderEnd):
    """The comm and executor of a real ZeroMqQueue follower, rank 1, of ``leader``'s end: the setup
    gather hands the follower's address to it, and the vote agrees with the follower's outcome."""
    comm = SimpleNamespace(
        allgather=Mock(side_effect=lambda failure: [None, failure]),
        gather=Mock(side_effect=leader.gather),
        Free=Mock(),
        Ibarrier=Mock(return_value=SimpleNamespace(Test=Mock(return_value=True))),
    )
    executor = SimpleNamespace(
        dist=SimpleNamespace(rank=1),
        request_broadcaster=SimpleNamespace(idle_notification=None),
        _event_loop_completed=False,
    )
    return comm, executor


def _zmq_port(address) -> tuple[str, int]:
    """The host and port of a ZeroMqQueue's ``tcp://host:port`` address."""
    host, port = address[0].removeprefix("tcp://").rsplit(":", 1)
    return host, int(port)


class _ParkProbe:
    """What a test sees of the real ZeroMqQueue follower that waits on its thread: each untimed
    ``zmq.Poller.poll`` it enters (a park), whether it is parked now, and each monitor event it
    reads. Each park is bounded at ``BOUND_S``, and a park that gets nothing in that time fails the
    test, so a follower whose wake regressed fails instead of hanging. The queue's untimed get is
    bounded the same way, for a follower that waits in it instead (the code before the watch). Polls
    with a timeout, and polls on other threads, pass through."""

    BOUND_S = 20.0

    def __init__(self, monkeypatch) -> None:
        import zmq
        import zmq.utils.monitor as monitor

        from tensorrt_llm.executor import ipc

        self._cond = threading.Condition()
        self._thread = threading.current_thread()
        self.parks = 0
        self.parked = False
        # The monitor's events, (event, value), in the order the follower read them.
        self.events: list[tuple[int, int]] = []
        self.park_at_event: list[int] = []  # the park count when each event was read
        poll = zmq.Poller.poll
        recv = monitor.recv_monitor_message
        get = ipc.ZeroMqQueue.get

        def bounded_poll(poller, timeout=None, *args, **kwargs):
            if timeout is not None or threading.current_thread() is not self._thread:
                return poll(poller, timeout, *args, **kwargs)
            with self._cond:
                self.parks += 1
                self.parked = True
                self._cond.notify_all()
            try:
                ready = poll(poller, int(self.BOUND_S * 1000), *args, **kwargs)
            finally:
                with self._cond:
                    self.parked = False
                    self._cond.notify_all()
            assert ready, f"the parked follower got nothing within {self.BOUND_S:g} s"
            return ready

        def recording_recv(socket, *args, **kwargs):
            event = recv(socket, *args, **kwargs)
            with self._cond:
                self.events.append((event["event"], event["value"]))
                self.park_at_event.append(self.parks)
                self._cond.notify_all()
            return event

        monkeypatch.setattr(zmq.Poller, "poll", bounded_poll)
        monkeypatch.setattr(monitor, "recv_monitor_message", recording_recv)
        monkeypatch.setattr(
            ipc.ZeroMqQueue,
            "get",
            lambda q, timeout=None: get(q, self.BOUND_S if timeout is None else timeout),
        )

    def read(self, event: int) -> int:
        """How many of the monitor's ``event`` the follower has read."""
        with self._cond:
            return sum(1 for e, _ in self.events if e == event)

    def wait(self, ready, what: str, timeout: float = 10.0) -> None:
        """Wait until ``ready(self)`` holds, bounded at ``timeout``."""
        with self._cond:
            assert self._cond.wait_for(lambda: ready(self), timeout), f"the follower never {what}"

    def wait_parked(self, parks: int) -> None:
        """Wait until the follower is parked in its ``parks``-th park, or a later one."""
        self.wait(lambda p: p.parks >= parks and p.parked, f"parked {parks} time(s)")

    def wait_parked_after(self, event: int) -> None:
        """Wait until the follower has read the monitor's ``event`` and parked again after it."""

        def ready(p) -> bool:
            at = [k for k, (e, _) in enumerate(p.events) if e == event]
            return bool(at) and p.parked and p.parks > p.park_at_event[at[-1]]

        self.wait(ready, f"parked again after reading monitor event {event}")


def _once_parked(probe: _ParkProbe, step, parks: int = 1):
    """A leader step that runs ``step`` once the follower is parked in its ``parks``-th park."""

    def run(leader) -> None:
        probe.wait_parked(parks)
        step(leader)

    return run


def _hold_pin(monkeypatch, probe: _ParkProbe, accepted: int, ended: int = 0, entered=None) -> None:
    """Hold the follower's pin until its monitor has reported ``accepted`` connections and ``ended``
    ends (bounded at 10 s), then pin as the runtime does: libzmq reports a connection on its own
    thread, so a pin that ran at once might not see it yet. ``entered`` is set as the pin starts."""
    import zmq

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime

    pin = runtime._LeaderWatch.pin

    def held(watch):
        if entered is not None:
            entered.set()
        deadline = time.monotonic() + 10
        while (
            probe.read(zmq.EVENT_ACCEPTED) < accepted or probe.read(zmq.EVENT_DISCONNECTED) < ended
        ):
            left = deadline - time.monotonic()
            assert left > 0 and watch._monitor.poll(int(left * 1000)), (
                "the follower's monitor reported no more connections"
            )
            watch._read()
        return pin(watch)

    monkeypatch.setattr(runtime._LeaderWatch, "pin", held)


def test_a_parked_zeromq_follower_ends_its_loop_once_the_leaders_connection_ends(
    monkeypatch,
) -> None:
    """ZeroMQ reconnects a lost connection without reporting it, so a notice written to a connection
    that then breaks is lost, and nothing would end the wait of the follower parked for it. The
    follower watches its leader's connection instead, as a TCP channel's follower sees its
    connection close: here the leader's end closes once the follower is parked, and the wait ends
    with ConnectionError, so the rank-crash kill can end the world. A watch that missed the end
    would leave the bounded park empty, which fails the test. Fail-before: the follower's wait was
    the queue's unbounded get, which no end of the connection ended (bounded here: queue.Empty)."""
    probe = _ParkProbe(monkeypatch)
    leader = _ZmqLeaderEnd()
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            notification = executor.request_broadcaster.idle_notification
            assert notification is not None
            leader.steps.put(_once_parked(probe, _close_zmq_at_once))
            with pytest.raises(ConnectionError, match="leader's ZeroMqQueue connection ended"):
                notification.count(1, [], Mock(return_value=-1), None)
    finally:
        leader.join()
    assert comm.allgather.call_args.args[0] is None  # the follower took the hello


def test_a_notice_wakes_a_parked_zeromq_follower(monkeypatch) -> None:
    """A parked follower waits in one poll on its queue and the queue's monitor, without a timer:
    the leader's notice, sent once the follower is parked, wakes it, and the queue's own get returns
    the notice. Fail-before: the follower waited in the queue's get, so it never parked here."""
    probe = _ParkProbe(monkeypatch)
    leader = _ZmqLeaderEnd()
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            notification = executor.request_broadcaster.idle_notification
            leader.steps.put(_once_parked(probe, lambda end: end.put((0, True, 2))))
            assert notification.count(1, [], Mock(return_value=-1), None) == ([], 2)
    finally:
        leader.join()


def test_a_frame_without_the_key_does_not_end_a_parked_zeromq_followers_wait(monkeypatch) -> None:
    """A frame whose HMAC does not match wakes the parked follower's poll, and the queue's own poll
    drops it, logs it and keeps the follower waiting: it parks again, and the leader's notice then
    wakes it. Fail-before: the follower waited in the queue's get, so it never parked here."""
    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    warning = Mock()
    monkeypatch.setattr(ipc.logger, "warning", warning)

    def forge(end) -> None:
        forged = bytearray(end._prepare_data(runtime._ZMQ_HELLO))
        forged[-1] ^= 1
        end.send_raw(bytes(forged))

    probe = _ParkProbe(monkeypatch)
    leader = _ZmqLeaderEnd()
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            notification = executor.request_broadcaster.idle_notification
            leader.steps.put(_once_parked(probe, forge, parks=1))
            leader.steps.put(_once_parked(probe, lambda end: end.put((0, True, 2)), parks=2))
            assert notification.count(1, [], Mock(return_value=-1), None) == ([], 2)
    finally:
        leader.join()
    dropped = [c for c in warning.call_args_list if "Dropping unauthenticated" in c.args[0]]
    assert len(dropped) == 1


def test_another_peers_connection_does_not_end_a_parked_zeromq_followers_wait(monkeypatch) -> None:
    """A peer other than the leader may reach a follower's port while the leader holds the queue.
    The bound PAIR refuses a ZeroMQ peer, whose connection may never report its end, and a raw TCP
    connection reports its end under its own descriptor: neither is the leader's, so neither ends
    the follower's wait. The leader's notice goes only once the follower has read that end and
    parked again, and then wakes it. Fail-before: the follower waited in the queue's get, so it
    never parked here; a watch that ended the loop at any connection's end fails too."""
    import socket

    import zmq

    def strangers(_end) -> None:
        with zmq.Context() as context:
            stranger = context.socket(zmq.PAIR)
            stranger.setsockopt(zmq.SNDTIMEO, 5000)
            stranger.connect(leader.address[0])
            stranger.send(b"not a frame of the queue's")
            # The leader's connection and the stranger's: the follower read both acceptances.
            probe.wait(
                lambda p: sum(1 for e, _ in p.events if e == zmq.EVENT_ACCEPTED) >= 2,
                "read the ZeroMQ stranger's acceptance",
            )
            stranger.close(linger=0)
        socket.create_connection(_zmq_port(leader.address), timeout=5).close()

    probe = _ParkProbe(monkeypatch)
    leader = _ZmqLeaderEnd()
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            notification = executor.request_broadcaster.idle_notification
            leader.steps.put(_once_parked(probe, strangers))

            def notice(end) -> None:
                probe.wait_parked_after(zmq.EVENT_DISCONNECTED)
                end.put((0, True, 2))

            leader.steps.put(notice)
            assert notification.count(1, [], Mock(return_value=-1), None) == ([], 2)
    finally:
        leader.join()


def test_a_second_connection_at_the_hello_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """At the hello the leader's connection must be the only one the follower's queue has accepted,
    and still open: a raw TCP connection from another peer reports its end too, so with a second one
    the follower could not tell the leader's end apart. Its setup then fails into the group's vote, and
    every rank keeps the existing wait, with the reason in the log. The pin waits for the monitor to
    report both connections, since libzmq reports each on its own thread. Fail-before: the group
    took the hello and went on to ZeroMqQueue."""
    import socket

    from tensorrt_llm.logger import logger

    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    probe = _ParkProbe(monkeypatch)
    _hold_pin(monkeypatch, probe, accepted=2)
    held = []

    def connect_first(address) -> None:
        held.append(socket.create_connection(_zmq_port(address), timeout=5))

    why = (
        "remote follower 1 cannot tell its leader's ZeroMqQueue connection apart "
        "(2 connections accepted and 0 ended at its hello, not 1 and 0)"
    )
    leader = _ZmqLeaderEnd(before_hello=connect_first)
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            assert executor.request_broadcaster.idle_notification is None
    finally:
        for end in held:
            end.close()
        leader.join()
    assert comm.allgather.call_args.args[0] == why
    info.assert_any_call(f"MPI idle notification inactive (auto): {why}; keeping existing wait")


def test_a_leaders_connection_that_ends_before_the_pin_keeps_every_rank_on_the_existing_wait(
    monkeypatch,
) -> None:
    """A hello names no connection. Say the leader's connection ends after its hello, before the
    follower's pin reads the monitor, and another peer connects in between: that peer's connection
    is then the only one open, and a pin that took the only open connection would watch it, so the
    leader's end would go unseen. So the pin also needs that no other connection came and none
    ended: here the leader's end closes once the pin has started, a raw TCP peer connects, the pin
    reads both, and every rank keeps the existing wait, with the reason in the log. Fail-before: the
    pin took the raw peer's connection, and the group went on to ZeroMqQueue."""
    import socket

    from tensorrt_llm.logger import logger

    info = Mock()
    monkeypatch.setattr(logger, "info", info)
    probe = _ParkProbe(monkeypatch)
    entered = threading.Event()
    _hold_pin(monkeypatch, probe, accepted=2, ended=1, entered=entered)
    held = []

    def end_then_stranger(end) -> None:
        assert entered.wait(10), "the follower never started its pin"
        _close_zmq_at_once(end)
        held.append(socket.create_connection(_zmq_port(leader.address), timeout=5))

    why = (
        "remote follower 1 cannot tell its leader's ZeroMqQueue connection apart "
        "(2 connections accepted and 1 ended at its hello, not 1 and 0)"
    )
    leader = _ZmqLeaderEnd()
    leader.steps.put(end_then_stranger)
    comm, executor = _zmq_follower(leader)
    try:
        with IdleNotificationRuntime(comm, "127.0.0.1").worker(executor):
            assert executor.request_broadcaster.idle_notification is None
    finally:
        for end in held:
            end.close()
        leader.join()
    assert comm.allgather.call_args.args[0] == why
    info.assert_any_call(f"MPI idle notification inactive (auto): {why}; keeping existing wait")


def test_zeromq_notification_connections_keep_tcp_keepalive_on_both_ends() -> None:
    """Both ends of a notification queue's connection keep TCP keepalive on with the timing of
    NIQL's TCP endpoints (60 s of silence, then six probes 10 s apart), as the runtime's options
    set it before each queue binds or connects, so an idle connection whose peer or path is gone
    ends within about two minutes. Read from each end's TCP socket, by the descriptor its queue's monitor
    reports. Fail-before: the options held only the limits."""
    import os
    import socket

    import zmq
    from zmq.utils.monitor import recv_monitor_message

    from tensorrt_llm._torch.pyexecutor import idle_notification_runtime as runtime
    from tensorrt_llm.executor import ipc

    if not hasattr(socket, "TCP_KEEPIDLE"):
        pytest.skip("TCP_KEEPIDLE, TCP_KEEPINTVL and TCP_KEEPCNT are Linux's")
    options = runtime._zmq_queue_options()
    with ExitStack() as opened:

        def queue_with_monitor(event, **kwargs):
            end = ipc.ZeroMqQueue(
                name="idle-request-notification", socket_options=options, **kwargs
            )
            opened.callback(_close_zmq_at_once, end)
            monitor = end.socket.get_monitor_socket(event)

            def stop() -> None:
                end.socket.disable_monitor()
                monitor.close(linger=0)

            opened.callback(stop)
            return end, monitor

        follower, accepted = queue_with_monitor(
            zmq.EVENT_ACCEPTED, address=("tcp://127.0.0.1:*", None), is_server=True
        )
        leader, connected = queue_with_monitor(
            zmq.EVENT_CONNECTED, address=follower.address, is_server=False
        )
        leader.put(runtime._ZMQ_HELLO)
        assert follower.get(timeout=5) == runtime._ZMQ_HELLO
        for monitor in (accepted, connected):
            assert monitor.poll(timeout=5000)
            descriptor = recv_monitor_message(monitor)["value"]
            with socket.socket(fileno=os.dup(descriptor)) as end:
                assert end.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
                assert end.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 60
                assert end.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == 10
                assert end.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == 6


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


def test_one_rank_opt_out_disables_group_before_socket_or_communicator_dup(monkeypatch) -> None:
    from tensorrt_llm._torch.pyexecutor.idle_notification_runtime import prepare_idle_notification

    executor, comm, _ = _fake_mpi_world(monkeypatch, 0, [["0", "auto"]])
    monkeypatch.setenv("TLLM_MPI_IDLE_NOTIFICATION", "0")

    assert prepare_idle_notification(executor) is None
    comm.Dup.assert_not_called()


@pytest.mark.parametrize(
    "scenario",
    [
        "unset",
        "auto",
        "one",
        "mixed_one",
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

    selection = "1" if scenario == "one" else "auto"
    if scenario == "opt_out":
        selection = "0"
    elif scenario == "invalid_selection":
        selection = "invalid"
    selections = [selection, selection]
    if scenario == "mixed_one":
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
    if scenario in ("invalid_selection", "one", "mixed_one"):
        # "1" is not a value: notification selects itself, and 0 is the one opt-out.
        with pytest.raises(ValueError, match="selection must be auto or 0"):
            runtime.prepare_idle_notification(executor)
        comm.Dup.assert_not_called()
        return
    result = runtime.prepare_idle_notification(executor)
    expected = scenario in (
        "unset",
        "auto",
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
            _check_queue_options(socket_options)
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
