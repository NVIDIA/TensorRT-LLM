# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ExecutorRequestQueue class.

This module tests the ExecutorRequestQueue class functionality including:
- Queue initialization
- Request enqueuing (single, multiple, cancel, shutdown)
- Queue operations (get from request queue, timeout behavior)
- RequestQueueItem special types
"""

import datetime
import pickle
import queue
import threading
import time
import types
from unittest.mock import Mock, patch

import pytest

from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    SHUTDOWN_REQUEST_ID, ExecutorRequestQueue, RequestAdmissionState,
    RequestQueueItem)
from tensorrt_llm._torch.pyexecutor.request_inputs import (ExecutorRequest,
                                                           PythonRequestInputs)
from tensorrt_llm.bindings.executor import Request, SamplingConfig

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def mock_dist():
    """Create a mock Distributed instance for testing."""
    mock_dist = Mock()
    mock_dist.rank = 0
    mock_dist.tp_size = 1
    mock_dist.pp_size = 1
    mock_dist.has_pp = False
    mock_dist.tp_rank = 0
    mock_dist.cp_rank = 0
    mock_dist.cp_size = 1
    mock_dist.cp_config = {}
    mock_dist.is_first_pp_rank = True
    mock_dist.is_last_pp_rank = True
    mock_dist.next_pp_rank = 1
    mock_dist.prev_pp_rank = 0
    mock_dist.broadcast = Mock(return_value=([], None))
    return mock_dist


@pytest.fixture
def executor_queue(mock_dist):
    """Create an ExecutorRequestQueue instance for testing."""
    return ExecutorRequestQueue(dist=mock_dist,
                                max_batch_size=8,
                                enable_iter_perf_stats=True,
                                batch_wait_timeout_ms=0.0)


@pytest.fixture
def integration_queue(mock_dist):
    """Create an ExecutorRequestQueue instance for integration testing."""
    return ExecutorRequestQueue(dist=mock_dist,
                                max_batch_size=4,
                                enable_iter_perf_stats=True,
                                batch_wait_timeout_ms=0.0)


def test_executor_queue_init(executor_queue, mock_dist):
    """Test ExecutorRequestQueue initialization."""
    assert executor_queue.dist == mock_dist
    assert executor_queue.next_request_id == 8
    assert executor_queue.enable_iter_perf_stats
    assert executor_queue.active
    assert executor_queue.get_admission_state() is RequestAdmissionState.RUNNING
    assert isinstance(executor_queue.request_queue, queue.Queue)
    assert isinstance(executor_queue.enqueue_lock, type(threading.Lock()))


def test_checkpoint_rejects_public_requests_and_competing_controls(
        executor_queue):
    """Protect the checkpoint independently of memory sleep and control sentinels."""
    executor_queue.close_checkpoint_admission("source")
    assert not executor_queue.can_enqueue_request()
    with pytest.raises(RuntimeError, match="Checkpoint"):
        executor_queue.enqueue_request(Mock())
    with pytest.raises(RuntimeError, match="Checkpoint"):
        executor_queue.begin_sleep_transition(["kv_cache"])
    with pytest.raises(RuntimeError, match="Checkpoint"):
        executor_queue.enqueue_control_request()
    with pytest.raises(RuntimeError, match="Profiling"):
        executor_queue.enqueue_profile_start_request({})
    executor_queue.enqueue_control_request(checkpoint_session="source")
    assert executor_queue.request_queue.get_nowait().is_control_request


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_private_permit_is_single_use(executor_queue, legacy):
    """One internal token admits one request, never an arbitrary batch or replay."""
    executor_queue.close_checkpoint_admission("source")
    executor_queue.bind_checkpoint_restore("source", "restore")
    executor_queue.set_checkpoint_validation("restore", "private")
    native = Request(input_token_ids=[1, 2],
                     max_tokens=2,
                     sampling_config=SamplingConfig())
    if legacy:
        native.py_checkpoint_validation_token = "private"  # pyrefly: ignore [missing-attribute]
        native.py_prompt_trimmed_prefix = 1  # pyrefly: ignore [missing-attribute]
        request = ExecutorRequest.adapt(native)
    else:
        request = ExecutorRequest(
            native,
            PythonRequestInputs(checkpoint_validation_token="private",
                                prompt_trimmed_prefix=1))
    request = pickle.loads(pickle.dumps(request))
    assert request.py_checkpoint_validation_token == "private"
    assert request.py_prompt_trimmed_prefix == 1
    with pytest.raises(RuntimeError):
        executor_queue.enqueue_requests([request, request])
    with patch.object(executor_queue, "_generate_child_request_ids"):
        executor_queue.enqueue_request(request)
    with pytest.raises(RuntimeError):
        executor_queue.enqueue_request(request)
    assert not executor_queue.can_enqueue_request()
    executor_queue.open_checkpoint_admission("restore")
    assert executor_queue.can_enqueue_request()


def test_memory_completion_cannot_clear_checkpoint_gate(executor_queue):
    """A memory-ready update is not checkpoint serving authorization."""
    executor_queue.close_checkpoint_admission("source")
    executor_queue.admission_state = RequestAdmissionState.WAKING
    executor_queue.complete_wakeup_transition()
    assert executor_queue.get_admission_state() == RequestAdmissionState.RUNNING
    assert not executor_queue.can_enqueue_request()
    with pytest.raises(RuntimeError, match="Stale"):
        executor_queue.open_checkpoint_admission("other")


def test_checkpoint_failure_cannot_be_activated(executor_queue):
    """A failed native transition requires host cleanup, not an activation retry."""
    executor_queue.close_checkpoint_admission("source")
    executor_queue.fail_checkpoint()
    with pytest.raises(RuntimeError):
        executor_queue.open_checkpoint_admission("source")
    assert not executor_queue.can_enqueue_request()


@pytest.mark.parametrize("first", ["checkpoint", "sleep_wakeup"])
def test_failure_reason_survives_repeated_cleanup(
        executor_queue: ExecutorRequestQueue, first: str) -> None:
    """Later cleanup must not relabel the operation that first failed admission.

    Args:
        executor_queue: Real request queue with an isolated distributed boundary.
        first: Failure category that owns the permanent admission latch.
    """
    failures = {
        "checkpoint": executor_queue.fail_checkpoint,
        "sleep_wakeup": executor_queue.fail_sleep_wakeup_transition,
    }
    failures[first]()
    for fail in failures.values():
        fail()
    assert executor_queue.get_memory_status() == (RequestAdmissionState.FAILED,
                                                  frozenset(), first)
    executor_queue.abort_sleep_transition()
    executor_queue.abort_wakeup_transition()
    assert not executor_queue.can_enqueue_request()
    with pytest.raises(RuntimeError, match=rf"admission is failed \({first}\)"):
        executor_queue.enqueue_request(Mock())


def test_enqueue_requests(executor_queue):
    """Test enqueuing multiple requests."""
    mock_requests = [Mock(), Mock(), Mock()]

    with (patch('time.time', return_value=1234.5),
          patch.object(executor_queue, '_generate_child_request_ids')):
        req_ids = executor_queue.enqueue_requests(mock_requests)  # type: ignore

    assert len(req_ids) == 3
    assert req_ids == [8, 9, 10]
    assert executor_queue.next_request_id == 11

    # Check start times were recorded
    for req_id in req_ids:
        assert req_id in executor_queue.start_times
        assert executor_queue.start_times[req_id] == 1234.5


def test_enqueue_request_single(executor_queue):
    """Test enqueuing a single request."""
    mock_request = Mock()

    with (patch('time.time', return_value=1234.5),
          patch.object(executor_queue, '_generate_child_request_ids')):
        req_id = executor_queue.enqueue_request(mock_request)

    assert req_id == 8
    assert executor_queue.next_request_id == 9
    assert req_id in executor_queue.start_times


@pytest.mark.parametrize("n_children", [0, 1, 2])
def test_enqueue_request_with_child_ids(executor_queue, n_children):
    """Test enqueuing a request with child request ids."""
    mock_request = Mock()
    with patch(
            'tensorrt_llm._torch.pyexecutor.executor_request_queue.get_num_child_requests'
    ) as mock_children:
        mock_children.return_value = n_children
        req_id = executor_queue.enqueue_request(mock_request)

    assert req_id == 8

    # Verify the item was enqueued with child ids
    item = executor_queue.request_queue.get_nowait()
    assert item.id == req_id
    assert item.request == mock_request
    if n_children == 0:
        assert item.child_req_ids is None
    else:
        assert item.child_req_ids is not None
        assert len(item.child_req_ids) == n_children
        assert item.child_req_ids == list(
            range(1 + req_id, 1 + req_id + n_children))


def test_a_queue_with_a_doorbell_rings_it_after_each_put(mock_dist):
    """Each item rings the doorbell the executor's idle pacing waits on, once
    the item is in the queue."""
    sizes_at_ring = []
    executor_queue = ExecutorRequestQueue(
        dist=mock_dist,
        max_batch_size=8,
        enable_iter_perf_stats=False,
        batch_wait_timeout_ms=0.0,
        ring_on_put=lambda: sizes_at_ring.append(executor_queue.request_queue.
                                                 qsize()))

    executor_queue.enqueue_cancel_request(42)
    executor_queue.enqueue_shutdown_request()

    assert sizes_at_ring == [1, 2]


def test_a_queue_without_a_doorbell_is_a_plain_queue(executor_queue):
    assert type(executor_queue.request_queue) is queue.Queue
    executor_queue.set_ring(None)  # clearing a ring is a no-op here
    with pytest.raises(ValueError):
        executor_queue.set_ring(lambda: None)


class _ErrorWithoutRepr(RuntimeError):

    def __repr__(self):
        raise RuntimeError("this error cannot be formatted")


@pytest.mark.parametrize("logged", [True, False],
                         ids=["warning_logged", "warning_raises"])
@pytest.mark.parametrize("error", [RuntimeError, _ErrorWithoutRepr],
                         ids=["error", "error_whose_repr_raises"])
def test_a_ring_that_fails_leaves_the_put_done(mock_dist, monkeypatch, error,
                                               logged):
    """The item is queued before its ring, so a ring that raises must not fail
    the submission: both items stay queued, in order, and the shutdown request
    still marks the queue inactive. The warning, once, is a fixed text, so an
    error that cannot be formatted fails nothing, and a warning that raises
    fails nothing either. Fail-before: a warning that raised failed the
    submission of an item already queued."""
    from tensorrt_llm._torch.pyexecutor import executor_request_queue

    warnings = []

    def warning(message):
        warnings.append(message)
        if not logged:
            raise RuntimeError("the logger failed")

    monkeypatch.setattr(executor_request_queue, "logger",
                        types.SimpleNamespace(warning=warning))

    def ring():
        raise error("the doorbell failed")

    executor_queue = ExecutorRequestQueue(dist=mock_dist,
                                          max_batch_size=8,
                                          enable_iter_perf_stats=False,
                                          batch_wait_timeout_ms=0.0,
                                          ring_on_put=ring)

    executor_queue.enqueue_cancel_request(42)
    executor_queue.enqueue_shutdown_request()

    cancel = executor_queue.request_queue.get_nowait()
    shutdown = executor_queue.request_queue.get_nowait()
    assert (cancel.id, cancel.is_canceled_request) == (42, True)
    assert shutdown.is_shutdown_request
    assert executor_queue.request_queue.empty()
    assert not executor_queue.active
    assert len(warnings) == 1 and "the item stays queued" in warnings[0]


def test_a_ringable_queue_rings_only_while_its_ring_is_set(mock_dist):
    """The group pace sets the ring once its group is up and clears it when the
    group ends; before and after, a put only queues."""
    sizes_at_ring = []
    executor_queue = ExecutorRequestQueue(dist=mock_dist,
                                          max_batch_size=8,
                                          enable_iter_perf_stats=False,
                                          batch_wait_timeout_ms=0.0,
                                          ringable=True)

    executor_queue.enqueue_cancel_request(1)
    executor_queue.set_ring(
        lambda: sizes_at_ring.append(executor_queue.request_queue.qsize()))
    executor_queue.enqueue_cancel_request(2)
    executor_queue.set_ring(None)
    executor_queue.enqueue_cancel_request(3)

    assert sizes_at_ring == [2]
    assert executor_queue.request_queue.qsize() == 3


def test_enqueue_cancel_request(executor_queue):
    """Test enqueuing a cancel request."""
    req_id = 42
    executor_queue.enqueue_cancel_request(req_id)

    item = executor_queue.request_queue.get_nowait()
    assert item.id == req_id
    assert item.request is None
    assert item.is_canceled_request


def test_enqueue_shutdown_request(executor_queue):
    """Test enqueuing a shutdown request."""
    assert executor_queue.active

    executor_queue.enqueue_shutdown_request()

    assert not executor_queue.active
    item = executor_queue.request_queue.get_nowait()
    assert item.is_shutdown_request


def test_enqueue_request_after_shutdown(executor_queue):
    """Test that enqueuing fails after shutdown."""
    executor_queue.enqueue_shutdown_request()

    with pytest.raises(AssertionError):
        executor_queue.enqueue_request(Mock())


def test_sleep_wakeup_admission_state_rejects_direct_enqueue(executor_queue):
    """Admission stays closed from PARKING until the matching wakeup completes."""
    executor_queue.begin_sleep_transition(["model", "kv_cache"])
    assert executor_queue.get_admission_state() is RequestAdmissionState.PARKING
    assert not executor_queue.can_enqueue_request()
    with pytest.raises(RuntimeError, match="admission is parking"):
        executor_queue.enqueue_request(Mock())

    executor_queue.complete_sleep_transition()
    assert executor_queue.get_admission_state() is RequestAdmissionState.PARKED
    assert executor_queue.can_enqueue_control_request()
    with pytest.raises(RuntimeError, match="admission is parked"):
        executor_queue.enqueue_request(Mock())

    executor_queue.begin_wakeup_transition(["kv_cache"])
    assert executor_queue.get_admission_state() is RequestAdmissionState.WAKING
    with pytest.raises(RuntimeError, match="admission is waking"):
        executor_queue.enqueue_request(Mock())

    executor_queue.complete_wakeup_transition()
    assert executor_queue.get_admission_state() is RequestAdmissionState.PARKED
    with pytest.raises(RuntimeError, match="admission is parked"):
        executor_queue.enqueue_request(Mock())

    executor_queue.begin_wakeup_transition(["model"])
    executor_queue.complete_wakeup_transition()
    assert executor_queue.get_admission_state() is RequestAdmissionState.RUNNING
    assert executor_queue.can_enqueue_request()


def test_wakeup_allows_extra_tags_and_reopens_after_parked_tags(executor_queue):
    executor_queue.begin_sleep_transition(["model"])
    executor_queue.complete_sleep_transition()

    executor_queue.begin_wakeup_transition(["model", "kv_cache"])
    executor_queue.complete_wakeup_transition()

    assert executor_queue.get_admission_state() is RequestAdmissionState.RUNNING


def test_recoverable_sleep_wakeup_failures_restore_prior_state(executor_queue):
    executor_queue.begin_sleep_transition(["model"])
    executor_queue.abort_sleep_transition()
    assert executor_queue.get_admission_state() is RequestAdmissionState.RUNNING

    executor_queue.begin_sleep_transition(["model"])
    executor_queue.complete_sleep_transition()
    executor_queue.begin_wakeup_transition(["model"])
    executor_queue.abort_wakeup_transition()
    assert executor_queue.get_admission_state() is RequestAdmissionState.PARKED


def test_post_mutation_failure_permanently_closes_admission(executor_queue):
    executor_queue.begin_sleep_transition(["model"])
    executor_queue.fail_sleep_wakeup_transition()
    executor_queue.abort_sleep_transition()

    assert executor_queue.get_admission_state() is RequestAdmissionState.FAILED
    assert not executor_queue.can_enqueue_request()
    with pytest.raises(RuntimeError, match="admission is failed"):
        executor_queue.enqueue_request(Mock())


def test_memory_status_snapshot_tracks_partial_restore(executor_queue):
    assert executor_queue.get_memory_status() == (
        RequestAdmissionState.RUNNING,
        frozenset(),
        None,
    )

    executor_queue.begin_sleep_transition(["model", "kv_cache"])
    executor_queue.complete_sleep_transition()
    assert executor_queue.get_memory_status() == (
        RequestAdmissionState.PARKED,
        frozenset({"model", "kv_cache"}),
        None,
    )

    executor_queue.begin_wakeup_transition(["kv_cache"])
    executor_queue.complete_wakeup_transition()
    assert executor_queue.get_memory_status() == (
        RequestAdmissionState.PARKED,
        frozenset({"model"}),
        None,
    )


@pytest.mark.parametrize(
    "rank,active,expected",
    [
        (0, True, True),  # rank 0 and active
        (0, False, False),  # rank 0 but not active
        (1, True, False),  # not rank 0
    ])
def test_can_enqueue_request(executor_queue, mock_dist, rank, active, expected):
    """Test can_enqueue_request method."""
    mock_dist.rank = rank
    executor_queue.active = active

    assert executor_queue.can_enqueue_request() == expected


def test_get_from_request_queue_no_timeout(executor_queue):
    """Test getting items from request queue without timeout."""
    # Add some items
    item1 = RequestQueueItem(1, Mock())
    item2 = RequestQueueItem(2, Mock())
    executor_queue.request_queue.put(item1)
    executor_queue.request_queue.put(item2)

    items = executor_queue.get_from_request_queue(None)

    assert len(items) == 2
    assert items[0] == item1
    assert items[1] == item2


def test_get_from_request_queue_with_timeout(executor_queue):
    """Test getting items from request queue with timeout."""
    timeout = datetime.timedelta(seconds=0.1)

    # Empty queue should return empty list quickly
    start_time = time.time()
    items = executor_queue.get_from_request_queue(timeout)
    elapsed = time.time() - start_time

    assert len(items) == 0
    assert elapsed < 0.2  # Should finish within timeout


@pytest.fixture
def idle_wait(executor_queue, monkeypatch):
    """Replace the blocking queue wait and its clock with a scripted pair.

    ``waits`` records every timeout the queue was asked to block for; an item
    put in ``arrivals`` is returned by the wait instead of timing out.
    """
    from tensorrt_llm._torch.pyexecutor import executor_request_queue as module

    state = types.SimpleNamespace(now=100.0, waits=[], arrivals=[])

    def get(timeout=None):
        # A wait that never ends must fail the test, not hang it.
        assert len(state.waits) < 100, "the idle wait did not end"
        state.waits.append(timeout)
        if state.arrivals:
            return state.arrivals.pop(0)
        state.now += timeout
        raise queue.Empty

    monkeypatch.setattr(
        module, "time",
        types.SimpleNamespace(monotonic=lambda: state.now, time=time.time))
    monkeypatch.setattr(executor_queue.request_queue, "get", get)
    return state


@pytest.mark.parametrize("tick_period,expected_waits",
                         [(0.125, [0.125, 0.125, 0.125]),
                          (0.25, [0.25, 0.125])])
def test_get_from_request_queue_runs_idle_tick_between_waits(
        executor_queue, idle_wait, tick_period, expected_waits):
    """The idle callback slices the wait; the timeout still bounds it."""
    idle_tick = Mock(return_value=tick_period)

    items = executor_queue.get_from_request_queue(
        datetime.timedelta(seconds=0.375), idle_tick=idle_tick)

    assert items == []
    assert idle_wait.waits == expected_waits
    # It runs before every wait and once more when the timeout has elapsed.
    assert idle_tick.call_count == len(expected_waits) + 1


def test_get_from_request_queue_idle_tick_does_not_delay_requests(
        executor_queue, idle_wait):
    """A request ends an unbounded idle wait at once, whatever the tick period."""
    item = RequestQueueItem(7, Mock())
    idle_wait.arrivals.append(item)
    idle_tick = Mock(return_value=30.0)

    items = executor_queue.get_from_request_queue(None, idle_tick=idle_tick)

    assert items == [item]
    assert idle_wait.waits == [30.0]
    idle_tick.assert_called_once()


@pytest.mark.parametrize("timeout", [None, datetime.timedelta(0)])
def test_get_from_request_queue_skips_idle_tick_without_a_wait(
        executor_queue, timeout):
    """Queued requests and non-blocking fetches never reach the idle callback."""
    idle_tick = Mock(return_value=1.0)
    item = RequestQueueItem(7, Mock())
    if timeout is None:
        executor_queue.request_queue.put(item)

    items = executor_queue.get_from_request_queue(timeout, idle_tick=idle_tick)

    assert items == ([item] if timeout is None else [])
    idle_tick.assert_not_called()


def test_get_from_request_queue_bounds_a_spinning_idle_tick(
        executor_queue, idle_wait):
    """A callback that asks for no wait cannot turn the wait into a busy loop."""
    idle_tick = Mock(return_value=0.0)

    items = executor_queue.get_from_request_queue(
        datetime.timedelta(seconds=0.01), idle_tick=idle_tick)

    assert items == []
    assert len(idle_wait.waits) <= 11
    assert min(idle_wait.waits) > 0


def test_get_from_request_queue_async_behavior(executor_queue):
    """Test asynchronous behavior where requests arrive over time."""
    import threading

    def add_requests_after_delay(delay, num_requests):
        """Helper function to add requests after a delay."""
        time.sleep(delay)
        for i in range(num_requests):
            item = RequestQueueItem(i + 10, Mock())
            executor_queue.request_queue.put(item)

    # Test 1: Without batch_wait_timeout_ms (should only get initial requests)
    executor_queue.batch_wait_timeout_ms = 0.0

    initial_requests = 3
    for i in range(initial_requests):
        item = RequestQueueItem(i, Mock())
        executor_queue.request_queue.put(item)

    thread = threading.Thread(target=add_requests_after_delay, args=(0.05, 2))
    thread.start()

    # Get requests immediately - should only get the initial ones
    start_time = time.time()
    items = executor_queue.get_from_request_queue(None)
    elapsed = time.time() - start_time

    assert len(items) == initial_requests
    assert elapsed < 0.1
    assert all(item.id < 10 for item in items)

    thread.join()

    # Test 2: With batch_wait_timeout_ms (should wait and get all requests)
    executor_queue.batch_wait_timeout_ms = 200.0

    # Clear the queue and add initial requests again
    while not executor_queue.request_queue.empty():
        try:
            executor_queue.request_queue.get_nowait()
        except queue.Empty:
            break

    initial_requests = 2
    for i in range(initial_requests):
        item = RequestQueueItem(i + 20, Mock())
        executor_queue.request_queue.put(item)

    thread = threading.Thread(target=add_requests_after_delay, args=(0.05, 3))
    thread.start()

    # Get requests with batch_wait_timeout_ms - should wait and get all
    start_time = time.time()
    items = executor_queue.get_from_request_queue(None)
    elapsed = time.time() - start_time

    # Should wait and return all requests
    assert len(items) == initial_requests + 3
    assert elapsed >= 0.05
    assert elapsed < 0.3

    initial_ids = {item.id for item in items if 20 <= item.id < 30}
    delayed_ids = {item.id for item in items if 10 <= item.id < 20}
    assert len(initial_ids) == initial_requests
    assert len(delayed_ids) == 3

    thread.join()


def _fetch_in_thread(executor_queue, timeout):
    """Run one fetch on a daemon thread; returns (thread, items)."""
    items = []
    thread = threading.Thread(target=lambda: items.extend(
        executor_queue.get_from_request_queue(timeout)),
                              daemon=True)
    thread.start()
    return thread, items


def _fill_to_max_batch(executor_queue, first_id):
    # The batch wait ends once max_batch_size (8) items are in, so a waiting
    # fetch returns without depending on the 60 s timeout.
    for request_id in range(first_id, 9):
        executor_queue.request_queue.put(RequestQueueItem(request_id, Mock()))


@pytest.mark.parametrize("skip", [True, False])
def test_skip_batch_wait_when_on_a_non_blocking_fetch(executor_queue, skip):
    """A non-blocking fetch returns only what is queued when the predicate holds,
    and batch-waits for more otherwise."""
    executor_queue.batch_wait_timeout_ms = 60_000.0
    calls = []
    reached = threading.Event()
    executor_queue.skip_batch_wait_when = lambda: calls.append(
        1) or reached.set() or skip
    executor_queue.request_queue.put(RequestQueueItem(1, Mock()))

    thread, items = _fetch_in_thread(executor_queue, datetime.timedelta(0))
    if not skip:
        assert reached.wait(timeout=30)
        _fill_to_max_batch(executor_queue, 2)
    thread.join(timeout=30)

    assert not thread.is_alive()
    assert len(calls) == 1
    assert [item.id for item in items] == ([1] if skip else list(range(1, 9)))


def test_request_queue_item_special_types():
    """Test RequestQueueItem special type detection."""
    # Create a mock request without sampling_config to avoid beam validation
    mock_request = Mock()
    delattr(mock_request, 'sampling_config') if hasattr(
        mock_request, 'sampling_config') else None

    normal_req = RequestQueueItem(1, mock_request)
    cancel_req = RequestQueueItem(2, is_canceled_request=True)
    shutdown_req = RequestQueueItem(SHUTDOWN_REQUEST_ID)

    # Test normal request
    assert normal_req.is_normal_request
    assert not normal_req.is_shutdown_request
    assert not normal_req.is_canceled_request

    # Test cancel request
    assert cancel_req.is_canceled_request
    assert not cancel_req.is_shutdown_request
    assert not cancel_req.is_normal_request

    # Test shutdown request
    assert shutdown_req.is_shutdown_request
    assert not shutdown_req.is_canceled_request
    assert not shutdown_req.is_normal_request


def test_queue_size_methods(executor_queue):
    """Test queue size getter methods."""
    # Test initial values
    assert executor_queue.get_request_queue_size() == 0
    assert executor_queue.request_queue_size_snapshot() == 0

    # Add some data and test
    executor_queue.request_queue.put(RequestQueueItem(1, Mock()))
    assert executor_queue.get_request_queue_size() == 1
    assert executor_queue.request_queue_size_snapshot() == 1


@pytest.mark.parametrize("arrives", [False, True])
def test_idle_wait_preserves_batch_fill_after_late_arrival(
        executor_queue, monkeypatch, arrives):
    import datetime
    import queue

    now = [0.0]
    first, second = object(), object()
    requests = executor_queue
    requests.request_queue = Mock()
    requests.request_queue.empty.return_value = True
    requests.batch_wait_timeout_ms = 5.0
    requests.max_batch_size = 2

    def get(*, timeout):
        if not arrives:
            now[0] = 1.0
            raise queue.Empty
        if requests.request_queue.get.call_count == 1:
            now[0] = 0.999
            return first
        return second

    requests.request_queue.get.side_effect = get
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.executor_request_queue.time.monotonic",
        lambda: now[0])
    result = requests.get_from_request_queue(datetime.timedelta(seconds=1))
    assert result == ([first, second] if arrives else [])
    assert [
        call.kwargs["timeout"]
        for call in requests.request_queue.get.call_args_list
    ] == pytest.approx([1.0, 0.005])
