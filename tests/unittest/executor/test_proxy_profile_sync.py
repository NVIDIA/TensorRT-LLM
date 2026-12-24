# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproducer + regression test for §2.1 of the PR review.

``GenerationExecutorProxy.stop_profile`` (and ``start_profile``) used to
``request_queue.put(...)`` and return immediately, even though the actual
``torch.profiler.stop()`` + ``export_chrome_trace()`` happens
asynchronously inside the worker subprocess. Callers that hit
``POST /stop_profile`` and then immediately tried to read the chrome
trace from disk would see an empty / partial file.

The contract documented in
``docs/source/commands/trtllm-serve/trtllm-serve.rst`` says::

    The call blocks until ``export_chrome_trace()`` has run on the
    backend thread, so by the time the handler returns the file is
    on disk.

These tests pin that contract for the IPC-proxy path.
"""

import concurrent.futures
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from tensorrt_llm._torch.pyexecutor.profiling import ProfileController
from tensorrt_llm.executor import worker as worker_module
from tensorrt_llm.executor.ipc import IpcQueue
from tensorrt_llm.executor.request import (
    PROFILE_EXPORT_FAILED,
    PROFILE_START_TIMEOUT,
    PROFILE_STOP_TIMEOUT,
    CancellingRequest,
    StartProfileRequest,
    StopProfileRequest,
)
from tensorrt_llm.executor.worker import _incoming_requests
from tensorrt_llm.llmapi.engine_client import proxy as proxy_module
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy, _RequestSender

# These tests deliberately keep a real single-thread
# ``_profile_control_executor`` alive for the whole test body -- pinning
# every profile ZMQ op to one owner thread is precisely what they assert.
# ``pytest-threadleak`` samples threads around the *call* phase, so a
# function-scoped fixture finalizer necessarily runs too late to satisfy
# it. The ``bare_proxy`` teardown below still drains the executor, so the
# owner threads are reclaimed and do not accumulate across the module.
pytestmark = pytest.mark.threadleak(enabled=False)


@pytest.fixture
def bare_proxy():
    """Build a minimal ``GenerationExecutorProxy`` for testing.

    Provides only the queues the profile handlers touch. Avoids the
    heavy real ``__init__`` (no MPI session, no zmq sockets, no worker
    subprocess).

    Also wires a real single-thread ``_profile_control_executor`` —
    this matches the production setup, which pins all profile-related
    ZMQ socket operations to one owning thread (see
    ``GenerationExecutorProxy.__init__``).
    """
    proxy = GenerationExecutorProxy.__new__(GenerationExecutorProxy)
    proxy._init_lifecycle()
    proxy._engine_dead = False
    proxy._shutdown_complete = True
    # Set by ``GenerationExecutor.__init__`` in production; the profile
    # handlers reject control once ``pre_shutdown()`` flips it.
    proxy.doing_shutdown = False
    proxy.request_queue = MagicMock()
    proxy.request_queue.put_interruptible.side_effect = (
        lambda request, should_stop: proxy.request_queue.put(request)
    )
    # The fix introduces a ``profile_ack_queue`` attribute. Pre-fix this
    # attribute does not exist; we stub it as MagicMock so old code paths
    # accessing it via getattr() see a sentinel.
    proxy.profile_ack_queue = MagicMock()
    proxy._profile_control_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="proxy_profile_control",
        initializer=proxy._initialize_profile_control_thread,
    )
    yield proxy
    # ``pytest-threadleak`` fails any test that leaves the owner thread
    # running, so always drain the executor -- including when the test
    # already cleared the attribute to simulate teardown.
    executor = proxy._profile_control_executor
    if executor is not None:
        executor.shutdown(wait=True)
        proxy._profile_control_executor = None


def test_stop_profile_blocks_until_worker_acks(bare_proxy):
    """*Reproducer* for §2.1.

    Simulates a worker that takes 500ms to actually flush the chrome
    trace. ``stop_profile()`` must not return before that flush
    completes — otherwise the documented "trace is on disk by the time
    /stop_profile returns 200" contract is violated.

    On HEAD (pre-fix): proxy.stop_profile() returns in microseconds
    because ``request_queue.put`` is non-blocking and there is no ack
    machinery. ``elapsed`` will be < 0.01s and the assertion below
    will FAIL — that is the bug being demonstrated.

    Post-fix: the proxy waits on ``profile_ack_queue`` until the worker
    has finished processing the StopProfileRequest. ``elapsed`` will be
    ~0.5s and the assertion will PASS.
    """
    proxy = bare_proxy

    worker_flush_duration = 0.5  # seconds the "worker" pretends to flush

    # Wire the mock so .get() blocks until the worker thread fires the ack.
    ack_event = threading.Event()

    def blocking_get(timeout=None):
        # Wait for the worker thread to finish, then return the ack.
        if not ack_event.wait(timeout=timeout):
            raise queue.Empty()
        req = proxy.request_queue.put.call_args.args[0]
        return ("stop", None, req.request_id)

    proxy.profile_ack_queue.get.side_effect = blocking_get

    def worker():
        time.sleep(worker_flush_duration)
        ack_event.set()

    threading.Thread(target=worker, daemon=True).start()

    t0 = time.monotonic()
    proxy.stop_profile()
    elapsed = time.monotonic() - t0

    # The request must have been forwarded to the worker.
    assert proxy.request_queue.put.call_count == 1
    assert isinstance(proxy.request_queue.put.call_args.args[0], StopProfileRequest)

    # The crucial contract: stop_profile must not return until the
    # worker has acked. Pre-fix this assertion FAILS (elapsed << 0.5s).
    assert elapsed >= worker_flush_duration * 0.9, (
        f"stop_profile returned in {elapsed:.3f}s — that is BEFORE the "
        f"worker finished its {worker_flush_duration:.3f}s flush. The "
        f"chrome trace would not be on disk yet. (See PR review §2.1.)"
    )


def test_start_profile_blocks_until_worker_acks(bare_proxy, tmp_path):
    """/start_profile blocks until the worker acks.

    Same contract as ``/stop_profile``: the handler should not return
    200 until the worker has accepted (or rejected) the request, so
    that 409 conflicts are visible in the IPC-proxy path too.
    """
    proxy = bare_proxy

    worker_setup_duration = 0.3
    ack_event = threading.Event()

    def blocking_get(timeout=None):
        if not ack_event.wait(timeout=timeout):
            raise queue.Empty()
        req = proxy.request_queue.put.call_args.args[0]
        return ("start", None, req.request_id)

    proxy.profile_ack_queue.get.side_effect = blocking_get

    def worker():
        time.sleep(worker_setup_duration)
        ack_event.set()

    threading.Thread(target=worker, daemon=True).start()

    t0 = time.monotonic()
    proxy.start_profile(
        output_dir=str(tmp_path),
        num_steps=5,
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
    )
    elapsed = time.monotonic() - t0

    assert proxy.request_queue.put.call_count == 1
    request = proxy.request_queue.put.call_args.args[0]
    assert isinstance(request, StartProfileRequest)
    assert request.with_stack and request.profile_memory
    assert not request.record_shapes
    assert request.profile_prefix == "capture"

    assert elapsed >= worker_setup_duration * 0.9, (
        f"start_profile returned in {elapsed:.3f}s before worker acked "
        f"(expected >= {worker_setup_duration:.3f}s). See PR review §2.1."
    )


def test_start_profile_propagates_worker_rejection_as_runtime_error(bare_proxy):
    """Worker rejection surfaces as RuntimeError on the proxy.

    If the worker's PyExecutor rejected the start (RequestError —
    "already in progress"), the proxy must surface that as a
    ``RuntimeError`` so the HTTP handler can map it to 409. Pre-fix the
    rejection was logged on the worker and silently dropped; the HTTP
    layer always saw success.
    """
    proxy = bare_proxy

    def fake_get(timeout=None):
        # Worker reports the start was rejected by PyExecutor.
        req = proxy.request_queue.put.call_args.args[0]
        return ("start", "Profiling is already in progress (...)", req.request_id)

    proxy.profile_ack_queue.get.side_effect = fake_get

    with pytest.raises(RuntimeError, match="already in progress"):
        proxy.start_profile()


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_profile_control_after_shutdown_raises_runtime_error(bare_proxy, kind):
    """Profile control after shutdown fails cleanly, not with AttributeError.

    ``shutdown()`` cancels, then joins the profile thread and sets
    ``_profile_control_executor`` to ``None``. A ``/start_profile`` or
    ``/stop_profile`` racing teardown
    would then hit ``None.submit(...)``. ``OpenAIServer`` only catches
    ``RuntimeError``/``OSError``/``ValueError``/``TimeoutError``, so an
    ``AttributeError`` escapes to FastAPI instead of producing a
    controlled response.
    """
    proxy = bare_proxy
    proxy._profile_control_executor.shutdown(wait=True)
    proxy._profile_control_executor = None

    with pytest.raises(RuntimeError, match=f"{kind}_profile"):
        getattr(proxy, f"{kind}_profile")()

    # The ZMQ queues must not be touched once the owning thread is gone.
    proxy.request_queue.put.assert_not_called()
    proxy.profile_ack_queue.get.assert_not_called()


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_profile_control_during_pre_shutdown_raises_runtime_error(bare_proxy, kind):
    """Profile control is rejected as soon as ``pre_shutdown()`` starts.

    ``pre_shutdown()`` sets ``doing_shutdown`` and sends the quit sentinel
    to the workers, but ``shutdown()`` only clears
    ``_profile_control_executor`` later. In that window the executor is
    still live, so a profile call would submit and then block for the full
    ack timeout against workers that are already exiting.
    """
    proxy = bare_proxy
    proxy.doing_shutdown = True

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=f"{kind}_profile"):
        getattr(proxy, f"{kind}_profile")()
    # Rejected immediately rather than after the ack timeout.
    assert time.monotonic() - t0 < 1.0

    proxy.request_queue.put.assert_not_called()
    proxy.profile_ack_queue.get.assert_not_called()


def test_start_profile_timeout_raises_without_hanging(bare_proxy, monkeypatch):
    """Start timeout raises PROFILE_START_TIMEOUT rather than returning silent success."""
    proxy = bare_proxy
    now = [0.0]
    monkeypatch.setattr(proxy_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def never_ack(timeout=None):
        assert timeout is not None and 0 < timeout <= 0.05
        now[0] += timeout
        raise queue.Empty()

    proxy.profile_ack_queue.get.side_effect = never_ack
    proxy._START_PROFILE_ACK_TIMEOUT_S = 0.5

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
        proxy.start_profile()
    assert time.monotonic() - t0 < 1.0


def test_proto_admin_profile_timeouts_raise_profile_timeout_errors(bare_proxy):
    """Negotiated ZMQ Admin timeouts translate to the same RuntimeError contract as IPC acks."""
    proxy = bare_proxy
    proxy._proto_admin_client = MagicMock()
    proxy._proto_admin_client.call.side_effect = TimeoutError("rpc timed out")

    with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
        proxy.start_profile()
    with pytest.raises(RuntimeError, match=PROFILE_STOP_TIMEOUT):
        proxy.stop_profile()


def test_stop_profile_timeout_raises_without_hanging(bare_proxy, monkeypatch):
    """Stop timeout raises PROFILE_STOP_TIMEOUT promptly rather than returning false success."""
    proxy = bare_proxy
    now = [0.0]
    monkeypatch.setattr(proxy_module, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def never_ack(timeout=None):
        assert timeout is not None and 0 < timeout <= 0.05
        now[0] += timeout
        raise queue.Empty()

    proxy.profile_ack_queue.get.side_effect = never_ack
    proxy._STOP_PROFILE_ACK_TIMEOUT_S = 0.5

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match=PROFILE_STOP_TIMEOUT):
        proxy.stop_profile()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0


@pytest.mark.parametrize(
    "scenario",
    [
        "export-failure",
        "worker-timeout",
        "two-timeouts",
        "rejected-start",
        "successful-start",
        "late-successful-start",
        "matching-stop-error",
        "missing-id",
    ],
)
def test_stop_profile_discards_delayed_ack_from_previous_stop(bare_proxy, scenario):
    bare_proxy._START_PROFILE_ACK_TIMEOUT_S = 0.02
    bare_proxy._STOP_PROFILE_ACK_TIMEOUT_S = 0.02
    get_ack = bare_proxy.profile_ack_queue.get
    put_request = bare_proxy.request_queue.put
    export_error = f"{PROFILE_EXPORT_FAILED}: disk full"

    def time_out_stop():
        get_ack.side_effect = queue.Empty
        with pytest.raises(RuntimeError, match=PROFILE_STOP_TIMEOUT):
            bare_proxy.stop_profile()
        return put_request.call_args.args[0].request_id

    stop_id = time_out_stop()
    delayed_acks = [("stop", export_error, stop_id)]
    if scenario == "worker-timeout":
        delayed_acks = [("stop", PROFILE_STOP_TIMEOUT, stop_id)]
    elif scenario == "missing-id":
        delayed_acks = [("stop", export_error)]
    elif scenario == "two-timeouts":
        delayed_acks.append(("stop", PROFILE_STOP_TIMEOUT, time_out_stop()))

    def acks(kind, error=None):
        yield from delayed_acks
        current = put_request.call_args.args[0]
        assert current.request_id != stop_id
        yield (kind, error, current.request_id)

    if scenario == "rejected-start":
        get_ack.side_effect = acks("start", "start rejected")
        with pytest.raises(RuntimeError, match="start rejected"):
            bare_proxy.start_profile()
        delayed_acks.clear()
    elif scenario == "successful-start":
        second_stop_id = time_out_stop()
        get_ack.side_effect = acks("start")
        bare_proxy.start_profile()
        delayed_acks = [("stop", export_error, second_stop_id)]
    elif scenario == "late-successful-start":
        get_ack.side_effect = queue.Empty
        with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
            bare_proxy.start_profile()
        start_id = put_request.call_args.args[0].request_id
        delayed_acks.append(("start", None, start_id))
    elif scenario == "matching-stop-error":
        get_ack.side_effect = acks("stop", "current stop failed")
        with pytest.raises(RuntimeError, match="current stop failed"):
            bare_proxy.stop_profile()
        delayed_acks.clear()

    if scenario == "late-successful-start":
        get_ack.side_effect = acks("stop", "current stop ack")
        with pytest.raises(RuntimeError, match="current stop ack"):
            bare_proxy.stop_profile()
        return

    get_ack.side_effect = acks("stop")
    if scenario in {"export-failure", "two-timeouts", "rejected-start", "matching-stop-error"}:
        with pytest.raises(RuntimeError, match=export_error):
            bare_proxy.stop_profile()
        delayed_acks.clear()
        get_ack.side_effect = acks("stop")
    bare_proxy.stop_profile()


def test_profile_control_pinned_to_single_owner_thread(bare_proxy, tmp_path):
    """Regression test for QiJune's review §2.

    All ZMQ socket operations triggered by ``start_profile`` /
    ``stop_profile`` must run on the same single owner thread, even
    though the public API is invoked from many different caller
    threads (``asyncio.to_thread`` does not pin to one worker).

    We capture the ``threading.current_thread()`` identity inside both
    the ``request_queue.put`` and ``profile_ack_queue.get`` mocks, and
    invoke the proxy from several caller threads in sequence. After
    the round-trip we assert:

      * Every queue operation observed exactly one owner thread.
      * That owner thread is *not* any of the caller threads — it is
        the dedicated ``proxy_profile_control`` worker created by
        ``_profile_control_executor``.
    """
    proxy = bare_proxy

    seen_threads = []

    def record_put(req):
        seen_threads.append(("put", threading.current_thread()))

    def record_get(timeout=None):
        seen_threads.append(("get", threading.current_thread()))
        req = proxy.request_queue.put.call_args.args[0]
        kind = "start" if isinstance(req, StartProfileRequest) else "stop"
        return (kind, None, req.request_id)

    proxy.request_queue.put.side_effect = record_put
    proxy.profile_ack_queue.get.side_effect = record_get

    caller_threads = []

    def run_start():
        caller_threads.append(threading.current_thread())
        proxy.start_profile(output_dir=str(tmp_path), num_steps=5)

    def run_stop():
        caller_threads.append(threading.current_thread())
        proxy.stop_profile()

    # Invoke from two distinct caller threads to mirror what
    # ``asyncio.to_thread`` may do under load.
    t1 = threading.Thread(target=run_start, name="caller_1")
    t1.start()
    t1.join()
    t2 = threading.Thread(target=run_stop, name="caller_2")
    t2.start()
    t2.join()

    # 2 puts (start request, stop request) + 2 gets (each ack) = 4 ops.
    assert len(seen_threads) == 4, seen_threads

    owner_threads = {th for _, th in seen_threads}
    assert len(owner_threads) == 1, (
        f"Profile-control queue ops touched multiple threads: "
        f"{[(op, th.name) for op, th in seen_threads]}"
    )

    owner = next(iter(owner_threads))
    # The owner is the executor's worker, not either caller thread.
    assert owner not in caller_threads, (
        f"Owner thread {owner.name!r} matched a caller thread; the "
        "executor pinning is not effective."
    )
    assert owner.name.startswith("proxy_profile_control"), (
        f"Owner thread name {owner.name!r} does not match the expected "
        "'proxy_profile_control' prefix."
    )


# --------------------------------------------------------------------------- #
# Strengthened regression tests for QiJune's PR review §2.
#
# pyzmq sockets are not thread-safe — concurrent access from multiple threads
# (even one writer + one reader) is undefined behavior in libzmq. The fix
# routes ALL profile-control ZMQ ops through ``_profile_control_executor``
# (max_workers=1) so the FastAPI thread-pool worker never touches the socket.
# These tests pin that contract under stress.
# --------------------------------------------------------------------------- #


class _ThreadSafetyRecorder:
    """Records every queue access plus a peak concurrency counter.

    Threads call ``record()`` on enter and increment a counter under a lock;
    any peak value > 1 violates the single-owner-thread contract.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._active = 0
        self.peak_concurrency = 0
        self.events = []  # list of ("op", thread)

    def record(self, op):
        with self._lock:
            self._active += 1
            self.peak_concurrency = max(self.peak_concurrency, self._active)
            self.events.append((op, threading.current_thread()))
        try:
            # Hold the "inside-the-socket" window briefly so any
            # concurrent caller has a chance to be observed.
            time.sleep(0.001)
        finally:
            with self._lock:
                self._active -= 1


def test_profile_ops_serialized_under_concurrent_callers(bare_proxy, tmp_path):
    """N concurrent callers must not produce concurrent ZMQ access.

    Mirrors what FastAPI would do under load: many request handlers each
    schedule a /start_profile or /stop_profile via ``asyncio.to_thread``
    simultaneously. If the proxy ever directly touched ZMQ sockets from
    those threads we would see ``peak_concurrency > 1``. The fix routes
    every op through ``_profile_control_executor`` (max_workers=1), so
    peak concurrency MUST stay at 1.
    """
    proxy = bare_proxy
    recorder = _ThreadSafetyRecorder()

    n_callers = 16
    # Pair each get with the ACK for the corresponding put.
    pending_acks = []
    state_lock = threading.Lock()

    def record_put(req):
        recorder.record("put")
        with state_lock:
            kind = "start" if isinstance(req, StartProfileRequest) else "stop"
            pending_acks.append((kind, None, req.request_id))

    def record_get(timeout=None):
        recorder.record("get")
        with state_lock:
            # The executor serializes put→get pairs.
            return pending_acks.pop(0)

    proxy.request_queue.put.side_effect = record_put
    proxy.profile_ack_queue.get.side_effect = record_get

    def caller(idx):
        proxy.start_profile(output_dir=str(tmp_path), num_steps=1)
        proxy.stop_profile()

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=n_callers,
        thread_name_prefix="fake_fastapi_to_thread",
    ) as pool:
        futures = [pool.submit(caller, i) for i in range(n_callers)]
        for f in futures:
            f.result()

    # 4 ops per caller (start put, start get, stop put, stop get).
    assert len(recorder.events) == 4 * n_callers, recorder.events

    # The crucial contract: ZMQ queue is never accessed by 2 threads
    # at the same time.
    assert recorder.peak_concurrency == 1, (
        f"Peak concurrent ZMQ queue access was "
        f"{recorder.peak_concurrency} — pyzmq is NOT thread-safe and "
        f"this would corrupt the socket. (See PR review §2.)"
    )

    owner_threads = {th for _, th in recorder.events}
    assert len(owner_threads) == 1, (
        f"Profile-control ZMQ ops touched {len(owner_threads)} threads "
        f"({[t.name for t in owner_threads]}) — must be exactly one."
    )

    (owner,) = owner_threads
    assert owner.name.startswith("proxy_profile_control"), (
        f"Owner thread {owner.name!r} is not the dedicated executor."
    )


def test_profile_control_thread_name_is_stable_across_calls(bare_proxy, tmp_path):
    """The same single owner thread serves *every* call, not just one.

    A pool with ``max_workers=1`` reuses its worker thread across submitted
    callables, so even with thousands of calls we should only ever see one
    owner thread name. This guards against an accidental future change to
    ``max_workers > 1`` (which would still pass under serialized tests but
    break the contract under concurrency).
    """
    proxy = bare_proxy
    seen_owners = []
    seen_lock = threading.Lock()
    pending_acks = []

    def record_put(req):
        with seen_lock:
            seen_owners.append(threading.current_thread())
            kind = "start" if isinstance(req, StartProfileRequest) else "stop"
            pending_acks.append((kind, None, req.request_id))

    def record_get(timeout=None):
        with seen_lock:
            seen_owners.append(threading.current_thread())
            return pending_acks.pop(0)

    proxy.request_queue.put.side_effect = record_put
    proxy.profile_ack_queue.get.side_effect = record_get

    n_calls = 25
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(n_calls):
            pool.submit(proxy.start_profile, output_dir=str(tmp_path), num_steps=1).result()
            pool.submit(proxy.stop_profile).result()

    # 2 ops per call * 2 calls per iter * n_calls = 4 * n_calls ops.
    assert len(seen_owners) == 4 * n_calls

    owner_set = set(seen_owners)
    assert len(owner_set) == 1, (
        f"Owner thread changed across calls: "
        f"{sorted(t.name for t in owner_set)}. "
        f"max_workers may have been bumped > 1."
    )


def test_caller_thread_never_touches_zmq_queue(bare_proxy, tmp_path):
    """The HTTP-handler thread is never the owner of a queue op.

    This is exactly what QiJune's review asked for: ``request_queue.put`` and
    ``profile_ack_queue.get`` must NOT run on the ``asyncio.to_thread``
    worker thread. We verify by capturing the caller's thread identity and
    asserting it is disjoint from the set of owner threads observed inside
    the queue mocks.
    """
    proxy = bare_proxy

    queue_op_threads = []
    queue_lock = threading.Lock()
    pending_acks = []

    def record_put(req):
        with queue_lock:
            queue_op_threads.append(threading.current_thread())
            kind = "start" if isinstance(req, StartProfileRequest) else "stop"
            pending_acks.append((kind, None, req.request_id))

    def record_get(timeout=None):
        with queue_lock:
            queue_op_threads.append(threading.current_thread())
            return pending_acks.pop(0)

    proxy.request_queue.put.side_effect = record_put
    proxy.profile_ack_queue.get.side_effect = record_get

    caller_threads = []
    caller_lock = threading.Lock()

    def caller():
        with caller_lock:
            caller_threads.append(threading.current_thread())
        proxy.start_profile(output_dir=str(tmp_path), num_steps=1)
        proxy.stop_profile()

    threads = [threading.Thread(target=caller, name=f"fake_to_thread_{i}") for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    caller_set = set(caller_threads)
    queue_owner_set = set(queue_op_threads)

    # The intersection MUST be empty — caller threads must never touch
    # the ZMQ socket directly.
    leaked = caller_set & queue_owner_set
    assert not leaked, (
        f"Caller threads {[t.name for t in leaked]} appeared as ZMQ "
        f"queue-op owners — pyzmq socket leaked into the FastAPI "
        f"thread-pool worker. (See PR review §2.)"
    )

    # And every owner is the dedicated executor worker.
    for th in queue_owner_set:
        assert th.name.startswith("proxy_profile_control"), (
            f"Unexpected owner thread {th.name!r}; expected 'proxy_profile_control*'."
        )


@pytest.mark.parametrize(
    ("error_type", "bad_options"),
    [
        (ValueError, {"activities": []}),
        (TypeError, None),
        (RuntimeError, None),
        (OSError, None),
    ],
)
def test_worker_acks_profile_errors_and_keeps_processing(
    monkeypatch, tmp_path, bare_proxy, error_type, bad_options
):
    ack_addr = ("profile-ack", b"key")
    start = StartProfileRequest(
        output_dir=str(tmp_path),
        activities=["MEM"],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
        ack_addr=ack_addr,
    )
    stop = StopProfileRequest(ack_addr=ack_addr)
    next_stop = StopProfileRequest(ack_addr=ack_addr)
    request_queue = Mock()
    bad_start = StartProfileRequest(
        **(bad_options or {}), output_dir=str(tmp_path), ack_addr=ack_addr
    )
    request_queue.get.side_effect = [bad_start, stop, start, next_stop, None]
    ack_queue = Mock()
    ipc_queues = {
        "worker_request_queue": request_queue,
        "worker_init_status_queue": Mock(),
        "worker_profile_ack_queue": ack_queue,
    }
    monkeypatch.setattr(worker_module, "IpcQueue", lambda *args, name, **kw: ipc_queues[name])
    monkeypatch.setattr(worker_module, "FusedIpcQueue", Mock())
    comm = Mock()
    comm.allgather.side_effect = lambda identity: [identity]
    monkeypatch.setattr(worker_module, "mpi_comm", lambda: comm)
    monkeypatch.setattr(worker_module, "mpi_rank", lambda: 0)
    monkeypatch.setattr(worker_module, "set_mpi_session_cpp", Mock())
    monkeypatch.setattr(worker_module, "capture_worker_process_identity", Mock())
    monkeypatch.delenv("TRTLLM_WORKER_PRINT_STACKS_PERIOD", raising=False)
    monkeypatch.delenv("TRTLLM_WORKER_DISABLE_GC", raising=False)

    worker = MagicMock()
    if bad_options:
        controller = ProfileController(
            rank=0,
            current_iteration=lambda: 0,
            is_warmup=lambda: False,
            broadcast_start=Mock(),
            broadcast_stop=Mock(),
        )
        worker.start_profile.side_effect = controller.start_profile
    else:
        worker.start_profile.side_effect = [error_type("start failed"), None]
    worker.stop_profile.side_effect = [error_type("stop failed"), None]
    worker_module.worker_main(
        worker_queues=Mock(
            frontend_result_queue_addrs=None,
            resource_governor_queue_addr=None,
            request_queue_addr=("request", b"key"),
            worker_init_status_queue_addr=("status", b"key"),
            result_queue_addr=("result", b"key"),
        ),
        log_level=worker_module.logger.level,
        worker_cls=Mock(return_value=worker),
    )

    acks = [args.args[0] for args in ack_queue.put.call_args_list]
    assert [kind for kind, _, _ in acks] == ["start", "stop", "start", "stop"]
    assert [request_id for _, _, request_id in acks] == [
        req.request_id for req in (bad_start, stop, start, next_stop)
    ]
    assert acks[2:] == [("start", None, start.request_id), ("stop", None, next_stop.request_id)]
    assert str(acks[1][1]) == "stop failed"
    expected_type = ValueError if bad_options else RuntimeError
    expected_message = next(iter(bad_options)) if bad_options else "start failed"
    bare_proxy.profile_ack_queue.get.side_effect = [acks[0], acks[2]]
    with pytest.raises(expected_type, match=expected_message):
        bare_proxy._submit_profile_control("start", bad_start, timeout=5)
    bare_proxy._submit_profile_control("start", start, timeout=5)
    worker.start_profile.assert_called_with(
        output_dir=str(tmp_path),
        num_steps=None,
        start_step=0,
        activities=["MEM"],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
    )


def test_ray_executor_forwards_profile_calls_via_engine_profile():
    pytest.importorskip("ray")
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.executor.ray.executor import RayExecutor
    from tensorrt_llm.executor.ray.gpu_worker import RayWorkerWrapper

    executor = RayExecutor.__new__(RayExecutor)
    executor.rpc_client = Mock()
    options = dict(
        output_dir="traces",
        num_steps=4,
        start_step=2,
        activities=["MEM"],
        with_stack=True,
        record_shapes=False,
        profile_memory=True,
        profile_prefix="capture",
    )

    executor.start_profile(**options)
    executor.start_profile()
    executor.stop_profile()

    assert executor.rpc_client.start_engine_profile.call_args_list == [
        call(**options),
        call(
            output_dir=None,
            num_steps=None,
            start_step=0,
            activities=None,
            with_stack=False,
            record_shapes=True,
            profile_memory=False,
            profile_prefix=None,
        ),
    ]
    assert executor.rpc_client.start_engine_profile.return_value.remote.call_args_list == [
        call(need_response=True),
        call(need_response=True),
    ]
    executor.rpc_client.stop_engine_profile.assert_called_once_with()
    executor.rpc_client.stop_engine_profile.return_value.remote.assert_called_once_with(
        need_response=True
    )

    # Injecting RLHF WorkerExtension overrides start_profile/stop_profile for collective_rpc
    # without intercepting start_engine_profile/stop_engine_profile.
    ext_worker_cls = RayWorkerWrapper._inject_worker_extension(
        BaseWorker, "tensorrt_llm.llmapi.rlhf_utils.WorkerExtension"
    )
    worker = ext_worker_cls.__new__(ext_worker_cls)
    worker.engine = Mock()
    worker.start_engine_profile(**options)
    worker.stop_engine_profile()
    worker.engine.start_profile.assert_called_once_with(**options)
    worker.engine.stop_profile.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("batching", [False, True])
def test_profile_close_settles_running_and_queued_calls_with_private_peer(
    bare_proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    batching: bool,
) -> None:
    proxy = bare_proxy
    proxy.request_queue = IpcQueue(is_server=True)
    proxy.profile_ack_queue = None
    if batching:
        proxy._request_sender = _RequestSender(
            proxy.request_queue,
            queue.Queue(),
            should_stop=proxy._request_send_stopped,
        )
    else:
        proxy._request_sender = None
    received = threading.Event()
    submitted = threading.Event()
    close_done = threading.Event()
    worker_errors: list[Exception] = []
    requests: list[object] = []
    send_calls = 0

    orig_put_interruptible = proxy.request_queue.put_interruptible
    orig_put_noblock = proxy.request_queue.put_noblock

    def counting_put_interruptible(payload, should_stop):
        nonlocal send_calls
        if payload is not None:
            send_calls += 1
        return orig_put_interruptible(payload, should_stop)

    def counting_put_noblock(payload, *args, **kwargs):
        nonlocal send_calls
        if payload is not None:
            send_calls += 1
        return orig_put_noblock(payload, *args, **kwargs)

    monkeypatch.setattr(proxy.request_queue, "put_interruptible", counting_put_interruptible)
    monkeypatch.setattr(proxy.request_queue, "put_noblock", counting_put_noblock)

    executor = proxy._profile_control_executor
    original_submit = executor.submit
    submit_count = 0

    def record_submit(*args, **kwargs):
        nonlocal submit_count
        future = original_submit(*args, **kwargs)
        submit_count += 1
        if submit_count == 2:
            submitted.set()
        return future

    monkeypatch.setattr(executor, "submit", record_submit)

    def worker():
        peer = IpcQueue(proxy.request_queue.address, is_server=False, recv_timeout=2.0)
        try:
            incoming = _incoming_requests(peer)
            request = next(incoming)
            requests.append(request)
            received.set()
            # Keep peer alive until _close_profile_control() completes so any
            # unexpectedly sent second request would still be observed.
            assert close_done.wait(timeout=3.0)
            while peer.poll(0.05):
                requests.append(next(incoming))
        except Exception as exc:
            worker_errors.append(exc)
        finally:
            peer.close()

    peer_thread = threading.Thread(target=worker)
    peer_thread.start()
    owner = None
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(proxy.start_profile)
            assert received.wait(timeout=2.0)
            second = callers.submit(proxy.start_profile)
            assert submitted.wait(timeout=2.0)
            owner = proxy._profile_control_thread
            with proxy._get_admission_lock():
                proxy.doing_shutdown = True
            assert proxy._close_profile_control() is True
            assert owner is not None and not owner.is_alive()
            for future in (first, second):
                with pytest.raises(RuntimeError, match="shutting down"):
                    future.result(timeout=1.0)
            # Stop and join _RequestSender while the peer is still listening so any
            # queued second profile request would be flushed and observed.
            assert proxy._close_request_sender() is True
            close_done.set()
            peer_thread.join(timeout=3.0)
            assert not peer_thread.is_alive()
            assert send_calls == 1
            assert len(requests) == 1
            assert proxy._profile_control_executor is None
    finally:
        close_done.set()
        try:
            peer_thread.join(timeout=3.0)
            assert not peer_thread.is_alive()
        finally:
            proxy._close_profile_control()
            proxy._close_request_sender()
            if proxy.profile_ack_queue is not None:
                proxy.profile_ack_queue.close()
            proxy.request_queue.close()
    assert not worker_errors


@pytest.mark.cpu_only
def test_profile_close_overrun_warns_abandons_ack_queue_and_retries(
    bare_proxy: GenerationExecutorProxy, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = bare_proxy
    entered = threading.Event()
    release = threading.Event()
    abandoned = 0
    closed = 0

    class _StuckAckQueue:
        address = ("inproc://stuck", b"key")

        def get(self, timeout=None):
            entered.set()
            release.wait(timeout=5.0)
            raise queue.Empty()

        def abandon_on_del(self):
            nonlocal abandoned
            abandoned += 1

        def close(self):
            nonlocal closed
            closed += 1

    proxy.profile_ack_queue = _StuckAckQueue()
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.05)
    warnings: list[str] = []
    monkeypatch.setattr(proxy_module.logger, "warning", lambda msg, *a, **kw: warnings.append(msg))
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as caller:
            fut = caller.submit(proxy.start_profile)
            assert entered.wait(timeout=2.0)
            with proxy._get_admission_lock():
                proxy.doing_shutdown = True
            # First close overruns: warns, abandons ack queue, does NOT close socket.
            assert proxy._close_profile_control() is False
            assert abandoned >= 1
            assert closed == 0
            assert warnings

            release.set()
            monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 2.0)
            assert proxy._close_profile_control() is True
            assert closed == 1
            with pytest.raises(RuntimeError, match="shutting down"):
                fut.result(timeout=2.0)
    finally:
        release.set()
        monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 2.0)
        proxy._close_profile_control()


@pytest.mark.cpu_only
def test_profile_shutdown_still_delivers_cancel_and_quit(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    proxy = bare_proxy
    proxy.workers_started = True
    proxy.mpi_futures = [concurrent.futures.Future()]
    proxy._results = {7: SimpleNamespace(abort=lambda: proxy.abort_request(7))}
    proxy._REQUEST_SHUTDOWN_TIMEOUT_S = 0.1
    proxy._START_PROFILE_ACK_TIMEOUT_S = 2.0
    proxy.request_queue = IpcQueue(is_server=True)
    proxy.profile_ack_queue = None
    peer = IpcQueue(proxy.request_queue.address, is_server=False)
    try:
        peer.put("ready")
        assert proxy.request_queue.get(timeout=2) == "ready"
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as caller:
            profile = caller.submit(proxy.start_profile)
            assert isinstance(peer.get(timeout=2), StartProfileRequest)
            proxy.pre_shutdown()
            with pytest.raises(RuntimeError, match="shutting down"):
                profile.result(timeout=2)
        cancel = peer.get(timeout=1)
        assert isinstance(cancel, CancellingRequest) and cancel.id == 7
        assert peer.get(timeout=1) is None
        proxy.pre_shutdown()
        assert not peer.poll(0.05)
    finally:
        if not proxy.mpi_futures[0].done():
            proxy.mpi_futures[0].set_result(None)
        proxy._shutdown_complete = True
        proxy._close_profile_control()
        proxy._close_request_sender()
        if proxy.profile_ack_queue is not None:
            proxy.profile_ack_queue.close()
        peer.close()
        proxy.request_queue.close()


@pytest.mark.cpu_only
def test_profile_send_respects_profile_timeout_without_peer(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """start_profile / stop_profile time out within the unified profile budget even if send blocks."""
    import zmq

    from tensorrt_llm.llmapi.engine_client.proxy import PROFILE_START_TIMEOUT, PROFILE_STOP_TIMEOUT

    proxy = bare_proxy
    proxy.request_queue = IpcQueue(is_server=True, socket_type=zmq.PUSH)
    proxy.profile_ack_queue = None
    proxy._START_PROFILE_ACK_TIMEOUT_S = 0.1
    proxy._STOP_PROFILE_ACK_TIMEOUT_S = 0.1
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
            proxy.start_profile()
        assert time.monotonic() - t0 < 2.0

        t1 = time.monotonic()
        with pytest.raises(RuntimeError, match=PROFILE_STOP_TIMEOUT):
            proxy.stop_profile()
        assert time.monotonic() - t1 < 2.0
    finally:
        proxy._close_profile_control()
        proxy.request_queue.close()


@pytest.mark.cpu_only
def test_submit_profile_control_prioritizes_engine_dead_over_shutdown(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """When both _engine_dead and doing_shutdown are set, profile calls raise EngineDeadError."""
    from tensorrt_llm.executor.utils import EngineDeadError

    proxy = bare_proxy
    proxy._engine_dead = True
    proxy.doing_shutdown = True
    with pytest.raises(EngineDeadError):
        proxy.start_profile()


@pytest.mark.cpu_only
def test_close_profile_control_bounds_thread_join_when_worker_thread_lingers(
    bare_proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_close_profile_control() uses bounded join instead of unbounded executor.shutdown(wait=True)."""
    from tensorrt_llm.llmapi.engine_client import proxy as proxy_module

    release = threading.Event()
    lingering_thread = threading.Thread(target=lambda: release.wait(timeout=5.0), daemon=True)
    lingering_thread.start()

    class _FakeExecutor:
        def __init__(self):
            self._threads = {lingering_thread}
            self.wait_true_calls = 0

        def shutdown(self, wait=True, cancel_futures=False):
            if wait:
                self.wait_true_calls += 1
                raise AssertionError("unbounded executor.shutdown(wait=True) must not be called")

    fake_exec = _FakeExecutor()
    abandoned = 0
    closed = 0

    class _FakeAckQueue:
        def abandon_on_del(self):
            nonlocal abandoned
            abandoned += 1

        def transfer_thread_ownership(self):
            pass

        def close(self):
            nonlocal closed
            closed += 1

    proxy = bare_proxy
    proxy._close_profile_control()
    proxy._profile_ack_transport_closed = False
    proxy._profile_control_executor = fake_exec
    proxy._profile_control_thread = lingering_thread
    proxy.profile_ack_queue = _FakeAckQueue()
    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.02)
    try:
        t0 = time.monotonic()
        assert proxy._close_profile_control() is False
        assert time.monotonic() - t0 < 1.0
        assert fake_exec.wait_true_calls == 0
        assert abandoned >= 1
        assert closed == 0

        release.set()
        lingering_thread.join(timeout=2.0)
        assert proxy._close_profile_control() is True
        assert closed == 1
    finally:
        release.set()
        lingering_thread.join(timeout=2.0)


@pytest.mark.cpu_only
def test_batched_profile_request_expired_before_delivery_is_dropped_without_closing_sender(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """An expired batched profile request is dropped individually without breaking _RequestSender."""
    from tensorrt_llm.executor.ipc import RequestSendCancelled
    from tensorrt_llm.llmapi.engine_client.proxy import PROFILE_START_TIMEOUT, _RequestSender

    blocker_entered = threading.Event()
    release_blocker = threading.Event()
    delivered: list[object] = []

    class _OrderedQueue:
        def __init__(self) -> None:
            self.calls = 0

        def put_interruptible(self, payload, should_stop):
            self.calls += 1
            if self.calls == 1:
                blocker_entered.set()
                assert release_blocker.wait(timeout=2.0)
                delivered.append(payload)
                return
            if should_stop():
                raise RequestSendCancelled("profile deadline expired")
            delivered.append(payload)

        def put_noblock(self, payload, retry=0):
            delivered.append(payload)

        def transfer_thread_ownership(self):
            pass

        def close(self):
            pass

    class _EmptyAckQueue:
        address = ("inproc://profile-ack-test", b"key")

        def get(self, timeout=None):
            if timeout:
                time.sleep(min(timeout, 0.01))
            raise queue.Empty()

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    proxy = bare_proxy
    q = _OrderedQueue()
    proxy.request_queue = q
    proxy.profile_ack_queue = _EmptyAckQueue()
    proxy._error_queue = queue.Queue()
    proxy._START_PROFILE_ACK_TIMEOUT_S = 0.05
    sender = _RequestSender(
        q, proxy._error_queue, should_stop=proxy._make_request_send_stop_callback()
    )
    proxy._request_sender = sender
    try:
        # Block sender thread on an ordinary generation request.
        assert sender.send(b"normal-1") is True
        assert blocker_entered.wait(timeout=2.0)

        # Profile request times out while queued behind normal-1.
        with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
            proxy.start_profile()

        # Release sender; expired profile request must be dropped, NOT delivered,
        # and subsequent normal requests must still be delivered.
        release_blocker.set()
        assert sender.send(b"normal-2") is True
        sender.close(timeout=2.0)
        flat = [
            item for batch in delivered for item in (batch if isinstance(batch, list) else [batch])
        ]
        assert flat == [b"normal-1", b"normal-2"]
    finally:
        release_blocker.set()
        sender.close(timeout=2.0)
        proxy._close_profile_control()


@pytest.mark.cpu_only
def test_queued_profile_request_honors_unified_deadline_and_engine_dead_cancellation(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """Queued profile calls count queue wait toward deadline and raise EngineDeadError on dead engine."""
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.proxy import PROFILE_START_TIMEOUT

    proxy = bare_proxy
    first_entered = threading.Event()
    release_first = threading.Event()

    class _BlockingAckQueue:
        address = ("inproc://blocking", b"key")

        def get(self, timeout=None):
            first_entered.set()
            release_first.wait(timeout=2.0)
            raise queue.Empty()

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    proxy.profile_ack_queue = _BlockingAckQueue()
    proxy._START_PROFILE_ACK_TIMEOUT_S = 0.08
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(proxy.start_profile)
            assert first_entered.wait(timeout=2.0)
            # Second call is queued behind f1; its deadline must expire while queued.
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
                proxy.start_profile()
            assert time.monotonic() - t0 < 1.0

            # Now queue a third call and kill the engine -> cancelled queued future raises EngineDeadError.
            f3 = pool.submit(proxy.start_profile)
            time.sleep(0.02)
            proxy._mark_engine_dead(RuntimeError("boom"))
            release_first.set()
            proxy._close_profile_control()
            with pytest.raises(EngineDeadError):
                f3.result(timeout=2.0)
            with pytest.raises((EngineDeadError, RuntimeError)):
                f1.result(timeout=2.0)
    finally:
        release_first.set()
        proxy._close_profile_control()


@pytest.mark.cpu_only
def test_proto_admin_profile_prioritizes_engine_dead(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """Proto-admin start_profile/stop_profile raise EngineDeadError when engine is dead."""
    from tensorrt_llm.executor.utils import EngineDeadError

    proxy = bare_proxy
    called = False

    class _FakeAdmin:
        def call(self, *args, **kwargs):
            nonlocal called
            called = True

    proxy._proto_admin_client = _FakeAdmin()
    proxy._engine_dead = True
    with pytest.raises(EngineDeadError):
        proxy.start_profile()
    with pytest.raises(EngineDeadError):
        proxy.stop_profile()
    assert called is False


@pytest.mark.cpu_only
def test_running_profile_future_returns_timeout_promptly_at_deadline(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """A running profile future stuck past its deadline raises timeout without waiting forever."""
    from tensorrt_llm.llmapi.engine_client.proxy import PROFILE_START_TIMEOUT

    proxy = bare_proxy
    entered = threading.Event()
    release = threading.Event()

    class _StuckAckQueue:
        address = ("inproc://stuck-ack", b"key")

        def get(self, timeout=None):
            del timeout
            entered.set()
            release.wait(timeout=2.0)
            raise queue.Empty()

        def transfer_thread_ownership(self):
            pass

        def abandon_on_del(self):
            pass

        def close(self):
            pass

    proxy.profile_ack_queue = _StuckAckQueue()
    proxy._START_PROFILE_ACK_TIMEOUT_S = 0.05
    try:
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match=PROFILE_START_TIMEOUT):
            proxy.start_profile()
        assert time.monotonic() - t0 < 0.8
        assert entered.is_set()
    finally:
        release.set()
        proxy._close_profile_control()


@pytest.mark.cpu_only
def test_proto_admin_profile_prioritizes_engine_dead_when_control_client_closes_mid_call(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """Proto-admin profile calls raise EngineDeadError if control client closes due to engine death."""
    from tensorrt_llm.executor.utils import EngineDeadError

    proxy = bare_proxy

    class _ClosingAdmin:
        def __init__(self, kill_engine: bool) -> None:
            self.kill_engine = kill_engine

        def call(self, *args, **kwargs):
            del args, kwargs
            if self.kill_engine:
                proxy._engine_dead = True
            raise RuntimeError("Control client is closed")

    proxy._proto_admin_client = _ClosingAdmin(kill_engine=False)
    with pytest.raises(RuntimeError, match="Control client is closed"):
        proxy.start_profile()

    proxy._proto_admin_client = _ClosingAdmin(kill_engine=True)
    with pytest.raises(EngineDeadError):
        proxy.start_profile()
    with pytest.raises(EngineDeadError):
        proxy.stop_profile()


@pytest.mark.cpu_only
def test_proto_admin_start_profile_translates_real_zmq_control_invalid_argument_to_value_error(
    bare_proxy: GenerationExecutorProxy,
) -> None:
    """Real ZmqControlError(INVALID_ARGUMENT) translates to ValueError despite RuntimeError subclassing."""
    from tensorrt_llm.contracts.engine.v1.bindings import common_pb2
    from tensorrt_llm.executor.zmq_wire.control import ZmqControlError

    proxy = bare_proxy

    class _InvalidArgAdmin:
        def call(self, *args, **kwargs):
            del args, kwargs
            raise ZmqControlError(
                common_pb2.ErrorInfo(
                    code=common_pb2.ERROR_CODE_INVALID_ARGUMENT,
                    message="bad profile step",
                )
            )

    proxy._proto_admin_client = _InvalidArgAdmin()
    with pytest.raises(ValueError, match="bad profile step"):
        proxy.start_profile()


@pytest.mark.cpu_only
@pytest.mark.parametrize("workers_started", [False, True])
def test_llm_shutdown_retains_proxy_until_deferred_profile_ack_cleanup_completes(
    bare_proxy: GenerationExecutorProxy,
    monkeypatch: pytest.MonkeyPatch,
    workers_started: bool,
) -> None:
    """LLM._shutdown_resources retains the proxy until deferred profile ACK cleanup finishes."""
    from tensorrt_llm.llmapi.llm import LLM

    proxy = bare_proxy
    proxy._shutdown_complete = False
    proxy.workers_started = workers_started
    if workers_started:
        done_future: concurrent.futures.Future = concurrent.futures.Future()
        done_future.set_result(None)
        proxy.mpi_futures = [done_future]
        proxy._results = {}
        proxy._error_queue = queue.Queue()
        proxy._fatal_error = None
        proxy.dispatch_result_thread = None
        proxy._stop_dispatch_thread = lambda drain=True: True
        proxy.result_queue = MagicMock()
        proxy._result_queue_close_state = "none"
    entered = threading.Event()
    release = threading.Event()
    abandoned = 0
    closed = 0

    class _StuckAckQueue:
        address = ("inproc://stuck-llm", b"key")

        def get(self, timeout=None):
            del timeout
            entered.set()
            release.wait(timeout=5.0)
            raise queue.Empty()

        def abandon_on_del(self):
            nonlocal abandoned
            abandoned += 1

        def close(self):
            nonlocal closed
            closed += 1

    proxy.profile_ack_queue = _StuckAckQueue()
    llm = object.__new__(LLM)
    llm._executor = proxy
    llm._encode_only = False
    llm._encoder_executor = None

    monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 0.05)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as caller:
            fut = caller.submit(proxy.start_profile)
            assert entered.wait(timeout=2.0)

            # First shutdown defers ACK queue cleanup while profile op is running.
            llm.shutdown()
            assert proxy.shutdown_complete is False
            assert llm._executor is proxy
            assert llm.shutdown_started is True
            assert llm.check_health() is False
            assert abandoned >= 1
            assert closed == 0

            # Once the profile op owner exits, two subsequent LLM.shutdown()
            # calls close the ACK queue exactly once and release the executor.
            release.set()
            with pytest.raises(RuntimeError, match="shutting down"):
                fut.result(timeout=2.0)

            monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 2.0)
            llm.shutdown()
            assert proxy.shutdown_complete is True
            assert llm._executor is None
            assert llm.executor_available is False
            assert closed == 1

            llm.shutdown()
            assert llm._executor is None
            assert closed == 1
    finally:
        release.set()
        monkeypatch.setattr(proxy_module, "_UNWIND_SLACK_S", 2.0)
        proxy._close_profile_control()


@pytest.mark.cpu_only
@pytest.mark.parametrize("executor_kind", ["rpc_proxy", "ray_executor"])
def test_llm_shutdown_retains_rpc_and_ray_executor_until_rpc_client_closes(
    executor_kind: str,
) -> None:
    """LLM._shutdown_resources retains RPC/Ray executors when rpc_client.close() defers."""
    from tensorrt_llm.llmapi.llm import LLM

    class _DeferredCloseRpcClient:
        def __init__(self) -> None:
            self._closed = False
            self.allow_close = False
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1
            if self.allow_close:
                self._closed = True

    rpc_client = _DeferredCloseRpcClient()
    if executor_kind == "rpc_proxy":
        from tensorrt_llm.llmapi.engine_client.rpc_proxy import GenerationExecutorRpcProxy

        executor = object.__new__(GenerationExecutorRpcProxy)
        executor._shutdown_event = threading.Event()
        executor._shutdown_lock = threading.Lock()
        executor._admission_lock = threading.Lock()
        executor._results = {}
        executor._error_queue = queue.Queue()
        executor._fatal_error = None
        executor.doing_shutdown = False
        executor.main_loop = None
        executor.main_loop_task_obj = None
        executor.main_loop_thread = None
        executor.mpi_session = None
        executor._owns_mpi_session = False
        executor.worker_futures = []
        executor.rpc_client = rpc_client
        executor._uses_collective_shutdown = lambda: False
        executor.shutdown_remote = lambda: None
    else:
        pytest.importorskip("ray")
        from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

        executor = object.__new__(RayExecutor)
        executor._shutdown_event = threading.Event()
        executor._shutdown_lock = threading.Lock()
        executor._admission_lock = threading.Lock()
        executor._results = {}
        executor._error_queue = queue.Queue()
        executor._fatal_error = None
        executor.doing_shutdown = False
        executor.main_loop = None
        executor.main_loop_task_obj = None
        executor.main_loop_thread = None
        executor.workers = None
        executor.placement_group = None
        executor.bundle_indices = None
        executor.has_start_local_cluser = False
        executor.rpc_client = rpc_client
        executor._cleanup_ray_resources = lambda: None

    llm = object.__new__(LLM)
    llm._executor = executor
    llm._encode_only = False
    llm._encoder_executor = None

    llm.shutdown()
    assert executor.shutdown_complete is False
    assert llm._executor is executor
    assert llm.shutdown_started is True
    assert llm.check_health() is False
    assert rpc_client.close_calls == 1

    rpc_client.allow_close = True
    llm.shutdown()
    assert executor.shutdown_complete is True
    assert llm._executor is None
    assert rpc_client.close_calls == 2

    llm.shutdown()
    assert llm._executor is None
    assert rpc_client.close_calls == 2
