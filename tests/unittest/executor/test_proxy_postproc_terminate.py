# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for proxy late-response handling after a hook terminate.

When a post-processor hook returns ``terminate`` the result is
marked done and popped from the
proxy's ``_results`` map, but the engine may still have in-flight responses for
the same ``client_id`` (abort is async). ``GenerationExecutorProxy.dispatch_result_task``
must drop those late responses via ``self._results.get(client_id)`` rather than
``pop``-ing a missing key and crashing the dispatch thread with a ``KeyError``.
"""

import pickle
from types import SimpleNamespace

import pytest

from tensorrt_llm.executor.utils import ErrorResponse, PackedResponses
from tensorrt_llm.llmapi.engine_client.proxy import GenerationExecutorProxy


class _FakeResultQueue:
    """Returns one queued item per ``get()`` call (mirrors the IPC queue)."""

    def __init__(self, items):
        self._items = list(items)

    def get(self):
        return self._items.pop(0)


class _RecordingQueue:
    """Stand-in for a result's delivery queue (non-``_SyncQueue`` branch)."""

    def __init__(self):
        self.delivered = []

    def put(self, res):
        self.delivered.append(res)


def _make_proxy():
    # Avoid GenerationExecutorProxy.__init__ (it spawns workers); we only
    # exercise the pure dispatch logic with hand-set attributes.
    proxy = object.__new__(GenerationExecutorProxy)
    # GC-time __del__ -> shutdown() reads these; __init__ is bypassed here, so
    # seed them to keep teardown a clean no-op.
    proxy.workers_started = False
    proxy._multi_frontend_ipc_dir = None
    return proxy


class _ErrorLlmResponse:
    """Minimal response stub matching bindings.executor.Response error semantics."""

    def __init__(self, client_id: int):
        self.client_id = client_id

    def has_error(self) -> bool:
        return True

    @property
    def result(self):
        raise RuntimeError("error response has no result")


def test_late_response_after_terminate_is_dropped_without_keyerror():
    """A response for an already-popped client_id must be dropped, not crash."""
    proxy = _make_proxy()
    proxy._results = {}  # terminate already finalized + popped this client_id

    late = SimpleNamespace(
        client_id=999,
        has_error=lambda: False,
        result=SimpleNamespace(is_final=True),
    )
    proxy.result_queue = _FakeResultQueue([late])

    # Must not raise KeyError; the dispatch loop stays alive (returns True).
    assert proxy.dispatch_result_task() is True


def test_final_response_is_delivered_and_popped():
    """A live, final response is delivered and removed from ``_results``.

    This establishes the exact condition under which a later duplicate becomes
    the 'late response' that the drop above guards against.
    """
    proxy = _make_proxy()
    queue = _RecordingQueue()
    proxy._results = {7: SimpleNamespace(queue=queue)}

    resp = SimpleNamespace(
        client_id=7,
        has_error=lambda: False,
        result=SimpleNamespace(is_final=True),
    )
    proxy.result_queue = _FakeResultQueue([resp])

    assert proxy.dispatch_result_task() is True
    assert queue.delivered == [resp]
    assert 7 not in proxy._results  # popped on is_final


@pytest.mark.cpu_only
def test_error_response_is_delivered_and_popped_without_reading_result():
    """An errored LLM response is delivered and popped without reading ``.result``."""
    proxy = _make_proxy()
    queue = _RecordingQueue()
    proxy._results = {7: SimpleNamespace(queue=queue)}

    resp = _ErrorLlmResponse(client_id=7)
    proxy.result_queue = _FakeResultQueue([resp])

    assert proxy.dispatch_result_task() is True
    assert queue.delivered == [resp]
    assert 7 not in proxy._results


@pytest.mark.cpu_only
def test_late_error_response_is_dropped_without_reading_result():
    """A late or lost-race errored response is dropped cleanly without reading ``.result``."""
    proxy = _make_proxy()
    queue = _RecordingQueue()
    already_notified = SimpleNamespace(queue=queue, _proxy_terminal_error_notified=True)
    proxy._results = {8: already_notified}

    late_unmapped = _ErrorLlmResponse(client_id=7)
    lost_race = _ErrorLlmResponse(client_id=8)
    proxy.result_queue = _FakeResultQueue([[late_unmapped, lost_race]])

    assert proxy.dispatch_result_task() is True
    assert queue.delivered == []
    assert 8 not in proxy._results


def test_packed_responses_are_delivered_like_individual_ones():
    """A rank's packed batch reaches the same queues as responses sent one by one."""
    proxy = _make_proxy()
    queues = {client_id: _RecordingQueue() for client_id in (7, 8, 9)}
    proxy._results = {
        client_id: SimpleNamespace(queue=queue) for client_id, queue in queues.items()
    }
    # Module-level types, so the payload pickles like real responses do.
    packed = [ErrorResponse(7, "first", 70), ErrorResponse(8, "second", 80)]
    single = ErrorResponse(9, "third", 90)
    payload = pickle.dumps(packed)
    proxy.result_queue = _FakeResultQueue([[PackedResponses([7, 8], payload), single]])

    assert proxy.dispatch_result_task() is True
    assert [queues[i].delivered for i in (7, 8, 9)] == [[packed[0]], [packed[1]], [single]]
    assert not proxy._results
