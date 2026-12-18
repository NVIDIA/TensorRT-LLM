# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_POOL_SAVE_ASYNC's executor half (py_executor._join_async_saves), on CPU: before the executor allocates,
slides or frees pages it asks the connector worker to join the queued save passes into the KV cache manager's stream
and the execution stream (each once); nothing without a worker that has the join; the page-read join's call sites
(a context update, a release) run it first."""

import contextlib
from types import SimpleNamespace

import tensorrt_llm._torch.pyexecutor.py_executor as pe


class Worker:
    def __init__(self):
        self.joined = []
        self.kv_pool = SimpleNamespace(save_async=True)

    def join_async_saves(self, streams):
        self.joined.append(list(streams))
        return len(streams)


def _executor(worker, kv_stream, exec_stream):
    return SimpleNamespace(
        kv_connector_manager=SimpleNamespace(worker=worker),
        kv_cache_manager=SimpleNamespace(_stream=kv_stream),
        execution_stream=exec_stream,
    )


def test_the_join_takes_both_streams_once_each():
    w, kv, ex = Worker(), object(), object()
    pe._join_async_saves(_executor(w, kv, ex))
    assert w.joined == [[kv, ex]]
    w.joined.clear()
    pe._join_async_saves(
        _executor(w, kv, kv)
    )  # the manager records on the execution stream: one wait
    assert w.joined == [[kv]]
    w.joined.clear()
    pe._join_async_saves(_executor(w, None, ex))
    assert w.joined == [[ex]]


def test_nothing_without_a_worker_join_or_the_switch():
    pe._join_async_saves(SimpleNamespace())  # no connector
    pe._join_async_saves(
        _executor(SimpleNamespace(), object(), object())
    )  # a worker without the join
    w = Worker()
    w.kv_pool.save_async = False
    pe._join_async_saves(_executor(w, object(), object()))
    assert w.joined == []


def test_the_join_is_timed_as_the_save_join_sub():
    w, subs = Worker(), []

    class Timer:
        def sub(self, name):
            subs.append(name)
            return contextlib.nullcontext()

    ex = _executor(w, object(), object())
    ex._ht_cur = Timer()
    pe._join_async_saves(ex)
    assert subs == ["save_join"] and len(w.joined) == 1


def test_the_page_read_join_runs_the_save_join_first():
    w, kv, ex = Worker(), object(), object()
    order = []
    w.join_async_saves = lambda streams: order.append("saves") or 0
    w.join_pending_page_reads = lambda rids, stream: order.append(("reads", rids)) or 0
    pe._join_pending_page_reads(_executor(w, kv, ex), [SimpleNamespace(py_request_id=5)])
    assert order == ["saves", ("reads", [5])]
    order.clear()
    pe._join_pending_page_reads(
        _executor(w, kv, ex), []
    )  # a release of nothing: the saves are still joined
    assert order == ["saves"]
