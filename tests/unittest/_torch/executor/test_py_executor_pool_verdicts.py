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
"""The executor's half of the unified pool's landed-after-H2D mode (CtxPool.landed_after_h2d), on CPU.

What matters: a request whose pool load's read-back verdict came back bad (the pool's `take_bad_verdicts`, read once
per iteration) recomputes from its prompt with no connector offer -- at once when no batch in flight holds it, and
otherwise only after that batch was processed, held meanwhile (`py_restart_pending`: the V2 scheduler skips it); the
send gate's restart (`restart_for_bad_verdict`) ends the same way, once, also for a request already held; without the
mode nothing happens. And before the executor slides or frees a request's pages -- the pass's context update, a
release -- the KV cache manager's stream joins that request's page reads still running (the worker's
`join_pending_page_reads`).
"""

import sys
from types import MethodType, SimpleNamespace

from test_py_executor_in_pass_loads import Connector, Request

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor


class Pool:
    landed_after_h2d = True

    def __init__(self):
        self.bad = []

    def take_bad_verdicts(self):
        out, self.bad = self.bad, []
        return out


def executor(monkeypatch, pool, requests):
    ctx_side = SimpleNamespace(active=lambda: pool)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side", ctx_side)
    import tensorrt_llm._torch.pyexecutor.kv_pool as kv_pool_package

    monkeypatch.setattr(kv_pool_package, "ctx_side", ctx_side, raising=False)
    ex = SimpleNamespace(
        active_requests=list(requests),
        previous_batch=None,
        kv_connector_manager=Connector({}),
        kv_cache_manager=SimpleNamespace(tokens_per_block=32),
        freed=[],
        _kv_pool_restart_pending={},
    )
    ex._free_request_resources = lambda r: ex.freed.append(r.py_request_id)
    for name in (
        "_kv_pool_restart_bad_verdicts",
        "restart_for_bad_verdict",
        "_restart_for_bad_verdict",
        "_restart_failed_landings",
    ):
        setattr(ex, name, MethodType(getattr(PyExecutor, name), ex))
    return ex


def in_flight(*requests):
    # What the executor reads of the batch in flight: its requests (ScheduledRequests.all_requests).
    return SimpleNamespace(scheduled_requests=SimpleNamespace(all_requests=lambda: list(requests)))


def restarted(ex, request):
    return (
        ex.freed.count(request.py_request_id),
        request.resets,
        ex.kv_connector_manager.no_offer.count(request.py_request_id),
        request.py_restart_pending,
    )


def test_a_bad_verdict_off_any_batch_in_flight_recomputes_at_once(monkeypatch):
    pool, a, b = Pool(), Request(1), Request(2)
    a.py_restart_pending = b.py_restart_pending = None
    ex = executor(monkeypatch, pool, [a, b])
    pool.bad = [1]
    ex._kv_pool_restart_bad_verdicts()
    assert restarted(ex, a) == (1, [a.prompt_len], 1, None)
    assert restarted(ex, b) == (0, [], 0, None)
    ex._kv_pool_restart_bad_verdicts()  # taken once: nothing again
    assert restarted(ex, a) == (1, [a.prompt_len], 1, None)


def test_one_in_the_batch_in_flight_is_held_then_recomputes_after_it(monkeypatch):
    pool, a = Pool(), Request(1)
    a.py_restart_pending = None
    ex = executor(monkeypatch, pool, [a])
    ex.previous_batch = in_flight(a)
    pool.bad = [1]
    ex._kv_pool_restart_bad_verdicts()
    assert (
        ex.freed == [] and a.resets == [] and a.py_restart_pending
    )  # held: the scheduler skips it
    ex._kv_pool_restart_bad_verdicts()
    assert ex.freed == []  # still in flight
    ex.previous_batch = None  # that batch was processed
    ex._kv_pool_restart_bad_verdicts()
    assert restarted(ex, a) == (1, [a.prompt_len], 1, None)


def test_the_send_gates_restart_recomputes_once_also_for_a_held_request(monkeypatch):
    pool, a, b = Pool(), Request(1), Request(2)
    a.py_restart_pending = b.py_restart_pending = None
    ex = executor(monkeypatch, pool, [a, b])
    ex.restart_for_bad_verdict(b, "read back bad")
    assert restarted(ex, b) == (1, [b.prompt_len], 1, None)
    ex.previous_batch = in_flight(a)
    pool.bad = [1]
    ex._kv_pool_restart_bad_verdicts()  # held: its batch is in flight
    ex.restart_for_bad_verdict(a, "read back bad")  # its last chunk reached the send gate first
    assert restarted(ex, a) == (1, [a.prompt_len], 1, None)
    ex.previous_batch = None
    ex._kv_pool_restart_bad_verdicts()  # no second restart
    assert restarted(ex, a) == (1, [a.prompt_len], 1, None)


def test_without_the_landed_after_h2d_mode_nothing_happens(monkeypatch):
    pool, a = Pool(), Request(1)
    a.py_restart_pending = None
    pool.landed_after_h2d = False
    ex = executor(monkeypatch, pool, [a])
    pool.bad = [1]
    ex._kv_pool_restart_bad_verdicts()
    assert ex.freed == [] and pool.bad == [1]  # not even asked
    ex._kv_pool_restart_pending = False  # the pool switch off: decided once
    pool.landed_after_h2d = True
    ex._kv_pool_restart_bad_verdicts()
    assert pool.bad == [1]


def test_the_context_update_and_a_release_join_the_requests_page_reads_first():
    order = []
    worker = SimpleNamespace(
        join_pending_page_reads=lambda ids, stream: order.append(("join", list(ids), stream))
    )
    manager = SimpleNamespace(
        _stream="kv-stream",
        update_context_resources=lambda batch: order.append(("update",)),
        free_resources=lambda request: order.append(("free", request.py_request_id)),
    )
    ex = SimpleNamespace(
        kv_connector_manager=SimpleNamespace(worker=worker),
        kv_cache_manager=manager,
        enable_joint_kv_cache_reuse=False,
        execution_stream="exec",
        resource_manager=manager,
        _prefetched_request_ids=set(),
        disagg=SimpleNamespace(forget_request=lambda rid: None),
    )
    a = Request(1)
    batch = SimpleNamespace(context_requests=[a])  # what the update reads of ScheduledRequests
    PyExecutor._update_v2_context_resources(ex, batch)
    PyExecutor._free_request_resources(ex, a)
    assert order == [
        ("join", [1], "kv-stream"),
        ("update",),
        ("join", [1], "kv-stream"),
        ("free", 1),
    ]
