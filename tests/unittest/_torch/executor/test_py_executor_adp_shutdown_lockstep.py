# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-DP ranks leave the executor loop together at shutdown (PyExecutor._stop_processing_together).

A context-only smoke run (one ctx DEP4 instance, context-only requests nobody fetched): at the shutdown request rank 0
had nothing left and left the loop, its last _flush_pending_transfer_responses entering a tp_gather, while rank 1 still
had a context request in transfer and went on to its next iteration's collective -- the two paired by call order,
rank 0 gathered rank 1's list of ints and _publish_responses raised "cannot unpack non-iterable int object"; every
rank was hard-killed. Here two ranks in two threads whose tp_gather and tp_allgather are one lockstep exchange (they
pair by call order, as MPI's do) run the loop's shape -- the stop decision, then either the final flush or the
iteration's own collective -- with the real _stop_processing_together, should_stop_processing,
_flush_pending_transfer_responses, _enqueue_responses and _publish_responses: the done rank waits for the busy one,
both flush together, rank 0 publishes the busy rank's buffered response as it is. The ablation (the rank-local
decision as before) reproduces the crash. While serving the decision adds no collective; without attention DP it is
the local one."""

import threading
import types
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

pytestmark = pytest.mark.cpu_only

R = 2


class _Group:
    """One exchange for every collective: each rank's call pairs with the peers' calls of the same order."""

    def __init__(self, n):
        self.n, self.slots, self.barrier = n, [None] * n, threading.Barrier(n, timeout=10)

    def exchange(self, rank, value):
        self.slots[rank] = value
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out


class _Dist:
    def __init__(self, group, rank, calls):
        self.group, self.rank, self.tp_rank, self.world_size, self.tp_size = (
            group,
            rank,
            rank,
            group.n,
            group.n,
        )
        self.mapping = types.SimpleNamespace(tp_group=list(range(group.n)))
        self.calls = calls

    def tp_gather(self, obj, root=0):
        self.calls.append("tp_gather")
        out = self.group.exchange(self.rank, obj)
        return out if self.rank == root else None

    def tp_allgather(self, obj):
        self.calls.append("tp_allgather")
        return self.group.exchange(self.rank, obj)


class _Stub(PyExecutor):
    """A PyExecutor without __init__; anything the paths under test touch besides the state set below is a mock."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock(name=name)
        object.__setattr__(self, name, value)
        return value


class _Resp:
    def __init__(self, tag):
        self.tag = tag

    def __repr__(self):
        return f"<{self.tag}>"


def _executor(rank, group, calls, active, shutdown=True, adp=True):
    ex = object.__new__(_Stub)
    ex.is_shutdown = shutdown
    ex.enable_attention_dp = adp
    ex.dist = _Dist(group, rank, calls)
    ex.active_requests = list(active)
    ex.waiting_queue = []
    ex.kv_connector_manager = None  # (no pending connector transfers)
    ex.gather_all_responses = False
    ex._one_response_gather = False
    ex._pending_transfer_responses = []
    ex._pending_response_terminations = []
    ex.responses, ex.response_cv, ex.result_wait_queues = {}, threading.Condition(), {}
    return ex


def _loop(ex, steps, finish_at, log):
    """The executor loop's shape around the stop decision: at `finish_at` this rank's request in transfer times out
    (its error response buffered, the request gone); then the stop decision, and either the final flush (as at
    `scheduled_batch is None`) or the iteration's own collective (handle_errors_synced's count of failed requests)."""
    for step in range(steps):
        if step == finish_at and ex.active_requests:
            rid = ex.active_requests.pop()
            ex._pending_transfer_responses.append((rid, _Resp(f"timeout{rid}")))
        if ex._stop_processing_together():
            ex._flush_pending_transfer_responses()
            log.append(("exit", step))
            return
        ex.dist.tp_allgather([len(ex.active_requests)])
        log.append(("iter", step))


def _run(finish_at):
    """Rank 0 done from the start, rank 1 with one request in transfer until step `finish_at`."""
    group = _Group(R)
    calls, logs, errors = [[] for _ in range(R)], [[] for _ in range(R)], [None] * R
    exs = [_executor(r, group, calls[r], [] if r == 0 else [7001]) for r in range(R)]

    def run(r):
        try:
            _loop(exs[r], 6, finish_at[r], logs[r])
        except BaseException as exc:  # noqa: BLE001 - reported per rank; the peers are released
            errors[r] = exc
            group.barrier.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(R)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    return exs, calls, logs, errors


def test_a_done_rank_waits_for_a_rank_with_a_request_in_transfer_and_both_flush_together():
    exs, calls, logs, errors = _run(finish_at=[None, 2])
    assert errors == [None, None], errors
    assert logs[0] == logs[1] == [("iter", 0), ("iter", 1), ("exit", 2)]  # nobody left first
    assert calls[0] == calls[1]  # the same collectives in the same order on both ranks
    got = exs[0].responses
    assert list(got) == [7001] and [r.tag for r in got[7001]] == [
        "timeout7001"
    ]  # published as buffered
    assert exs[0]._pending_transfer_responses == exs[1]._pending_transfer_responses == []


def test_ablated_the_rank_local_decision_leaves_early_and_publish_crashes_on_the_peers_ints(
    monkeypatch,
):
    """The decision before the fix (should_stop_processing alone): rank 0 leaves at step 0 and its flush's gather
    pairs with rank 1's per-iteration collective -- the TypeError above."""
    monkeypatch.setattr(
        PyExecutor, "_stop_processing_together", lambda self: bool(self.should_stop_processing)
    )
    _exs, _calls, logs, errors = _run(finish_at=[None, 2])
    assert isinstance(errors[0], TypeError) and "cannot unpack non-iterable int object" in str(
        errors[0]
    ), errors
    assert logs[0] == []  # it left before any iteration's collective


def test_while_serving_and_without_attention_dp_no_collective_is_added():
    calls = []
    serving = _executor(0, _Group(1), calls, [], shutdown=False)
    assert serving._stop_processing_together() is False and calls == []
    single = _executor(0, _Group(1), calls, [], adp=False)
    assert single._stop_processing_together() is True and calls == []
    single.active_requests.append(1)
    assert single._stop_processing_together() is False and calls == []
