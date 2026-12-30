# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The pipelined request-count probe of RequestBroadcaster on CPU, three ranks on threads."""

import collections
import contextlib
import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster

pytestmark = pytest.mark.cpu_only

RANKS = 3


class _World:
    """Collectives of ``RANKS`` threads: rank 0 deposits each broadcast's value, the others wait for it."""

    def __init__(self) -> None:
        self.cv = threading.Condition()
        self.values = {}
        self.logs = [[] for _ in range(RANKS)]

    def post(self, rank, op, value):
        with self.cv:
            seq = sum(1 for o, _ in self.logs[rank] if o == op)
            self.logs[rank].append((op, seq))
            if rank == 0:
                self.values[(op, seq)] = copy.deepcopy(value)
                self.cv.notify_all()
        return op, seq

    def get(self, key):
        with self.cv:
            assert self.cv.wait_for(lambda: key in self.values, timeout=10), (
                f"{key} never broadcast"
            )
            return copy.deepcopy(self.values[key])


class _Probe:
    def __init__(self, world, key):
        self.world, self.key = world, key

    def wait(self):
        return np.asarray(self.world.get(self.key), dtype=np.int64)


class _Dist:
    """One rank of an MPI-like transport (a nonblocking int64 broadcast, no single-round broadcast)."""

    supports_nonblocking_int64_broadcast = True
    supports_single_round_broadcast = False
    world_size = RANKS
    has_pp = False

    def __init__(self, world, rank):
        self.world, self.rank = world, rank

    def ibroadcast_int64(self, values, root=0):
        assert root == 0
        return _Probe(self.world, self.world.post(self.rank, "probe", list(values)))

    def broadcast_int64(self, values, root=0, prefer_cpu=False):
        return _Probe(self.world, self.world.post(self.rank, "probe", list(values))).wait()

    def broadcast(self, obj, root=0, prefer_cpu=False):
        return self.world.get(self.world.post(self.rank, "payload", obj))


_HANG = SimpleNamespace(pause=contextlib.nullcontext)


def _item(name, **kw):
    return SimpleNamespace(name=name, request=None, **kw)


def _run(fetches, pipelined=True, stop_on_shutdown=False):
    """Each rank calls broadcast once per entry of ``fetches`` (what rank 0 fetched before that call); returns the
    names delivered per call on every rank, the broadcasters and the collective logs."""
    world = _World()
    casts = [RequestBroadcaster(_Dist(world, r), _HANG) for r in range(RANKS)]
    if pipelined:
        assert all(c.pipeline_count_probe() for c in casts)

    def rank_loop(rank):
        out = []
        for fetched in fetches:
            got = casts[rank].broadcast(
                [SimpleNamespace(**vars(i)) for i in fetched] if rank == 0 else []
            )
            out.append([i.name for i in got])
            if stop_on_shutdown and any(getattr(i, "shutdown", False) for i in got):
                casts[rank].drain()
                break
        return out

    with ThreadPoolExecutor(max_workers=RANKS) as pool:
        results = [f.result(timeout=30) for f in [pool.submit(rank_loop, r) for r in range(RANKS)]]
    return results, casts, world.logs


# Arrivals at every phase: the first call (no probe started), a call after an empty probe, two calls in a row (one
# announced while the previous one is still undelivered), a cancellation among requests, and an empty tail.
_FETCHES = [
    [_item("a")],
    [],
    [_item("b"), _item("c")],
    [_item("d")],
    [_item("cancel-b", cancel="b"), _item("e")],
    [],
    [],
]


def test_every_request_is_delivered_one_call_later_on_every_rank():
    results, casts, logs = _run(_FETCHES)
    expected = [[]] + [[i.name for i in f] for f in _FETCHES[:-1]]
    for rank in range(RANKS):
        assert results[rank] == expected, rank
    assert all(log == logs[0] for log in logs), "the ranks issued different collectives"
    # One probe per call; a payload only for calls that deliver something.
    ops = collections.Counter(op for op, _ in logs[0])
    assert ops == {"probe": len(_FETCHES), "payload": sum(1 for e in expected if e)}


def test_shutdown_drains_the_started_probe_on_every_rank():
    # The shutdown item is delivered one call later; a request rank 0 fetched in that call is announced but never
    # delivered (nothing is admitted after shutdown), and no rank waits on a collective another rank skips.
    fetches = [[_item("a")], [_item("stop", shutdown=True)], [_item("late")], [_item("never")]]
    results, casts, logs = _run(fetches, stop_on_shutdown=True)
    for rank in range(RANKS):
        assert results[rank] == [[], ["a"], ["stop"]], rank
    assert all(log == logs[0] for log in logs)
    assert all(c._pending_probe is None and not c.holds_requests for c in casts)
