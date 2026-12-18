# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_KV_CONNECTOR_FINISHED_PIPELINED (default off): get_finished agrees on finished saves/loads through a pipelined
non-blocking round. Simulates TP ranks in lockstep in one process with a fake communicator."""

import random
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as kc


class _Group:
    """Lockstep Iallgather across `n` simulated ranks: round k completes once every rank started round k."""

    def __init__(self, n):
        self.n = n
        self.rounds = []  # list of {rank: buffer copy}
        self.started = [0] * n


class _Req:
    def __init__(self, group, k, recv):
        self.group, self.k, self.recv = group, k, recv

    def Wait(self):
        posted = self.group.rounds[self.k]
        assert len(posted) == self.group.n, (
            f"round {self.k}: only ranks {sorted(posted)} started it (desync)"
        )
        for r in range(self.group.n):
            self.recv[r, :] = posted[r]


class _Comm:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank

    def Get_size(self):
        return self.group.n

    def Iallgather(self, send, recv):
        k = self.group.started[self.rank]
        self.group.started[self.rank] += 1
        while len(self.group.rounds) <= k:
            self.group.rounds.append({})
        self.group.rounds[k][self.rank] = np.array(send, copy=True)
        return _Req(self.group, k, recv)


class _Worker:
    """Saves of request id `rid` finish on this rank at iteration `done[rid]` (local, rank-dependent)."""

    def __init__(self):
        self.done = {}
        self.it = 0
        self.closed = set()

    def get_finished(self, finished_gen_req_ids, started_loading_req_ids):
        self.closed.update(finished_gen_req_ids)
        out = [r for r in self.closed if self.done.get(r, 1 << 30) <= self.it]
        self.closed.difference_update(out)
        return out, list(started_loading_req_ids)


class _Manager:
    """Plain stand-in carrying KvCacheConnectorManager's own get_finished methods (the real class derives from a
    nanobind base, which cannot be built without a C++ connector)."""

    _M = kc.KvCacheConnectorManager
    get_finished = _M.get_finished
    _get_finished_pipelined = _M._get_finished_pipelined
    _has_registered_async_requests = _M._has_registered_async_requests
    _poll_prefix_loads = _M._poll_prefix_loads
    _finish_load = _M._finish_load
    shutdown = _M.shutdown


def _manager(comm=None, capacity=8):
    m = _Manager()
    m.capacity_only = False
    m.enable_attention_dp = False
    m.prefix_reservations_enabled = False
    m.new_async_requests = kc.AsyncRequests(dict(), dict())
    m.pending_async_requests = kc.AsyncRequests(dict(), dict())
    m.local_finished_async_requests = kc.AsyncRequests(dict(), dict())
    m.finished_async_loading_requests = {}
    m._deferred_load_terminations = {}
    m._finished_load_terminations = []
    m._landing_dropped = {}  # GB300 in-pass landing state read by _poll_prefix_loads
    m._landing_orphans = {}
    m._finished_round = kc._FinishedRound(comm, capacity=capacity) if comm is not None else None
    m.worker = _Worker()
    return m


def _req(rid):
    return SimpleNamespace(request_id=rid, state=None)


def _expected_stock(done_by_rank, register_at):
    """Stock get_finished returns rid at the first call t >= its registration where every rank has it finished."""
    return {rid: max(max(d[rid] for d in done_by_rank), register_at[rid]) for rid in register_at}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pipelined_returns_every_save_one_call_after_stock_on_every_rank(seed):
    rnd = random.Random(seed)
    n, iters = 4, 60
    group = _Group(n)
    ranks = [_manager(_Comm(group, r), capacity=64) for r in range(n)]
    register_at = {rid: rnd.randrange(0, 30) for rid in range(100, 140)}
    done = [{rid: register_at[rid] + rnd.randrange(0, 6) for rid in register_at} for _ in range(n)]
    for r, m in enumerate(ranks):
        m.worker.done = done[r]
    returned = [dict() for _ in range(n)]
    for it in range(iters):
        for r, m in enumerate(ranks):
            m.worker.it = it
            for rid, t in register_at.items():
                if t == it:
                    m.new_async_requests.saving[rid] = _req(rid)
            for req in m.get_finished():
                assert req.request_id not in returned[r]
                returned[r][req.request_id] = it
    stock = _expected_stock(done, register_at)
    for r in range(n):
        assert returned[r] == {rid: t + 1 for rid, t in stock.items()}, f"rank {r}"
        assert not ranks[r]._has_registered_async_requests()
    # identical rounds and skips on every rank
    assert len({(m._finished_round.rounds, m._finished_round.skipped) for m in ranks}) == 1


def test_idle_rounds_skipped_identically():
    n = 4
    group = _Group(n)
    ranks = [_manager(_Comm(group, r)) for r in range(n)]
    for it in range(10):
        for m in ranks:
            m.worker.it = it
            assert m.get_finished() == []
    for m in ranks:
        assert m._finished_round.rounds == 0 and m._finished_round.skipped == 10
    assert group.rounds == []


def test_more_finished_than_capacity_drains_over_rounds():
    n = 2
    group = _Group(n)
    ranks = [_manager(_Comm(group, r)) for r in range(n)]  # capacity 8
    rids = list(range(20))
    for m in ranks:
        m.worker.done = {rid: 0 for rid in rids}
        for rid in rids:
            m.new_async_requests.saving[rid] = _req(rid)
    got = [set() for _ in range(n)]
    for it in range(6):
        for r, m in enumerate(ranks):
            m.worker.it = it
            got[r].update(q.request_id for q in m.get_finished())
    assert got[0] == got[1] == set(rids)


def test_async_load_finish_is_applied():
    n = 2
    group = _Group(n)
    ranks = [_manager(_Comm(group, r)) for r in range(n)]
    for it in range(3):
        for m in ranks:
            m.worker.it = it
            if it == 0:
                m.new_async_requests.loading[7] = _req(7)
            assert m.get_finished() == []
    for m in ranks:
        assert 7 in m.finished_async_loading_requests


def test_default_off_uses_blocking_allgather(monkeypatch):
    m = _manager(None)
    calls = []
    monkeypatch.setattr(kc, "mpi_allgather", lambda x: calls.append(x) or [x, x])
    m.worker.done = {5: 0}
    m.new_async_requests.saving[5] = _req(5)
    out = m.get_finished()
    assert [q.request_id for q in out] == [5] and len(calls) == 1


def test_bad_request_id_fails_loudly():
    group = _Group(1)
    round_ = kc._FinishedRound(_Comm(group, 0), capacity=4)
    with pytest.raises(ValueError, match="int64"):
        round_.start([-1], [])


def test_init_gate_refuses_attention_dp_and_single_rank():
    import inspect

    src = inspect.getsource(kc.KvCacheConnectorManager.__init__)
    block = src[
        src.index("FINISHED_PIPELINED_ENV") : src.index("[KV_CONNECTOR_FINISHED_PIPELINED] engaged")
    ]
    assert "not self.capacity_only" in block
    assert "if enable_attention_dp:" in block and "mpi_world_size() > 1" in block
    assert "_FinishedRound(mpi_comm().Dup())" in block


def test_shutdown_drains_outstanding_round():
    group = _Group(1)
    m = _manager(_Comm(group, 0))
    m.worker.shutdown = Mock()
    m._prefix_completion_tracker = None
    m._finished_round.start([1], [])
    m.shutdown()
    assert not m._finished_round.outstanding and m.worker.shutdown.called
