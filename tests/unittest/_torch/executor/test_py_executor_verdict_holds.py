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
"""The unified pool's verdict commit hold (landed-after-H2D, guard 3) on the executor's side, on CPU.

A world of context requests on one rank, through the executor's real methods: each request's pool load goes out (the
worker names it, `take_verdict_loads`, and the executor holds its block commits: VERDICT_HOLD in py_commit_holds), its
pass computes over the load before the load's read-back verdict, and then one of five things happens -- the verdict
comes in good (`take_good_verdicts`), comes back bad (`take_bad_verdicts`, the recompute; deferred while its batch is in
flight), the load fails (the connector's failed-load restart), the send gate restarts it (`restart_for_bad_verdict`),
or it is cancelled (its resources released). The KV cache manager stands in with the image's commit rule (no commit
while `commit_held`: an unsettled landing ticket or any commit hold). The rules: no block is committed while its load's
verdict is pending; every request that is not cancelled ends with its blocks in the reuse tree; none is left holding.
Ablations, each caught in every seed: the hold never taken at dispatch (commits before the verdict); the removal
skipped on a failure path -- the connector's failed-load restart, the release every restart and cancellation goes
through -- (those requests' recomputed blocks never reach the tree); a good verdict that does not let go. And the
executor's guard counters for the readout (CtxPool.note_executor): guard_commit_unheld stays 0 and, without the
hold, counts every verdict; verdict_restarts counts every bad verdict's restart; page_read_joins the read-backs a join
made the stream wait for.
"""

import random
import sys
from types import MethodType, SimpleNamespace

import pytest
from test_py_executor_in_pass_loads import Request

import tensorrt_llm._torch.pyexecutor.py_executor as pe
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

SEEDS = range(8)
KINDS = ("good", "bad", "failed", "gate", "cancel")
REQUESTS = 12
METHODS = (
    "_kv_pool_hold_verdicts",
    "_kv_pool_restart_bad_verdicts",
    "restart_for_bad_verdict",
    "_restart_for_bad_verdict",
    "_restart_failed_landings",
    "_restart_failed_connector_loads",
    "_free_request_resources",
    "_update_v2_context_resources",
)


class Worker:
    def __init__(self):
        self.queued = []

    def take_verdict_loads(self):
        out, self.queued = self.queued, []
        return out


class Connector:
    def __init__(self):
        self.worker = Worker()
        self.failed = []
        self.no_offer = []

    def take_failed_load_requests(self):
        out, self.failed = self.failed, []
        return out

    def mark_no_offer(self, request):
        self.no_offer.append(request.py_request_id)


class Pool:
    landed_after_h2d = True
    EXECUTOR_KEYS = ("guard_commit_unheld", "verdict_restarts", "page_read_joins")

    def __init__(self):
        self.good, self.bad = [], []
        self.counts = dict.fromkeys(self.EXECUTOR_KEYS, 0)

    def note_executor(self, key, n=1):  # CtxPool.note_executor: only its three keys
        if key not in self.counts:
            raise KeyError(key)
        self.counts[key] += n

    def take_good_verdicts(self):
        out, self.good = self.good, []
        return out

    def take_bad_verdicts(self):
        out, self.bad = self.bad, []
        return out


class Manager:
    """KVCacheManagerV2 as the executor sees it here, with the image's commit rule (commit_held)."""

    tokens_per_block = 32
    _stream = "kv-stream"

    def __init__(self, world):
        self.world = world
        self.committed = set()
        self.early = []  # committed while its load's verdict was pending

    @staticmethod
    def commit_held(req):
        return getattr(req, "py_landing_ticket", None) is not None or bool(
            getattr(req, "py_commit_holds", None)
        )

    def _commit(self, req):
        if self.world.pending.get(req.py_request_id):
            self.early.append(req.py_request_id)
        self.committed.add(req.py_request_id)

    def update_context_resources(self, batch):
        for req in batch.context_requests:
            if not self.commit_held(req):
                self._commit(req)

    def commit_held_context(self, req):
        if not self.commit_held(req) and req.py_request_id in self.world.alive:
            self._commit(req)

    def free_resources(self, req):
        pass


def in_flight(requests):
    return SimpleNamespace(scheduled_requests=SimpleNamespace(all_requests=lambda: list(requests)))


class World:
    def __init__(self, monkeypatch, rng):
        self.rng = rng
        self.pool = Pool()
        ctx_side = SimpleNamespace(active=lambda: self.pool)
        monkeypatch.setitem(
            sys.modules, "tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side", ctx_side
        )
        import tensorrt_llm._torch.pyexecutor.kv_pool as kv_pool_package

        monkeypatch.setattr(kv_pool_package, "ctx_side", ctx_side, raising=False)
        self.pending, self.alive = {}, set()
        self.manager = Manager(self)
        self.connector = Connector()
        ex = SimpleNamespace(
            active_requests=[],
            previous_batch=None,
            kv_connector_manager=self.connector,
            kv_cache_manager=self.manager,
            resource_manager=self.manager,
            enable_joint_kv_cache_reuse=False,
            execution_stream="exec",
            _prefetched_request_ids=set(),
            disagg=SimpleNamespace(forget_request=lambda rid: None),
            _kv_pool_restart_pending={},
        )
        for name in METHODS:
            setattr(ex, name, MethodType(getattr(PyExecutor, name), ex))
        self.ex = ex
        kinds = list(KINDS) + [rng.choice(KINDS) for _ in range(REQUESTS - len(KINDS))]
        rng.shuffle(kinds)
        self.requests = [Request(rid) for rid in range(1, REQUESTS + 1)]
        self.kind = {r.py_request_id: k for r, k in zip(self.requests, kinds)}
        self.phase = {r.py_request_id: "new" for r in self.requests}
        self.start = {r.py_request_id: rng.randrange(4) for r in self.requests}
        self.verdict_at = {}

    def step(self, t):
        ex, connector = self.ex, self.connector
        # Top of the iteration: the verdicts and the failed loads that came in since the last one.
        ex._kv_pool_restart_bad_verdicts()
        ex._restart_failed_connector_loads()
        computing = []
        for r in self.requests:
            rid = r.py_request_id
            phase, kind = self.phase[rid], self.kind[rid]
            if phase == "new" and t >= self.start[rid]:
                # Bound: its pool load goes out at this iteration's batch start.
                ex.active_requests.append(r)
                self.alive.add(rid)
                connector.worker.queued.append(rid)
                self.pending[rid] = True
                self.phase[rid] = "loading"
            elif phase == "loading":
                if kind == "failed":  # the load failed: no verdict comes; the connector restarts it
                    self.pending[rid] = False
                    connector.failed.append(r)
                    self.phase[rid] = "restarting"
                else:  # landed at its H2D: its pass computes over it before the verdict
                    computing.append(r)
                    self.phase[rid] = "computed"
                    self.verdict_at[rid] = t + 1 + self.rng.randrange(3)
            elif phase == "computed" and t >= self.verdict_at[rid]:
                self.pending[rid] = False
                if kind == "good":
                    self.pool.good.append(rid)
                    self.phase[rid] = "done"
                elif kind == "bad":
                    self.pool.bad.append(rid)
                    self.phase[rid] = "restarting"
                elif (
                    kind == "gate"
                ):  # finished and held by the send gate: its bad verdict restarts it there
                    ex.restart_for_bad_verdict(r, "read back bad")
                    self.phase[rid] = "restarting"
                else:  # cancelled: its resources go
                    ex._free_request_resources(r)
                    ex.active_requests.remove(r)
                    self.alive.discard(rid)
                    self.phase[rid] = "gone"
            elif phase == "restarting" and rid in connector.no_offer:
                self.phase[rid] = "recompute"
            elif phase == "recompute":  # its recompute's pass, no pool load
                computing.append(r)
                self.phase[rid] = "done"
        ex._kv_pool_hold_verdicts()  # right after the batch start dispatched the loads
        ex._update_v2_context_resources(SimpleNamespace(context_requests=computing))
        ex.previous_batch = in_flight(computing)  # in flight during the next iteration's top

    def run(self):
        for t in range(60):
            self.step(t)
            if all(phase in ("done", "gone") for phase in self.phase.values()):
                break
        for t in range(60, 63):  # the last verdicts are taken up
            self.step(t)
        not_in_tree = sorted(
            rid
            for rid, kind in self.kind.items()
            if kind != "cancel" and rid not in self.manager.committed
        )
        holding = sorted(
            r.py_request_id
            for r in self.requests
            if pe.VERDICT_HOLD in (getattr(r, "py_commit_holds", None) or ())
        )
        return self.manager.early, not_in_tree, holding


def run_world(monkeypatch, seed):
    return World(monkeypatch, random.Random(seed)).run()


@pytest.mark.parametrize("seed", SEEDS)
def test_no_block_reaches_the_tree_before_its_verdict_and_every_one_does_after(monkeypatch, seed):
    world = World(monkeypatch, random.Random(seed))
    early, not_in_tree, holding = world.run()
    assert (early, not_in_tree, holding) == ([], [], [])
    # The guard counters on the context pool's stats line: no verdict met an unheld request; one restart per bad
    # verdict, the executor's and the send gate's alike.
    restarts = sum(1 for kind in world.kind.values() if kind in ("bad", "gate"))
    assert world.pool.counts == {
        "guard_commit_unheld": 0,
        "verdict_restarts": restarts,
        "page_read_joins": 0,
    }


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_hold_never_taken_at_dispatch_is_caught(monkeypatch, seed):
    """Caught twice: blocks committed before their verdict, and guard_commit_unheld on the stats line (every good and
    bad verdict finds its request unheld)."""
    monkeypatch.setattr(PyExecutor, "_kv_pool_hold_verdicts", lambda self: None)
    world = World(monkeypatch, random.Random(seed))
    early, _not_in_tree, _holding = world.run()
    verdicts = sum(1 for kind in world.kind.values() if kind in ("good", "bad"))
    assert early != [] and world.pool.counts["guard_commit_unheld"] == verdicts


@pytest.mark.parametrize("path", ["_restart_failed_connector_loads", "_free_request_resources"])
@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_removal_skipped_on_a_failure_path_is_caught(monkeypatch, seed, path):
    """The hold left on: that path's requests -- a failed load's, or every restart's and cancellation's (they all go
    through the release) -- recompute, and their blocks never reach the tree."""
    original = pe._drop_verdict_hold

    def drop(request):
        if sys._getframe(1).f_code.co_name != path:
            original(request)

    monkeypatch.setattr(pe, "_drop_verdict_hold", drop)
    _early, not_in_tree, _holding = run_world(monkeypatch, seed)
    assert not_in_tree != []


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_a_good_verdict_that_does_not_let_go_is_caught(monkeypatch, seed):
    monkeypatch.setattr(pe, "_release_commit_hold", lambda request, holder: False)
    _early, not_in_tree, _holding = run_world(monkeypatch, seed)
    assert not_in_tree != []


def test_without_the_mode_nothing_is_held():
    ex = SimpleNamespace(
        kv_connector_manager=SimpleNamespace(worker=Worker()), active_requests=[Request(1)]
    )
    PyExecutor._kv_pool_hold_verdicts(ex)  # the worker names no load with the mode off
    assert not getattr(ex.active_requests[0], "py_commit_holds", None)
    ex.kv_connector_manager.worker = SimpleNamespace()  # a worker without the hook
    PyExecutor._kv_pool_hold_verdicts(ex)


@pytest.mark.parametrize("joined", [0, 2])
def test_the_joins_that_made_the_stream_wait_are_counted(monkeypatch, joined):
    """page_read_joins: the read-backs a context update or a release actually made the KV cache manager's stream wait
    for (guard 5 at work); a join with nothing pending adds nothing."""
    pool = Pool()
    ctx_side = SimpleNamespace(active=lambda: pool)
    monkeypatch.setitem(sys.modules, "tensorrt_llm._torch.pyexecutor.kv_pool.ctx_side", ctx_side)
    import tensorrt_llm._torch.pyexecutor.kv_pool as kv_pool_package

    monkeypatch.setattr(kv_pool_package, "ctx_side", ctx_side, raising=False)
    worker = SimpleNamespace(join_pending_page_reads=lambda ids, stream: joined)
    ex = SimpleNamespace(
        kv_connector_manager=SimpleNamespace(worker=worker),
        kv_cache_manager=SimpleNamespace(_stream="kv-stream"),
    )
    pe._join_pending_page_reads(ex, [Request(1)])
    assert pool.counts["page_read_joins"] == joined
