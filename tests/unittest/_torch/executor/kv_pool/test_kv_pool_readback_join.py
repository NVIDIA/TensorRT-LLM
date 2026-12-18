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
"""Landed-after-H2D (CtxPool.landed_after_h2d): a load's read-back runs on the loader's stream behind its copies while
its request already computes, so the executor joins it before it frees or slides the pages it reads, on CPU.

A world on one rank (stream_fakes.py): each round an in-pass request loads into pages, its pass computes over them,
the pass's update releases them (the KV cache manager's release event, recorded on the executor's stream after the
worker's real `join_pending_page_reads`), and the next request takes those pages at once and loads into them through
the worker's real pool loader thread, waiting only for their release events (page waits). The rules: every read-back
reads its own load's bytes, never the next owner's; the pass's forward never runs before its read-back is registered
(the issue is published only then). Ablations, each caught in every seed: the join skipped; the issue published at
once, before the read-back is registered. And the join is free when nothing is pending, and drops finished reads.
"""

__extra_import_path__ = ["."]

import itertools
import random
import threading

import pytest
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from stream_fakes import FakeCudaEvent, FakeStream, Snapshot, pool_rank, queue_load  # noqa: E402

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as lg  # noqa: E402

SEEDS = range(8)
ROUNDS = 4


class Rounds:
    def __init__(self, r, rng):
        self.r = r
        self.rng = rng
        self.gate = lg.LandingGate(
            event_factory=FakeCudaEvent, cap_per_pass=1, watchdog_s=5.0, hard_s=10.0
        )
        r.worker.set_landing_gate(self.gate)
        self.ready = {p: threading.Event() for p in range(r.num_pages)}
        for done in self.ready.values():
            done.set()
        self.pages = {}
        r.worker.set_page_ready_source(self.source)
        self.rid = itertools.count(1)
        self.reservation = itertools.count(100)
        self.unregistered_forwards = []

    def source(self, rid, groups):
        if rid not in self.pages:
            return None
        return {g: Snapshot(self.pages[rid], self.ready) for g in groups}

    def one_round(self, pages):
        r, gate = self.r, self.gate
        rid, reservation = next(self.rid), next(self.reservation)
        self.pages[rid] = pages
        number = gate.begin_pass()
        ticket = gate.add_load(number, reservation)
        queue_load(r, rid, pages, reservation, landing=ticket)
        gate.close_pass(number)
        events, _unclaimed = gate.wait_issued(number)
        if (
            rid not in r.worker._pending_page_reads
        ):  # the forward would go before the read-back is registered
            self.unregistered_forwards.append(rid)
        for event in events:
            r.executor.wait_event(event.raw)
        r.executor.enqueue(lambda: None)  # the pass's forward over the pages
        # The pass's update: the window slides, the pages go back -- after the join, as PyExecutor does it.
        r.worker.join_pending_page_reads([rid], r.executor)
        for page in pages:
            done = threading.Event()
            self.ready[page] = done
            r.executor.enqueue(done.set)
        assert gate.wait_outcome(ticket, 5.0) is True
        gate.forget(reservation)
        return rid

    def run(self):
        pages = self.rng.sample(range(self.r.num_pages), 3)
        for _ in range(ROUNDS):
            self.one_round(pages)  # the next round's request takes the pages this one just released
        self.r.executor.drain()
        finished = set()
        for _ in range(200):
            finished.update(self.r.worker.get_finished_prefix_loads())
            if len(finished) == ROUNDS:
                break
            threading.Event().wait(0.01)
        return {
            rid: seen
            for rid, seen in self.r.pool.readback_seen.items()
            if any(tag != ("loaded", rid) for tag in seen.values())
        }


def run_world(tmp_path, monkeypatch, seed):
    # Two loader threads: the next round's load runs while this round's read-back still reads (one thread would
    # serialize them).
    with pool_rank(tmp_path, monkeypatch, copy_s=0.002, threads=2) as r:
        r.pool.landed_after_h2d = True
        r.pool.readback_s = 0.03
        r.pool.readback_queue_s = 0.02  # the read-back's copies take a moment to queue
        world = Rounds(r, random.Random(seed))
        misread = world.run()
        return world, misread


@pytest.mark.parametrize("seed", SEEDS)
def test_every_read_back_reads_its_own_load_and_runs_registered(tmp_path, monkeypatch, seed):
    world, misread = run_world(tmp_path, monkeypatch, seed)
    assert misread == {} and world.unregistered_forwards == []


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_join_skipped_is_caught(tmp_path, monkeypatch, seed):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

    monkeypatch.setattr(
        worker_module.MooncakeStoreConnectorWorker,
        "join_pending_page_reads",
        lambda self, request_ids, stream: 0,
    )
    _world, misread = run_world(tmp_path, monkeypatch, seed)
    assert misread != {}


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_issue_published_before_the_read_back_is_registered_is_caught(
    tmp_path, monkeypatch, seed
):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

    original = worker_module.MooncakeStoreConnectorWorker._note_pending_page_read

    def late(self, request_id, stream):  # the registration lands after the issue was published
        event = threading.Event()
        threading.Timer(0.05, lambda: (original(self, request_id, stream), event.set())).start()

    monkeypatch.setattr(worker_module.MooncakeStoreConnectorWorker, "_note_pending_page_read", late)
    world, _misread = run_world(tmp_path, monkeypatch, seed)
    assert world.unregistered_forwards != []


def test_the_join_drops_finished_reads_and_is_free_when_none_is_pending(tmp_path, monkeypatch):
    with pool_rank(tmp_path, monkeypatch) as r:
        w = r.worker
        executor = FakeStream()
        assert (
            w.join_pending_page_reads([1, 2], executor) == 0
        )  # nothing pending: nothing looked at
        loader = FakeStream()
        hold = threading.Event()
        loader.wait(hold)  # a read still running
        w._note_pending_page_read(1, loader)
        done = FakeStream()
        w._note_pending_page_read(2, done)
        done.drain()  # this one has run
        assert (
            w.join_pending_page_reads([1, 2], executor) == 1
        )  # only the running one is waited for
        assert w._pending_page_reads == {}
        mark = executor.record()
        assert not mark.wait(0.05)  # the executor's stream waits for the read
        hold.set()
        assert mark.wait(5)
