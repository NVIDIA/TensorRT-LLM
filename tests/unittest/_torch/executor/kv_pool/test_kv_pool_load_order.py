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
"""What a pool load waits for before it writes its pages (TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES in pool mode), on CPU.

A world of requests on one rank (stream_fakes.py): each runs steps on the executor's stream that read its pages; a
finished request's pages go back to the free list at once, and their ready event completes only when the step still
using them is done (KVCacheManagerV2's slot ready event); a new request takes freed pages and its pool load writes
them through the worker's real pool loader thread. The rule: no load writes a page while that page's previous user
still runs (a step sees only its own load's bytes, at its start and at its end), and with page waits a load does not
wait for unrelated work on the executor's stream. Ablations: the loader skipping the page waits, and the coverage
check passing a snapshot that misses the pages, each break the rule in every seed; victim pages on, the switch is
refused at start (a flag on the pool's stats line) and every load keeps the stream event.
"""

__extra_import_path__ = ["."]

import itertools
import random
import threading
import time

import pytest
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from stream_fakes import Snapshot, pool_rank, queue_load  # noqa: E402

from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import (  # noqa: E402  (after load_kv_pool())
    worker as worker_module,
)

SEEDS = range(8)
ROUNDS = 4


rank = pool_rank


class World:
    """Requests on the rank: pages from a free list, steps on the executor's stream, pool loads on the worker."""

    def __init__(self, r, rng, missing_page=False):
        self.r = r
        self.rng = rng
        self.missing_page = missing_page  # the source's snapshot lists none of the load's pages
        self.free = list(range(r.num_pages))
        self.ready = {p: threading.Event() for p in self.free}
        for done in self.ready.values():
            done.set()
        self.pages = {}  # live request -> its pages
        self.violations = []
        self.steps_done = []
        self.rid = itertools.count(1)
        self.reservation = itertools.count(100)
        self.by_reservation = {}  # reservation -> (request, its pages)
        self.taken_up_early = []  # reported finished while one of its pages did not hold its bytes yet
        r.worker.set_page_ready_source(self.source)

    def source(self, request_id, groups):
        pages = self.pages.get(request_id)
        if pages is None:
            return None
        listed = (
            [] if self.missing_page else pages
        )  # none of the load's pages (say its cache is already gone)
        return {g: Snapshot(listed, self.ready) for g in groups}

    def step(self, rid, seconds):
        """A step of `rid` on the executor's stream: reads its pages at its start and at its end, and must see its own
        load's bytes both times -- another request's load writing one of them before or while it runs is a
        violation."""
        pages = list(self.pages[rid])
        device = self.r.device
        own = ("loaded", rid)

        def run():
            before = device.read(pages)
            time.sleep(seconds)
            after = device.read(pages)
            wrong = {p: (before[p], after[p]) for p in pages if before[p] != own or after[p] != own}
            if wrong:
                self.violations.append((rid, wrong))
            self.steps_done.append(rid)

        self.r.executor.enqueue(run)

    def finish(self, rid):
        """The request's pages go back now; each page's ready event completes after the work queued so far."""
        pages = self.pages.pop(rid)
        for page in pages:
            done = threading.Event()
            self.ready[page] = done
            self.r.executor.enqueue(done.set)
        self.free.extend(pages)

    def admit(self, num_pages):
        """A new request takes the most recently freed pages and queues its pool load (the executor's thread)."""
        rid = next(self.rid)
        taken, self.free = self.free[-num_pages:], self.free[:-num_pages]
        self.pages[rid] = taken
        reservation = next(self.reservation)
        self.by_reservation[reservation] = (rid, list(taken))
        queue_load(self.r, rid, taken, reservation)
        return rid, reservation

    def landed(self, reservations, timeout=20.0):
        deadline = time.monotonic() + timeout
        want, got = set(reservations), set()
        while got != want and time.monotonic() < deadline:
            # The executor's completion step (with TRTLLM_KV_CONNECTOR_PREFIX_LANDING_POLL also right before every
            # scheduling): what it takes up may compute in the coming pass, so each page must hold its bytes already.
            for reservation in self.r.worker.get_finished_prefix_loads():
                rid, pages = self.by_reservation[reservation]
                seen = self.r.device.read(pages)
                if any(tag != ("loaded", rid) for tag in seen.values()):
                    self.taken_up_early.append((reservation, seen))
                got.add(reservation)
            assert not self.r.worker.get_failed_prefix_loads()
            time.sleep(0.002)
        assert got == want, f"loads {sorted(want - got)} never landed"

    def run(self):
        """Each round: requests run long steps and finish while those steps still run; new requests take their pages
        and load into them at once -- a page's previous user is still reading it when its next load is queued."""
        rng = self.rng
        live = [self.admit(rng.randint(2, 4))[0] for _ in range(3)]
        self.landed(range(100, 103))
        for _ in range(ROUNDS):
            for rid in live:
                self.step(rid, rng.uniform(0.04, 0.09))
            for rid in rng.sample(live, 2):
                live.remove(rid)
                self.finish(rid)
            admitted = [self.admit(rng.randint(2, 4)) for _ in range(2)]
            self.landed([reservation for _rid, reservation in admitted])
            live += [rid for rid, _reservation in admitted]
        self.r.executor.drain()
        return self.violations


# ---- the tests ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_no_pool_load_writes_a_page_its_previous_user_still_reads(tmp_path, monkeypatch, seed):
    with rank(tmp_path, monkeypatch) as r:
        assert World(r, random.Random(seed)).run() == []
        assert (
            r.pool.counts.get("page_wait_loads", 0) == 3 + 2 * ROUNDS
        )  # every load took the page waits
        assert not any(k.startswith("page_wait_fallback_") for k in r.pool.counts)


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_loader_skipping_the_page_waits_is_caught(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(worker_module._PageWaits, "queue_on", lambda self, cuda_stream: None)
    with rank(tmp_path, monkeypatch) as r:
        assert World(r, random.Random(seed)).run() != []


@pytest.mark.parametrize("seed", SEEDS)
def test_a_snapshot_that_misses_a_page_falls_back_to_the_stream(tmp_path, monkeypatch, seed):
    with rank(tmp_path, monkeypatch) as r:
        assert World(r, random.Random(seed), missing_page=True).run() == []
        assert r.pool.counts.get("page_wait_fallback_page_not_in_snapshot", 0) == 3 + 2 * ROUNDS
        assert r.pool.counts.get("page_wait_loads", 0) == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_coverage_check_passing_a_short_snapshot_is_caught(
    tmp_path, monkeypatch, seed
):
    monkeypatch.setattr(worker_module, "_snapshots_cover", lambda snapshots, targets: True)
    with rank(tmp_path, monkeypatch) as r:
        assert World(r, random.Random(seed), missing_page=True).run() != []


def test_with_victim_pages_the_switch_is_refused_at_start_and_every_load_keeps_the_stream_event(
    tmp_path, monkeypatch
):
    with rank(tmp_path, monkeypatch, victims=True) as r:
        world = World(
            r, random.Random(0)
        )  # the executor's offer of the page-ready source: refused here
        assert r.worker._load_wait_pages is False
        assert r.pool.counts.get(f"refused_{worker_module.LOAD_WAIT_PAGES_ENV}") == 1
        assert world.run() == []
        assert r.pool.counts.get("page_wait_loads", 0) == 0
        assert not any(k.startswith("page_wait_fallback_") for k in r.pool.counts)


@pytest.mark.parametrize("wait_pages", [True, False])
def test_a_load_waits_for_unrelated_work_only_without_page_waits(tmp_path, monkeypatch, wait_pages):
    """Pages free for long, a long unrelated step on the executor's stream: with page waits the load lands while that
    step still runs; without, after it (the stream event)."""
    with rank(tmp_path, monkeypatch, wait_pages=wait_pages) as r:
        w = World(r, random.Random(0))
        other, reservation = w.admit(2)
        w.landed([reservation])
        w.step(other, 0.6)
        started = time.monotonic()
        _rid, reservation = w.admit(2)
        w.landed([reservation])
        waited = time.monotonic() - started
        r.executor.drain()
        assert (waited < 0.4) if wait_pages else (waited >= 0.55), waited
        assert w.violations == []


@pytest.mark.parametrize("landed_after_h2d", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_a_load_is_taken_up_only_once_its_pages_hold_its_bytes(
    tmp_path, monkeypatch, seed, landed_after_h2d
):
    """TRTLLM_KV_CONNECTOR_PREFIX_LANDING_POLL takes landed loads up right before scheduling: whatever the worker
    reports finished -- when the pool's load returns, or at its `landed` (landed-after-H2D: H2D done, read-back still
    running) -- has every page written, so the extra poll never schedules a request over pages not landed yet."""
    with rank(tmp_path, monkeypatch, copy_s=0.004) as r:
        r.pool.landed_after_h2d = landed_after_h2d
        world = World(r, random.Random(seed))
        assert world.run() == [] and world.taken_up_early == []


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_a_load_reported_landed_before_its_copies_ran_is_caught(
    tmp_path, monkeypatch, seed
):
    import stream_fakes

    original = stream_fakes.FakePool.load

    def early(self, rid, pages, copier, **kw):
        landed = kw.pop("landed", None)
        if landed is not None:
            landed()  # before a single copy is queued
        return original(self, rid, pages, copier, **kw)

    monkeypatch.setattr(stream_fakes.FakePool, "load", early)
    with rank(tmp_path, monkeypatch, copy_s=0.004) as r:
        r.pool.landed_after_h2d = True
        world = World(r, random.Random(seed))
        world.run()
        assert world.taken_up_early != []
