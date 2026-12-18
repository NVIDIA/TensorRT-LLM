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
"""In-pass pool loads: the pool loader keeps the landing gate's loader-side contract (landing_gate.py), on CPU.

A world of passes on one rank (stream_fakes.py): each pass takes new requests whose pool loads it computes over in
flight -- a ticket per load in the real LandingGate, the load queued with it to the worker's real pool loader thread
-- then waits until every load is issued, makes the executor's stream wait on their recorded events, and runs its
forward there, which reads each request's pages. Some loaders start after the watchdog limit (the gate fails their
tickets first), some loads fail their read-back after their copies ran. The rules: every forward reads only the bytes
of its requests' own loads; a load whose ticket failed before its issue never writes a page; every reservation is
reported once -- finished if it landed, failed otherwise (by the loader, or by the watchdog or the waiting executor
for one never claimed). Ablations, each caught in every seed: the issue event recorded off the loader's stream; the
loader reporting a load the gate already failed and reported. And the switch: in pool mode in-pass loads are refused
until the pool's landed-after-H2D guards are on. (That CtxPool.load queues nothing after a refused claim and reports
`issued` only once every copy is queued: test_kv_pool_ctx_load_landing.py.)
"""

__extra_import_path__ = ["."]

import itertools
import random
import time

import pytest
from dataplane_fakes import load_kv_pool  # noqa: E402

pytestmark = pytest.mark.cpu_only

load_kv_pool()
from stream_fakes import FakeCudaEvent, FakeStream, pool_rank, queue_load  # noqa: E402

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as lg  # noqa: E402

SEEDS = range(8)
PASSES = 5
WATCHDOG_S = 0.15


class Passes:
    """The executor's side: a pass per round, its in-pass loads, the forward over them, the settle."""

    def __init__(self, r, rng, busy=False):
        self.r = r
        self.rng = rng
        self.busy = busy  # every pass also computes requests that landed earlier (a busy rank's in-pass loads)
        self.resident = []  # (rid, pages) of those, two passes each
        self.gate = lg.LandingGate(
            event_factory=FakeCudaEvent, cap_per_pass=2, watchdog_s=WATCHDOG_S, hard_s=10.0
        )
        r.worker.set_landing_gate(self.gate)
        self.free = list(range(r.num_pages))
        self.rid = itertools.count(1)
        self.reservation = itertools.count(100)
        self.misread = []
        self.outcomes = {}  # reservation -> True (landed) / False (failed)
        self.queued = 0

    def one_pass(self):
        rng, r, gate = self.rng, self.r, self.gate
        number = gate.begin_pass()
        loads = []
        for k in range(2):
            rid, reservation = next(self.rid), next(self.reservation)
            pages = [self.free.pop(rng.randrange(len(self.free))) for _ in range(rng.randint(2, 4))]
            # Slow: the first pass's first load (in every seed; the one loader thread makes its second late too), and
            # otherwise only a pass's second load -- a slow first one would fail its whole pass, and a seed could
            # then land nothing.
            if (number, k) == (1, 0) or (k == 1 and rng.random() < 0.3):
                r.pool.slow[rid] = WATCHDOG_S * 2  # its loader starts after the watchdog limit
            elif rng.random() < 0.3:
                r.pool.bad.add(rid)  # its read-back fails after its copies ran
            ticket = gate.add_load(number, reservation)
            loads.append((rid, reservation, pages, ticket))
            queue_load(r, rid, pages, reservation, landing=ticket)
            self.queued += 1
        gate.close_pass(number)
        events, unclaimed = gate.wait_issued(number)
        if unclaimed:
            r.worker.report_landing_failures(
                unclaimed, "no loader claimed it in time (the executor)"
            )
        for event in events:
            r.executor.wait_event(event.raw)
        for rid, _reservation, _pages, ticket in loads:
            if ticket.state == lg.FAILED and ticket.event is None:
                r.device.failed_before_issue.add(
                    rid
                )  # its forward goes on without it: it must never write
        device, misread = r.device, self.misread
        computed = [(rid, pages) for rid, _res, pages, ticket in loads if ticket.event is not None]
        computed += [(rid, pages) for rid, pages, _left in self.resident]

        def forward():
            for rid, pages in computed:
                seen = device.read(pages)
                wrong = {p: tag for p, tag in seen.items() if tag != ("loaded", rid)}
                if wrong:
                    misread.append((rid, wrong))

        r.executor.enqueue(forward)
        r.executor.drain()
        kept = []
        for rid, pages, left in self.resident:
            if left > 1:
                kept.append((rid, pages, left - 1))
            else:
                self.free.extend(pages)
        self.resident = kept
        for rid, reservation, pages, ticket in loads:
            outcome = gate.wait_outcome(ticket, 5.0)
            assert outcome is not None, f"reservation {reservation} never settled"
            self.outcomes[reservation] = outcome
            gate.forget(reservation)
            if outcome and self.busy:
                self.resident.append((rid, pages, 2))
            else:
                self.free.extend(pages)
        # The next pass starts with the loader idle: a slow loader of this pass (failed by the watchdog) must not
        # make the next pass's loads late too.
        deadline = time.monotonic() + 10.0
        while r.pool.ended < self.queued and time.monotonic() < deadline:
            time.sleep(0.005)

    def run(self):
        for _ in range(PASSES):
            self.one_pass()
        time.sleep(WATCHDOG_S * 3)  # every slow loader has come and gone
        reported = {}
        deadline = time.monotonic() + 5.0
        while len(reported) < len(self.outcomes) and time.monotonic() < deadline:
            for reservation in self.r.worker.get_finished_prefix_loads():
                reported.setdefault(reservation, []).append(True)
            for reservation in self.r.worker.get_failed_prefix_loads():
                reported.setdefault(reservation, []).append(False)
            time.sleep(0.01)
        return reported


def run_world(tmp_path, monkeypatch, seed, busy=False):
    with pool_rank(tmp_path, monkeypatch, copy_s=0.004, num_pages=40) as r:
        r.pool.landed_after_h2d = True
        world = Passes(r, random.Random(seed), busy=busy)
        reported = world.run()
        return world, reported, list(r.device.late_writes)


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_in_pass_pool_loads_keep_the_landing_contract(tmp_path, monkeypatch, seed, busy):
    world, reported, late = run_world(tmp_path, monkeypatch, seed, busy=busy)
    assert world.misread == [] and late == []
    assert reported == {reservation: [outcome] for reservation, outcome in world.outcomes.items()}
    assert any(world.outcomes.values()) and not all(
        world.outcomes.values()
    )  # both kinds in every seed


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_the_issue_event_recorded_off_the_loaders_stream_is_caught(
    tmp_path, monkeypatch, seed, busy
):
    """The forward -- on a busy rank, with the other requests it computes -- reads an in-flight load's pages before
    their H2D landed."""
    original = lg.GateEvent.record
    monkeypatch.setattr(lg.GateEvent, "record", lambda self, stream: original(self, FakeStream()))
    world, _reported, _late = run_world(tmp_path, monkeypatch, seed, busy=busy)
    assert world.misread != []


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_reporting_a_load_the_gate_already_failed_is_caught(tmp_path, monkeypatch, seed):
    from tensorrt_llm._torch.pyexecutor.connectors.mooncake_store import worker as worker_module

    original = worker_module.MooncakeStoreConnectorWorker._pool_load_ended
    monkeypatch.setattr(
        worker_module.MooncakeStoreConnectorWorker,
        "_pool_load_ended",
        lambda self, reservation_id, result, gate, ticket, refused: original(
            self, reservation_id, result, None if refused else gate, ticket, False
        ),
    )
    world, reported, _late = run_world(tmp_path, monkeypatch, seed)
    assert reported != {reservation: [outcome] for reservation, outcome in world.outcomes.items()}


def test_pool_mode_refuses_in_pass_loads_without_the_landed_after_h2d_guards(tmp_path, monkeypatch):
    with pool_rank(tmp_path, monkeypatch) as r:
        reasons = r.worker.in_pass_load_refusals()
        assert any("TRTLLM_KV_POOL_LANDED_AFTER_H2D" in why for why in reasons)
        r.pool.landed_after_h2d = True
        assert not any("POOL" in why for why in r.worker.in_pass_load_refusals())


def test_pool_saves_carry_the_pass_landings_as_outcomes_only_when_there_are_some(
    tmp_path, monkeypatch
):
    """The pass's saves go to the pool with the landing outcome of each of its in-pass requests -- a callable, the
    gate's `outcome` of its ticket: None pending, True landed, False failed (the pool holds those saves until it is True
    and the verdict is good); a pass without one calls the pool exactly as before."""
    with pool_rank(tmp_path, monkeypatch) as r:
        gate = lg.LandingGate(
            event_factory=FakeCudaEvent, cap_per_pass=2, watchdog_s=5.0, hard_s=10.0
        )
        r.worker.set_landing_gate(gate)
        calls = []
        r.pool.snapshot = lambda saves, order_after, order_before, **kw: calls.append(
            (len(saves), kw)
        )
        r.worker._snapshot_and_queue([object()], FakeStream(), None)
        number = gate.begin_pass()
        landing, failing = gate.add_load(number, 100), gate.add_load(number, 101)
        gate.close_pass(number)
        r.worker._snapshot_and_queue(
            [object()], FakeStream(), None, landing={7: landing, 8: failing}
        )
        assert [(n, sorted(kw)) for n, kw in calls] == [(1, []), (1, ["landing"])]
        outcomes = calls[1][1]["landing"]
        assert (
            sorted(outcomes) == [7, 8] and outcomes[7]() is None and outcomes[8]() is None
        )  # both pending
        stream = FakeStream()
        assert gate.claim(landing) and gate.claim(failing)
        gate.issued_after(landing, stream)
        gate.landed(landing)
        gate.loader_failed(failing)
        assert outcomes[7]() is True and outcomes[8]() is False


def test_the_worker_names_its_pool_loads_for_their_verdicts_only_with_the_landed_after_h2d_mode(
    tmp_path, monkeypatch
):
    """take_verdict_loads (the executor's verdict commit hold): the requests whose pool load was queued since the last
    call -- none with the mode off, none for a load with no pages (it has no read-back, so no verdict)."""
    with pool_rank(tmp_path, monkeypatch) as r:
        queue_load(r, 1, [0, 1], 100)
        assert r.worker.take_verdict_loads() == []
        r.pool.landed_after_h2d = True
        queue_load(r, 2, [2, 3], 101)
        queue_load(r, 3, [], 102)
        queue_load(r, 4, [4], 103)
        assert r.worker.take_verdict_loads() == [2, 4]
        assert r.worker.take_verdict_loads() == []
        deadline = time.monotonic() + 5.0
        while r.pool.ended < 3 and time.monotonic() < deadline:
            time.sleep(0.005)


def fetch_at_bind_world(tmp_path, monkeypatch, seed, attach=True):
    """Fetch-at-bind step 1 (TRTLLM_KV_CONNECTOR_FETCH_AT_BIND): each round two loads go out parked -- the worker opens
    a ticket in no pass for each -- and the next pass computes over the first while it is still in flight (its ticket
    attached, the forward waiting for it) while the second lands on its own. Returns (misreads, reported, late writes,
    tickets opened)."""
    monkeypatch.setenv(lg.FETCH_AT_BIND_ENV, "1")
    with pool_rank(tmp_path, monkeypatch, copy_s=0.004, num_pages=40) as r:
        r.pool.landed_after_h2d = True
        rng = random.Random(seed)
        gate = lg.LandingGate(
            event_factory=FakeCudaEvent, cap_per_pass=2, watchdog_s=WATCHDOG_S, hard_s=10.0
        )
        r.worker.set_landing_gate(gate)
        rids, reservations = itertools.count(1), itertools.count(100)
        misread, opened, expected = [], 0, {}
        free = list(range(r.num_pages))
        for _ in range(PASSES):
            loads = []
            for _k in range(2):
                rid, reservation = next(rids), next(reservations)
                pages = [free.pop(rng.randrange(len(free))) for _ in range(rng.randint(2, 4))]
                loads.append((rid, reservation, pages))
                queue_load(r, rid, pages, reservation)  # parked: no ticket of its own
            tickets = r.worker.take_opened_landings()
            opened += len(tickets)
            (rid, reservation, pages), (_other, other_reservation, other_pages) = loads
            number = gate.begin_pass()
            if attach:
                assert gate.attach(number, reservation) is tickets[reservation]
            gate.close_pass(number)
            events, _unclaimed = gate.wait_issued(number)
            for event in events:
                r.executor.wait_event(event.raw)
            device = r.device

            def forward(rid=rid, pages=pages):
                seen = device.read(pages)
                if any(tag != ("loaded", rid) for tag in seen.values()):
                    misread.append((rid, seen))

            r.executor.enqueue(forward)
            r.executor.drain()
            for res in (reservation, other_reservation):
                tk = tickets[res]
                assert gate.wait_outcome(tk, 5.0) is True
                expected[res] = True
                gate.forget(res)
            free.extend(pages + other_pages)
        reported = {}
        deadline = time.monotonic() + 5.0
        while len(reported) < len(expected) and time.monotonic() < deadline:
            for res in r.worker.get_finished_prefix_loads():
                reported.setdefault(res, []).append(True)
            for res in r.worker.get_failed_prefix_loads():
                reported.setdefault(res, []).append(False)
            time.sleep(0.01)
        return (
            misread,
            reported,
            {res: [True] for res in expected},
            list(r.device.late_writes),
            opened,
        )


@pytest.mark.parametrize("seed", SEEDS)
def test_fetch_at_bind_a_parked_load_computed_over_in_flight_keeps_the_contract(
    tmp_path, monkeypatch, seed
):
    misread, reported, expected, late, opened = fetch_at_bind_world(tmp_path, monkeypatch, seed)
    assert misread == [] and late == [] and reported == expected and opened == 2 * PASSES


@pytest.mark.parametrize("seed", SEEDS)
def test_ablation_computing_over_a_parked_load_without_attaching_its_ticket_is_caught(
    tmp_path, monkeypatch, seed
):
    misread, _reported, _expected, _late, _opened = fetch_at_bind_world(
        tmp_path, monkeypatch, seed, attach=False
    )
    assert misread != []
