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
"""The KV connector manager's side of in-pass prefix loads (connectors/landing_gate.py IN_PASS_LOADS_ENV).

What matters: a request the scheduler kept in its bind pass gets a landing-gate ticket at the batch start and stays in
the batch (the take does not park it, the pending-load count does not count it); one its batch did not take, or whose
batch start never ran, is parked like any prefetch; the forward's first decoder layer -- or the announcement of a graph
replay -- waits once (the host until the pass's loads are issued, the stream on their recorded events), and a forward
that never waited fails its requests; once the pass completed,
`settle_landings` sorts its requests into landed and failed and retires their loads (a completion the worker reported
earlier is left to it, and the request is neither resumed nor restarted by the parked-load path); a request is held
from the next pass until its load landed; a vetoed forward parks its requests; a termination that waited for the load
is finished by the settle. The real manager and gate; stand-in connector roles and completion events.
"""

import threading
from types import SimpleNamespace

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.connectors import kv_cache_connector as connector
from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import LlmRequestState

LOADING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS


class Scheduler(connector.KvCacheConnectorScheduler):
    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)
        self.released = []

    def reserve_prefix(self, req, num_computed_tokens, reservation_id):
        return 96 - num_computed_tokens, True

    def release_prefix_reservation(self, req, reservation_id, start, end):
        self.released.append((req.request_id, reservation_id, start, end))

    def build_connector_meta(self, scheduler_output):
        return scheduler_output

    def get_num_new_matched_tokens(self, req, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, req, block_ids):
        pass

    def request_finished(self, req, cache_block_ids):
        return False


class Worker(connector.KvCacheConnectorWorker):
    """Records the tickets it is handed and the requests it is told to forget; its loads land when the test says."""

    supports_attention_dp = True

    def __init__(self):
        super().__init__(llm_args=None)
        self.landed, self.failed = [], []
        self.tickets = {}
        self.forgotten = []

    def register_kv_caches(self, kv_cache_tensor):
        pass

    def start_load_kv(self, stream):
        pass

    def wait_for_layer_load(self, layer_idx, stream):
        pass

    def save_kv_layer(self, layer_idx, stream):
        pass

    def wait_for_save(self, stream):
        pass

    def get_finished(self, finished_gen_req_ids, started_loading_req_ids):
        return [], []

    def get_finished_prefix_loads(self):
        landed, self.landed = self.landed, []
        return landed

    def get_failed_prefix_loads(self):
        failed, self.failed = self.failed, []
        return failed

    def set_landing_tickets(self, tickets):
        self.tickets.update(tickets)

    def forget_landing(self, request_id):
        self.forgotten.append(request_id)

    def report_landing_failures(self, reservations, why):
        self.failed += list(reservations)


class RawEvent:
    """A completion event: records the streams made to wait on it (torch.cuda.Stream.wait_event calls `wait`)."""

    def __init__(self):
        self.waited = []

    def record(self, stream=None):
        pass

    def wait(self, stream):
        self.waited.append(stream)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(connector, "mpi_rank", lambda: 0)
    monkeypatch.setattr(connector, "mpi_broadcast", lambda result, root: result)
    monkeypatch.setattr(connector, "mpi_allgather", lambda result: [result])
    monkeypatch.setattr(connector, "mpi_world_size", lambda: 1)
    manager = connector.KvCacheConnectorManager(Worker(), Scheduler(), enable_attention_dp=True)
    manager.configure_prefix_reservations(True)
    clock = Clock()
    gate = LG.LandingGate(
        event_factory=RawEvent, cap_per_pass=2, watchdog_s=2.0, hard_s=30.0, clock=clock
    )
    manager.set_landing_gate(gate)
    return SimpleNamespace(manager=manager, gate=gate, clock=clock, worker=manager.worker)


def bound(manager, request_id):
    """A first chunk bound this pass whose asynchronous prefix load was just accepted (bind-time prefetch)."""
    req = SimpleNamespace(
        request_id=request_id,
        state=LlmRequestState.CONTEXT_INIT,
        cache_salt=None,
        get_tokens=lambda beam: list(range(128)),
        context_current_position=96,
        context_remaining_length=32,
        context_chunk_size=32,
        kv_cache_retention_config=None,
    )
    manager.reserve_prefix(req, 32)
    manager.accept_prefix_load(req, 32, 96, [[10, 11, 12]])
    return req


def reservation_of(manager, req):
    return next(
        rid for rid, load in manager._prefix_loads.items() if load.request_id == req.request_id
    )


def batch_of(*requests):
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = list(requests)
    return batch


#: What the scheduler output reads of a (V1-style) KV cache manager.
CACHE = SimpleNamespace(
    get_cache_indices=lambda req: [10, 11, 12, 13], commit_and_get_block_hashes=lambda req: []
)


def reported(t):
    """Request ids the last scheduler output reports as computing (new or cached)."""
    output = t.manager._scheduler_output
    return sorted(data.request_id for data in output.new_requests + output.cached_requests)


def batch_start(t, batch):
    """What prepare_resources (the connector report) and PyExecutor._kv_connector_start_batch do with in-pass loads
    on."""
    m = t.manager
    m.build_scheduler_output(batch, CACHE)
    t.reported = reported(t)
    m.issue_landing_tickets(batch)
    m.take_scheduled_requests_pending_load(batch)
    m.handle_metadata()
    m.mark_prefix_loads_dispatched()
    m.close_landing_pass()


def land(t, req):
    """The loader: claim, copies, issue (completion event recorded), scan judged clean."""
    ticket = req.py_landing_ticket
    assert t.gate.claim(ticket)
    t.gate.issued_after(ticket, None)
    t.gate.landed(ticket)


def test_a_kept_request_in_its_batch_gets_a_ticket_and_stays_in_the_batch(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    assert req.state == LlmRequestState.CONTEXT_INIT
    batch = batch_of(req)
    assert t.manager.count_scheduled_requests_pending_load(batch) == 0  # no padding: it computes
    batch_start(t, batch)
    rid = reservation_of(t.manager, req)
    assert t.reported == [
        7
    ]  # reported as computing: its saves are listed (and dropped if its load fails)
    assert batch.context_requests_last_chunk == [req] and req.state == LlmRequestState.CONTEXT_INIT
    assert (
        req.py_landing_ticket is t.worker.tickets[rid]
        and req.py_landing_ticket.reservation_id == rid
    )
    assert t.manager.has_pending_load(req)  # its pages stay owned by the load until the settle
    assert t.manager._landing_open == req.py_landing_ticket.pass_no


def test_a_kept_request_its_batch_did_not_take_is_parked_and_lands_as_a_prefetch(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of())  # the pass's batch did not take it
    assert req.state == LOADING and t.worker.tickets == {} and t.manager._landing_open is None
    rid = reservation_of(t.manager, req)
    t.worker.landed.append(rid)
    t.manager.get_finished()
    assert t.manager.apply_local_prefix_load_completions() == 1
    assert req.state == LlmRequestState.CONTEXT_INIT and not t.manager.has_pending_load(req)


def test_a_kept_request_whose_batch_start_never_ran_is_parked_before_its_load_goes_out(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    t.manager.park_kept_prefix_loads()  # what _dispatch_parked_prefix_loads does first
    assert req.state == LOADING and not t.manager._in_pass_request_ids


def test_at_most_the_pass_cap_get_tickets_and_the_rest_park(setup):
    t = setup
    reqs = [bound(t.manager, rid) for rid in (7, 8, 9)]
    for req in reqs:
        assert t.manager.keep_prefix_load_in_pass(req)
    batch = batch_of(*reqs)
    batch_start(t, batch)
    ticketed = [req for req in reqs if getattr(req, "py_landing_ticket", None) is not None]
    assert len(ticketed) == 2 and batch.context_requests_last_chunk == ticketed
    assert t.reported == sorted(
        req.request_id for req in ticketed
    )  # the parked one is not reported
    (parked,) = [req for req in reqs if req not in ticketed]
    assert parked.state == LOADING


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the wait's timing events need CUDA")
def test_the_first_decoder_layer_waits_once_and_settle_sorts_landed_from_failed(setup):
    t = setup
    a, b = bound(t.manager, 7), bound(t.manager, 8)
    for req in (a, b):
        assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(a, b))
    ticket_a, ticket_b = a.py_landing_ticket, b.py_landing_ticket
    assert t.gate.claim(ticket_a)  # a's loader is copying
    t.clock.now = 5.0
    assert t.gate.scan() == [
        ticket_b.reservation_id
    ]  # b's copy never started: the watchdog fails it
    hooks = threading.Thread(
        target=lambda: (
            [t.manager.layer_pre_hook(SimpleNamespace(layer_idx=layer)) for layer in range(3)],
            t.manager.before_graph_replay(),
        )
    )
    hooks.start()
    hooks.join(0.3)
    assert hooks.is_alive()  # the host waits for a's issue
    t.gate.issued_after(ticket_a, None)
    t.gate.landed(ticket_a)
    hooks.join(10.0)
    assert not hooks.is_alive()
    assert (
        len(ticket_a.event.raw.waited) == 1 and ticket_b.event is None
    )  # once, at layer 0, on a's event only
    t.manager.end_landing_pass()
    torch.cuda.synchronize()  # the pass completed
    landed, failed, dropped = t.manager.settle_landings([a, b])
    assert landed == [a] and failed == [b] and dropped == []
    for req in (a, b):
        assert req.py_landing_ticket is None and not t.manager.has_pending_load(req)
        assert (
            req.state == LlmRequestState.CONTEXT_INIT
        )  # neither resumed nor parked by the load path
    assert t.manager._prefix_loads == {} and t.manager._landing_requests == {}
    assert sorted(t.worker.forgotten) == [7, 8] and t.manager.take_failed_load_requests() == []
    assert len(t.manager._landing_stall_ms) == 1 and len(t.manager._landing_host_ms) == 1
    assert t.gate._live == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the wait's timing events need CUDA")
def test_the_waiting_executor_fails_a_load_nobody_claimed_and_reports_it(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.clock.now = 5.0  # no watchdog thread scanned
    t.manager.layer_pre_hook(SimpleNamespace(layer_idx=0))
    rid = req.py_landing_ticket.reservation_id
    assert req.py_landing_ticket.owner == LG.EXECUTOR and t.worker.failed == [rid]
    t.manager.end_landing_pass()
    torch.cuda.synchronize()
    assert t.manager.settle_landings([req]) == ([], [req], [])


def test_a_forward_that_never_waited_fails_its_requests(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager.end_landing_pass()  # no decoder layer ran, no replay announced
    land(t, req)
    assert not t.manager.landing_settled_ok(req)
    assert t.manager.settle_landings([req]) == ([], [req], [])


def test_a_completion_the_worker_reported_before_the_settle_is_left_to_it(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    land(t, req)
    t.worker.landed.append(reservation_of(t.manager, req))
    req.state = LlmRequestState.GENERATION_IN_PROGRESS  # its last chunk computed
    t.manager.get_finished()
    t.manager.apply_local_prefix_load_completions()
    assert req.state == LlmRequestState.GENERATION_IN_PROGRESS and t.manager.has_pending_load(req)
    assert t.manager.settle_landings([req]) == ([req], [], [])
    assert not t.manager.has_pending_load(req) and t.manager.take_failed_load_requests() == []


def test_a_request_is_held_from_the_next_pass_until_its_load_landed(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    assert not t.manager.landing_settled_ok(req)  # in flight
    land(t, req)
    assert t.manager.landing_settled_ok(req)  # landed: its next chunk follows the bytes on the GPU
    other = bound(t.manager, 8)
    assert t.manager.keep_prefix_load_in_pass(other)
    batch_start(t, batch_of(other))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    t.gate.loader_failed(other.py_landing_ticket)
    assert not t.manager.landing_settled_ok(other)  # failed: it restarts at the settle


def test_a_request_still_unsettled_in_a_later_batch_is_not_parked(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    land(t, req)
    later = batch_of()
    later.context_requests_chunking = [req]  # its next chunk, scheduled before its pass is settled
    batch_start(t, later)
    assert later.context_requests_chunking == [req] and req.state == LlmRequestState.CONTEXT_INIT


def test_a_vetoed_forward_parks_its_in_pass_requests(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager.revert_unforwarded_landing()
    assert req.state == LOADING and req.py_landing_ticket is None and t.worker.forgotten == [7]
    land(t, SimpleNamespace(py_landing_ticket=next(iter(t.worker.tickets.values()))))
    t.worker.landed.append(reservation_of(t.manager, req))
    t.manager.get_finished()
    assert t.manager.apply_local_prefix_load_completions() == 1
    assert req.state == LlmRequestState.CONTEXT_INIT
    assert t.gate._live == {}  # its ticket was forgotten once it had an outcome


def test_a_termination_that_waited_for_the_load_is_finished_by_the_settle(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    assert t.manager.defer_load_termination(req)  # cancelled while its load owns the pages
    t.gate.loader_failed(req.py_landing_ticket)
    # it leaves the batch like a failed request, and the termination path finishes it (no restart)
    assert t.manager.settle_landings([req]) == ([], [], [req])
    assert t.manager.take_finished_load_terminations() == [req]


# ---- a forward that raised (the executor drops its batch: KvCacheConnectorManager.drop_landings) ----


class NoDrop(connector.KvCacheConnectorManager):
    """The guard taken out: the executor's drop of a batch whose forward raised does nothing."""

    def drop_landings(self, requests):
        pass


class NoScanGate(LG.LandingGate):
    """The guard taken out: the watchdog fails nothing."""

    def scan(self):
        return []


def build(monkeypatch, cls, gate_cls=LG.LandingGate):
    """The setup fixture's manager and gate, with the manager class `cls` and the gate class `gate_cls`."""
    monkeypatch.setattr(connector, "mpi_rank", lambda: 0)
    monkeypatch.setattr(connector, "mpi_broadcast", lambda result, root: result)
    monkeypatch.setattr(connector, "mpi_allgather", lambda result: [result])
    monkeypatch.setattr(connector, "mpi_world_size", lambda: 1)
    manager = cls(Worker(), Scheduler(), enable_attention_dp=True)
    manager.configure_prefix_reservations(True)
    clock = Clock()
    gate = gate_cls(
        event_factory=RawEvent, cap_per_pass=2, watchdog_s=2.0, hard_s=30.0, clock=clock
    )
    manager.set_landing_gate(gate)
    return SimpleNamespace(manager=manager, gate=gate, clock=clock, worker=manager.worker)


def a_later_pass_goes_on(t):
    """Another request kept in its bind pass, its load landed: whether its forward's wait returns with its event."""
    other = bound(t.manager, 8)
    assert t.manager.keep_prefix_load_in_pass(other)
    batch_start(t, batch_of(other))
    land(t, other)
    done = []
    waiter = threading.Thread(
        target=lambda: done.append(t.gate.wait_issued(other.py_landing_ticket.pass_no))
    )
    waiter.start()
    waiter.join(5.0)
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    return bool(done) and done[0][0] == [other.py_landing_ticket.event]


def forward_raised(monkeypatch, cls):
    """Pass N computes over request 7's load; its forward raises. The executor's error path: `_handle_errors` failed
    every active request (7's termination waits for its load, which owns its pages) and the batch is dropped. The load
    then ends (the watchdog: its copy never started). Returns whether 7 terminated cleanly and a later pass went on."""
    t = build(monkeypatch, cls)
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    req.state = LlmRequestState.GENERATION_COMPLETE  # failed by _handle_errors
    assert t.manager.defer_load_termination(req)
    t.manager.drop_landings([req])
    t.clock.now = 5.0
    t.gate.scan()
    later = a_later_pass_goes_on(t)
    t.manager.get_finished()  # the iteration tail
    clean = t.manager.take_finished_load_terminations() == [req] and not t.manager.has_pending_load(
        req
    )
    return clean and later


def batch_start_raised(monkeypatch, gate_cls):
    """Pass N's tickets are issued, then its batch start raises (in `start_load_kv`): no load goes out, no forward
    waits. (In the executor such a raise leaves the event loop, which is fatal: PyExecutor._event_loop_wrapper marks the
    rank crashed and arms the crash-kill watchdog -- an abort, not a hang.) The gate is consistent all the same:
    returns whether pass N's ticket gets an outcome without any forward (the watchdog fails it) and a later pass
    goes on."""
    t = build(monkeypatch, connector.KvCacheConnectorManager, gate_cls)
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch = batch_of(req)
    t.manager.build_scheduler_output(batch, CACHE)
    t.manager.issue_landing_tickets(batch)
    # ... start_load_kv raised: neither close_landing_pass nor the forward ran
    t.clock.now = 5.0
    t.gate.scan()
    return t.gate.outcome(req.py_landing_ticket) is False and a_later_pass_goes_on(t)


def test_a_forward_that_raised_leaves_no_request_behind_and_the_test_sees_the_missing_drop(
    monkeypatch,
):
    assert forward_raised(monkeypatch, connector.KvCacheConnectorManager)
    assert not forward_raised(monkeypatch, NoDrop), (
        "without the drop the request's termination still completed"
    )


def test_a_batch_start_that_raised_leaves_no_load_unresolved_and_the_test_sees_a_watchdog_that_fails_nothing(
    monkeypatch,
):
    assert batch_start_raised(monkeypatch, LG.LandingGate)
    assert not batch_start_raised(monkeypatch, NoScanGate), (
        "with no watchdog the unclaimed load still got an outcome"
    )


def test_a_dropped_request_still_alive_restarts_once_its_load_ended(setup):
    t = setup
    req = bound(t.manager, 7)
    assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(req))
    t.manager.drop_landings([req])  # its batch dropped, but it was not failed
    assert t.manager.take_landing_restarts() == []  # its load may still be writing its pages
    t.gate.loader_failed(req.py_landing_ticket)
    t.manager.get_finished()
    assert t.manager.take_landing_restarts() == [req] and not t.manager.has_pending_load(req)
    assert req.py_landing_ticket is None and t.worker.forgotten == [7]


def test_the_trace_names_each_settled_in_pass_request_for_a_client_join(monkeypatch):
    """IN_PASS_TRACE_ENV: one line per in-pass request once its load is settled (landed, failed or dropped), with the
    fields a readout matches a client's requests on (request id, prompt length) and the epoch time."""
    import re

    monkeypatch.setenv(connector.IN_PASS_TRACE_ENV, "1")
    t = build(monkeypatch, connector.KvCacheConnectorManager)
    lines = []
    monkeypatch.setattr(connector.logger, "info", lambda message, *a, **k: lines.append(message))
    landed, failed = bound(t.manager, 7), bound(t.manager, 8)
    landed.prompt_len, failed.prompt_len = 4000, 5000
    for req in (landed, failed):
        assert t.manager.keep_prefix_load_in_pass(req)
    batch_start(t, batch_of(landed, failed))
    t.manager._landing_waited = True
    t.manager.end_landing_pass()
    land(t, landed)
    t.gate.loader_failed(failed.py_landing_ticket)
    dropped = bound(
        t.manager, 9
    )  # bound (and its load accepted) in a later pass, as the scheduler does
    dropped.prompt_len = 6000
    assert t.manager.keep_prefix_load_in_pass(dropped)
    batch_start(t, batch_of(dropped))
    t.manager.drop_landings([dropped])
    t.gate.loader_failed(dropped.py_landing_ticket)
    t.manager.settle_landings([landed, failed])
    t.manager.get_finished()
    trace = re.compile(
        r"in-pass load: request (\d+) prompt (\d+) prefix \[(\d+), (\d+)\) pass (\d+) (\w+) at ([\d.]+)"
    )
    got = [trace.search(line).groups() for line in lines if line.startswith("in-pass load: ")]
    assert [(g[0], g[1], g[2], g[3], g[5]) for g in got] == [
        ("7", "4000", "32", "96", "landed"),
        ("8", "5000", "32", "96", "failed"),
        ("9", "6000", "32", "96", "dropped"),
    ]
    assert all(abs(float(g[6]) - __import__("time").time()) < 60 for g in got)
