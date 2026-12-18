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
"""The landing gate: a pass may compute over prefix pages whose load is still in flight.

A request whose prefix loads from the pool today parks for the pass that binds it. With the gate it computes in its
bind pass: right before the forward's first decoder layer (or its graph launch) the host waits until each load of the
pass is *issued* -- its copies and its post-load scan enqueued on the loader's stream and its completion event
recorded -- and the execution stream then waits on those recorded events (cudaStreamWaitEvent). The GPU still overlaps
the last copies with the launch of the forward; the host never waits for the bytes themselves.

Every dependency is one CUDA sees. The first version made the execution stream wait on the GPU (a stream memory wait)
for a counter that only the loader's later CUDA work released; CUDA cannot see that dependency, and a run hung
two ranks at their first in-pass loads. On GB300 an unsatisfied stream memory wait with kernels queued behind it stops
every other stream of the process -- the loader's copies and the release among them -- so once the GPU reached the wait
before the load landed, nothing could ever release it (micro-tests; never use one here:
tests/unittest/_torch/executor/test_no_gpu_stream_memory_waits.py).

Rules, each one a hazard a test makes visible when it is taken out:
  * The execution stream waits only on recorded events: a cudaStreamWaitEvent on an event not recorded yet waits for
    nothing, so `wait_issued` returns only events that `issued` checked were recorded.
  * Each load is resolved by exactly one of its loader, the waiting executor or the watchdog thread: a try-lock on the
    ticket, taken before the load's first host-to-device copy (a compare-and-swap; never waited on, never released).
    A load whose claim nobody took within `watchdog_s` of its pass opening is failed: the loader that lost enqueues
    nothing, the forward runs without it, and its request restarts -- its output and KV are never used.
  * A load claimed but not issued within `hard_s` is a hang: the waiting executor calls `on_hang` (the full dump, then
    a loud abort) and raises `LandingHang`.
  * No lock is shared between the executor, the loader threads and the watchdog thread, and none is held across a
    blocking or CUDA call: each hand-off is a ticket's own try-lock and threading.Events; the pass table and the
    counters are the executor thread's alone (the others read copies; a ticket is counted when forgotten).
  * After issue the loader judges its scan on the host. A load that failed verification fails after its forward ran
    over it, so its request restarts the same way (`outcome` is False: nothing of it is stored, handed off or
    committed). `wait_outcome` gives the judgment a moment.
  * A completion event goes back to the pool only once its ticket is forgotten (after the forward's wait on it was
    enqueued: a later record does not affect an enqueued wait).

The CPU tests stand in for the CUDA events (`event_factory`).
"""

import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

PENDING, ISSUED, LANDED, FAILED = 0, 1, 2, 3
NONE, LOADER, EXECUTOR, WATCHDOG = 0, 1, 2, 3
_STATES = ("pending", "issued", "landed", "failed")
_OWNERS = ("none", "loader", "executor", "watchdog")

#: Set to 1 for in-pass prefix loads (default off): under attention DP with bind-time prefetch
#: (TRTLLM_SCHED_BIND_PREFETCH) and page waits (TRTLLM_MOONCAKE_STORE_LOAD_WAIT_PAGES), a request bound to a rank that
#: would otherwise idle computes its first chunk in its bind pass, over its prefix load in flight; before its first
#: decoder layer the forward waits until the load is issued (PyExecutor._init_in_pass_loads).
IN_PASS_LOADS_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_LOADS"  # nosec B105
#: At most this many in-pass loads per pass on a rank (default 2).
IN_PASS_MAX_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_MAX"  # nosec B105
#: Set to 1 (default off) to keep new first chunks in their bind pass over their in-flight loads on a rank that has
#: other context work too -- not only on one that would otherwise idle. Meant for the unified KV pool, whose loads
#: issue within milliseconds of the pass's start (its host-side work is the bind answer and the copy plan; a Mooncake
#: get takes 77-122 ms, which a busy pass's forward would wait for at its first layer).
IN_PASS_WHEN_BUSY_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_WHEN_BUSY"  # nosec B105
#: Set to 1 (default off; needs IN_PASS_LOADS_ENV) for fetch-at-bind step 1: every load that
#: goes out parked gets a ticket at its batch start, in no pass (`open_load`); a later pass may compute its request
#: over it while it is still in flight (`attach`) instead of waiting for it to land -- the watchdog and the hard limit
#: count from the attach.
FETCH_AT_BIND_ENV = "TRTLLM_KV_CONNECTOR_FETCH_AT_BIND"
#: A load whose claim nobody took this many seconds after its pass opened is failed (default 2.0).
IN_PASS_WATCHDOG_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_WATCHDOG_S"  # nosec B105
#: A load claimed but not issued this many seconds after its pass opened is a hang: dump, then abort (default 60).
IN_PASS_HARD_ENV = "TRTLLM_KV_CONNECTOR_IN_PASS_HARD_S"  # nosec B105
#: How long `wait_issued` sleeps between looks at the clock (it wakes at once on an issue).
_WAIT_SLICE_S = 0.02


class LandingHang(RuntimeError):
    """A claimed load was not issued within the hard limit."""


class GateEvent:
    """A load's completion event, as the gate hands it out: it knows whether it has been recorded, so the execution
    stream is never made to wait on an event not recorded yet (that wait would wait for nothing)."""

    __slots__ = ("raw", "recorded")

    def __init__(self, raw):
        self.raw = raw
        self.recorded = False

    def record(self, stream) -> None:
        self.raw.record(stream)
        self.recorded = True


class LoadTicket:
    """One in-flight load of one pass."""

    __slots__ = (
        "pass_no",
        "reservation_id",
        "issued_at",
        "owner",
        "state",
        "why",
        "lost",
        "event",
        "_claim",
        "_issued",
        "_settled",
    )

    def __init__(self, pass_no: Optional[int], reservation_id: int, issued_at: Optional[float]):
        self.pass_no = (
            pass_no  # None: opened for a parked load and in no pass yet (`LandingGate.open_load`)
        )
        self.reservation_id = reservation_id
        self.issued_at = (
            issued_at  # when a pass took it (the watchdog and the hard limit count from here)
        )
        self.owner = NONE
        self.state = PENDING
        self.why = ""
        self.lost = False  # its loader came after the watchdog or the executor had failed it
        self.event: Optional[GateEvent] = None
        self._claim = threading.Lock()  # taken once and never released: the compare-and-swap
        self._issued = threading.Event()  # issued, or failed before issue
        self._settled = threading.Event()  # landed or failed: the outcome is final

    def try_claim(self, owner: int) -> bool:
        if not self._claim.acquire(blocking=False):
            return False
        self.owner = owner
        return True

    def fail(self, why: str) -> None:
        """The load ends without its bytes (before or after its issue): its request restarts."""
        if self.state == LANDED:
            raise RuntimeError(
                f"landing gate: reservation {self.reservation_id} failed after it landed"
            )
        self.why = self.why or why
        self.state = FAILED
        self._issued.set()
        self._settled.set()

    @property
    def done(self) -> bool:
        return self._settled.is_set()


class LandingGate:
    """Per-rank bookkeeping of the loads each pass computes over. See the module docstring for the rules."""

    def __init__(
        self,
        *,
        event_factory: Callable[[], object],
        cap_per_pass: int = 2,
        watchdog_s: float = 2.0,
        hard_s: float = 60.0,
        on_hang: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._new_event = event_factory
        self._cap = max(1, int(cap_per_pass))
        self._watchdog_s = float(watchdog_s)
        self._hard_s = float(hard_s)
        self._on_hang = on_hang
        self._clock = clock
        self._pool: List[
            GateEvent
        ] = []  # appended by the executor thread, popped by loaders (atomic list ops)
        self._next_pass = 1
        # The executor thread's alone; the watchdog thread and the hang dump read copies.
        self._passes: Dict[int, List[LoadTicket]] = {}
        self._closed: set = set()
        self._live: Dict[int, LoadTicket] = {}
        #: Executor thread only (a ticket is counted when forgotten).
        self.stats = {
            "passes": 0,
            "loads": 0,
            "issued": 0,
            "landed": 0,
            "failed_unclaimed": 0,
            "failed_loader": 0,
            "failed_after_issue": 0,
            "lost_claims": 0,
            "opened": 0,
            "attached": 0,
        }

    # ---- the executor thread ----

    def begin_pass(self) -> int:
        """Open the next pass (one per forward that computes over in-pass loads); returns its number."""
        number = self._next_pass
        self._next_pass += 1
        self._passes[number] = []
        self.stats["passes"] += 1
        return number

    def add_load(self, number: int, reservation_id: int) -> Optional[LoadTicket]:
        """Register an in-flight load pass `number` computes over; None when the pass is closed or full."""
        tickets = self._passes[number]
        if number in self._closed or len(tickets) >= self._cap:
            return None
        ticket = LoadTicket(number, reservation_id, self._clock())
        tickets.append(ticket)
        self._live[reservation_id] = ticket
        self.stats["loads"] += 1
        return ticket

    def open_load(self, reservation_id: int) -> LoadTicket:
        """Fetch-at-bind (FETCH_AT_BIND_ENV): a ticket for a load that goes out parked, in no pass. Its loader claims,
        issues and lands it as any other; nothing waits for it and no watchdog times it out until a pass takes it
        (`attach`). Executor thread."""
        ticket = LoadTicket(None, reservation_id, None)
        self._live[reservation_id] = ticket
        self.stats["opened"] += 1
        return ticket

    def attach(self, number: int, reservation_id: int) -> Optional[LoadTicket]:
        """Fetch-at-bind: pass `number` computes over the parked load `reservation_id` -- its ticket joins the pass
        (pending, issued or landed alike: the forward waits for its recorded event), and its watchdog and hard limit
        count from now. None when the pass is closed or full, the ticket is in a pass already, or its load failed (the
        request then goes the failed load's way). Executor thread."""
        ticket = self._live.get(reservation_id)
        tickets = self._passes.get(number)  # (a pass closed with no load is gone)
        if (
            ticket is None
            or tickets is None
            or ticket.pass_no is not None
            or ticket.state == FAILED
            or number in self._closed
            or len(tickets) >= self._cap
        ):
            return None
        ticket.pass_no = number
        ticket.issued_at = self._clock()
        tickets.append(ticket)
        self.stats["attached"] += 1
        return ticket

    def close_pass(self, number: int) -> None:
        """No more loads for pass `number` (a pass that got none is gone at once: nothing waits for it)."""
        if not self._passes.get(number):
            self._passes.pop(number, None)
            return
        self._closed.add(number)

    def has_loads(self, number: int) -> bool:
        return bool(self._passes.get(number))

    def wait_issued(self, number: int) -> Tuple[List[GateEvent], List[int]]:
        """Block until every load of pass `number` is issued or failed. Returns the recorded completion events of the
        issued ones, for the execution stream to wait on, and the reservations this call failed: a load nobody
        claimed within `watchdog_s` is failed here (this thread wins its claim; the caller reports it like the
        watchdog's). One claimed but not issued within `hard_s` calls `on_hang`, then raises `LandingHang`."""
        events: List[GateEvent] = []
        unclaimed: List[int] = []
        for ticket in list(self._passes.get(number, ())):
            while not ticket._issued.is_set():
                age = self._clock() - ticket.issued_at
                if age >= self._watchdog_s and ticket.owner == NONE and ticket.try_claim(EXECUTOR):
                    ticket.fail("unclaimed")
                    unclaimed.append(ticket.reservation_id)
                    break
                if age >= self._hard_s:
                    self._hang(ticket, age)
                ticket._issued.wait(_WAIT_SLICE_S)
            if ticket.state in (ISSUED, LANDED):
                event = ticket.event
                if event is None or not event.recorded:
                    raise RuntimeError(
                        f"landing gate: reservation {ticket.reservation_id} is issued without a recorded completion "
                        "event (the stream would wait for nothing)"
                    )
                events.append(event)
        return events, unclaimed

    def _hang(self, ticket: LoadTicket, age: float) -> None:
        text = (
            f"landing gate: in-pass load {ticket.reservation_id} of pass {ticket.pass_no} was claimed by the "
            f"{_OWNERS[ticket.owner]} but not issued {age:.1f} s after its pass opened (limit {self._hard_s:g} s)"
        )
        if self._on_hang is not None:
            self._on_hang(text)
        raise LandingHang(text)

    def outcome(self, ticket: LoadTicket) -> Optional[bool]:
        """None while the load is in flight or being judged; True once it landed (issued, its scan clean); False once
        it failed (not claimed in time, its loader failed, or its scan failed after the issue)."""
        if not ticket._settled.is_set():
            return None
        return ticket.state == LANDED

    def wait_outcome(self, ticket: LoadTicket, timeout_s: float) -> Optional[bool]:
        """`outcome`, giving the loader's judgment up to `timeout_s` (any thread)."""
        ticket._settled.wait(timeout_s)
        return self.outcome(ticket)

    def failed(self, reservation_id: int) -> bool:
        """Whether a live load failed (its request must restart)."""
        ticket = self._live.get(reservation_id)
        return ticket is not None and ticket.state == FAILED

    def forget(self, reservation_id: int) -> None:
        """The executor settled the load; its completion event may be recorded again from here on."""
        ticket = self._live.pop(reservation_id, None)
        if ticket is None:
            return
        self.stats["issued"] += ticket.event is not None
        self.stats["lost_claims"] += ticket.lost
        if ticket.state == LANDED:
            self.stats["landed"] += 1
        elif ticket.state == FAILED:
            key = {"unclaimed": "failed_unclaimed", "after issue": "failed_after_issue"}.get(
                ticket.why, "failed_loader"
            )
            self.stats[key] += 1
        if ticket.event is not None:
            self._pool.append(ticket.event)
        tickets = self._passes.get(ticket.pass_no)
        if tickets is not None:
            tickets[:] = [t for t in tickets if t is not ticket]
            if not tickets and ticket.pass_no in self._closed:
                del self._passes[ticket.pass_no]
                self._closed.discard(ticket.pass_no)

    # ---- loader threads ----

    def event(self) -> GateEvent:
        """A completion event for a load, to be recorded on its stream after its copies and scan are enqueued."""
        try:
            event = self._pool.pop()
        except IndexError:
            event = GateEvent(self._new_event())
        event.recorded = False
        return event

    def claim(self, ticket: LoadTicket) -> bool:
        """Before the load's first host-to-device copy: True if the loader owns the load now, False if the watchdog or
        the waiting executor already failed it (the loader then enqueues nothing)."""
        if ticket.try_claim(LOADER):
            return True
        ticket.lost = True
        return False

    def issued(self, ticket: LoadTicket, event: GateEvent) -> None:
        """The load's copies and scan are enqueued and its completion `event` is recorded after them: the forward
        may go (its stream waits on `event`)."""
        if ticket.owner != LOADER or ticket.state != PENDING:
            raise RuntimeError(
                f"landing gate: reservation {ticket.reservation_id} issued by a {_OWNERS[ticket.owner]} owner in state "
                f"{_STATES[ticket.state]}"
            )
        if not getattr(event, "recorded", False):
            raise RuntimeError(
                f"landing gate: reservation {ticket.reservation_id} issued with an event not recorded yet (the forward "
                "would wait for nothing)"
            )
        ticket.event = event
        ticket.state = ISSUED
        ticket._issued.set()

    def issued_after(self, ticket: LoadTicket, stream) -> GateEvent:
        """What a loader does once its copies and scan are enqueued on `stream`: record a completion event there and
        issue the load."""
        event = self.event()
        event.record(stream)
        self.issued(ticket, event)
        return event

    def landed(self, ticket: LoadTicket) -> None:
        """After the issue: the load's scan found its pages clean. Its outcome is final."""
        if ticket.state != ISSUED:
            raise RuntimeError(
                f"landing gate: reservation {ticket.reservation_id} landed in state {_STATES[ticket.state]}"
            )
        ticket.state = LANDED
        ticket._settled.set()

    def loader_failed(self, ticket: LoadTicket) -> None:
        """The load failed: before its issue (the caller has synchronized whatever it enqueued; the forward goes on
        without it) or after it (its forward ran over pages that failed verification). Its request restarts."""
        if ticket.done:
            return
        if ticket.state == ISSUED:
            ticket.fail("after issue")
            return
        if ticket.owner == NONE:
            ticket.try_claim(LOADER)  # lost to the watchdog or the executor: their failure stands
        ticket.fail("loader")

    # ---- the watchdog thread ----

    def scan(self) -> List[int]:
        """Fail the loads nobody claimed within `watchdog_s`; returns their reservations (their requests restart)."""
        released: List[int] = []
        now = self._clock()
        for ticket in list(self._live.values()):
            if ticket.pass_no is None:  # a parked load in no pass: nothing waits for it
                continue
            if (
                not ticket._issued.is_set()
                and ticket.owner == NONE
                and now - ticket.issued_at >= self._watchdog_s
                and ticket.try_claim(WATCHDOG)
            ):
                ticket.fail("unclaimed")
                released.append(ticket.reservation_id)
        return released

    # ---- the hang dump (hang_dump.py) ----

    def snapshot(self) -> str:
        """The live loads (host state, no lock, no CUDA call)."""
        now = self._clock()
        lines = [f"landing gate: next pass {self._next_pass}, {dict(self.stats)}"]
        for ticket in sorted(
            list(self._live.values()), key=lambda t: (t.pass_no or 0, t.reservation_id)
        ):
            taken = (
                "in no pass"
                if ticket.issued_at is None
                else f"taken {now - ticket.issued_at:.1f} s ago"
            )
            lines.append(
                f"  pass {ticket.pass_no} reservation {ticket.reservation_id}: {_STATES[ticket.state]}"
                f"{' (' + ticket.why + ')' if ticket.why else ''}, owner {_OWNERS[ticket.owner]}, {taken}, "
                f"completion event "
                f"{'recorded' if ticket.event is not None and ticket.event.recorded else 'none'}"
            )
        return "\n".join(lines)

    def query_device(self) -> str:
        """Whether each live load's completion event has completed (CUDA queries: may block in a stuck driver)."""
        return (
            "\n".join(
                f"landing gate reservation {ticket.reservation_id}: completion event done {ticket.event.raw.query()}"
                for ticket in list(self._live.values())
                if ticket.event is not None
            )
            or "landing gate: no recorded completion events"
        )


def make_gate(**kwargs) -> LandingGate:
    """A gate whose completion events are CUDA events."""
    import torch

    return LandingGate(event_factory=lambda: torch.cuda.Event(), **kwargs)
