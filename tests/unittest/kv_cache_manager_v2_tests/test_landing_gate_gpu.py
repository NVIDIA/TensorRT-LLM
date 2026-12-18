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
"""The landing gate on one GPU.

A pass's compute reads its prefix pages only after their own copies, and a loader's CUDA work can never queue behind the
forward it is to let go.

Real streams and events: each load's host-to-device copy is held late by a HostGate (a device-side spin on a
host-mapped flag the test releases); the pass's forward runs on a thread of its own -- its host waits in the gate
until the pass's loads are issued, then its stream waits on their recorded completion events -- and reads its pages
into outputs that are compared byte for byte with what the loads brought. Both paths of the forward: eager (the wait
right before the read) and captured (the read is a CUDA graph captured beforehand, replayed after the wait). Each
ordering case runs with the gate as written, where the bytes match, and with the guard it is about taken out, where
the compute reads a page before its copy and the bytes differ -- so the test can see the bug.

The cases: a pass with two loads that issue apart; a loader that reports its load before recording its event; a load
the watchdog failed whose loader comes back late. Where the forward waits (the KV connector manager's own hooks): a
load whose sliding-window pages land last, after its full-attention blocks -- layer 0, a sliding-window layer, still
reads its window pages, and moving the wait to the first full-attention layer (layer 1) makes it read them early.
And the hazard that hung a run: a loader that makes a device-synchronizing call between its claim and its issue
(a module load, an allocator release, cudaFree) -- it completes with the gate, and deadlocks with the first version's
GPU-side counter wait (run in a subprocess with a deadline).
"""

import importlib
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tensorrt_llm._torch.pyexecutor.connectors import landing_gate as LG  # noqa: E402
from tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector import (
    KvCacheConnectorManager,  # noqa: E402
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

PAGE = 1 << 20
#: How long a case lets the compute run while copies are still held (a gate as written keeps it waiting).
SETTLE_S = 0.5
#: HostGate's bail-out budget (~1 ms per iteration): far longer than any hold here, short enough that a mistake ends
#: in a failed compare rather than a hung job.
MAX_ITERS = 20_000
TIMEOUT = 30.0


@pytest.fixture
def no_stream_memory_ops(monkeypatch):
    """The in-pass path must never issue a stream memory operation.

    Each one fails the test if called (test_stream_memory_wait_hazard.py: on this platform such a wait with kernels
    behind it stalls every other stream).
    """
    calls = []

    def forbidden(name):
        def call(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} called on the in-pass path")

        return call

    for module_name in ("cuda.bindings.driver", "cuda.cuda"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in (
            "cuStreamWaitValue32",
            "cuStreamWaitValue64",
            "cuStreamWriteValue32",
            "cuStreamWriteValue64",
            "cuStreamBatchMemOp",
        ):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, forbidden(name))
    yield calls
    assert not calls, f"stream memory operations on the in-pass path: {calls}"


# ---- the guards, each taken out ----


class FirstLoadGate(LG.LandingGate):
    """Lets the forward go once the first load of its pass is issued."""

    def wait_issued(self, number):
        first = self._passes[number][0]
        assert first._issued.wait(TIMEOUT)
        return [first.event], []


class UncheckedEventGate(LG.LandingGate):
    """Takes an issue whose event is not recorded yet."""

    def issued(self, ticket, event):
        ticket.event = event
        ticket.state = LG.ISSUED
        ticket._issued.set()

    def wait_issued(self, number):
        events = []
        for ticket in self._passes[number]:
            assert ticket._issued.wait(TIMEOUT)
            events.append(ticket.event)
        return events, []


class NoClaimGate(LG.LandingGate):
    """Lets a loader whose load was already failed go on and copy."""

    def claim(self, ticket):
        ticket.owner = LG.LOADER
        return True


class Bench:
    live: list = []

    def __init__(self, gate_cls, captured, pages, graphs=(), **gate_kwargs):
        from cuda_test_utils import init_cuda_once
        from kernels import HostGate

        init_cuda_once()
        Bench.live.append(self)
        self._holds = [HostGate() for _ in range(3)]
        warm = torch.cuda.Stream()
        self._holds[0].block_stream(warm.cuda_stream, 1)
        warm.synchronize()
        self._streams = [torch.cuda.Stream() for _ in range(4)]
        self.captured = captured
        self.now = 0.0
        self.pages = torch.zeros(pages, PAGE, dtype=torch.uint8, device="cuda")
        self.outs = {}
        self.graphs = {}
        self.hosts = []
        self.exec = torch.cuda.Stream()
        self.gate = gate_cls(
            event_factory=lambda: torch.cuda.Event(), clock=lambda: self.now, **gate_kwargs
        )
        for page, label in graphs:  # captured before any stream is held, at fixed addresses
            out = torch.zeros(PAGE, dtype=torch.uint8, device="cuda")
            self.outs[label] = out
            if captured:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out.copy_(self.pages[page])
                self.graphs[label] = graph
        torch.cuda.synchronize()

    def data(self, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randint(0, 256, (PAGE,), dtype=torch.uint8, generator=generator).pin_memory()

    def hold(self, stream):
        """Hold `stream` until the returned gate is released (gates made up front: see __init__)."""
        gate = self._holds.pop()
        self.hosts.append(gate)
        gate.block_stream(stream.cuda_stream, MAX_ITERS)
        return gate

    def copy(self, page, data, hold=True, stream=None):
        """A loader stream copying `data` into `page`, held (when `hold`) until the returned gate is released."""
        stream = stream or self._streams.pop()
        gate = self.hold(stream) if hold else None
        with torch.cuda.stream(stream):
            self.pages[page].copy_(data, non_blocking=True)
        return stream, gate

    def forward(self, number, reads):
        """The pass's forward on a thread of its own.

        The gate's wait, then the reads of `reads` ((page, label)) on the execution stream. Returns (thread, box):
        box["done"] is the event after the reads.
        """
        box = {}

        def run():
            torch.cuda.set_device(0)
            try:
                if self.gate.has_loads(number):
                    events, _ = self.gate.wait_issued(number)
                    for event in events:
                        self.exec.wait_event(event.raw)
                with torch.cuda.stream(self.exec):
                    for page, label in reads:
                        if self.captured:
                            self.graphs[label].replay()
                        else:
                            self.outs[label].copy_(self.pages[page])
                done = torch.cuda.Event()
                done.record(self.exec)
                box["done"] = done
            except Exception as exc:  # noqa: BLE001 - reported by the case
                box["error"] = exc

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, box

    def settle(self, thread, box):
        deadline = time.monotonic() + SETTLE_S
        while time.monotonic() < deadline and not (
            box.get("done") is not None and box["done"].query()
        ):
            time.sleep(0.005)

    def finish(self):
        for gate in self.hosts:
            gate.release()
        torch.cuda.synchronize()
        for gate in self.hosts + self._holds:
            gate.close()

    def equal(self, label, data):
        return torch.equal(self.outs[label].cpu(), data)


# ---- the ordering cases (each returns whether every read got its load's bytes) ----


def two_loads_issue_apart(gate_cls, captured):
    b = Bench(gate_cls, captured, 2, graphs=[(0, "p0"), (1, "p1")])
    d0, d1 = b.data(1), b.data(2)
    n = b.gate.begin_pass()
    t0 = b.gate.add_load(n, 11)
    t1 = b.gate.add_load(n, 12)
    b.gate.close_pass(n)
    assert b.gate.claim(t0) and b.gate.claim(t1)
    s0, g0 = b.copy(0, d0)
    b.gate.issued_after(t0, s0)
    thread, box = b.forward(n, [(0, "p0"), (1, "p1")])
    time.sleep(0.05)
    s1, g1 = b.copy(1, d1)  # the second load issues after the forward started waiting
    b.gate.issued_after(t1, s1)
    g0.release()
    b.settle(thread, box)  # the second copy is still held
    g1.release()
    thread.join(TIMEOUT)
    b.finish()
    return "error" not in box and b.equal("p0", d0) and b.equal("p1", d1)


def issue_before_record(gate_cls, captured):
    b = Bench(gate_cls, captured, 1, graphs=[(0, "p0")])
    d0 = b.data(3)
    n = b.gate.begin_pass()
    t0 = b.gate.add_load(n, 21)
    b.gate.close_pass(n)
    assert b.gate.claim(t0)
    s0, g0 = b.copy(0, d0)
    event = b.gate.event()
    refused = False
    try:
        b.gate.issued(t0, event)  # before the record
    except RuntimeError:
        refused = True
    thread, box = b.forward(n, [(0, "p0")])
    if refused:
        event.record(s0)
        b.gate.issued(t0, event)
    b.settle(thread, box)
    g0.release()
    if not refused:
        event.record(s0)
    thread.join(TIMEOUT)
    b.finish()
    return refused and "error" not in box and b.equal("p0", d0)


def late_loader_after_watchdog(gate_cls, captured):
    """The watchdog failed the load.

    Its forward reads the page as it was; the loader that comes back late must not write it (the page may belong to
    another request by then).
    """
    b = Bench(gate_cls, captured, 1, graphs=[(0, "p0")], watchdog_s=2.0)
    stale = b.pages[0].cpu().clone()
    n = b.gate.begin_pass()
    t0 = b.gate.add_load(n, 31)
    b.gate.close_pass(n)
    b.now = 2.5
    assert b.gate.scan() == [31]
    thread, box = b.forward(n, [(0, "p0")])
    thread.join(TIMEOUT)
    if b.gate.claim(t0):
        b.copy(0, b.data(4), hold=False)
    b.finish()
    return (
        "error" not in box and torch.equal(b.pages[0].cpu(), stale) and b.gate.outcome(t0) is False
    )


CASES = [
    (two_loads_issue_apart, FirstLoadGate),
    (issue_before_record, UncheckedEventGate),
    (late_loader_after_watchdog, NoClaimGate),
]


# ---- where the forward waits (the connector manager's hooks, as written and with the wait moved) ----

#: Muse Spark: layer 0 is sliding-window (it reads the loaded window pages), layer 1 the first full-attention layer.
FIRST_FULL_ATTENTION = 1


class Hooks:
    """The KV connector manager's in-pass wait, its own code.

    The decoder layers' pre-hook and the graph-replay announcement, over the pass `number` the batch start opened.
    """

    layer_pre_hook = KvCacheConnectorManager.layer_pre_hook
    before_graph_replay = KvCacheConnectorManager.before_graph_replay
    _wait_for_landing = KvCacheConnectorManager._wait_for_landing

    def __init__(self, gate, number):
        self.worker = SimpleNamespace(
            wait_for_layer_load=lambda layer_idx, stream: None,
            report_landing_failures=lambda reservations, why: None,
        )
        self._landing_gate = gate
        self._landing_open = number
        self._landing_waited = False
        self._landing_waits = {}
        self._landing_stats = defaultdict(int)

    def at_segment(self, layer):
        """Between the captured segments of a breakable graph (eager breaks): nothing to do as written."""


class WaitAtFirstFullAttention(Hooks):
    """The guard taken out: the wait moved to the first full-attention layer."""

    def layer_pre_hook(self, module, *args):
        if module.layer_idx == FIRST_FULL_ATTENTION:
            self._wait_for_landing("eager")

    def before_graph_replay(self):
        pass

    def at_segment(self, layer):
        if layer == FIRST_FULL_ATTENTION:
            self._wait_for_landing("captured")


def window_pages_land_last(hooks_cls, captured):
    """One load writes a full-attention block (read by layer 1) and then, held, a window page (read by layer 0)."""
    b = Bench(LG.LandingGate, captured, 2, graphs=[(0, "window"), (1, "full")])
    window, full = b.data(9), b.data(10)
    n1 = b.gate.begin_pass()
    t1 = b.gate.add_load(n1, 91)
    b.gate.close_pass(n1)
    hooks = hooks_cls(b.gate, n1)
    layers = [(0, "window"), (1, "full")]  # layer index == the page it reads
    box = {}

    def forward():
        torch.cuda.set_device(0)
        try:
            with torch.cuda.stream(b.exec):
                if captured:
                    hooks.before_graph_replay()
                    for layer, (_, label) in enumerate(layers):
                        hooks.at_segment(layer)
                        b.graphs[label].replay()
                else:
                    for layer, (page, label) in enumerate(layers):
                        hooks.layer_pre_hook(SimpleNamespace(layer_idx=layer))
                        b.outs[label].copy_(b.pages[page])
                done = torch.cuda.Event()
                done.record(b.exec)
                box["done"] = done
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=forward, daemon=True)
    thread.start()
    time.sleep(
        0.05
    )  # the forward is in its wait, or (wait moved) has enqueued layer 0's read already
    assert b.gate.claim(t1)
    stream = b._streams.pop()
    with torch.cuda.stream(stream):
        b.pages[1].copy_(full, non_blocking=True)  # the full-attention block lands first
    held = b.hold(stream)
    with torch.cuda.stream(stream):
        b.pages[0].copy_(window, non_blocking=True)  # the window page last
    b.gate.issued_after(t1, stream)
    b.settle(thread, box)
    held.release()
    thread.join(TIMEOUT)
    b.finish()
    return "error" not in box and b.equal("window", window) and b.equal("full", full)


def run(case, gate_cls, captured):
    """Run a case; whatever happens, release every hold it placed (a held stream would hang what follows)."""
    Bench.live = []
    try:
        return case(gate_cls, captured)
    finally:
        for bench in Bench.live:
            for gate in bench.hosts + bench._holds:
                if gate._host_ptr:  # not closed by the case's finish() yet
                    gate.release()
        torch.cuda.synchronize()


@pytest.mark.timeout(300)
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
def test_window_pages_landing_last_are_read_after_the_wait(captured, no_stream_memory_ops):
    assert run(window_pages_land_last, Hooks, captured), (
        "with the wait at the first decoder layer layer 0 read stale bytes"
    )
    assert not run(window_pages_land_last, WaitAtFirstFullAttention, captured), (
        "with the wait moved to the first full-attention layer layer 0 still read its window pages"
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("captured", [False, True], ids=["eager", "captured"])
@pytest.mark.parametrize("case, broken", CASES, ids=[c.__name__ for c, _ in CASES])
def test_the_compute_reads_its_load_and_the_test_sees_the_missing_guard(
    case, broken, captured, no_stream_memory_ops
):
    assert run(case, LG.LandingGate, captured), (
        "with the gate as written the pass read bytes that were not its load's"
    )
    assert not run(case, broken, captured), (
        f"with {broken.__name__} the pass still read its load's bytes"
    )


# ---- the hazard: a device-synchronizing call of the loader between its claim and its issue ----

_SCENARIO = r"""
import importlib.util, sys, threading
import torch
design, gate_path = sys.argv[1], sys.argv[2]
torch.cuda.set_device(0)
exec_s, load_s, release_s = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
src = torch.full((1 << 20,), 7, dtype=torch.uint8).pin_memory()
page = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
out = torch.zeros_like(page)
torch.cuda.synchronize()
if design == "counter":  # the first version: the forward waits on the GPU for a counter the loader releases later
    try:
        from cuda.bindings import driver as drv
    except ImportError:
        from cuda import cuda as drv
    counter = torch.zeros(1, dtype=torch.int32, device="cuda")
    drv.cuStreamWaitValue32(drv.CUstream(exec_s.cuda_stream), drv.CUdeviceptr(counter.data_ptr()), 1,
                            drv.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
    with torch.cuda.stream(exec_s):
        out.copy_(page)
    with torch.cuda.stream(load_s):  # the loader, after its claim
        page.copy_(src, non_blocking=True)
    torch.cuda.synchronize()  # a device-synchronizing call before its release
    done = torch.cuda.Event()
    done.record(load_s)
    release_s.wait_event(done)
    drv.cuStreamWriteValue32(drv.CUstream(release_s.cuda_stream), drv.CUdeviceptr(counter.data_ptr()), 1,
                             drv.CUstreamWriteValue_flags.CU_STREAM_WRITE_VALUE_DEFAULT)
else:  # the gate: the host waits for the issue, the stream for the recorded event
    spec = importlib.util.spec_from_file_location("landing_gate", gate_path)
    LG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LG)
    gate = LG.make_gate()
    number = gate.begin_pass()
    ticket = gate.add_load(number, 1)
    gate.close_pass(number)

    def forward():
        torch.cuda.set_device(0)
        events, _ = gate.wait_issued(number)
        for event in events:
            exec_s.wait_event(event.raw)
        with torch.cuda.stream(exec_s):
            out.copy_(page)

    thread = threading.Thread(target=forward)
    thread.start()
    assert gate.claim(ticket)
    with torch.cuda.stream(load_s):
        page.copy_(src, non_blocking=True)
    torch.cuda.synchronize()  # the same call between the claim and the issue
    gate.issued_after(ticket, load_s)
    gate.landed(ticket)
    thread.join()
exec_s.synchronize()
assert torch.equal(out.cpu(), src)
print("DONE", flush=True)
"""


def _scenario(design, timeout_s):
    gate_path = os.path.abspath(LG.__file__)
    try:
        out = subprocess.run(
            [sys.executable, "-c", _SCENARIO, design, gate_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return "deadlock"
    return (
        "done" if out.returncode == 0 and "DONE" in out.stdout else f"failed: {out.stderr[-2000:]}"
    )


@pytest.mark.timeout(300)
def test_a_device_synchronizing_call_of_the_loader_cannot_deadlock_the_forward():
    assert _scenario("gate", 120) == "done"
    assert _scenario("counter", 60) == "deadlock", (
        "the counter design no longer shows the hazard this test guards"
    )
