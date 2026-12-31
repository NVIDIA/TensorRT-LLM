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
"""Device-placed media of a session: the caller's queued reads against slot reuse."""

import gc
import multiprocessing
import threading
from types import SimpleNamespace

import pytest
import torch
from test_session_executor import CountingPipeline, Harness, _make_executor, _wait_until

from tensorrt_llm._torch.shared_tensor.shared_tensor import _LocalTensorStore
from tensorrt_llm._torch.visual_gen import slot_pool as slot_pool_module
from tensorrt_llm._torch.visual_gen import streaming_executor as executor_module
from tensorrt_llm._torch.visual_gen.executor import DiffusionRequest
from tensorrt_llm._torch.visual_gen.pipeline import (
    AdvanceResult,
    SessionCapabilities,
    SessionStreamSpec,
)
from tensorrt_llm._torch.visual_gen.session_protocol import (
    SessionClosed,
    SessionOpened,
    SessionResultMessage,
)
from tensorrt_llm._torch.visual_gen.slot_pool import (
    SlotPool,
    make_view,
    map_slots,
    open_return_events,
)
from tensorrt_llm.visual_gen.session import VisualGenSession

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="device media needs CUDA")

SHAPE = (1, 4, 256, 256, 3)
RESULTS = 6
# The caller's own work queued ahead of each read of a slot, in device clock ticks.
PENDING_TICKS = 300_000_000


def _device_caps():
    return SessionCapabilities(
        inputs=(),
        streams=(
            SessionStreamSpec(
                name="video", kind="video", dtype=torch.uint8, max_shape=SHAPE, placement="device"
            ),
        ),
        initial_result=False,
        length=RESULTS,
        lockstep=False,
    )


class DeviceMediaPipeline(CountingPipeline):
    """Autonomous: each advance fills a device-placed slot with its index on the
    worker thread's stream and returns the event recorded behind that write."""

    def __init__(self):
        super().__init__(queued=False, initial=False, length=RESULTS)

    def session_capabilities(self, req):
        return _device_caps()

    def advance(self, state, inputs, slot):
        index = state.count
        state.count += 1
        view = slot["video"].view(SHAPE, torch.uint8)
        view.fill_(index)
        event = torch.cuda.Event()
        event.record()
        return AdvanceResult(written={"video": view}, event=event, done=state.count >= RESULTS)


def _warm_up(*streams):
    """Run once, on each stream, what the tests time against pending device
    work, so no first-use setup on the host outlasts that work."""
    sample = torch.zeros(SHAPE, dtype=torch.uint8, device="cuda")
    for stream in streams or (torch.cuda.current_stream(),):
        with torch.cuda.stream(stream):
            bool((sample.clone() == 0).all())
            torch.cuda._sleep(1000)
            torch.cuda.Event().record()
    if len(streams) > 1:
        streams[0].wait_stream(streams[1])
    torch.cuda.synchronize()


def _read_view(result, _other):
    return result.video == result.advance_index


def _read_copy(result, _other):
    return result.copy().video == result.advance_index


def _read_copy_on_another_stream(result, other):
    with torch.cuda.stream(other):
        torch.cuda._sleep(PENDING_TICKS)
        return result.copy().video == result.advance_index


class RaisesWithWorkQueued(CountingPipeline):
    """Its advance queues device work on a stream of its own, then raises."""

    def __init__(self):
        super().__init__(queued=False, initial=False, length=RESULTS)
        self.side = torch.cuda.Stream()
        self.pending_at_close = None

    def session_capabilities(self, req):
        return _device_caps()

    def advance(self, state, inputs, slot):
        with torch.cuda.stream(self.side):
            torch.cuda._sleep(PENDING_TICKS)
        raise RuntimeError("raised with work still queued")

    def close_session(self, state):
        self.pending_at_close = not self.side.query()
        super().close_session(state)


def test_advance_that_raises_with_work_queued_is_waited_for_before_teardown():
    """The slot and the session state may still be written by what the failed
    advance queued: the pipeline's close runs only after that work is done."""
    pipe = RaisesWithWorkQueued()
    _warm_up(pipe.side)
    with Harness(pipe, SimpleNamespace(delivery_slots=1, idle_timeout=None)) as h:
        with h.open() as session, session.results() as results:
            terminal = next(results)
            assert terminal.done and "work still queued" in terminal.error
        _wait_until(lambda: pipe.closed == 1, what="the close")
    assert pipe.pending_at_close is False


@pytest.mark.parametrize("read", [_read_view, _read_copy, _read_copy_on_another_stream])
def test_queued_reads_of_a_slot_run_before_the_worker_writes_it_again(read):
    """The caller reads each result on its own stream, behind work of its own, and
    asks for the next one without waiting. With one slot the worker's next advance
    writes the slot the caller's reads are still queued on; every read must see the
    result it was issued for. ``pending`` proves the reads had not run when the
    slot went back."""
    caller, other = torch.cuda.Stream(), torch.cuda.Stream()
    _warm_up(caller, other)
    intact, pending = [], []
    config = SimpleNamespace(delivery_slots=1, idle_timeout=None)
    with Harness(DeviceMediaPipeline(), config) as h, torch.cuda.stream(caller):
        with h.open() as session, session.results() as results:
            while True:
                result = next(results)
                if result.done:
                    assert result.error is None, result.error
                    break
                torch.cuda._sleep(PENDING_TICKS)
                intact.append(read(result, other).all())
                marker = torch.cuda.Event()
                marker.record()
                pending.append(not marker.query())
        torch.cuda.synchronize()
    assert pending == [True] * RESULTS, "the reads were not pending when the slot went back"
    assert [bool(flag) for flag in intact] == [True] * RESULTS


def _pool_owner(conn):
    """The worker's side in a process of its own: a one-slot pool, rewritten with
    each value the test sends, through the pool's own acquire."""
    pool = SlotPool(_device_caps(), 1, torch.device("cuda:0"))
    conn.send((pool.export_handles(), pool.export_return_events()))
    for value in iter(conn.recv, None):
        slot_id, slot = pool.acquire()
        slot["video"].view(SHAPE, torch.uint8).fill_(value)
        torch.cuda.synchronize()
        pool.release(slot_id)
        conn.send(value)


def test_pool_in_another_process_waits_for_the_reads_recorded_on_its_slot():
    """The event handles a pool exports order a write in the pool's process behind
    reads queued in the process that mapped the slot."""
    ctx = multiprocessing.get_context("spawn")
    conn, child_conn = ctx.Pipe()
    owner = ctx.Process(target=_pool_owner, args=(child_conn,), daemon=True)
    owner.start()
    try:
        assert conn.poll(600), "the pool's process did not come up"
        handles, event_handles = conn.recv()
        slots = map_slots(handles)
        event = open_return_events(event_handles, slots)[0]
        view = make_view(slots[0]["video"], SHAPE, torch.uint8)
        _warm_up()
        intact, pending = [], []
        for value in (1, 2, 3, 0):
            conn.send(value)
            assert conn.poll(60), "the pool's process did not write the slot"
            conn.recv()
            if value == 0:
                break  # the write behind the last read
            torch.cuda._sleep(PENDING_TICKS)
            intact.append((view == value).all())
            event.record(torch.cuda.current_stream())
            pending.append(not event.query())
        torch.cuda.synchronize()
        assert pending == [True] * 3, "the reads were not pending when the slot went back"
        assert [bool(flag) for flag in intact] == [True] * 3
        del view, slots, event
        conn.send(None)
        owner.join(timeout=60)
        assert owner.exitcode == 0
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join()


def _pool_owner_waiting(conn):
    """The worker's side in a process of its own: exports a one-slot pool, then
    waits for the readers on request and says whether the return event was still
    pending before and is complete after."""
    pool = SlotPool(_device_caps(), 1, torch.device("cuda:0"))
    conn.send((pool.export_handles(), pool.export_return_events()))
    conn.recv()
    event = pool._return_events[0]
    pending_before = not event.query()
    pool.wait_for_readers()
    conn.send((pending_before, event.query()))
    conn.recv()


def test_pool_in_another_process_blocks_the_host_until_the_reads_recorded_on_its_slot_ran():
    """The host of the pool's process is held until the reads the client queued
    on a slot have finished: the client unmaps the slots once the worker says
    the session is over."""
    ctx = multiprocessing.get_context("spawn")
    conn, child_conn = ctx.Pipe()
    owner = ctx.Process(target=_pool_owner_waiting, args=(child_conn,), daemon=True)
    owner.start()
    try:
        assert conn.poll(600), "the pool's process did not come up"
        handles, event_handles = conn.recv()
        slots = map_slots(handles)
        event = open_return_events(event_handles, slots)[0]
        _warm_up()
        torch.cuda._sleep(PENDING_TICKS)
        event.record(torch.cuda.current_stream())
        conn.send("wait")
        assert conn.poll(60), "the pool's process did not come back from waiting"
        pending_before, complete_after = conn.recv()
        assert pending_before, "the reads were not pending when the worker began to wait"
        assert complete_after, "the worker's wait returned with the reads still queued"
        del slots, event
        conn.send(None)
        owner.join(timeout=60)
        assert owner.exitcode == 0
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join()


def test_session_that_ends_unreturned_waits_for_a_copy_before_it_unmaps_its_slots():
    """The worker closes an idle session whose caller still holds a result and
    has a copy of it queued behind other work on another stream. No slot was
    returned, so no return event carries that copy: the client's end of the
    session must wait for the copy itself."""
    caller = torch.cuda.Stream()
    _warm_up(caller)
    config = SimpleNamespace(delivery_slots=1, idle_timeout=0.05)
    with Harness(DeviceMediaPipeline(), config) as h:
        session = h.open()
        result = next(session.results())
        with torch.cuda.stream(caller):
            torch.cuda._sleep(4 * PENDING_TICKS)
            result.copy()
        assert not caller.query(), "the copy was not pending when the worker closed the session"
        _wait_until(
            lambda: session._channel._closed is not None and session._channel._closed.done(),
            what="the worker to close the idle session",
        )
        assert caller.query(), "the session unmapped its slots under a queued copy"


def test_slot_pool_whose_events_fail_releases_what_it_exported(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("no event")

    monkeypatch.setattr(torch.cuda, "Event", refuse)
    before = set(_LocalTensorStore._store)
    with pytest.raises(RuntimeError, match="no event"):
        SlotPool(_device_caps(), 2, torch.device("cuda:0"), local=True)
    assert set(_LocalTensorStore._store) == before


class EndsAtOpen(CountingPipeline):
    """Device-placed and declared with no advance: the session is over at open."""

    def __init__(self):
        super().__init__(queued=False, initial=False, length=0)

    def session_capabilities(self, req):
        return _device_caps().model_copy(update={"length": 0})


def test_session_over_before_the_client_saw_it_open_still_opens_and_ends():
    """The worker has ended the session and dropped its pool before the client
    reads any of its replies; the open still succeeds and yields the terminal."""
    with Harness(EndsAtOpen(), SimpleNamespace(delivery_slots=1, idle_timeout=None)) as h:
        served = threading.Event()
        serve = h.executor.session_worker.serve

        def serve_then_signal(req):
            try:
                return serve(req)
            finally:
                served.set()

        h.executor.session_worker.serve = serve_then_signal
        h.hold(SessionOpened, SessionResultMessage, SessionClosed)
        request = DiffusionRequest(request_id=1, prompt=["p"], params=SimpleNamespace())
        channel = h.client.open_session(request)
        assert served.wait(60), "the worker did not finish the session"
        gc.collect()
        h.release()
        channel.wait_open(timeout=10)
        session = VisualGenSession(h.client, channel)
        terminal = next(session.results())
        assert terminal.done and terminal.error is None
        session.close()
    assert slot_pool_module._local_return_events == {}


def test_worker_keeps_one_set_of_return_events_for_all_its_sessions():
    """The events outlive each session's pool, so a client that records one
    after its session ended records an event that still exists."""
    worker = _make_executor(DeviceMediaPipeline(), in_client_process=False).session_worker
    device = torch.device("cuda:0")
    caps = _device_caps()
    first = SlotPool(caps, 1, device, return_events=worker._session_return_events(caps, 1, device))
    second = SlotPool(caps, 2, device, return_events=worker._session_return_events(caps, 2, device))
    try:
        assert len(worker._return_events) == 2
        assert first._return_events[0] is worker._return_events[0]
        assert second._return_events == worker._return_events
        host_caps = CountingPipeline().session_capabilities(None)
        assert worker._session_return_events(host_caps, 2, device) is None
    finally:
        first.release_handles()
        second.release_handles()


def test_slots_that_fail_to_map_leave_no_return_events_registered(monkeypatch):
    pipe = DeviceMediaPipeline()
    real = executor_module.map_slots

    def map_then_fail(handles):
        real(handles)
        raise OSError("no map")

    with Harness(pipe, SimpleNamespace(delivery_slots=1, idle_timeout=None)) as h:
        monkeypatch.setattr(executor_module, "map_slots", map_then_fail)
        with pytest.raises(RuntimeError, match="cannot map the delivery slots"):
            h.open()
        _wait_until(lambda: pipe.closed == 1, what="the worker to close the unusable session")
    assert slot_pool_module._local_return_events == {}


def test_failed_host_registration_leaves_no_error_for_the_next_kernel():
    """The runtime refuses to register a range twice. The refusal must not be
    raised by whatever kernel is launched next."""
    from tensorrt_llm._torch.visual_gen.slot_pool import _page_lock, _page_unlock

    torch.zeros(1, device="cuda")
    storage = torch.empty(1 << 20, dtype=torch.uint8).share_memory_()
    assert _page_lock(storage)
    try:
        assert not _page_lock(storage)
        assert int((torch.ones(4, device="cuda") + 1).sum()) == 8
    finally:
        _page_unlock(storage)
