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
"""The generation side's copy path under CUDA faults (in a smoke run the copy thread ran on device 0, so on ranks 1-3
its first event was a context on rank 0's full GPU -- cudaErrorMemoryAllocation --, every driver copy after it
returned 709, each failure planned again at once, and rank 3's executor died of a sticky 719 twelve seconds later),
on CPU, with the real CudaEvents over a fake runtime and the real directory (gen_fakes.GenWorld):
- the copy thread makes the engine's device current before its first CUDA call; failing that, it issues nothing;
- an event that cannot be made, a driver copy that returns 709 and a wait that fails each break the copy path at
  once: no batch is issued again (no retry storm), every request this rank pre-copies is given up (`lost`) and its
  pages freed, none is pooled after that, the executor's hooks keep going, and nothing of it is left half done --
  counted, on the stats line;
- `drained` only after a confirmed drain (I11): a failed batch whose stream cannot be synchronized is reported
  failed only, the directory keeps its grains quarantined, and no later report of this rank says drained;
- failures that are not fatal are planned again after a back-off, and ISSUE_FAIL_MAX of them in a row break the
  path; one failure followed by a batch that runs does not."""

__extra_import_path__ = ["."]

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

xxhash = pytest.importorskip("xxhash")
from dataplane_fakes import FakeCudart  # noqa: E402
from gen_fakes import GenWorld, gs, kr  # noqa: E402

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def world():
    worlds = []

    def make(**kw):
        w = GenWorld(**kw)
        worlds.append(w)
        return w

    yield make
    for w in worlds:
        w.close()


class FaultyCudart(FakeCudart):
    """FakeCudart whose cudaEventCreateWithFlags answers cudaErrorMemoryAllocation from its `fail_create`-th call on
    (the first event of a copy thread on another rank's GPU), and whose cudaEventQuery /
    cudaEventSynchronize answer 719 (a sticky launch failure) once `fail_wait` is set."""

    class cudaError_t(FakeCudart.cudaError_t):
        cudaErrorMemoryAllocation = 2
        cudaErrorLaunchFailure = 719

    def __init__(self, stream, fail_create: int = 0, fail_wait: bool = False):
        super().__init__(stream)
        self.fail_create = int(fail_create)
        self.fail_wait = bool(fail_wait)

    def cudaEventCreateWithFlags(self, flags):
        if self.fail_create and self.calls.get("create", 0) + 1 >= self.fail_create:
            self._call("create")
            return self.cudaError_t.cudaErrorMemoryAllocation, None
        return super().cudaEventCreateWithFlags(flags)

    def cudaEventQuery(self, event):
        if self.fail_wait:
            self._call("query")
            return (self.cudaError_t.cudaErrorLaunchFailure,)
        return super().cudaEventQuery(event)

    def cudaEventSynchronize(self, event):
        if self.fail_wait:
            self._call("synchronize")
            return (self.cudaError_t.cudaErrorLaunchFailure,)
        return super().cudaEventSynchronize(event)


class FailingEngine:
    """A rank's copy stream whose copy raises `make_error()` on the calls in `fail` (all of them from `fail_from` on):
    DriverBatchCopy's CudaDriverError, or any other error."""

    def __init__(self, stream, *, fail=(), fail_from: int = 0, make_error=None):
        self.stream = stream
        self.fail, self.fail_from = set(fail), int(fail_from)
        self.make_error = make_error or (lambda: gs.CudaDriverError(709, "cuMemcpyBatchAsync_v2"))
        self.calls = 0

    def copy(self, dsts, srcs, sizes, stream):
        self.calls += 1
        if self.calls in self.fail or (self.fail_from and self.calls >= self.fail_from):
            raise self.make_error()
        return self.stream.copy(dsts, srcs, sizes, stream)


def events_over(runtimes, **faults):
    """events_for of GenWorld: the real CudaEvents over a FaultyCudart of each rank's stream (kept in `runtimes`)."""

    def make(stream):
        rt = FaultyCudart(stream, **faults)
        runtimes.append(rt)
        return kr.CudaEvents(runtime=rt)

    return make


def broken_world(world, **kw):
    """A world whose rank 0 has a short decode of 8 blocks (its pre-copy due at once), stepped to its first batch's
    failure."""
    w = world(pages_per_step=4, lead_s=0.0, **kw)
    req = w.request(31, blocks=8, max_new=2)
    w.receive(req)
    w.until(lambda: w.pool.counts.get("issue_failed"), steps=10)
    return w, req


def wait_for(cond, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not cond():
        assert time.monotonic() < deadline, "not reached in time"
        time.sleep(0.001)


def assert_path_broken_and_the_rank_keeps_serving(w, req):
    """Broken once; nothing issued again over many steps; the held request goes at its end (lost, its pages freed at
    once); a later one is not pooled and is freed at its end too; the executor-thread hooks never raise."""
    c = w.pool.counts
    failed = c["issue_failed"]
    assert c["copy_path_broken"] == 1 and failed >= 1 and w.pool.stats()["copy_path_broken"]
    batches = w.copiers[0].stats["submits"] + w.copiers[0].stats["errors"]
    w.step(40)
    assert (
        c["issue_failed"] == failed
        and w.copiers[0].stats["submits"] + w.copiers[0].stats["errors"] == batches
    )
    assert w.terminate(req) and 31 in w.freed_rids  # given up: not held
    assert [m["why"] for m in w.clients[0].ops("lost")] == ["copy_path_broken"]
    later = w.request(32, blocks=4, max_new=2)
    w.receive(later)
    w.step(2)
    assert c["not_pooled_copy_path_broken"] == 1 and w.terminate(later)
    w.pool.pump()
    assert [m["why"] for m in w.clients[0].ops("lost")] == ["copy_path_broken", "copy_path_broken"]
    assert not w.pool.holds_pages()


# ---------------------------------------------------------------------------------------------------------------
# the copy thread's device


def test_the_copy_thread_binds_its_device_before_its_first_cuda_call():
    calls = []
    here = threading.current_thread

    class Copier:
        batch_pages = 64

        def submit(self, dsts, srcs, sizes, *, page_ends=None, then=None):
            calls.append(("submit", here().name))
            ticket = SimpleNamespace(id=1)
            then(ticket)
            return ticket

        def wait(self, ticket):
            calls.append(("wait", here().name))

        def drain(self):
            pass

    class Pool:
        def _pieces_ran(self, pieces):
            calls.append(("ran", here().name))

        def _pieces_failed(self, pieces, exc, drained=True, fatal=None):
            calls.append(("failed", str(exc), drained, fatal))

        def _pieces_unissued(self, pieces):
            calls.append(("unissued",))

    task = SimpleNamespace(
        dsts=np.arange(4, dtype=np.int64) * 64,
        srcs=np.arange(4, dtype=np.int64) * 64,
        sizes=np.full(4, 64, dtype=np.int64),
    )
    for bind in (lambda: calls.append(("bind", here().name)), None):
        calls.clear()
        path = gs.D2HPush(
            Copier(),
            None,
            SimpleNamespace(copies_per_page=1),
            name="kvpool-gen-copy-t",
            on_thread=bind,
        )
        path.start(Pool())
        path.submit([(task, 0, 4)])
        wait_for(lambda: ("ran", "kvpool-gen-copy-t") in calls)
        path.close(time.monotonic() + 5.0)
        mine = [c for c in calls if c[0] != "bind"]
        assert mine[:2] == [("submit", "kvpool-gen-copy-t"), ("ran", "kvpool-gen-copy-t")]
        if bind is not None:
            assert calls[0] == ("bind", "kvpool-gen-copy-t")  # before any CUDA call of the thread

    def no_device():
        raise RuntimeError("cudaSetDevice(3) failed: 101")

    calls.clear()
    path = gs.D2HPush(
        Copier(),
        None,
        SimpleNamespace(copies_per_page=1),
        name="kvpool-gen-copy-t",
        on_thread=no_device,
    )
    path.start(Pool())
    path.submit([(task, 0, 4)])
    wait_for(lambda: calls)
    path.close(time.monotonic() + 5.0)
    assert not [
        c for c in calls if c[0] == "submit"
    ]  # nothing issued from a thread without its device
    (failed,) = calls
    assert (
        failed[0] == "failed"
        and "no CUDA device" in failed[1]
        and failed[2] is True
        and failed[3] is True
    )
    assert path.thread_error == "RuntimeError: cudaSetDevice(3) failed: 101"


def test_the_driver_copy_raises_its_cuda_result_and_drains_through_cu_stream_synchronize():
    copy = gs.DriverBatchCopy(fn=lambda *args: 709, sync_fn=lambda stream: 0)
    with pytest.raises(gs.CudaDriverError) as err:
        copy.copy(np.zeros(1, np.int64), np.zeros(1, np.int64), np.ones(1, np.int64), 7)
    assert err.value.code == 709 and str(err.value) == "cuMemcpyBatchAsync_v2 returned 709"
    assert gs.fatal_copy_error(err.value)
    copy.synchronize(7)
    with pytest.raises(gs.CudaDriverError, match="cuStreamSynchronize returned 719"):
        gs.DriverBatchCopy(fn=lambda *args: 0, sync_fn=lambda stream: 719).synchronize(7)
    assert gs.fatal_copy_error(
        RuntimeError("cudaEventCreateWithFlags failed: <cudaError_t.cudaErrorMemoryAllocation: 2>")
    )
    assert not gs.fatal_copy_error(RuntimeError("cudaMemcpyAsync failed: injected"))
    assert not gs.fatal_copy_error(
        gs.CudaDriverError(1, "cuMemcpyBatchAsync_v2")
    )  # invalid value: retried


# ---------------------------------------------------------------------------------------------------------------
# fatal failures: the path breaks once, the rank keeps serving


def test_an_event_the_copy_thread_cannot_make_breaks_the_path_once_and_leaks_no_event(world):
    runtimes = []
    w, req = broken_world(world, events_for=events_over(runtimes, fail_create=1), drain="ok")
    c = w.pool.counts
    assert (
        c["issue_failed"] == c["issue_failed_fatal"] == 1
        and c.get("issue_failed_undrained", 0) == 0
    )
    assert w.pool.stats()["copy_path_broken"].startswith(
        "RuntimeError: cudaEventCreateWithFlags failed"
    )
    copied = w.clients[0].ops("copied")
    assert any(m.get("failed") for m in copied) and any(
        m.get("drained") for m in copied
    )  # the drain ran: drained
    assert_path_broken_and_the_rank_keeps_serving(w, req)
    events = w.copiers[0]._events.stats()
    assert (
        len(runtimes[0].live) == events["free"]
    )  # every event the runtime made is back in the free list


def test_a_driver_copy_that_returns_709_breaks_the_path_without_a_retry_storm(world):
    w, req = broken_world(
        world, engine_for=lambda stream: FailingEngine(stream, fail_from=1), drain="ok"
    )
    c = w.pool.counts
    assert c["issue_failed"] == c["issue_failed_fatal"] == 1
    assert (
        w.pool.stats()["copy_path_broken"] == "CudaDriverError: cuMemcpyBatchAsync_v2 returned 709"
    )
    assert_path_broken_and_the_rank_keeps_serving(w, req)
    assert w.violations() == [] and w.kvms[0].early == []


def test_a_batch_whose_wait_fails_breaks_the_path_and_its_then_never_runs(world):
    runtimes = []
    w = world(pages_per_step=4, lead_s=0.0, events_for=events_over(runtimes), drain="ok")
    req = w.request(31, blocks=8, max_new=2)
    w.receive(req)
    runtimes[
        0
    ].fail_wait = (
        True  # the batch is issued, its event recorded; waiting for it fails (a sticky error)
    )
    w.until(lambda: w.pool.counts.get("issue_failed"), steps=10)
    c = w.pool.counts
    assert (
        c["issue_failed"] == c["issue_failed_fatal"] == 1 and c.get("copied_sent", 0) == 0
    )  # never `copied`
    assert w.pool.stats()["copy_path_broken"].startswith("RuntimeError: cudaEventQuery failed")
    assert_path_broken_and_the_rank_keeps_serving(w, req)


# ---------------------------------------------------------------------------------------------------------------
# drained only after a confirmed drain (I11)


def test_a_failed_batch_whose_stream_cannot_be_drained_is_never_reported_drained(world):
    w, req = broken_world(
        world, engine_for=lambda stream: FailingEngine(stream, fail_from=1), drain="fail"
    )
    c = w.pool.counts
    assert c["issue_failed"] == c["issue_failed_undrained"] == c["issue_failed_fatal"] == 1
    copied = w.clients[0].ops("copied")
    assert any(m.get("failed") for m in copied) and not any(m.get("drained") for m in copied)
    assert w.d.quarantine.get(
        "gen0"
    )  # the directory keeps the failed task's grains quarantined to this rank
    assert_path_broken_and_the_rank_keeps_serving(w, req)
    assert (
        all(m["drained"] is False for m in w.clients[0].ops("lost")) and c["drains_withheld"] >= 2
    )
    assert not any(m.get("drained") for m in w.clients[0].ops("copied"))
    assert w.d.quarantine.get("gen0")  # ... after its lost too


class DrainlessRecord:
    """A copy stream as its copier's events, whose `record` raises from the `fail_from`-th call on: a failed issue's
    drain cannot make its event, and the stream (StreamOrderedCopies) has no synchronize -- nothing shows it drained."""

    def __init__(self, stream, fail_from: int):
        self.stream, self.fail_from, self.calls = stream, int(fail_from), 0

    def record(self, stream):
        self.calls += 1
        if self.calls >= self.fail_from:
            raise RuntimeError("cudaEventCreateWithFlags failed: 2")
        return self.stream.record(stream)

    def wait(self, mark):
        return self.stream.wait(mark)

    def query(self, mark):
        return self.stream.query(mark)

    def release(self, mark):
        return self.stream.release(mark)


def test_without_a_stream_sync_a_drain_the_copier_could_not_show_is_never_reported_drained(world):
    """No copy_sync (a stand-in engine): a failed issue is drained only if the copier showed the stream drained --
    here its drain's event cannot be made and the stream has no synchronize, so BatchCopier counts the drain
    unconfirmed and the rank reports the batch failed, never drained; the grains stay quarantined (I11)."""
    injected = lambda: RuntimeError("cudaMemcpyAsync failed: injected")  # noqa: E731
    w = world(
        pages_per_step=4,
        lead_s=0.0,
        engine_for=lambda stream: FailingEngine(stream, fail={1}, make_error=injected),
        events_for=lambda stream: DrainlessRecord(stream, fail_from=1),
    )
    req = w.request(31, blocks=8, max_new=2)
    w.receive(req)
    w.until(lambda: w.pool.counts.get("issue_failed"), steps=10)
    c = w.pool.counts
    assert w.copiers[0].stats["unconfirmed_drains"] == 1
    assert c["issue_failed"] == c["issue_failed_undrained"] == 1 and c["copy_path_broken"] == 1
    copied = w.clients[0].ops("copied")
    assert any(m.get("failed") for m in copied) and not any(m.get("drained") for m in copied)
    assert w.d.quarantine.get("gen0")
    assert w.terminate(req)


# ---------------------------------------------------------------------------------------------------------------
# failures that are not fatal


def test_failures_that_are_not_fatal_back_off_and_three_in_a_row_break_the_path(world):
    injected = lambda: RuntimeError("cudaMemcpyAsync failed: injected")  # noqa: E731
    w = world(
        pages_per_step=4,
        lead_s=0.0,
        drain="ok",
        engine_for=lambda stream: FailingEngine(stream, fail_from=1, make_error=injected),
    )
    req = w.request(31, blocks=8, max_new=2)
    w.receive(req)
    failed_at, planned_at = [], []
    for _ in range(30):
        n, p = w.pool.counts.get("issue_failed", 0), len(w.clients[0].ops("precopy_plan"))
        w.step()
        if w.pool.counts.get("issue_failed", 0) > n:
            failed_at.append(w.t)
        if len(w.clients[0].ops("precopy_plan")) > p:
            planned_at.append(w.t)
    c = w.pool.counts
    assert c["issue_failed"] == gs.ISSUE_FAIL_MAX and c.get("issue_failed_fatal", 0) == 0
    assert (
        c["copy_path_broken"] == 1
        and "3 failed batches in a row" in w.pool.stats()["copy_path_broken"]
    )
    replans = [t for t in planned_at if t > failed_at[0]]
    assert 0 < len(replans) < gs.ISSUE_FAIL_MAX  # planned again, but never once a step
    assert all(
        t - max(f for f in failed_at if f < t) >= w.tun.retry_s - 1e-9 for t in replans
    )  # after a back-off
    tun = w.tun  # the back-off doubles with each failed batch in a row, at most retry_max_s
    assert [gs.copy_retry_s(k, tun) for k in (1, 2, 3, 9)] == [
        tun.retry_s,
        2 * tun.retry_s,
        4 * tun.retry_s,
        tun.retry_max_s,
    ]
    assert_path_broken_and_the_rank_keeps_serving(w, req)


def test_one_failure_and_then_a_batch_that_runs_is_planned_again_and_lands(world):
    injected = lambda: RuntimeError("cudaMemcpyAsync failed: injected")  # noqa: E731
    w = world(
        pages_per_step=4,
        lead_s=0.0,
        drain="ok",
        engine_for=lambda stream: FailingEngine(stream, fail={1}, make_error=injected),
    )
    req = w.request(31, blocks=8, max_new=2)
    w.receive(req)
    assert not w.terminate(req)  # held for its landing
    w.until(lambda: w.freed_rids == [31])
    c = w.pool.counts
    assert c["issue_failed"] == 1 and "copy_path_broken" not in c and c["released"] == 1
    assert (
        w.pool.stats()["copy_path_broken"] is None
        and w.violations() == []
        and w.kvms[0].early == []
    )
