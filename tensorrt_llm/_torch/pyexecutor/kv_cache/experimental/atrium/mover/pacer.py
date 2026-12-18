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
"""Bulk copies to host memory issued in slices, one slice in flight at a time.

Why: a GPU's copies towards host memory share its copy engines. While one bulk device -> host move is queued (a
held request's pages demoted to a host arena, several GB as one ``cudaMemcpyBatchAsync``), any other small device ->
host copy on that GPU waits behind it: the engine's own copies, e.g. the executor's sampled tokens to pinned memory
every step. A small copy queued behind one multi-GiB range, or behind thousands of scattered ranges, waits for all of
them (milliseconds, tens of ms at the tail); with at most 64 MiB in flight (the next slice issued once the previous
one completed) it waits for one slice at most, at nearly full copy rate. Under attention DP ranks wait for the latest
one at the next collective, so one rank's late step is everyone's (in a full-size run without slicing, 22 % of gen
iterations lost about one step that way, in the seconds when that rank's demotions ran).

``CopyPacer`` owns one stream and one thread. ``submit`` returns at once with a ``PacedJob``; the thread copies the
job's ranges in slices of at most ``slice_bytes`` (a longer range is cut), each slice one batched call, and waits for a
slice to complete (a blocking-sync event) before it issues the next. The slice loop runs in native code without the
interpreter lock (``_pacer.c``, built on first use; ``native_loop``): in Python each slice had to win the lock back
from the executor thread, and a busy executor cut the pacer's rate sharply, which in a full-size run let the demotions
fall behind until the gen GPUs were full of held pages and admitted almost nothing. The Python loop stays as the
fallback.
Jobs run one after another in submission order. A job may name an event the copy must follow (``after``: e.g. the
work queued on the caller's stream so far); the pacer's stream waits for it before the first slice and destroys it.

``rate`` (bytes/s; 0, the default: none; else at least 1) spaces the slices: a slice of b bytes holds the next one, of
its job or of a later job, until b / rate after it was issued, and the copy engines are idle in between. Over any span
the pacer therefore issues at most rate x span bytes plus one slice: a slice that waited on the GPU (its job's
``after`` event, busy copy engines) longer than its b / rate may be followed at once, never by more than that one. A
page job's batches are held back the same way, on the same clock. A copy that need not end soon can then cost a GPU's
standing load less: what the load pays per byte copied stays, the bytes per second fall. It matters most for pages
scattered over many per-layer buffers (about a hundred ranges of 8-22 KB per page), where the cost follows the ranges
copied per second (under a decode-like step, a full-speed copy of scattered pages costs a step-time increase that a
lower rate cuts to a small fraction).

A page job (``submit_pages``) copies pool pages to arena slots through a page gather stage (``pagegather``: a few
driver calls per batch of pages instead of one range per page and buffer), in the same queue and under the same rate.
When the stage fails, the same pages go out as ranges, sliced as any job (``fallback``), and the pacer counts it.

Counters (``stats``, ints, ``COUNTERS``): jobs, bytes, calls (slices), ranges, failed, busy_ms, queue_ms, and the
nanoseconds spent inside the copy calls (``issue_ns``: while the pacer thread is inside the driver, the process's other
driver calls may wait for it) and waiting for slices (``wait_ns``); their cost is three clock reads per slice. Page
jobs add gather_jobs, gather_bytes, gather_fallbacks, gather_scatter_ns (scatter thread time) and gather_wait_ns (the
GPU side waiting for a staging block: the scatter is behind). With metrics on (ATRIUM_METRICS >= 1, the level that
records counters), a job's counts also go to the process recorder's counters ``pacer_<name>`` once the job is done;
off, that is one ``is not None`` per job. The recorder is never in the copy's way: it is
looked up, and every id registered, once the first job is done, and an error in it stops the recording
(``mx_error``), not the pacer.
"""

import collections
import ctypes
import os
import threading
import time
from typing import Callable, Optional

import numpy as np

from .copier import Copier
from .native import built
from .streams import make_stream

__all__ = ["COUNTERS", "CopyPacer", "PacedJob", "build_lib", "native_loop", "slices"]

#: the pacer's counters (``CopyPacer.stats``; the recorder's ``pacer_<name>``)
COUNTERS = ("jobs", "bytes", "calls", "ranges", "failed", "busy_ms", "queue_ms", "issue_ns", "wait_ns", "gather_jobs",
            "gather_bytes", "gather_fallbacks", "gather_scatter_ns", "gather_wait_ns")

_UNSET = object()
_LIB_LOCK = threading.Lock()
_LIB = None  # the helper once built and loaded (``build_lib``)
_NATIVE_LOCK = threading.Lock()
_NATIVE = None  # the loaded helper, False when it cannot be built or loaded (the Python loop then)
NATIVE_WHY = ""


def build_lib():
    """The native helper (``_pacer.c``), built with the system C compiler once per source version into
    TRTLLM_ATRIUM_NATIVE_DIR (default ~/.cache/atrium), and loaded: a ctypes library, every call of which releases the
    interpreter lock. Raises why not: e.g. a directory that cannot be written and holds no build of this version (a
    container whose home is read-only points TRTLLM_ATRIUM_NATIVE_DIR at a directory it can write, where the NIC's
    native loop builds too). Loading needs no GPU; the copies do (``native_loop``)."""
    global _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        so = built(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_pacer.c"), "atrium_pacer")
        lib = ctypes.CDLL(so)  # (CDLL: every call releases the interpreter lock)
        lib.so_path = so
        lib.atrium_pacer_init.restype = ctypes.c_int
        lib.atrium_pacer_batched.restype = ctypes.c_int
        lib.atrium_paced_copy.restype = ctypes.c_int
        lib.atrium_paced_copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                          ctypes.c_size_t, ctypes.c_void_p, ctypes.c_double,
                                          ctypes.POINTER(ctypes.c_longlong), ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.POINTER(ctypes.c_longlong)]
        _LIB = lib
        return lib


def native_loop():
    """The native slice loop (``build_lib``; TRTLLM_ATRIUM_PACER_NATIVE=0: never): a ctypes library whose
    ``atrium_paced_copy`` runs a job's slices without the interpreter lock, or None (``NATIVE_WHY`` says why)."""
    global _NATIVE, NATIVE_WHY
    with _NATIVE_LOCK:
        if _NATIVE is not None:
            return _NATIVE or None
        _NATIVE = False
        if os.environ.get("TRTLLM_ATRIUM_PACER_NATIVE", "1") == "0":
            NATIVE_WHY = "off (TRTLLM_ATRIUM_PACER_NATIVE=0)"
            return None
        try:
            lib = build_lib()
            if lib.atrium_pacer_init() != 0:
                raise RuntimeError("libcuda.so.1 entry points not found")
            _NATIVE = lib
            NATIVE_WHY = f"native ({lib.so_path}, batched {bool(lib.atrium_pacer_batched())})"
            return lib
        except Exception as exc:  # noqa: BLE001 - the Python loop does the same, with the lock between slices
            NATIVE_WHY = f"Python loop ({exc!r})"
            return None


def slices(dsts: np.ndarray, srcs: np.ndarray, sizes: np.ndarray, slice_bytes: int):
    """The ranges cut at ``slice_bytes`` and grouped in order into calls of at most ``slice_bytes`` each (a call holds
    at least one range): [(dsts, srcs, sizes)]."""
    dsts, srcs, sizes = (np.asarray(x, np.int64) for x in (dsts, srcs, sizes))
    if not sizes.size:
        return []
    m = int(slice_bytes)
    if m > 0 and int(sizes.max()) > m:
        parts = -(-sizes // m)
        idx = np.repeat(np.arange(sizes.size), parts)
        off = (np.arange(idx.size) - (np.cumsum(parts) - parts)[idx]) * m
        dsts, srcs, sizes = dsts[idx] + off, srcs[idx] + off, np.minimum(m, sizes[idx] - off)
    if m <= 0:
        return [(dsts, srcs, sizes)]
    # greedy: a call takes the next ranges while their bytes stay within m (at least one, the rule of _pacer.c); a
    # range is never cut here
    ends = np.cumsum(sizes)
    out, start, budget = [], 0, m
    while start < sizes.size:
        stop = int(np.searchsorted(ends, (ends[start - 1] if start else 0) + budget, side="right"))
        stop = max(stop, start + 1)
        out.append((dsts[start:stop], srcs[start:stop], sizes[start:stop]))
        start = stop
    return out


class PacedJob:
    """One copy: ``done()`` when it completed or failed; ``quiet`` also proves a failed copy drained its stream."""

    __slots__ = ("calls", "after", "nbytes", "error", "t_submit", "t_start", "t_done", "_ev", "gather", "quiet")

    def __init__(self, calls, after, nbytes: int):
        self.calls = calls
        self.after = after
        self.gather = None  # (stage, pages, positions, fallback): a page job (``CopyPacer.submit_pages``)
        self.nbytes = int(nbytes)
        self.error: Optional[str] = None
        self.quiet = False  # A failed job is quiet only after its stream was drained.
        self.t_submit = time.monotonic()
        self.t_start = 0.0
        self.t_done = 0.0
        self._ev = threading.Event()

    def done(self) -> bool:
        return self._ev.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._ev.wait(timeout)


class CopyPacer:
    """A stream and a thread that issue submitted copies slice by slice (module doc)."""

    def __init__(self, device: int, slice_bytes: int, name: str = "atrium-copy-pacer", torch_mod=None,
                 copier: Optional[Copier] = None, native: bool = True, rate: float = 0.0):
        if torch_mod is None:
            import torch as torch_mod
        self.torch = torch_mod
        self.device = int(device)
        self.slice_bytes = int(slice_bytes)
        self.rate = float(rate)  # bytes/s the pacer copies at most (0: as fast as its slices complete; module doc)
        if not (self.rate == 0 or 1 <= self.rate < float("inf")):
            raise ValueError(f"copy pacer rate {rate!r}: 0 (none) or at least 1 byte/s")
        self._next = ctypes.c_longlong(0)  # with a rate: the earliest monotonic ns the next slice may be issued
        self._stream_obj = make_stream(self.device, torch_mod=torch_mod)  # (TRTLLM_ATRIUM_OWN_STREAMS: its own)
        self.stream = int(self._stream_obj.cuda_stream)
        self.copier = copier if copier is not None else Copier()
        self._q: collections.deque = collections.deque()
        self._cv = threading.Condition()
        self._stop = False
        # why the thread could not start (submit raises then; the caller copies unpaced)
        self.dead: Optional[str] = None
        # the native slice loop, built / loaded here (start-up), or None: the Python loop (``mode`` says which, and why)
        self.native_lib = native_loop() if native else None
        self.mode = NATIVE_WHY if native else "Python loop (native off)"
        self.stats = collections.Counter()  # (module doc, Counters)
        # the process recorder and the ids of its pacer_<name> counters, looked up when the first job is done (the
        # process names its recorder at start-up, before any job); None when metrics are off
        self._mx, self._mx_ids, self.mx_error = _UNSET, {}, None
        self.gather_error: Optional[str] = None  # why the latest page job fell back to ranges
        # called (from the pacer thread) after every job ends, e.g. the pool thread's wake-up: it then need not poll
        # for its moves every few ms (each poll takes the interpreter lock from the executor thread)
        self.on_done: Optional[Callable[[], None]] = None
        self._th = threading.Thread(target=self._run, name=name, daemon=True)
        self._th.start()

    def submit(self, dsts, srcs, sizes, after=None) -> PacedJob:
        """Queue the copy of ranges (``dsts[i]`` <- ``srcs[i]``, ``sizes[i]`` bytes) behind every earlier job."""
        sizes = np.asarray(sizes, np.int64)
        return self._queue(PacedJob(slices(dsts, srcs, sizes, self.slice_bytes), after,
                                    int(sizes.sum()) if sizes.size else 0))

    def submit_pages(self, stage, pages, pos, fallback: Callable[[], tuple], after=None) -> PacedJob:
        """Queue the copy of pool pages ``pages[i]`` to arena slots ``pos[i]`` through ``stage`` (a
        ``pagegather.GatherStage``) behind every earlier job. ``fallback()`` gives the same copy as ranges (dsts, srcs,
        sizes): what runs when the stage fails."""
        job = PacedJob([], after, len(pages) * int(stage.rec))
        job.gather = (stage, pages, pos, fallback)
        return self._queue(job)

    def _queue(self, job: PacedJob) -> PacedJob:
        with self._cv:
            if self._stop or self.dead:
                raise RuntimeError(f"copy pacer {'closed' if self._stop else 'dead: ' + str(self.dead)}")
            self._q.append(job)
            self._cv.notify()
        return job

    def close(self, timeout: float = 30.0) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._th.join(timeout)

    def _run(self) -> None:
        torch = self.torch
        try:
            from cuda.bindings import runtime as rt

            rt.cudaSetDevice(self.device)
            torch.cuda.set_device(self.device)
            ev = torch.cuda.Event(blocking=True)  # cudaEventBlockingSync: the waiting thread sleeps
            lib = self.native_lib
        except Exception as exc:  # noqa: BLE001 - no pacer: what was queued fails, later submits raise
            with self._cv:
                self.dead = repr(exc)
                left, self._q = list(self._q), collections.deque()
            for job in left:
                job.error = f"copy pacer dead: {self.dead}"
                job.quiet = True  # No job reached the copy stream.
                job._ev.set()
            return
        while True:
            with self._cv:
                while not self._q and not self._stop:
                    self._cv.wait()
                if not self._q:
                    return  # stopped, nothing left
                job = self._q.popleft()
            job.t_start = time.monotonic()
            n = collections.Counter()  # what the job adds to the counters
            try:
                if job.after is not None:
                    err = rt.cudaStreamWaitEvent(self.stream, job.after, 0)
                    err = err[0] if isinstance(err, tuple) else err
                    rt.cudaEventDestroy(job.after)
                    job.after = None
                    if err != rt.cudaError_t.cudaSuccess:
                        raise RuntimeError(f"cudaStreamWaitEvent: {err}")
                if job.gather is not None:
                    self._gather(job, n)
                self._copy(job, lib, ev, n)
                job.quiet = True
                n["bytes"] = job.nbytes
            except Exception as exc:  # noqa: BLE001 - the job fails; the caller sees job.error
                job.error = repr(exc)
                n["failed"] = 1
                try:  # whatever of it was queued is over before the job says so
                    ev.record(self._stream_obj)
                    ev.synchronize()
                    job.quiet = True
                except Exception:  # noqa: BLE001
                    pass
            finally:
                job.calls = job.gather = None
                job.t_done = time.monotonic()
                n.update(jobs=1, busy_ms=int((job.t_done - job.t_start) * 1e3),
                         queue_ms=int((job.t_start - job.t_submit) * 1e3))
                self.stats.update(n)
                job._ev.set()
                cb = self.on_done
                if cb is not None:
                    try:
                        cb()
                    except Exception:  # noqa: BLE001 - a wake-up that fails only means the caller polls later
                        pass
                if self._mx is not None:
                    self._record(n)

    def _gather(self, job: PacedJob, n: collections.Counter) -> None:
        """A page job through its stage, no faster than ``rate``; when the stage fails, the same pages as ranges become
        the job's slices (counted, ``gather_error`` says why)."""
        stage, pages, pos, fallback = job.gather
        job.gather = None
        try:
            scatter_ns, wait_ns = stage.copy(pages, pos, self.stream, self.rate, self._next)
        except Exception as exc:  # noqa: BLE001 - the pages go out the way without the stage
            n["gather_fallbacks"] += 1
            self.gather_error = repr(exc)
            job.calls = slices(*fallback(), self.slice_bytes)
            return
        n.update(gather_jobs=1, gather_bytes=job.nbytes, gather_scatter_ns=int(scatter_ns),
                 gather_wait_ns=int(wait_ns))

    def _copy(self, job: PacedJob, lib, ev, n: collections.Counter) -> None:
        """The job's slices, each completed before the next is issued, held back by ``rate`` (module doc): in one
        native call without the interpreter lock, or one Python step per slice. Adds to ``n`` the calls, ranges,
        issue_ns and wait_ns of what ran (until a failure, which raises)."""
        if not job.calls:
            return
        if lib is not None:
            d = np.ascontiguousarray(np.concatenate([c[0] for c in job.calls]), dtype=np.uint64)
            s_ = np.ascontiguousarray(np.concatenate([c[1] for c in job.calls]), dtype=np.uint64)
            sz = np.ascontiguousarray(np.concatenate([c[2] for c in job.calls]), dtype=np.uint64)
            done, ns = ctypes.c_size_t(0), (ctypes.c_longlong * 2)()
            r = lib.atrium_paced_copy(d.ctypes.data, s_.ctypes.data, sz.ctypes.data, sz.size, self.slice_bytes,
                                      ctypes.c_void_p(self.stream), ctypes.c_double(self.rate),
                                      ctypes.byref(self._next), ctypes.byref(done), ns)
            n.update(calls=len(job.calls), ranges=int(done.value), issue_ns=int(ns[0]), wait_ns=int(ns[1]))
            if r != 0:
                raise RuntimeError(f"native paced copy: CUresult {r} after {done.value} of {sz.size} ranges")
            return
        calls = ranges = issue = wait = 0
        try:
            for d, s_, sz in job.calls:
                if self.rate > 0:
                    ahead = self._next.value - time.monotonic_ns()
                    if ahead > 0:
                        time.sleep(ahead * 1e-9)
                t1 = time.monotonic_ns()
                if self.rate > 0:
                    self._next.value = t1 + min(int(int(sz.sum()) / self.rate * 1e9), 4 * 10 ** 18)
                self.copier.copy_ranges(d, s_, sz, self.stream)
                ev.record(self._stream_obj)
                t2 = time.monotonic_ns()
                ev.synchronize()
                calls, ranges, issue = calls + 1, ranges + len(sz), issue + t2 - t1
                wait += time.monotonic_ns() - t2
        finally:
            n.update(calls=calls, ranges=ranges, issue_ns=issue, wait_ns=wait)

    def _record(self, n) -> None:
        """A finished job's counts to the recorder's counters (all of them registered at the first job); an error
        there ends the recording, never the pacer."""
        try:
            if self._mx is _UNSET:
                self._mx = None
                from .. import metrics

                rec = metrics.get()
                if rec is None:
                    return
                self._mx_ids = {k: rec.counter_id(f"pacer_{k}") for k in COUNTERS}
                self._mx = rec
            for k, v in n.items():
                if v:
                    self._mx.count(self._mx_ids[k], int(v))
        except ImportError:  # (the movers without the rest of atrium)
            self._mx = None
        except Exception as exc:  # noqa: BLE001 - observability only
            self._mx, self.mx_error = None, repr(exc)
