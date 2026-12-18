# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host phase timing of the overlap executor loop (diagnostic, default off).

Why: under attention DP every MoE layer is a lockstep barrier, so one rank that launches its decode CUDA graph after its
GPU went idle delays all ranks (a gen rank 0 trace: 1.1 ms/step of layer-0 dispatch wait plus 0.8 ms/step of
own step-start idle; one host iteration took 63 ms against a 52 ms GPU step). The torch profiler sees 16 steps of one
rank; this module measures every iteration of every rank for the whole run at a few microseconds per iteration.

What it measures, per rank and iteration ``i``:

* the host time of each loop phase (``PHASES``), from ``mark`` calls the loop makes;
* ``crit``: the host critical window, from the moment the wait for the previous GPU step returned (``note_wait_done``)
  to the return of the next forward launch (``note_launch``). In the overlap loop the GPU runs step ``i`` while the host
  works through this window, so a window longer than the GPU step makes the GPU idle;
* ``gap``: the GPU time between the end of one step's sampling and the start of the next step's input preparation,
  from two CUDA events (``GpuGapProbe``); read lazily, never synchronizing. Non-zero gap = the GPU waited for this host;
* whether the scheduled generation batch changed (requests joined or left), and the host collectives' count and time
  per phase when ``CollectiveTimer`` wraps the executor's ``dist`` (``TLLM_HOST_COLLECTIVE_TIMING=1``).

Output (INFO, rank-local, no collective): one summary line every ``window`` iterations and one detail line for every
iteration whose critical window exceeds ``slow_ms`` (rate limited). Iteration ids are the executor's ``iter_counter``,
the same on every rank of an attention-DP group, so the 16 ranks' lines join on ``it=``.

Environment (read once at executor construction):

* ``TLLM_HOST_PHASE_TIMING=<window>``: iterations per summary line (0 or unset: off; this module costs nothing then).
* ``TLLM_HOST_PHASE_SLOW_MS=<ms>``: detail threshold for the critical window (default 30).
* ``TLLM_HOST_PHASE_SLOW_MAX=<n>``: detail lines per summary window at most (default 20); each summary line
  says how many it logged and dropped, and the worst critical window among the dropped.
* ``TLLM_HOST_PHASE_GPU_GAP=0``: skip the CUDA events (default on when the timer is on).
* ``TLLM_HOST_PHASE_STALL_MS=<ms>``: stall line threshold (default 150; 0: no stall lines). Any one phase segment (the
  time between two marks) longer than this logs a stall line at once -- the phase, its wall time, the executor
  thread's own CPU and the other threads' CPU in it (``time.thread_time`` / ``time.process_time``, read at every mark),
  the GC pauses inside it by generation and the sub-timers that ran in it -- at most ``TLLM_HOST_PHASE_STALL_MAX``
  (default 20) per window (the summary counts the rest).

* ``TLLM_HOST_PHASE_PREPARE_SUBS=1`` (default off; a measurement, with ``TLLM_HOST_PHASE_FORWARD_SUBS=1``): the decoder
  runner's input preparation (``forward.prepare_inputs``) split into consecutive pieces, each a sub-timer named
  ``prep.<piece>`` (``Laps``); and while a torch profiler records (the executor's ``/start_profile`` window; checked at
  each iteration's start), every sub-timer and piece is also a ``torch.profiler.record_function`` range of the same
  name, so a trace shows them.

* ``TLLM_HOST_PHASE_GIL=1`` (default off): the executor thread's time off its CPU per phase -- each segment's wall
  time less the thread's own CPU, the other threads' CPU over it, and the smaller of the two (the time it most likely
  waited for the interpreter lock while another thread ran Python: a segment's off-CPU time with no other thread
  running is a blocking wait, a GPU event or a collective's sleep, not the lock) -- for every segment, not only those
  over the stall threshold; summed per phase into one part of the summary line. It also turns on the overlap loop's
  ``gil_probe`` sub-timer: a ``time.sleep(0)`` at each iteration's start, timed (how long the executor thread waits to
  get the GIL back; it costs that wait, 0.1-0.2 ms per step with other Python threads in the process).

GC (also only with the timer on): a ``gc.callbacks`` hook times every collection of the process, whichever thread ran it
(the executor waits on the GIL meanwhile), by generation; each pause is charged to the executor's current phase segment.
The summary line reports per generation the collections, their total / max ms, gen-2 collections per minute and the
gen-2 pause p99, the GC ms per step by phase, and per thread (the thread that ran the collection -- the one whose
allocation triggered it -- by its name with trailing numbers dropped, the busiest eight) the same per generation.

Sub-timers and thread CPU (also only with the timer on): the loop wraps named pieces of its phases in ``sub(name)``
(one executor hook each: the KV connector's and the unified KV pool's per-step work), and the summary line adds each
one's mean / max ms per step and calls per step; and, read once per summary window from ``/proc/self/task``, the CPU
this process's threads used over the window by thread name (trailing numbers dropped: one group per kind of thread),
in ms per wall second -- the threads that compete with the executor's thread for the GIL show up there.

No numeric or scheduling change: the loop's statements and their order are unchanged; the timer only reads clocks,
records two CUDA events per iteration on the current stream (outside graph capture) and, before ``_update_requests``,
waits on the previous step's sampler event that ``_update_requests`` waits on anyway.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

ENV_WINDOW = "TLLM_HOST_PHASE_TIMING"
ENV_SLOW_MS = "TLLM_HOST_PHASE_SLOW_MS"
ENV_SLOW_MAX = "TLLM_HOST_PHASE_SLOW_MAX"
ENV_GPU_GAP = "TLLM_HOST_PHASE_GPU_GAP"
ENV_COLLECTIVES = "TLLM_HOST_COLLECTIVE_TIMING"
ENV_STALL_MS = "TLLM_HOST_PHASE_STALL_MS"
ENV_STALL_MAX = "TLLM_HOST_PHASE_STALL_MAX"
ENV_GIL = "TLLM_HOST_PHASE_GIL"
ENV_PREPARE_SUBS = "TLLM_HOST_PHASE_PREPARE_SUBS"

DEFAULT_SLOW_MS = 30.0
DEFAULT_SLOW_MAX = 20
DEFAULT_STALL_MS = 150.0
STALL_MAX_PER_WINDOW = 20

#: Loop phases in loop order. ``mark(p)`` charges the time since the previous mark (or ``begin``) to ``p``.
PHASES: Tuple[str, ...] = (
    "head",  # loop top: governor, pool rebalance, error vote, L1 presave, parked loads, input-copy wait
    "schedule",  # _prepare_and_schedule_batch: fetch + ADP placement, transfers, scheduler
    "can_queue",  # forward verdict (ADP allgather)
    "resources",  # prepare_resources, KV connector, second verdict, dummy finalize
    "pre_forward",  # first-token responses, speculative-decoding prep
    "forward",  # _forward_step: input preparation + CUDA graph launch
    "wait",  # waiting for the previous GPU step's sampler event
    "update",  # _update_requests of the previous batch + KV sends
    "mid",  # first-token emission, transfer-response flush, draft cleanup, pause
    "sample",  # _sample_async + request state update
    "process_prev",  # _process_previous_batch (responses, terminations)
    "tail",  # timeouts, iter stats flush, batch state, connector termination
)
_PHASE_INDEX = {p: i for i, p in enumerate(PHASES)}
#: Phases of the critical window: those after the wait in iteration i, then those up to the launch in iteration i + 1.
CRIT_TAIL_PHASES: Tuple[str, ...] = ("update", "mid", "sample", "process_prev", "tail")
CRIT_HEAD_PHASES: Tuple[str, ...] = (
    "head",
    "schedule",
    "can_queue",
    "resources",
    "pre_forward",
    "forward",
)


def _env_int(environ, name: str, default: int) -> int:
    raw = (environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(environ, name: str, default: float) -> float:
    raw = (environ.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _pct(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an ascending list (0 for an empty one)."""
    if not sorted_values:
        return 0.0
    k = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))
    return sorted_values[k]


@dataclass
class IterRecord:
    """One iteration's host timing (seconds) and facts."""

    it: int
    phases: List[float] = field(default_factory=lambda: [0.0] * len(PHASES))
    coll_calls: List[int] = field(default_factory=lambda: [0] * len(PHASES))
    coll_time: List[float] = field(default_factory=lambda: [0.0] * len(PHASES))
    crit: Optional[float] = None  # critical window ending at this iteration's launch
    launched: bool = False
    batch: int = -1
    joined: int = 0
    left: int = 0
    gap: Optional[float] = None  # GPU gap before this iteration's step (filled lazily)
    stall: Optional[str] = None  # stack samples of the critical window (host_stall_sampler), if any


class GpuGapProbe:
    """GPU idle time at each step start, from two events per iteration, read without synchronizing.

    ``record_end(it)`` after the step's sampling launch, ``record_start(it)`` right before the next step's
    ``_forward_step``; the gap of step ``it`` = elapsed(end of the previous step, start of ``it``). Pairs are read with
    ``query`` only (``poll``); an unread pair is dropped after ``depth`` iterations. ``event_factory`` makes a
    timing-enabled event with ``record()``, ``query()`` and ``elapsed_time(other)`` (ms): ``torch.cuda.Event`` in
    serving, a fake in the unit tests.
    """

    def __init__(
        self,
        event_factory: Callable[[], Any],
        depth: int = 8,
        capturing: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._factory = event_factory
        self._depth = max(int(depth), 2)
        self._capturing = capturing
        self._last_end: Optional[Any] = None
        self._pending: Deque[Tuple[int, Any, Any]] = deque()
        self._free: List[Any] = []

    def _event(self) -> Any:
        return self._free.pop() if self._free else self._factory()

    def _is_capturing(self) -> bool:
        return bool(self._capturing()) if self._capturing is not None else False

    def record_start(self, it: int) -> None:
        if self._is_capturing():
            return
        start = self._event()
        start.record()
        if self._last_end is not None:
            self._pending.append((it, self._last_end, start))
            self._last_end = None
            while len(self._pending) > self._depth:
                _, e, s = self._pending.popleft()
                self._free.extend((e, s))
        else:
            self._free.append(start)

    def record_end(self) -> None:
        if self._is_capturing():
            return
        if self._last_end is not None:
            self._free.append(self._last_end)
        end = self._event()
        end.record()
        self._last_end = end

    def poll(self) -> List[Tuple[int, float]]:
        """``(iteration, gap seconds)`` of every pair whose events both completed, oldest first."""
        out: List[Tuple[int, float]] = []
        while self._pending:
            it, end, start = self._pending[0]
            if not (end.query() and start.query()):
                break
            self._pending.popleft()
            out.append((it, max(float(end.elapsed_time(start)), 0.0) / 1e3))
            self._free.extend((end, start))
        return out


class HostPhaseTimer:
    """Per-iteration phase timing, critical window, GPU gap and summaries (see the module docstring)."""

    def __init__(
        self,
        window: int,
        slow_ms: float = DEFAULT_SLOW_MS,
        slow_max: int = DEFAULT_SLOW_MAX,
        rank: int = 0,
        clock: Callable[[], float] = time.perf_counter,
        log: Optional[Callable[[str], None]] = None,
        gap_probe: Optional[GpuGapProbe] = None,
        stall_ms: float = 0.0,
        cpu_clocks: Optional[Tuple[Callable[[], float], Callable[[], float]]] = None,
        gil: bool = False,
        stall_max: int = STALL_MAX_PER_WINDOW,
    ) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        if int(stall_max) < 0:
            raise ValueError("stall_max must be >= 0")
        self.stall_max = int(stall_max)
        self.window = int(window)
        self.slow_s = float(slow_ms) / 1e3
        self.slow_max = int(slow_max)
        self.rank = int(rank)
        self._clock = clock
        self._log = log if log is not None else _default_log
        self.gap_probe = gap_probe
        #: Optional ``host_stall_sampler.StallSampler`` (TLLM_HOST_STALL_SAMPLE_MS): armed over the critical window.
        self.stall_sampler: Any = None
        self.format_stall: Optional[Callable[..., str]] = None
        self._cur: Optional[IterRecord] = None
        self._prev: Optional[IterRecord] = None
        self._last_mark = 0.0
        self._phase_for_coll = 0
        self._wait_done_at: Optional[float] = None
        self._prev_batch_ids: Optional[frozenset] = None
        self._records: Dict[int, IterRecord] = {}
        self._window_records: List[IterRecord] = []
        self._slow_logged = 0
        #: Detail lines the per-window cap (slow_max) held back, and the worst critical window among them: a
        #: readout knows from the summary line whether a window it judges could have gone unlogged.
        self._slow_dropped = 0
        self._slow_dropped_max = 0.0
        self._late_gaps: List[float] = []
        #: ``sub`` timings of the current window: name -> [seconds, calls, max seconds of one call].
        self._subs: Dict[str, List[float]] = {}
        #: Thread CPU at the start of the window (``_thread_cpu_line``): (wall time, {tid: (name, CPU seconds)}).
        self._cpu0: Optional[Tuple[float, Dict[int, Tuple[str, float]]]] = None
        #: Stall lines (``stall_ms``; 0: off): the executor thread's and the process's CPU clocks, read at every mark;
        #: their values at the last mark; the current segment's sub-timers and GC pauses; this window's count.
        self.stall_s = float(stall_ms) / 1e3
        self._cpu_clocks = (
            cpu_clocks if cpu_clocks is not None else (time.thread_time, time.process_time)
        )
        self._seg_cpu = (0.0, 0.0)
        self._seg_subs: Dict[str, float] = {}
        self._seg_gc: Dict[int, List[float]] = {}
        self._stall_logged = 0
        self._stall_dropped = 0
        self._stall_dropped_max = 0.0
        #: GIL (ENV_GIL): per phase, this window's seconds of the executor thread off its CPU, of the other threads'
        #: CPU and of the smaller of the two per segment (the likely interpreter-lock wait); the CPU clocks are read at
        #: every mark whenever this or the stall lines are on.
        self.gil = bool(gil)
        #: PREPARE_SUBS (ENV_PREPARE_SUBS; set by from_env): ``laps`` for the runner's input preparation, and profiler
        #: ranges for every sub-timer while a torch profiler records.
        self.prepare_subs = False
        self._ranges_on = (
            False  # PREPARE_SUBS and a torch profiler recording at this iteration's begin
        )
        self._gil_off: List[float] = [0.0] * len(PHASES)
        self._gil_other: List[float] = [0.0] * len(PHASES)
        self._gil_est: List[float] = [0.0] * len(PHASES)
        #: GC (``gc_start`` / ``gc_stop``, from ``gc.callbacks``): per generation [collections, seconds, max seconds] of
        #: the window, the window's gen-2 pauses, the GC seconds per phase, the window's start (wall).
        self._gc: Dict[int, List[float]] = {}
        self._gc_gen2: List[float] = []
        self._gc_phase: List[float] = [0.0] * len(PHASES)
        self._gc_t0: Optional[float] = None
        #: per (the thread that ran the collection -- its name --, generation) [collections, seconds, max seconds] of
        #: the window: who triggers the pauses the executor waits out (a pool thread's allocations, say)
        self._gc_thread: Dict[Tuple[str, int], List[float]] = {}
        self._gc_name: str = ""
        self._gc_pending = (
            0.0  # GC seconds of the current segment, charged to its phase at the next mark
        )
        self._gc_window_start = clock()
        self.gc_installed = False  # from_env installs ``gc_callback`` in gc.callbacks

    def sub(self, name: str) -> "_SubTimer":
        """Time a named piece of a phase: ``with timer.sub("start_batch"): ...``; summed per summary window."""
        return _SubTimer(self, name)

    def laps(self) -> Optional["Laps"]:
        """A ``Laps`` over a stretch of this iteration (``TLLM_HOST_PHASE_PREPARE_SUBS``), else None."""
        return Laps(self) if self.prepare_subs and self._cur is not None else None

    def note_sub(self, name: str, seconds: float) -> None:
        if self._cur is None:
            return  # outside an iteration (warm-up forwards, between end and the next begin): not a phase's
        if self.stall_s > 0:
            self._seg_subs[name] = self._seg_subs.get(name, 0.0) + seconds
        entry = self._subs.get(name)
        if entry is None:
            self._subs[name] = [seconds, 1, seconds]
        else:
            entry[0] += seconds
            entry[1] += 1
            if seconds > entry[2]:
                entry[2] = seconds

    # ------------------------------------------------------------------ loop hooks
    def begin(self, it: int) -> None:
        self._cur = IterRecord(it=int(it))
        self._ranges_on = self.prepare_subs and _profiler_recording()
        self._last_mark = self._clock()
        self._phase_for_coll = 0
        if self.stall_s > 0 or self.gil:
            self._seg_cpu = (self._cpu_clocks[0](), self._cpu_clocks[1]())
            self._seg_subs = {}
            self._seg_gc = {}

    # ------------------------------------------------------------------ GC (gc.callbacks)
    def install_gc(self) -> None:
        """Time every collection of the process (``gc.callbacks``); ``uninstall_gc`` takes the hook out again."""
        import gc

        if self.gc_callback not in gc.callbacks:
            gc.callbacks.append(self.gc_callback)
        self.gc_installed = True

    def uninstall_gc(self) -> None:
        import gc

        if self.gc_callback in gc.callbacks:
            gc.callbacks.remove(self.gc_callback)
        self.gc_installed = False

    def gc_callback(self, phase: str, info: Dict[str, Any]) -> None:
        """``gc.callbacks`` hook: times each collection, by generation, charged to the executor's current segment."""
        now = self._clock()
        if phase == "start":
            self._gc_t0 = now
            self._gc_name = (
                _current_thread_name()
            )  # the collecting thread: the one whose allocation triggered it
            return
        t0, self._gc_t0 = self._gc_t0, None
        if t0 is None:
            return
        dt = now - t0
        gen = int(info.get("generation", -1))
        entry = self._gc.get(gen)
        if entry is None:
            self._gc[gen] = [1, dt, dt]
        else:
            entry[0] += 1
            entry[1] += dt
            entry[2] = max(entry[2], dt)
        by = self._gc_thread.get((self._gc_name, gen))
        if by is None:
            self._gc_thread[(self._gc_name, gen)] = [1, dt, dt]
        else:
            by[0] += 1
            by[1] += dt
            by[2] = max(by[2], dt)
        if gen == 2:
            self._gc_gen2.append(dt)
        if self._cur is not None:
            # The next mark names the phase this pause fell in.
            seg = self._seg_gc.get(gen)
            if seg is None:
                self._seg_gc[gen] = [1, dt]
            else:
                seg[0] += 1
                seg[1] += dt
            self._gc_pending += dt

    def mark(self, phase: str) -> None:
        """Charge the time since the previous mark to ``phase``; later collectives count to the next phase."""
        cur = self._cur
        if cur is None:
            return
        now = self._clock()
        idx = _PHASE_INDEX[phase]
        seg = now - self._last_mark
        cur.phases[idx] += seg
        self._last_mark = now
        self._phase_for_coll = min(idx + 1, len(PHASES) - 1)
        if self._gc_pending:
            self._gc_phase[idx] += self._gc_pending
            self._gc_pending = 0.0
        if self.stall_s > 0 or self.gil:
            own, proc = self._cpu_clocks[0](), self._cpu_clocks[1]()
            if self.gil:
                own_d = own - self._seg_cpu[0]
                off = max(seg - own_d, 0.0)
                other = max(proc - self._seg_cpu[1] - own_d, 0.0)
                self._gil_off[idx] += off
                self._gil_other[idx] += other
                self._gil_est[idx] += min(off, other)
            if self.stall_s > 0 and seg > self.stall_s:
                self._stall(cur, phase, seg, own - self._seg_cpu[0], proc - self._seg_cpu[1])
            self._seg_cpu = (own, proc)
            if self._seg_subs:
                self._seg_subs = {}
            if self._seg_gc:
                self._seg_gc = {}

    def _stall(
        self, cur: IterRecord, phase: str, seg: float, own_cpu: float, proc_cpu: float
    ) -> None:
        """One phase segment longer than ``stall_s``: its line now, or counted once the window's lines are used up."""
        if self._stall_logged >= self.stall_max:
            self._stall_dropped += 1
            self._stall_dropped_max = max(self._stall_dropped_max, seg)
            return
        self._stall_logged += 1
        gc_part = ", ".join(
            f"gen{g} {v[1] * 1e3:.1f} ms ({int(v[0])})" for g, v in sorted(self._seg_gc.items())
        )
        subs = ", ".join(
            f"{k} {v * 1e3:.1f}" for k, v in sorted(self._seg_subs.items(), key=lambda kv: -kv[1])
        )
        self._log(
            f"host-phase stall rank={self.rank} it={cur.it} phase={phase}: {seg * 1e3:.1f} ms (> "
            f"{self.stall_s * 1e3:.0f}); executor thread cpu {own_cpu * 1e3:.1f} ms, other threads cpu "
            f"{max(proc_cpu - own_cpu, 0.0) * 1e3:.1f} ms; gc [{gc_part or 'none'}]; subs [{subs or 'none'}]"
        )

    def note_collective(self, seconds: float) -> None:
        cur = self._cur
        if cur is None:
            return
        cur.coll_calls[self._phase_for_coll] += 1
        cur.coll_time[self._phase_for_coll] += seconds

    def note_batch(self, request_ids) -> None:
        """The scheduled generation batch of this iteration (request ids); joined / left vs the previous one."""
        cur = self._cur
        if cur is None:
            return
        ids = frozenset(request_ids)
        cur.batch = len(ids)
        if self._prev_batch_ids is not None:
            cur.joined = len(ids - self._prev_batch_ids)
            cur.left = len(self._prev_batch_ids - ids)
        self._prev_batch_ids = ids

    def note_launch(self) -> None:
        """Right after ``_forward_step`` returned: closes the critical window opened by the previous wait."""
        cur = self._cur
        if cur is None:
            return
        cur.launched = True
        if self._wait_done_at is not None:
            cur.crit = self._clock() - self._wait_done_at
            self._wait_done_at = None
        sampler = self.stall_sampler
        if sampler is not None:
            samples, open_s = sampler.disarm()
            if samples and self.format_stall is not None:
                cur.stall = self.format_stall(
                    samples, open_s, sampler.interval_s, sampler.threshold_s
                )

    def note_wait_done(self) -> None:
        self._wait_done_at = self._clock()
        if self.stall_sampler is not None:
            self.stall_sampler.arm()

    def end(self) -> None:
        cur = self._cur
        if cur is None:
            return
        self._cur = None
        self._records[cur.it] = cur
        if self.gap_probe is not None:
            for it, gap in self.gap_probe.poll():
                rec = self._records.get(it)
                if rec is not None:
                    rec.gap = gap
        if cur.crit is not None and cur.crit > self.slow_s:
            if self._slow_logged < self.slow_max:
                self._slow_logged += 1
                self._log(self.slow_line(cur, self._prev))
            else:
                self._slow_dropped += 1
                self._slow_dropped_max = max(self._slow_dropped_max, cur.crit)
        self._window_records.append(cur)
        self._prev = cur
        if len(self._window_records) >= self.window:
            # Keep the last few records for the lazily read gaps of the newest iterations.
            done = self._window_records
            self._window_records = []
            self._log(self.summary_line(done))
            self._slow_logged = 0
            self._slow_dropped = 0
            self._slow_dropped_max = 0.0
            keep = {r.it for r in done[-16:]}
            self._records = {k: v for k, v in self._records.items() if k in keep}

    # ------------------------------------------------------------------ output
    def slow_line(self, cur: IterRecord, prev: Optional[IterRecord]) -> str:
        def fmt(rec: Optional[IterRecord], names: Sequence[str]) -> str:
            if rec is None:
                return "-"
            parts = []
            for name in names:
                i = _PHASE_INDEX[name]
                s = f"{name} {rec.phases[i] * 1e3:.1f}"
                if rec.coll_calls[i]:
                    s += f" (coll {rec.coll_calls[i]}x {rec.coll_time[i] * 1e3:.1f})"
                parts.append(s)
            return ", ".join(parts)

        return (
            f"host-phase slow it={cur.it} rank={self.rank}: crit {cur.crit * 1e3:.1f} ms (> "
            f"{self.slow_s * 1e3:.0f}); "
            f"prev tail [{fmt(prev, CRIT_TAIL_PHASES)}]; head [{fmt(cur, CRIT_HEAD_PHASES)}]; "
            f"batch {cur.batch} joined {cur.joined} left {cur.left}"
            + (f"; stacks: {cur.stall}" if cur.stall else "")
        )

    def summary_line(self, recs: List[IterRecord]) -> str:
        n = len(recs)
        crits = sorted(r.crit for r in recs if r.crit is not None)
        gaps = sorted(r.gap for r in recs if r.gap is not None)
        changed = [r.crit for r in recs if r.crit is not None and (r.joined or r.left)]
        steady = [r.crit for r in recs if r.crit is not None and not (r.joined or r.left)]
        late = sum(1 for g in gaps if g > 1e-4)
        parts = [f"host-phase rank={self.rank} it={recs[0].it}..{recs[-1].it} n={n}"]
        if crits:
            parts.append(
                f"crit ms p50 {_pct(crits, 0.5) * 1e3:.1f} p90 {_pct(crits, 0.9) * 1e3:.1f} "
                f"p99 {_pct(crits, 0.99) * 1e3:.1f} max {crits[-1] * 1e3:.1f}"
            )
        if gaps:
            parts.append(
                f"gpu gap ms/step mean {sum(gaps) / len(gaps) * 1e3:.3f} max {gaps[-1] * 1e3:.2f} "
                f"late {late}/{len(gaps)}"
            )
        if changed or steady:
            mean = lambda xs: (sum(xs) / len(xs) * 1e3) if xs else 0.0  # noqa: E731
            parts.append(
                f"batch-change iters {len(changed)} crit mean {mean(changed):.1f} vs "
                f"steady {mean(steady):.1f}"
            )
        # Before the phase part (readouts take that one to the end of the line): the window's detail lines.
        parts.append(
            f"detail lines {self._slow_logged} logged, {self._slow_dropped} dropped"
            + (
                f" (dropped crit max {self._slow_dropped_max * 1e3:.1f} ms)"
                if self._slow_dropped
                else ""
            )
        )
        phase_parts = []
        for i, name in enumerate(PHASES):
            vals = sorted(r.phases[i] for r in recs)
            calls = sum(r.coll_calls[i] for r in recs)
            ctime = sum(r.coll_time[i] for r in recs)
            s = f"{name} {sum(vals) / n * 1e3:.2f}/{_pct(vals, 0.9) * 1e3:.2f}/{vals[-1] * 1e3:.1f}"
            if calls:
                s += f" coll {calls / n:.1f}x {ctime / n * 1e3:.2f}"
            phase_parts.append(s)
        gc_part = self._gc_line(n)
        if gc_part:
            parts.append(gc_part)
        if self.gil:
            parts.append(self._gil_line(n))
        if self.stall_s > 0:
            parts.append(
                f"stall lines {self._stall_logged} logged, {self._stall_dropped} dropped"
                + (
                    f" (dropped max {self._stall_dropped_max * 1e3:.1f} ms)"
                    if self._stall_dropped
                    else ""
                )
            )
            self._stall_logged = self._stall_dropped = 0
            self._stall_dropped_max = 0.0
        # Sub-timers and thread CPU go before the phase part too (readouts take that one to the end of the line).
        if self._subs:
            subs, self._subs = self._subs, {}
            parts.append(
                "subs ms/step mean/max (calls/step): "
                + ", ".join(
                    f"{name} {v[0] / n * 1e3:.2f}/{v[2] * 1e3:.1f} ({v[1] / n:.1f})"
                    for name, v in sorted(subs.items())
                )
            )
        cpu = self._thread_cpu_line()
        if cpu:
            parts.append(cpu)
        parts.append("phase mean/p90/max ms: " + ", ".join(phase_parts))
        return "; ".join(parts)

    def _gil_line(self, n: int) -> str:
        """The window's GIL part (ENV_GIL): per phase with any off-CPU time, ms per step of the likely lock wait /
        off-CPU / other threads' CPU, and the critical-window phases' lock-wait total; resets the window's sums."""
        est, off, other = self._gil_est, self._gil_off, self._gil_other
        self._gil_est, self._gil_off, self._gil_other = ([0.0] * len(PHASES) for _ in range(3))
        crit = sum(est[_PHASE_INDEX[p]] for p in CRIT_TAIL_PHASES + CRIT_HEAD_PHASES)
        per = ", ".join(
            f"{name} {est[i] / n * 1e3:.2f}/{off[i] / n * 1e3:.2f}/{other[i] / n * 1e3:.2f}"
            for i, name in enumerate(PHASES)
            if off[i] > 0 or other[i] > 0
        )
        return (
            f"gil wait est ms/step in the critical window {crit / n * 1e3:.2f}; gil est/off-cpu/other cpu "
            f"ms/step by phase: {per or 'none'}"
        )

    def _gc_line(self, n: int) -> str:
        """The window's GC: per generation collections / total / max ms, gen-2 per minute and pause p99, GC ms per step
        by phase ("" when the hook is not installed and nothing was seen)."""
        now = self._clock()
        wall = max(now - self._gc_window_start, 1e-9)
        self._gc_window_start = now
        gc_, gen2, by_phase = self._gc, sorted(self._gc_gen2), self._gc_phase
        self._gc, self._gc_gen2, self._gc_phase = {}, [], [0.0] * len(PHASES)
        by_thread, self._gc_thread = self._gc_thread, {}
        if not self.gc_installed and not gc_:
            return ""
        gens = ", ".join(
            f"gen{g} {int(v[0])}/{v[1] * 1e3:.1f}/{v[2] * 1e3:.1f}" for g, v in sorted(gc_.items())
        )
        phases = ", ".join(
            f"{name} {by_phase[i] / n * 1e3:.2f}"
            for i, name in enumerate(PHASES)
            if by_phase[i] > 0
        )
        groups: Dict[
            str, Dict[int, List[float]]
        ] = {}  # thread kind (trailing numbers dropped) -> gen -> sums
        for (name, gen), v in by_thread.items():
            g = groups.setdefault(_thread_group(name) or "?", {}).setdefault(gen, [0, 0.0, 0.0])
            g[0] += v[0]
            g[1] += v[1]
            g[2] = max(g[2], v[2])
        ranked = sorted(groups.items(), key=lambda kv: -sum(v[1] for v in kv[1].values()))
        threads = " | ".join(
            f"{name} "
            + ", ".join(
                f"gen{gen} {int(v[0])}/{v[1] * 1e3:.1f}/{v[2] * 1e3:.1f}"
                for gen, v in sorted(gens_.items())
            )
            for name, gens_ in ranked[:8]
        )
        return (
            f"gc n/ms/max: {gens or 'none'}; gc gen2 per min {len(gen2) / wall * 60:.2f}, pause p99 "
            f"{_pct(gen2, 0.99) * 1e3:.1f} ms; gc ms/step by phase: {phases or 'none'}; "
            f"gc by thread n/ms/max: {threads or 'none'}"
        )

    def _thread_cpu_line(self) -> str:
        """CPU ms per wall second of this process's threads over the window, by thread name with its trailing numbers
        dropped, busiest first ("" on the first window, or without /proc)."""
        now, snap = self._clock(), _thread_cpu()
        if not snap:
            return ""
        prev, self._cpu0 = self._cpu0, (now, snap)
        if prev is None or now <= prev[0]:
            return ""
        wall = now - prev[0]
        groups: Dict[str, float] = {}
        for tid, (name, cpu) in snap.items():
            before = prev[1].get(tid)
            used = cpu - (before[1] if before is not None else 0.0)
            if used > 0:
                key = _thread_group(name)
                groups[key] = groups.get(key, 0.0) + used
        top = sorted(groups.items(), key=lambda kv: -kv[1])[:10]
        return "threads cpu ms/s: " + ", ".join(f"{k} {v / wall * 1e3:.0f}" for k, v in top)


class _SubTimer:
    __slots__ = ("_timer", "_name", "_t0", "_range")

    def __init__(self, timer: HostPhaseTimer, name: str) -> None:
        self._timer, self._name, self._t0, self._range = timer, name, 0.0, None

    def __enter__(self) -> "_SubTimer":
        if self._timer._ranges_on:
            self._range = _profiler_range(self._name)
        self._t0 = self._timer._clock()
        return self

    def __exit__(self, *exc) -> bool:
        self._timer.note_sub(self._name, self._timer._clock() - self._t0)
        if self._range is not None:
            self._range.__exit__(None, None, None)
            self._range = None
        return False


def _profiler_recording() -> bool:
    """Whether a torch profiler records now (read once per iteration, at ``begin``)."""
    try:
        import torch

        return bool(torch.autograd._profiler_enabled())
    except Exception:  # diagnostic only
        return False


def _profiler_range(name: str):
    """An entered ``torch.profiler.record_function(name)``, or None if it cannot be opened."""
    try:
        import torch

        rf = torch.profiler.record_function(name)
        rf.__enter__()
        return rf
    except Exception:  # diagnostic only
        return None


class Laps:
    """Consecutive named pieces of one stretch of code (``TLLM_HOST_PHASE_PREPARE_SUBS``): ``next(name)`` ends the
    piece in progress and starts ``name``; ``end()`` ends the last. Each piece is a sub-timer of the timer
    (``note_sub``), and a profiler range of the same name while a torch profiler records. Pieces cover the stretch
    without gaps, so they add up to the stretch's sub-timer (``forward.prepare_inputs``) up to the code before the
    first ``next`` and after ``end``."""

    __slots__ = ("_timer", "_name", "_t0", "_range")

    def __init__(self, timer: HostPhaseTimer) -> None:
        self._timer, self._name, self._t0, self._range = timer, None, 0.0, None

    def next(self, name: str) -> None:
        self.end()
        self._name = name
        self._range = _profiler_range(name) if self._timer._ranges_on else None
        self._t0 = self._timer._clock()

    def end(self) -> None:
        if self._name is None:
            return
        self._timer.note_sub(self._name, self._timer._clock() - self._t0)
        if self._range is not None:
            self._range.__exit__(None, None, None)
            self._range = None
        self._name = None


def _current_thread_name() -> str:
    """The running thread's Python name (a dict lookup; inside a gc callback: the thread that collects)."""
    return threading.current_thread().name


def _thread_group(name: str) -> str:
    """A thread's kind: its name without trailing numbers and separators ("kvpool-ctx-save-3" -> "kvpool-ctx-save")."""
    stripped = name.rstrip("0123456789-_ ")
    return stripped or name


def _thread_cpu() -> Dict[int, Tuple[str, float]]:
    """{native thread id: (Python thread name or the kernel's comm, CPU seconds)} of this process, from /proc."""
    import threading

    try:
        tick = os.sysconf("SC_CLK_TCK")
        names = {t.native_id: t.name for t in threading.enumerate() if t.native_id is not None}
        out = {}
        for entry in os.listdir("/proc/self/task"):
            try:
                with open(f"/proc/self/task/{entry}/stat") as f:
                    stat = f.read()
            except OSError:
                continue
            tid = int(entry)
            comm = stat[stat.index("(") + 1 : stat.rindex(")")]
            fields = stat[stat.rindex(")") + 2 :].split()
            out[tid] = (names.get(tid, comm), (int(fields[11]) + int(fields[12])) / tick)
        return out
    except (OSError, ValueError):
        return {}


def _default_log(msg: str) -> None:
    from tensorrt_llm.logger import logger

    logger.info(msg)


class CollectiveTimer:
    """Wraps the host collectives of one ``Distributed`` instance to charge their wall time to the timer's phase.

    Instance attributes shadow the class's methods, so only this object's calls are timed (the model engine's
    ``dist`` is timed only if it is the same object). ``uninstall`` restores the class methods.
    """

    NAMES: Tuple[str, ...] = (
        "tp_allgather",
        "tp_allgather_int64",
        "tp_cp_allgather",
        "tp_cp_allgather_int64",
        "allgather",
        "tp_gather",
        "tp_broadcast",
        "broadcast",
        "broadcast_int64",
        "tp_cp_broadcast",
        "tp_cp_broadcast_int64",
        "tp_allreduce",
        "allreduce",
        "barrier",
        "tp_barrier",
    )

    def __init__(
        self, dist: Any, timer: HostPhaseTimer, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.dist = dist
        self.timer = timer
        self._clock = clock
        self.installed: List[str] = []

    def install(self) -> List[str]:
        for name in self.NAMES:
            orig = getattr(self.dist, name, None)
            if orig is None or not callable(orig) or name in self.installed:
                continue
            setattr(self.dist, name, self._wrap(orig))
            self.installed.append(name)
        return list(self.installed)

    def uninstall(self) -> None:
        for name in self.installed:
            try:
                delattr(self.dist, name)
            except AttributeError:
                pass
        self.installed = []

    def _wrap(self, orig: Callable[..., Any]) -> Callable[..., Any]:
        timer, clock = self.timer, self._clock

        def timed(*args, **kwargs):
            t0 = clock()
            try:
                return orig(*args, **kwargs)
            finally:
                timer.note_collective(clock() - t0)

        timed.__wrapped__ = orig  # type: ignore[attr-defined]
        return timed


def from_env(rank: int, dist: Any = None, environ=os.environ) -> Optional[HostPhaseTimer]:
    """The timer the environment asks for (None when ``TLLM_HOST_PHASE_TIMING`` is unset or 0).

    With CUDA available and ``TLLM_HOST_PHASE_GPU_GAP`` not 0, the timer gets a ``GpuGapProbe`` on timing events;
    with ``TLLM_HOST_COLLECTIVE_TIMING=1`` and a ``dist``, the dist's host collectives are wrapped.
    """
    window = _env_int(environ, ENV_WINDOW, 0)
    if window <= 0:
        return None
    slow_ms = _env_float(environ, ENV_SLOW_MS, DEFAULT_SLOW_MS)
    slow_max = _env_int(environ, ENV_SLOW_MAX, DEFAULT_SLOW_MAX)
    probe = None
    if (environ.get(ENV_GPU_GAP, "1") or "1").strip() != "0":
        try:
            import torch

            if torch.cuda.is_available():
                probe = GpuGapProbe(
                    lambda: torch.cuda.Event(enable_timing=True),
                    capturing=torch.cuda.is_current_stream_capturing,
                )
        except Exception:  # diagnostic only: run without the probe
            probe = None
    stall_ms = _env_float(environ, ENV_STALL_MS, DEFAULT_STALL_MS)
    stall_max = _env_int(environ, ENV_STALL_MAX, STALL_MAX_PER_WINDOW)
    if stall_max < 0:
        raise ValueError(f"{ENV_STALL_MAX} must be >= 0, got {stall_max}")
    gil = (environ.get(ENV_GIL, "0") or "0").strip()
    if gil not in ("0", "1"):
        raise ValueError(f"{ENV_GIL} must be 0 or 1, got {gil!r}")
    prepare_subs = (environ.get(ENV_PREPARE_SUBS, "0") or "0").strip()
    if prepare_subs not in ("0", "1"):
        raise ValueError(f"{ENV_PREPARE_SUBS} must be 0 or 1, got {prepare_subs!r}")
    timer = HostPhaseTimer(
        window,
        slow_ms=slow_ms,
        slow_max=slow_max,
        rank=rank,
        gap_probe=probe,
        stall_ms=max(stall_ms, 0.0),
        gil=gil == "1",
        stall_max=stall_max,
    )
    timer.prepare_subs = prepare_subs == "1"
    timer.install_gc()
    wrapped: List[str] = []
    if dist is not None and (environ.get(ENV_COLLECTIVES, "0") or "0").strip() == "1":
        wrapped = CollectiveTimer(dist, timer).install()
    timer._log(
        f"host-phase timing on: window {window} iterations, slow window > {slow_ms:g} ms (at most {slow_max} "
        f"lines per window), stall lines > {stall_ms:g} ms (at most {stall_max} per "
        f"window), gc timed, gil per phase "
        f"{'on' if gil == '1' else 'off'}, gpu gap probe "
        f"{'on' if probe is not None else 'off'}, collectives timed {','.join(wrapped) if wrapped else 'none'}, "
        f"prepare pieces and profiler ranges {'on' if timer.prepare_subs else 'off'}"
    )
    return timer
