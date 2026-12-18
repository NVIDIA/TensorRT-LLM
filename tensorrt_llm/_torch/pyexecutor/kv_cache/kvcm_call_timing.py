# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wall and thread-CPU time of the KV cache manager V2 calls on the executor thread (diagnostic, default off).

``TLLM_KVCM_CALL_TIMING=<slow_ms>`` (0 or unset: off) times the C++ calls the executor makes inside the
step-start critical window: the admission ``resize`` of a disagg generation request (``admit``), the per-step
generation growth ``resize`` (``grow``), the update rewind ``resize`` (``rewind``) and ``close`` (``close``); and on
a context server ``create_kv_cache`` with its reuse match (``create``), ``resume`` (``resume``), the per-chunk
``resize`` (``ctx_chunk``), the connector-prefix ``resize`` (``ctx_prefix``), ``commit`` into the reuse tree
(``commit``) and the history ``resize`` after a chunk (``ctx_history``). The Python page-priority callback the core
calls once per new page (block reuse with ``swa_endpoint_rewind_tokens``) is counted and timed as ``prio_cb``
(its Python body only; the core's GIL re-acquisition around each call is inside the enclosing call's time).
A call slower than ``slow_ms`` is logged with its wall time, the thread's CPU time and context switches during
the call, and the cache's block count; every ``TLLM_KVCM_CALL_TIMING_EVERY`` timed calls (default 4000) one
summary line per kind is logged.

Reading it: wall close to CPU means the call itself worked that long. Wall well above CPU means the thread
waited (for the GIL once the call returned, for the manager lock, or for a core): voluntary context switches
point to the GIL or a lock, involuntary ones to preemption.

``TLLM_KVCM_CALL_TIMING_THREADS=1`` also reads every thread's CPU time (``/proc/self/task``) around the
admission and close calls and names, for a slow one, the threads that ran meanwhile: who held the GIL or the
cores while the executor thread waited. The reads happen outside the timed region but inside the step.
"""

from __future__ import annotations

import os
import resource
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

ENV = "TLLM_KVCM_CALL_TIMING"
ENV_EVERY = "TLLM_KVCM_CALL_TIMING_EVERY"
ENV_THREADS = "TLLM_KVCM_CALL_TIMING_THREADS"
DEFAULT_EVERY = 4000
KINDS = (
    "admit",
    "grow",
    "rewind",
    "close",
    "create",
    "resume",
    "ctx_chunk",
    "ctx_prefix",
    "commit",
    "ctx_history",
)
# Kinds whose calls can be long enough for a context switch to matter (the per-step kinds read
# only the two clocks).
_SWITCH_KINDS = ("admit", "close", "create", "resume", "ctx_chunk", "ctx_prefix", "commit")


_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def thread_cpu_ticks() -> Dict[int, Tuple[str, int]]:
    """{tid: (name, utime + stime in clock ticks)} of this process's threads ({} without /proc)."""
    out: Dict[int, Tuple[str, int]] = {}
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/stat", "rb") as f:
                stat = f.read()
        except OSError:
            continue
        # comm is in parentheses and may contain spaces; utime and stime are fields 14 and 15.
        lpar, rpar = stat.find(b"("), stat.rfind(b")")
        fields = stat[rpar + 2 :].split()
        try:
            ticks = int(fields[11]) + int(fields[12])
            out[int(tid)] = (stat[lpar + 1 : rpar].decode(errors="replace"), ticks)
        except (IndexError, ValueError):
            continue
    return out


def busiest_threads(
    before: Dict[int, Tuple[str, int]],
    after: Dict[int, Tuple[str, int]],
    skip_tid: int,
    top: int = 4,
) -> str:
    """``name/tid:ms`` of the threads other than ``skip_tid`` that used the most CPU between two
    reads; a Python thread is named by its ``threading`` name."""
    py_names = {t.native_id: t.name for t in threading.enumerate() if t.native_id is not None}
    deltas = []
    for tid, (name, ticks) in after.items():
        if tid == skip_tid:
            continue
        used = ticks - before.get(tid, (name, ticks))[1]
        if used > 0:
            deltas.append((used, f"{py_names.get(tid, name)}/{tid}"))
    deltas.sort(reverse=True)
    parts = [f"{label}:{used * 1000 // _CLK_TCK}ms" for used, label in deltas[:top]]
    return ",".join(parts) or "none"


def _pct(sorted_values: List[float], q: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(q * (len(sorted_values) - 1) + 0.5))]


class KvcmCallTimer:
    """Times ``fn(*args)`` per kind and logs slow calls and periodic summaries."""

    def __init__(
        self,
        slow_ms: float,
        every: int = DEFAULT_EVERY,
        log: Optional[Callable[[str], None]] = None,
        rank: Optional[int] = None,
        threads: bool = False,
    ) -> None:
        if slow_ms <= 0:
            raise ValueError("slow_ms must be positive")
        self.slow_ns = int(slow_ms * 1e6)
        self.every = max(1, int(every))
        self._log = log
        self._tag = "" if rank is None else f" rank={rank}"
        # kind -> [(wall_ns, cpu_ns, blocks)]
        self._samples: Dict[str, List[Tuple[int, int, int]]] = {k: [] for k in KINDS}
        self._num_timed = 0
        self.num_slow = 0
        self.threads = bool(threads)
        # Priority callback: calls, total and largest time (ns) since the last flush.
        self._cb = [0, 0, 0]

    def _emit(self, line: str) -> None:
        if self._log is None:
            from tensorrt_llm.logger import logger

            self._log = logger.info
        self._log(line)

    def wrap_priority_callback(self, fn: Callable[[int, Any], int]) -> Callable[[int, Any], int]:
        """``fn`` with each call counted and timed (summarized as ``prio_cb`` at every flush)."""
        cb = self._cb
        clock = time.perf_counter_ns

        def timed(ordinal: int, life_cycle: Any) -> int:
            t0 = clock()
            try:
                return fn(ordinal, life_cycle)
            finally:
                dt = clock() - t0
                cb[0] += 1
                cb[1] += dt
                if dt > cb[2]:
                    cb[2] = dt

        return timed

    def call(self, kind: str, kv_cache: Any, fn: Callable[..., Any], *args: Any) -> Any:
        """``fn(*args)`` timed as ``kind``; ``kv_cache`` gives the block count (read before a close; None: the
        call's result is the cache, as for ``create``)."""
        switches = kind in _SWITCH_KINDS
        blocks = int(kv_cache.num_blocks) if kind == "close" else -1
        result = None
        threads0 = thread_cpu_ticks() if switches and self.threads else None
        ru0 = resource.getrusage(resource.RUSAGE_THREAD) if switches else None
        cpu0 = time.thread_time_ns()
        wall0 = time.perf_counter_ns()
        try:
            result = fn(*args)
            return result
        finally:
            wall = time.perf_counter_ns() - wall0
            cpu = time.thread_time_ns() - cpu0
            ru1 = resource.getrusage(resource.RUSAGE_THREAD) if switches else None
            if kind != "close":
                cache = kv_cache if kv_cache is not None else result
                blocks = int(cache.num_blocks) if cache is not None else -1
            self._samples.setdefault(kind, []).append((wall, cpu, blocks))
            if wall > self.slow_ns:
                self.num_slow += 1
                csw = ""
                if ru0 is not None and ru1 is not None:
                    csw = (
                        f" vol_csw {ru1.ru_nvcsw - ru0.ru_nvcsw}"
                        f" invol_csw {ru1.ru_nivcsw - ru0.ru_nivcsw}"
                    )
                if threads0 is not None:
                    after = thread_cpu_ticks()
                    others = busiest_threads(threads0, after, threading.get_native_id())
                    csw += f" others {others}"
                self._emit(
                    f"kvcm-call slow{self._tag} {kind}: wall {wall / 1e6:.2f} ms"
                    f" cpu {cpu / 1e6:.2f} ms blocks {blocks}{csw}"
                )
            self._num_timed += 1
            if self._num_timed % self.every == 0:
                self.flush()

    def summary(self) -> List[str]:
        """One line per kind with calls since the last flush."""
        lines = []
        for kind, samples in self._samples.items():
            if not samples:
                continue
            walls = sorted(s[0] / 1e3 for s in samples)
            cpus = sorted(s[1] / 1e3 for s in samples)
            mean_blocks = sum(s[2] for s in samples) / len(samples)
            lines.append(
                f"kvcm-call summary{self._tag} {kind}: n {len(samples)}"
                f" wall_us mean {sum(walls) / len(walls):.1f} p50 {_pct(walls, 0.5):.1f}"
                f" p90 {_pct(walls, 0.9):.1f} max {walls[-1]:.1f}"
                f" | cpu_us mean {sum(cpus) / len(cpus):.1f} p50 {_pct(cpus, 0.5):.1f}"
                f" p90 {_pct(cpus, 0.9):.1f} max {cpus[-1]:.1f} | blocks mean {mean_blocks:.0f}"
            )
        calls, total, largest = self._cb
        if calls:
            lines.append(
                f"kvcm-call summary{self._tag} prio_cb: n {calls} mean_us {total / calls / 1e3:.2f}"
                f" total_ms {total / 1e6:.1f} max_us {largest / 1e3:.1f}"
            )
        return lines

    def flush(self) -> None:
        for line in self.summary():
            self._emit(line)
        for samples in self._samples.values():
            samples.clear()
        self._cb[:] = [0, 0, 0]


def from_env(rank: Optional[int] = None) -> Optional[KvcmCallTimer]:
    """The timer configured by ``TLLM_KVCM_CALL_TIMING`` (None when it is unset or 0)."""
    raw = os.environ.get(ENV, "")
    try:
        slow_ms = float(raw) if raw else 0.0
    except ValueError:
        slow_ms = 0.0
    if slow_ms <= 0:
        return None
    every = int(os.environ.get(ENV_EVERY, "") or DEFAULT_EVERY)
    threads = os.environ.get(ENV_THREADS, "") == "1"
    return KvcmCallTimer(slow_ms, every=every, rank=rank, threads=threads)
