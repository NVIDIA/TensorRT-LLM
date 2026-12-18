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
"""Python GC aligned across the lockstep ranks (TLLM_EXECUTOR_GC_ALIGNED=1, default off).

Why: under attention DP the ranks meet at every collective. An automatic collection -- triggered by whichever thread of
a rank allocates past the threshold, the pool's background threads most of all -- holds the GIL and stops that rank's
executor thread; the other ranks wait for it at the next collective (measured: the ctx's prep.dp_counts 27.9 ms a
forward against off's 5.0, about 90 % of the extra wait in forwards whose last rank was collecting).

What: at the end of warmup, one full collection, gc.freeze() (the objects alive then -- the model, the KV cache manager,
the pool's tables -- leave every generation) and gc.disable(): no thread triggers a collection any more. Then every rank
collects at the same iterations, where its executor thread waits for the previous step's GPU anyway (`in_gap`, called
just before that wait): generation 0 every iteration, 1 every `gen1_every`, 2 every `gen2_every` -- decided by the
iteration number alone, the same on every rank of the lockstep group. A due collection whose GPU already finished (no
gap: collecting there would lengthen the step) waits for the next gap, at most `max_defer` iterations, then runs anyway
(counted `forced_no_gap`). The guard: generation 0's count past `max_count` (objects allocated since the last
collection) or the process's RSS `rss_gib` above its level at the end of warmup makes the next gap a full one (counted
`guard_gen2`); an executor that runs no iteration for `idle_s` (nothing to wait for: a quiet server) has the guard's
thread collect generation 0 (counted `idle_collects`) -- the background threads' garbage never grows without bound.
"""

import os
import threading
import time
from typing import Callable, Dict, Optional

GC_ALIGNED_ENV = "TLLM_EXECUTOR_GC_ALIGNED"
#: integers / floats (unset: the defaults below)
GC_ALIGNED_KNOBS = {
    key: f"{GC_ALIGNED_ENV}_{key.upper()}"
    for key in ("gen1_every", "gen2_every", "max_defer", "max_count", "rss_gib", "idle_s")
}
DEFAULTS = {
    "gen1_every": 10,
    "gen2_every": 1000,
    "max_defer": 8,
    "max_count": 2_000_000,
    "rss_gib": 8.0,
    "idle_s": 30.0,
}


def _rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def options_from_env(environ=os.environ) -> Optional[dict]:
    """The aligned GC's options, or None when GC_ALIGNED_ENV is not 1 (0 / unset: off; anything else refused)."""
    raw = (environ.get(GC_ALIGNED_ENV, "0") or "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{GC_ALIGNED_ENV} must be 0 or 1, got {raw!r}")
    if raw == "0":
        return None
    out = dict(DEFAULTS)
    for key, env in GC_ALIGNED_KNOBS.items():
        v = (environ.get(env, "") or "").strip()
        if v:
            out[key] = type(DEFAULTS[key])(float(v)) if isinstance(DEFAULTS[key], int) else float(v)
            if out[key] <= 0:
                raise ValueError(f"{env} must be positive, got {v!r}")
    return out


class GcAligned:
    """See the module doc. `gc_module`, `clock`, `rss` and `start_thread` are the tests' seams."""

    def __init__(
        self,
        *,
        gen1_every: int,
        gen2_every: int,
        max_defer: int,
        max_count: int,
        rss_gib: float,
        idle_s: float,
        gc_module=None,
        clock: Callable[[], float] = time.monotonic,
        rss: Callable[[], int] = _rss_bytes,
        start_thread: bool = True,
    ):
        if gc_module is None:
            import gc as gc_module
        self.gc = gc_module
        self.gen1_every, self.gen2_every, self.max_defer = (
            int(gen1_every),
            int(gen2_every),
            int(max_defer),
        )
        self.max_count, self.rss_limit, self.idle_s = (
            int(max_count),
            int(rss_gib * (1 << 30)),
            float(idle_s),
        )
        self.clock, self.rss = clock, rss
        self.counts: Dict[str, int] = dict.fromkeys(
            ("gen0", "gen1", "gen2", "deferred", "forced_no_gap", "guard_gen2", "idle_collects"), 0
        )
        self.ms: Dict[str, float] = dict.fromkeys(("gen0", "gen1", "gen2", "max"), 0.0)
        self._lock = (
            threading.Lock()
        )  # one collection at a time (the executor's or the guard thread's)
        self._due = -1  # the generation due and not collected yet (-1: none)
        self._deferred = 0
        self._guard = False
        self._base_rss = 0
        self._last = clock()
        self._stop = threading.Event()
        self.started = False
        self._thread = None
        self._start_thread = start_thread

    @classmethod
    def from_env(cls, environ=os.environ, **seams) -> Optional["GcAligned"]:
        opts = options_from_env(environ)
        return None if opts is None else cls(**opts, **seams)

    def start(self) -> None:
        """At the end of warmup (once): a full collection, freeze, disable; the guard's idle thread."""
        if self.started:
            return
        self.gc.collect()
        self.gc.freeze()
        self.gc.disable()
        self._base_rss = self.rss()
        self._last = self.clock()
        self.started = True
        if self._start_thread:
            self._thread = threading.Thread(
                target=self._idle_loop, name="gc-aligned-guard", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _generation_due(self, iteration: int) -> int:
        if self.gen2_every and iteration % self.gen2_every == 0:
            return 2
        if self.gen1_every and iteration % self.gen1_every == 0:
            return 1
        return 0

    def in_gap(self, iteration: int, busy: Callable[[], bool]) -> Optional[int]:
        """Just before the executor waits for the previous step's GPU (`busy()`: it is still running). Returns the
        generation collected, or None. The same `iteration` on every rank of the lockstep group: the same decision."""
        if not self.started:
            return None
        gen = max(self._due, self._generation_due(iteration))
        if self._guard or self.gc.get_count()[0] > self.max_count or self._rss_over():
            if not self._guard:
                self._guard = True
            gen = 2
        try:
            gap = bool(busy())
        except Exception:  # noqa: BLE001 - an event that cannot say: as no gap
            gap = False
        if not gap and self._deferred < self.max_defer:
            self._due = gen
            self._deferred += 1
            self.counts["deferred"] += 1
            return None
        if not gap:
            self.counts["forced_no_gap"] += 1
        if self._guard:
            self.counts["guard_gen2"] += 1
        self._collect(gen)
        self._due, self._deferred, self._guard = -1, 0, False
        return gen

    def _rss_over(self) -> bool:
        return (
            self.rss_limit > 0
            and self._base_rss > 0
            and self.rss() - self._base_rss > self.rss_limit
        )

    def _collect(self, gen: int) -> None:
        with self._lock:
            t0 = time.perf_counter()
            self.gc.collect(gen)
            ms = (time.perf_counter() - t0) * 1e3
            self.counts[f"gen{gen}"] += 1
            self.ms[f"gen{gen}"] += ms
            self.ms["max"] = max(self.ms["max"], ms)
            self._last = self.clock()

    def _idle_loop(self) -> None:
        while not self._stop.wait(min(5.0, self.idle_s)):
            self.idle_tick()

    def idle_tick(self) -> bool:
        """The guard thread: no collection for `idle_s` (no iteration ran) -- collect generation 0 here."""
        if self.clock() - self._last < self.idle_s:
            return False
        self._collect(0)
        self.counts["idle_collects"] += 1
        return True

    def stats(self) -> dict:
        return dict(
            self.counts,
            ms={k: round(v, 1) for k, v in self.ms.items()},
            rss_gib=round(self.rss() / (1 << 30), 2),
            rss_base_gib=round(self._base_rss / (1 << 30), 2),
        )


__all__ = ["GC_ALIGNED_ENV", "GC_ALIGNED_KNOBS", "DEFAULTS", "GcAligned", "options_from_env"]
