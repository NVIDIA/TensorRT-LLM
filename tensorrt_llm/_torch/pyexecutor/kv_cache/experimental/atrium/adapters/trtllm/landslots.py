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
"""A landing's fresh slots: ready pages kept for them (``LandReserve``) and how long landings waited for their slots.

A landing's fresh slots are the pool's recycled ones, ready once their last users are done. In the window pool those
users are mostly work still queued: a launch-ahead executor's commits free pages that its queued forward reads. A
landing copy into such a slot waits for that forward. The FA side has a way out: with TRTLLM_ATRIUM_PREFREE_READY=1 a
landing evicts ahead what the ready free slots do not cover, and an evicted page sits at rest in the tree, long done.
The window pool is small and holds few pages at rest, so there is little to evict ahead there, and landings waited for
their window slots (measured window-class slot wait p99 1.70 s).

TRTLLM_ATRIUM_LAND_RESERVE=1 (opt-in; where requests land, ``caps.SWITCHES``) keeps ready pages on hand:
- The pool thread borrows pages ahead as external pages, so nobody else takes them. It borrows on a stream of its own
  (a CUDA stream of its own with TRTLLM_ATRIUM_OWN_STREAMS=1, ``mover/streams.py``) and records an event there. The
  pages count as ready once that event is done, i.e. once their previous users have finished.
- Just before a landing allocates, ``give`` returns up to its need of ready pages to the free list.
  - With the engine's ready-first order (TLLM_KV_CACHE_MANAGER_V2_READY_FIRST=1), the allocation takes them first.
  - Without it, ``give`` first sweeps the free slots out and returns them behind the ready pages, so the ready pages
    lead the manager's free order.
- Sizing, per layer group:
  - the landings' page rate x the borrow-to-ready time x 1.3;
  - at least ``burst`` landings' need (TRTLLM_ATRIUM_LAND_RESERVE_BURST_WIN, default 4; _BURST_FA, default 1);
  - at most ``max_frac`` of the pool (TRTLLM_ATRIUM_LAND_RESERVE_MAX_FRAC, 0.15).
- It refills ``slice_pages`` per borrow while the pool keeps two chunks of room above its resume floor. Below one chunk
  it gives every ready page back, so the executor's chunks come first.
- Layer groups: TRTLLM_ATRIUM_LAND_RESERVE_GROUPS, "win" by default (the window groups); "fa,win" adds the FA groups.
  The FA side is covered by prefree ready-first already.
- The pages it holds are out of the reuse tree. That is its cost: the window pages (snapshots) that room would hold.

A reserve of ready pages for landings, with a burst floor.
"""

import functools
import math
import os
from typing import Callable, Dict, List, Optional

from .seam import PRIORITY_MAX, _check, _cudart, destroy_event, record_event
from .rankstats import _Lat

__all__ = ["LandReserve", "attach", "count_slot_wait", "line"]

#: below this many free slots a non-ready-first ``give`` sweeps them behind the ready pages; above, it does not (their
#: head is old, and the sweep costs more than it saves)
SWEEP_MAX = 4096


def event_done(event) -> bool:
    rt = _cudart()
    err = rt.cudaEventQuery(event)
    err = err[0] if isinstance(err, tuple) else err
    if err == rt.cudaError_t.cudaErrorNotReady:
        return False
    _check(err, "cudaEventQuery")
    return True


class LandReserve:
    """Ready pages for landings, per layer group (see the module doc). One thread, the pool thread, calls ``pump`` and
    ``give`` (a landing's allocation runs there)."""

    def __init__(self, seam, make_stream: Callable, chunk_pages: Callable[[], int], resume_util: float,
                 groups: List[int], burst: Optional[Dict[int, float]] = None, max_frac: float = 0.15,
                 slice_pages: int = 256, min_pages: int = 0, ready_first: bool = False, every_s: float = 0.02):
        self.seam = seam
        self._obj = make_stream()  # (kept: the stream lives as long as the reserve)
        self.stream = int(self._obj.cuda_stream)
        self.chunk_pages = chunk_pages  # (the executor's chunk in pages, read when used: the connector may set it late)
        self.resume_util = float(resume_util)
        self.burst = {int(k): float(v) for k, v in (burst or {}).items()}
        self.max_frac = float(max_frac)
        self.slice_pages = max(1, int(slice_pages))
        self.min_pages = max(0, int(min_pages))
        #: the engine hands its ready free slots out first: a ready page given back is taken first, no sweep needed
        self.ready_first = bool(ready_first)
        self.every_s = float(every_s)
        self.ready: Dict[int, List[int]] = {int(lg): [] for lg in groups}
        self.pending: Dict[int, list] = {lg: [] for lg in self.ready}  # [(tags, event, t borrowed)]
        self.target: Dict[int, int] = {lg: self.min_pages for lg in self.ready}
        self._need = {lg: 0 for lg in self.ready}  # pages the landings asked for since the last rate update
        self.rate = {lg: 0.0 for lg in self.ready}  # pages / s (EWMA)
        self.per_landing = {lg: 0.0 for lg in self.ready}  # pages one landing asks for (EWMA)
        self.lag_s = 0.5  # borrow to ready (EWMA)
        self.lag = _Lat()  # borrow-to-ready times (ms)
        self._t = self._t_rate = None
        self.c: Dict[str, int] = {k: 0 for k in ("give_full", "give_part", "give_none", "give_skip_free", "given",
                                                 "swept", "sweep_race", "borrowed", "refused", "drained")}

    def pages(self, lg: int) -> int:
        return len(self.ready[lg]) + sum(len(t) for t, _, _ in self.pending[lg])

    def _rooms(self) -> Dict[int, tuple]:
        """Per layer group: free + evictable pages above the resume floor, and the pool's size."""
        stats = self.seam.mgr.get_storage_statistics(0)
        out = {}
        for g in self.seam.layout.groups:
            if g.layer_group_id in self.ready:
                s = stats[g.pool_group]
                floor = int(math.ceil((1.0 - self.resume_util) * int(s.total)))
                out[g.layer_group_id] = (int(s.free) + int(s.evictable) - floor, int(s.total))
        return out

    def pump(self, now: float) -> None:
        """Every ``every_s`` at most: pages whose borrow is done become ready; then each group is refilled towards its
        target, or given back when the pool has less than a chunk of room."""
        if self._t is not None and now - self._t < self.every_s:
            return
        self._t = now
        self.seam.bind_thread()
        for lg, pend in self.pending.items():
            keep = []
            for tags, ev, t0 in pend:
                if event_done(ev):
                    destroy_event(ev)
                    self.ready[lg].extend(tags)
                    self.lag_s += 0.1 * ((now - t0) - self.lag_s)
                    self.lag.add((now - t0) * 1e3)
                else:
                    keep.append((tags, ev, t0))
            self.pending[lg] = keep
        if self._t_rate is None or now - self._t_rate >= 0.5:
            dt = 0.5 if self._t_rate is None else now - self._t_rate
            self._t_rate = now
            for lg in self.rate:
                self.rate[lg] += 0.2 * (self._need[lg] / dt - self.rate[lg])
                self._need[lg] = 0
        chunk = int(self.chunk_pages())
        for lg, (room, total) in self._rooms().items():
            want = max(self.min_pages, int(self.rate[lg] * self.lag_s * 1.3),
                       int(self.per_landing[lg] * self.burst.get(lg, 1.0)))
            self.target[lg] = want = min(want, int(self.max_frac * total))
            if room < chunk and self.ready[lg]:
                self.drain(lg)  # (the executor's chunks first)
                continue
            n = min(self.slice_pages, want - self.pages(lg), room - 2 * chunk)
            if n <= 0:
                continue
            tags = list(self.seam.mgr.borrow_external_pages(lg, int(n), 0, PRIORITY_MAX + 1, self.stream))
            if len(tags) != int(n):
                if tags:
                    self.seam.mgr.release_external_pages(tags, 0)
                self.c["refused"] += 1
                continue
            self.pending[lg].append((tags, record_event(self.stream), now))
            self.c["borrowed"] += len(tags)

    def give(self, lg: int, need: int) -> int:
        """Just before a landing's allocation of ``need`` slots of layer group ``lg``: up to that many ready pages go
        back to the free list, on no stream (each keeps its own ready event, done). With the engine's ready-first order
        the allocation takes them first; without it the free slots are swept out first and given back behind them
        (KVCM's free list hands out its ready head first). Returns the pages given."""
        need = int(need)
        if need <= 0 or lg not in self.ready:
            return 0
        self._need[lg] += need
        pl = self.per_landing[lg]  # (the first landing sets it: an average from zero would size the reserve late)
        self.per_landing[lg] = float(need) if pl == 0.0 else pl + 0.2 * (need - pl)
        ready = self.ready[lg]
        if not ready:
            self.c["give_none"] += 1
            return 0
        mgr = self.seam.mgr
        self.seam.bind_thread()
        swept = []
        if not self.ready_first:
            free = self.seam.free_slots()[lg]
            if free > SWEEP_MAX:
                self.c["give_skip_free"] += 1
                return 0
            swept = list(mgr.borrow_external_pages(lg, int(free), 0, 0, 0)) if free > 0 else []
            if free > 0 and not swept:
                self.c["sweep_race"] += 1  # (the executor took some meanwhile: given back behind them)
        k = min(need, len(ready))
        give, self.ready[lg] = ready[:k], ready[k:]
        for tags in (give, swept):
            for a in range(0, len(tags), self.slice_pages):
                mgr.release_external_pages(tags[a: a + self.slice_pages], 0)
        self.c["given"] += k
        self.c["swept"] += len(swept)
        self.c["give_full" if k >= need else "give_part"] += 1
        return k

    def drain(self, lg: Optional[int] = None) -> int:
        """Give every ready page back (``lg``: of that group only; pending ones stay until ready)."""
        n = 0
        for g in ([lg] if lg is not None else list(self.ready)):
            tags, self.ready[g] = self.ready[g], []
            for a in range(0, len(tags), self.slice_pages):
                self.seam.mgr.release_external_pages(tags[a: a + self.slice_pages], 0)
            n += len(tags)
        self.c["drained"] += n
        return n

    def close(self) -> None:
        self.seam.bind_thread()
        for lg, pend in self.pending.items():
            for tags, ev, _ in pend:
                self.seam.mgr.release_external_pages(tags, 0)
                destroy_event(ev)
            self.pending[lg] = []
        self.drain()


def _env_on(env, name: str, default: str = "0") -> bool:
    return (env.get(name, default) or default).strip() == "1"


def attach(backend, caps, role: str, chunk_tokens: Callable[[], int], make_stream=None,
           environ=None) -> Optional[LandReserve]:
    """TRTLLM_ATRIUM_LAND_RESERVE=1 where requests land (``caps.lands``; without a record, a context rank): a reserve
    on the backend's seam, whose landings' allocations it gives ready pages first. ``chunk_tokens``: the executor's
    chunk, read when used. None when off, idle here, or on a backend without a seam."""
    env = os.environ if environ is None else environ
    seam = getattr(backend, "seam", None)
    lands = role == "ctx" if caps is None else (caps.lands and caps.pool_thread_pages)
    if not _env_on(env, "TRTLLM_ATRIUM_LAND_RESERVE") or seam is None or not lands:
        return None
    if make_stream is None:
        from ...mover.streams import make_stream as _make

        make_stream = functools.partial(_make, backend.device)  # (a CUDA stream of its own with OWN_STREAMS)
    names = {x.strip() for x in env.get("TRTLLM_ATRIUM_LAND_RESERVE_GROUPS", "win").split(",")}
    groups = [g.layer_group_id for g in seam.layout.groups if ("win" if g.window is not None else "fa") in names]
    burst = {g.layer_group_id: float(env.get("TRTLLM_ATRIUM_LAND_RESERVE_BURST_WIN", "4") or 4) if g.window is not None
             else float(env.get("TRTLLM_ATRIUM_LAND_RESERVE_BURST_FA", "1") or 1) for g in seam.layout.groups}
    r = LandReserve(seam, make_stream, lambda: int(chunk_tokens()) // seam.tpb,
                    float(getattr(backend, "resume_util", 1.0)), groups, burst=burst,
                    max_frac=float(env.get("TRTLLM_ATRIUM_LAND_RESERVE_MAX_FRAC", "0.15")),
                    slice_pages=int(env.get("TRTLLM_ATRIUM_LAND_RESERVE_SLICE", "256")),
                    min_pages=int(env.get("TRTLLM_ATRIUM_LAND_RESERVE_MIN_PAGES", "0")),
                    ready_first=_env_on(env, "TLLM_KV_CACHE_MANAGER_V2_READY_FIRST"))
    seam.reserve = r
    return r


def count_slot_wait(lat, counters, rs, fa_lg: int, ms: float, reserve=None) -> None:
    """A landing's slot wait, split by whether its allocation evicted ahead (prefree: free slots were short) and in
    which layer group (FA / window): which pool's recycled pages keep landings waiting for the executor's step. With a
    reserve, also by the layer groups it was given ready pages in."""
    def kind(d):
        return "none" if not d else "+".join("fa" if lg == fa_lg else "win" for lg in sorted(d))

    k = kind(getattr(rs, "prefreed", None) or {})
    lat[f"slot_wait_prefree_{k}"].add(ms)
    counters[f"landing_prefree_{k}"] += 1
    if reserve is not None:
        k = kind(getattr(rs, "reserved", None) or {})
        lat[f"slot_wait_reserve_{k}"].add(ms)
        counters[f"landing_reserve_{k}"] += 1


def line(reserve, fmt: Callable[[str], str]) -> str:
    """The reserve's part of the rank's stats line ("" without one): per group ready / pending / target pages and the
    landings' page rate, the borrow-to-ready time (EWMA; p50 / p99 / max ms), its counters, and the slot waits of the
    landings it gave pages to or not (``fmt``: the line's percentile format of a latency key)."""
    if reserve is None:
        return ""
    groups = " ".join(f"{lg} {len(reserve.ready[lg])}/{reserve.pages(lg) - len(reserve.ready[lg])}/"
                      f"{reserve.target[lg]} rate {reserve.rate[lg]:.0f}/s" for lg in reserve.ready)
    x = reserve.lag.summary()
    lag = f"{x['p50']:.1f}/{x['p99']:.1f}/{x['max']:.1f}" if x["n"] else "-"
    waits = " ".join(f"{k} {fmt(f'slot_wait_reserve_{k}')}" for k in ("none", "win", "fa", "win+fa"))
    return (f" | reserve {groups} lag_s {reserve.lag_s:.3f} lag {lag} "
            + " ".join(f"{k} {v}" for k, v in reserve.c.items()) + f" slot_wait_by_reserve {waits}")
