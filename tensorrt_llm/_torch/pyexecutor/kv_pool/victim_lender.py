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
"""Victim pages, the lender's side: a context rank lends its free KV pages to the directory's victims (victim.py has
the directory's side). Off unless TRTLLM_KV_POOL_VICTIM=1: start_ctx_pool makes
one then, and CtxPool.note_iteration ticks it once an executor iteration.

The mechanism is the KV cache manager v2's external pages (C++). A borrowed slot is
HELD -- never revoked -- while this rank copies a victim into it; then it is queued at priority P_VICTIM (80: above
the reuse tree's 35, so the rank's allocations take its duplicate tree pages first), and an allocation that needs it
takes it back at once (no write-out, no wait) and reports it (`take_revoked_external_pages`). A borrow's floor is
P_VICTIM too: it takes free slots and evictable pages below 80 (tree pages), never another victim.
Every slot has a generation word in host memory that moves (+1) before the slot can hold anything else. A reader on any
machine reads the word before and after the pages and keeps the bytes only if both equal the value the directory
answered (and the writer signatures match): a slot taken back reads as a miss, never as other bytes.

Everything runs on the executor thread, in `tick`, and none of it may lengthen a step:
- the source, once, at the pool's start (`start`, from PyExecutor right after the KV cache layout's registration:
  nothing is made, mapped or registered while serving): the NIXL agent for readers (gen_side.NixlGenSource: UCX rc
  on the VF rails; this rank's KV pool spans as VRAM and the generation words of both pool groups as DRAM), and
  `lend_source` tells the directory (victim_source: the agent, the spans, per group the slot
  regions -- slot s of region r at base + stride x s --, page bytes and gens). Nothing is lent before;
- revocations since the last tick: `victim_lost`;
- the directory's `victim_free`: those slots go back (`release_external_pages`);
- finished copies: their slots are queued (`unhold_external_pages`) and every move answers `victim_landed` with each
  page's (slot, generation, tag); copies that failed give their slots back and answer ok false;
- the directory's `victim_move`s, paced: at most `max_inflight` submissions in flight, and per step ONE batched
  submission on the lender's own copy stream -- never the compute stream, never waited for -- of at most
  `step_bytes` of pages, and no further move once the tick took `step_ms` on the executor thread (the rest wait for
  the next step). A move's slots are all borrowed HELD when it starts; its pages go in chunks, the moves begun first
  first, the step's budget left over to the next ones, so a move of any size costs a step at most `step_bytes` of
  planning and copies (one 6,242-page move planned whole took 71 ms on the executor thread). It lands --
  unheld, answered `victim_landed`, readable -- only once its last chunk's copies ran; a chunk that failed stops it:
  its slots go back and it answers ok false, nothing of it lent. `whole_moves` (the old way, for an A/B): whole moves
  up to `step_bytes`, one larger move alone in its step. The KV cache manager is called once per object (borrow, slot
  ids) and once per step for the moves that landed (unhold); a page costs no call, only arithmetic. A move whose slots
  cannot all be borrowed answers ok false and keeps nothing (counted victim_offer_miss: the offer counted pages it
  could not take); a move whose deadline (`timeout_s` after it came) passed -- still queued or begun -- answers ok
  false, its slots given back, nothing of it lent (counted victim_move_expired_dropped): the directory gave it up and
  unpinned the host copies, and its deadline already covers this lender's queue and steps (victim.py), so copying it
  late only delays the moves behind it (otherwise they time out, each answered late);
- the offer (with this rank's step time: the p90 of the interval between ticks, and `step_bytes` -- the directory
  sets a move's deadline by them): per pool group what a borrow at the floor may take -- free slots plus evictable
  pages less this rank's
  own queued victims (a page at >= 80 other than those would be counted too: its borrow comes back empty) -- above an
  admission reserve, its total, and the p99 of its own in-flight
  pages (unavailable less what the lender holds) over the last `p99_window` iterations -- until `p99_min` samples the
  larger of their max and `p99_default` of the total; the directory never lends a group past total - p99. Sent as
  `lend_offer` when a group moved by `offer_step` of its total, at most every `offer_min_s`, at least every
  `offer_max_s`.
A step that submitted copies logs one line: moves, pages, copies, bytes, the tick's time on the executor thread. A
failure is logged once and turns lending off for this rank (its victims go with the lender's next revocations).
"""

import collections
import ctypes
import os
import sys
import time
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from .protocol import GRAIN_BYTES
from .remote import plan_copies
from .victim import VICTIM_ENV

#: the external pages' priority, and a borrow's floor : above the
#: reuse-tree pages (35) -- when the rank needs pages its duplicate tree pages go before a unique victim -- and a
#: borrow takes free slots and the evictable pages below 80 (tree pages), never another victim
P_VICTIM = 80
STEP_MIB_ENV = "TRTLLM_KV_POOL_VICTIM_STEP_MIB"
DEFAULTS = {
    "reserve": 0.02,
    "p99_window": 4000,
    "p99_min": 500,
    "p99_default": 0.655,
    "offer_step": 0.01,
    "offer_min_s": 0.1,
    "offer_max_s": 1.0,
    "step_bytes": 256 << 20,
    "max_inflight": 2,
    "max_moves": 64,
    "step_ms": 1.0,
    "whole_moves": False,
}


def enabled() -> bool:
    return os.environ.get(VICTIM_ENV, "").strip() == "1"


def options_from_env() -> dict:
    mib = os.environ.get(STEP_MIB_ENV, "").strip()
    return {"step_bytes": int(float(mib) * (1 << 20))} if mib else {}


def _log(msg: str) -> None:
    print(f"[kv-pool victim lender] {msg}", file=sys.stderr, flush=True)


def _cut(spans: Sequence[Tuple[int, int]], pages: int, page: int) -> List[List[Tuple[int, int]]]:
    """`spans` (address, bytes) covering `pages` pages of `page` bytes back to back, cut into each page's spans."""
    out: List[List[Tuple[int, int]]] = []
    cur: List[Tuple[int, int]] = []
    need = page
    for address, n in spans:
        address, n = int(address), int(n)
        while n > 0 and len(out) < pages:
            take = min(n, need)
            cur.append((address, take))
            address, n, need = address + take, n - take, need - take
            if need == 0:
                out.append(cur)
                cur, need = [], page
    if len(out) != pages:
        raise ValueError(
            f"spans of {sum(int(n) for _a, n in spans)} B are not {pages} pages of {page} B"
        )
    return out


def _grain_slice(runs: Sequence[Sequence[int]], start: int, count: int) -> List[List[int]]:
    """The runs ([numa, segment, offset, count]) of grains [start, start + count) of an object whose `runs` cover its
    grains back to back."""
    out: List[List[int]] = []
    for numa, seg, off, n in runs:
        numa, seg, off, n = int(numa), int(seg), int(off), int(n)
        if start >= n:
            start -= n
            continue
        take = min(n - start, count)
        out.append([numa, seg, off + start, take])
        count -= take
        start = 0
        if count == 0:
            break
    if count:
        raise ValueError(f"runs end {count} grains short of the slice")
    return out


class InflightP99:
    """The p99 of a pool group's in-flight pages over the last `window` samples (the directory's lending cap)."""

    def __init__(self, window: int, min_samples: int, default_frac: float):
        self.samples: Deque[int] = collections.deque(maxlen=int(window))
        self.min_samples, self.default_frac = int(min_samples), float(default_frac)

    def add(self, pages: int) -> None:
        self.samples.append(int(pages))

    def p99(self, total: int) -> int:
        if len(self.samples) < self.min_samples:
            return max(max(self.samples, default=0), int(self.default_frac * total))
        ordered = sorted(self.samples)
        return ordered[min(len(ordered) - 1, int(0.99 * (len(ordered) - 1) + 0.5))]


class VictimLender:
    """A context rank's lending (module doc). `send(op, **fields)`: to the directory, never blocking
    (DirectoryLink.send); `groups`: the full-attention and window layer groups (KVCM life cycles); `grains_per_page` /
    `page_bytes`: per group; `copier`: a remote.BatchCopier on a stream of the lender's own whose `max_inflight` is at
    least this lender's and whose `batch_pages` covers one step's pages (a submit then never waits); `stream`: that
    stream's handle, for the external-page calls (a borrow makes it wait for the slots' previous users);
    `host_spans(runs)`: (address, bytes) of grain runs [numa, segment, offset, count] of this machine's arena;
    `slot_regions(group, slot)`: (address, bytes) of a slot's regions in the KV pool, in region order;
    `source(kv_cache_manager, regions=, dram=)`: makes the readers' source (gen_side.NixlGenSource: `ready()`,
    `describe(timeout_s)`); `exclude()`: device memory this rank lends otherwise (its device arena,
    CtxPool.device_spans: (address, bytes) per segment) -- the KV pool spans the source publishes must not overlap it,
    else the rank lends no victim pages (the two must come from disjoint HBM; its start checks the same against the
    published spans)."""

    def __init__(
        self,
        *,
        send: Callable[..., Any],
        rank: int,
        groups: Sequence[int],
        grains_per_page: Mapping[int, int],
        page_bytes: Mapping[int, int],
        copier,
        stream: int,
        host_spans: Callable[[Sequence[Sequence[int]]], List[Tuple[int, int]]],
        slot_regions: Callable[[int, int], Sequence[Tuple[int, int]]],
        source: Callable[..., Any],
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = _log,
        exclude: Callable[[], Sequence[Tuple[int, int]]] = lambda: (),
        **options,
    ):
        unknown = set(options) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown victim lender options {sorted(unknown)}")
        self.send, self.rank, self.groups = send, int(rank), tuple(int(g) for g in groups)
        self.gpp = {int(g): int(n) for g, n in grains_per_page.items()}
        self.page_bytes = {int(g): int(n) for g, n in page_bytes.items()}
        self.copier, self.stream = copier, int(stream)
        self.host_spans, self.slot_regions, self.source_factory = host_spans, slot_regions, source
        self.clock, self.log, self.exclude = clock, log, exclude
        self.opt = dict(DEFAULTS, **options)
        self.state = "new"  # new -> registering -> lending | off
        self.failed: Optional[str] = None
        self._source = None
        self.source: Optional[dict] = None  # the published victim_source, once lending
        self._pg: Dict[int, int] = {}  # layer group -> pool group (the storage statistics' index)
        self._words: Dict[int, Any] = {}  # layer group -> the generation words (ctypes u64 array)
        self.lent: Dict[int, int] = {}  # tag -> layer group, landed and queued (revocable)
        self._queued: Dict[int, int] = (
            collections.Counter()
        )  # layer group -> how many of `lent` (kept with it)
        #: per group the last tick's (in-flight, free, tree) pages and this tick's pages taken back: what the rank's
        #: growth took, free slots then tree pages then victims (counts grew_free / grew_tree / grew_victims)
        self._prev: Dict[int, Tuple[int, int, int]] = {}
        self._revoked_now: Dict[int, int] = collections.Counter()
        self.held: Dict[int, int] = {}  # tag -> layer group, borrowed for a copy still running
        self.moves: Deque[Tuple[float, dict]] = collections.deque()  # (when it came, victim_move)
        self.frees: Deque[List[int]] = collections.deque()
        self.active: Deque[dict] = (
            collections.deque()
        )  # moves started (slots HELD), not landed yet, oldest first
        self.pending: Deque[dict] = collections.deque()  # submissions whose copies have not all run
        self.p99 = {
            g: InflightP99(self.opt["p99_window"], self.opt["p99_min"], self.opt["p99_default"])
            for g in self.groups
        }
        self._offer_at, self._offer_last = float("-inf"), {}
        self.steps = 0
        self.counts = collections.Counter()
        self.tick_ms: Deque[float] = collections.deque(maxlen=4096)
        self._tick_at: Optional[float] = None
        self.step_s: Deque[float] = collections.deque(
            maxlen=512
        )  # the interval between ticks (the rank's steps)

    # ---- the directory's messages (its link's thread) ----

    def pushed(self, msg: Mapping[str, Any]) -> bool:
        """A message the directory pushed: queued for the next tick if it is the lender's (victim_move /
        victim_free)."""
        op = msg.get("op")
        if op == "victim_move":
            self.moves.append((self.clock(), dict(msg)))
            return True
        if op == "victim_free":
            self.frees.append([int(t) for t in msg.get("tags") or ()])
            return True
        return False

    # ---- the executor thread ----

    def start(self, kv_cache_manager, timeout_s: float = 600.0) -> None:
        """At the pool's start, before serving: the readers' source made and registered (the NIXL agent's creation and
        the KV pool's registration take seconds and touch the driver: never while serving), then `lend_source`. Never
        raises: a failure turns lending off."""
        if self.state != "new":
            return
        impl = None
        try:
            impl = kv_cache_manager.impl
            self._start(kv_cache_manager, impl)
            deadline = time.monotonic() + float(timeout_s)
            while not self._source.ready():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"the readers' source was not registered in {float(timeout_s):g} s"
                    )
                time.sleep(0.05)
            self._registered()
        except Exception as exc:  # noqa: BLE001 - lending is optional: the rank serves without it
            self._off(f"{type(exc).__name__}: {exc}", impl)

    def tick(self, kv_cache_manager, level) -> None:
        """Once an iteration (CtxPool.note_iteration; `level`: the GPU cache level of the storage statistics): see the
        module doc. Never raises."""
        if self.state == "off":
            return
        started = time.perf_counter()
        submitted, impl = None, None
        try:
            impl = kv_cache_manager.impl
            if (
                self.state != "lending"
            ):  # `start` never ran (or never finished): nothing is registered while serving
                raise RuntimeError(
                    "the lender was not started with its pool (VictimLender.start): it lends nothing"
                )
            self.steps += 1
            t = self.clock()
            if self._tick_at is not None:
                self.step_s.append(t - self._tick_at)
            self._tick_at = t
            self._revoked(impl)
            while self.frees:
                self._free(impl, self.frees.popleft())
            self._expire(t)
            self._landed(impl)
            submitted = self._submit(impl, started)
            self._offer(kv_cache_manager, level)
        except Exception as exc:  # noqa: BLE001 - lending is optional: the executor never pays for it
            self._off(f"{type(exc).__name__}: {exc}", impl)
        finally:
            ms = (time.perf_counter() - started) * 1e3
            self.tick_ms.append(ms)
            if submitted is not None:
                moves, pages, copies, nbytes = submitted
                self.log(
                    f"rank {self.rank} step {self.steps}: {moves} victim moves, {pages} pages, {copies} copies, "
                    f"{nbytes / (1 << 20):.1f} MiB on the lender's stream; {ms:.2f} ms on the executor thread, "
                    f"{len(self.pending)} submissions in flight"
                )

    def _off(self, why: str, impl) -> None:
        """Lending off for good: every slot goes back (after the lender's stream: a copy still running finishes before
        the slot's next user writes it), the landed ones reported lost so the directory voids their units."""
        self.state, self.failed = "off", why
        self.counts["turned_off"] += 1
        self.log(f"rank {self.rank}: victim lending off: {why}")
        lent, tags = sorted(self.lent), sorted(self.lent) + sorted(self.held)
        self.lent, self.held = {}, {}
        self._queued.clear()
        self.moves.clear()
        self.active.clear()
        self.pending.clear()
        try:
            if impl is not None and tags:
                impl.release_external_pages(tags, self.stream)
            if lent:
                self.send("victim_lost", tags=lent)
        except Exception as exc:  # noqa: BLE001 - the manager's shutdown gives them back; readers see the words move
            self.log(
                f"rank {self.rank}: giving the lent slots back failed too: {type(exc).__name__}: {exc}"
            )

    def _start(self, kv_cache_manager, impl) -> None:
        meta = (
            kv_cache_manager._stats_life_cycle_metadata()
        )  # life cycle -> (pool group, window, kind)
        self._pg = {g: int(meta[g][0]) for g in self.groups}
        gens, dram = {}, []
        for g in self.groups:
            address, count = impl.external_page_generations(g)
            self._words[g] = (ctypes.c_uint64 * int(count)).from_address(int(address))
            gens[str(g)] = [int(address), int(count)]
            dram.append((int(address), 8 * int(count)))
        regions = {}
        for g in self.groups:
            first, second = list(self.slot_regions(g, 0)), list(self.slot_regions(g, 1))
            regions[str(g)] = [
                [int(a0), int(a1) - int(a0), int(n)] for (a0, n), (a1, _) in zip(first, second)
            ]
            if any(stride < n for _, stride, n in regions[str(g)]):
                raise ValueError(
                    f"layer group {g}: slot regions {regions[str(g)]} overlap from one slot to the next"
                )
        self._gens, self._regions = gens, regions
        self._source = self.source_factory(kv_cache_manager, regions=regions, dram=dram)
        self.state = "registering"

    def _registered(self) -> None:
        desc = self._source.describe(0.0)
        if desc is None:
            raise RuntimeError(
                f"the readers' source failed: {getattr(self._source, 'error', None)}"
            )
        source = dict(
            desc,
            regions=self._regions,
            page_bytes={str(g): n for g, n in self.page_bytes.items()},
            gens=self._gens,
        )
        spans = [(int(sp[0]), int(sp[1])) for sp in source.get("spans") or ()]
        for a, n in self.exclude() or ():
            hit = next(((b, m) for b, m in spans if b < int(a) + int(n) and int(a) < b + m), None)
            if hit is not None:
                raise RuntimeError(
                    f"the KV pool span [{hit[0]:#x}, +{hit[1]}) overlaps device memory this rank "
                    f"lends otherwise [{int(a):#x}, +{int(n)}): no victim pages from it"
                )
        self.source = (
            source  # what readers see: the device arena's start checks it against these spans
        )
        self.send("lend_source", victim_source=source)
        self.state = "lending"
        self.log(
            f"rank {self.rank}: lending; groups {list(self.groups)}, {len(source.get('spans') or ())} KV pool "
            f"spans registered in {source.get('register_s')} s"
        )

    def _revoked(self, impl) -> None:
        tags = [int(t) for t in impl.take_revoked_external_pages() or ()]
        mine = []
        for t in tags:
            g = self.lent.pop(t, None)
            if g is not None:
                mine.append(t)
                self._queued[g] -= 1
                self._revoked_now[g] += 1
        if mine:
            self.counts["revoked"] += len(mine)
            self.send("victim_lost", tags=mine)

    def _free(self, impl, tags: Sequence[int]) -> None:
        mine = [t for t in tags if t in self.lent]
        if mine:
            impl.release_external_pages(mine, self.stream)
            for t in mine:
                self._queued[self.lent.pop(t)] -= 1
            self.counts["freed"] += len(mine)

    def _landed(self, impl) -> None:
        """Submissions whose copies ran; then every move begun whose pages were all submitted and ran lands, in order --
        one unhold for all of them -- or, if a chunk failed, gives its slots back and answers ok false."""
        while self.pending and self.copier.done(self.pending[0]["ticket"]):
            p = self.pending.popleft()
            error = getattr(p["ticket"], "error", None)
            for m in p["moves"]:
                m["open"] -= 1
                if error and not m["error"]:
                    m["error"] = str(error)
        done = []
        while self.active and not self.active[0]["left"] and not self.active[0]["open"]:
            done.append(self.active.popleft())
        if not done:
            return
        landed, tags = [], []
        for m in done:
            mine = [t for o in m["objects"] for t in o["tags"]]
            for t in mine:
                self.held.pop(t, None)
            if m["error"]:
                impl.release_external_pages(mine, self.stream)
                if not m.get("dropped"):
                    self.counts["copy_failed"] += 1
                self._refuse(
                    m["msg"], m["error"] if m.get("dropped") else f"the copies failed: {m['error']}"
                )
                continue
            landed.append(m)
            tags += mine
        if not landed:
            return
        words = {}
        for m in (
            landed
        ):  # the generations before the slots can be taken back (HELD until the unhold below)
            for o in m["objects"]:
                w = self._words[o["group"]]
                words[id(o)] = [int(w[s]) for s in o["slots"]]
        impl.unhold_external_pages(tags, P_VICTIM, self.stream)
        for m in landed:
            objects = []
            for o in m["objects"]:
                for t in o["tags"]:
                    self.lent[t] = o["group"]
                self._queued[o["group"]] += len(o["tags"])
                objects.append(
                    {
                        "key": o["key"],
                        "version": o["version"],
                        "slots": [
                            [s, gen, t] for s, gen, t in zip(o["slots"], words[id(o)], o["tags"])
                        ],
                    }
                )
            self.send("victim_landed", task=m["msg"].get("task"), ok=True, objects=objects)
            self.counts["landed"] += 1

    def _expire(self, now: float) -> None:
        """Every move whose deadline passed: a queued one answers ok false at once, unread; one begun stops -- no more
        of it is copied, and once its copies in flight ran it gives its slots back and answers ok false (_landed)."""
        if any(now - came > float(msg.get("timeout_s") or 5.0) for came, msg in self.moves):
            keep: Deque[Tuple[float, dict]] = collections.deque()
            for came, msg in self.moves:
                if now - came > float(msg.get("timeout_s") or 5.0):
                    self.counts["victim_move_expired_dropped"] += 1
                    self._refuse(
                        msg, "its deadline passed in the lender's queue: the directory gave it up"
                    )
                else:
                    keep.append((came, msg))
            self.moves = keep
        for m in self.active:
            if not m["error"] and now - m["came"] > float(m["msg"].get("timeout_s") or 5.0):
                m["error"], m["left"], m["dropped"] = (
                    "its deadline passed: the directory gave it up",
                    0,
                    True,
                )
                self.counts["victim_move_expired_dropped"] += 1

    def _step_p90(self) -> Optional[float]:
        """The p90 of this rank's step (the interval between ticks), None before 8 of them."""
        if len(self.step_s) < 8:
            return None
        v = sorted(self.step_s)
        return v[min(len(v) - 1, int(0.9 * (len(v) - 1) + 0.5))]

    def _refuse(self, msg: Mapping[str, Any], error: str) -> None:
        self.send("victim_landed", task=msg.get("task"), ok=False, objects=[], error=error)

    def _submit(self, impl, started: float) -> Optional[Tuple[int, int, int, int]]:
        """This step's one submission: the next pages of the moves begun, then new moves (their slots borrowed HELD),
        up to `step_bytes` of pages while the tick (begun at `started`, perf_counter) is within `step_ms` (module doc;
        `whole_moves`: whole moves only). Returns (moves in it, pages, copies, bytes), None when nothing went."""
        if len(self.pending) >= int(self.opt["max_inflight"]):
            return None
        while len(self.moves) > int(
            self.opt["max_moves"]
        ):  # a backlog the pace cannot take: the oldest go unread
            self._refuse(self.moves.popleft()[1], "the lender's queue is full")
            self.counts["refused_backlog"] += 1
        budget, whole = int(self.opt["step_bytes"]), bool(self.opt["whole_moves"])
        chunks: List[Tuple[dict, dict, int, int]] = []  # (move, object, first page, end page)
        used = [0]

        def take(m: dict) -> bool:
            """The next pages of move `m` within the budget (False once the budget is spent); at least one page when the
            submission is still empty, so a page larger than the budget goes alone."""
            if m["error"]:  # a chunk failed: no more of it; it lands nothing (_landed)
                m["left"] = 0
                return True
            for o in m["objects"]:
                pb = self.page_bytes[o["group"]]
                left = o["n"] - o["next"]
                if left <= 0:
                    continue
                k = left if whole else min(left, max(0 if chunks else 1, (budget - used[0]) // pb))
                if k <= 0:
                    return False
                chunks.append((m, o, o["next"], o["next"] + k))
                o["next"] += k
                m["left"] -= k
                used[0] += k * pb
                if k < left:
                    return False
            return True

        for m in self.active:  # the moves begun first go on first
            if m["left"] and not take(m):
                break
        while (
            self.moves
            and used[0] < budget
            and (not chunks or (time.perf_counter() - started) * 1e3 <= float(self.opt["step_ms"]))
        ):
            came, msg = self.moves[0]
            if whole and chunks:
                need = sum(
                    int(o["pages"]) * self.page_bytes[int(o["group"])]
                    for o in msg.get("objects") or ()
                )
                if used[0] + need > budget:
                    break
            self.moves.popleft()
            m = self._borrow(impl, msg)
            if m is None:
                continue
            m["came"] = came
            self.active.append(m)
            self.counts["moves"] += 1
            if not take(m):
                break
        if not chunks:
            return None
        rows = []
        for m, o, a, b in chunks:
            rows += self._rows(o, a, b)
        dsts, srcs, sizes, ends = plan_copies(rows, to_host=False)
        moves = list({id(m): m for m, _o, _a, _b in chunks}.values())
        try:
            ticket = self.copier.submit(dsts, srcs, sizes, page_ends=ends)
        except Exception:
            for m in (
                moves
            ):  # nothing of them is in flight but what earlier submissions carry: they stop there
                m["error"], m["left"] = "the copies could not be submitted", 0
            raise
        for m in moves:
            m["open"] += 1
        self.pending.append({"moves": moves, "ticket": ticket})
        pages = sum(b - a for _m, _o, a, b in chunks)
        self.counts["pages"] += pages
        self.counts["bytes"] += used[0]
        self.counts["submissions"] += 1
        return len(moves), pages, len(sizes), int(sum(sizes))

    def _rows(self, o: dict, a: int, b: int) -> list:
        """(regions, host spans) of pages [a, b) of a move's object: slot s of region r at base + stride x s."""
        g = o["group"]
        gpp = self.gpp[g]
        spans = self.host_spans(_grain_slice(o["runs"], a * gpp, (b - a) * gpp))
        regions = self._regions[str(g)]
        return [
            ([(base + stride * slot, size) for base, stride, size in regions], page)
            for slot, page in zip(o["slots"][a:b], _cut(spans, b - a, gpp * GRAIN_BYTES))
        ]

    def _borrow(self, impl, msg: Mapping[str, Any]) -> Optional[dict]:
        """A move's slots borrowed HELD (a move: {msg, objects, left, open, error}; an object: key, version, group,
        tags, slots, runs, n, next); None (answered ok false, nothing kept) when a group has not that many free pages or
        an object's runs are not its pages. Nothing is planned per page here (`_rows`, a chunk at a time)."""
        objects, tags = [], []
        try:
            for o in msg.get("objects") or ():
                g, n = int(o["group"]), int(o["pages"])
                if g not in self._words:
                    raise ValueError(f"layer group {g} is not lent")
                runs = [[int(x) for x in r] for r in o["runs"]]
                if sum(r[3] for r in runs) != n * self.gpp[g] or any(r[3] <= 0 for r in runs):
                    raise ValueError(
                        f"runs of {sum(r[3] for r in runs)} grains are not {n} pages of {self.gpp[g]}"
                    )
                got = [
                    int(t)
                    for t in impl.borrow_external_pages(g, n, P_VICTIM, P_VICTIM, self.stream) or ()
                ]
                tags += got
                for t in got:
                    self.held[t] = g
                if (
                    len(got) < n
                ):  # the offer counted pages the borrow could not take: a wasted move, never wrong bytes
                    self.counts["victim_offer_miss"] += 1
                    raise LookupError(f"{len(got)} of {n} pages of layer group {g} free")
                slots = [int(x) for x in impl.external_page_slot_ids(got)]
                objects.append(
                    {
                        "key": o["key"],
                        "version": o["version"],
                        "group": g,
                        "tags": got,
                        "slots": slots,
                        "runs": runs,
                        "n": n,
                        "next": 0,
                    }
                )
        except (LookupError, ValueError, KeyError) as exc:
            if tags:
                impl.release_external_pages(tags, self.stream)
                for t in tags:
                    self.held.pop(t, None)
            self._refuse(msg, str(exc))
            return None
        return {
            "msg": dict(msg),
            "objects": objects,
            "left": sum(o["n"] for o in objects),
            "open": 0,
            "error": None,
        }

    def _offer(self, kv_cache_manager, level) -> None:
        """Every iteration: the in-flight sample of each group (the p99's window counts iterations). The offer itself
        -- the count of this rank's queued victims, the p99's sort -- only once `offer_min_s` passed since the last
        one (done every iteration, they were most of the tick's 0.24-0.43 ms p50)."""
        stats = kv_cache_manager._get_storage_statistics(level)
        held = collections.Counter(
            self.held.values()
        )  # pages of copies still running: a step's moves at most
        for g in self.groups:
            st = stats[self._pg[g]]
            now_ = (
                max(0, int(st.unavailable) - held[g]),
                int(st.free),
                max(0, int(st.evictable) - self._queued[g]),
            )
            self.p99[g].add(now_[0])  # the rank's own in-flight pages
            prev = self._prev.get(g)
            if (
                prev is not None and now_[0] > prev[0]
            ):  # it grew: what it took (approximate: releases overlap)
                self.counts["grew_free"] += max(0, prev[1] - now_[1])
                self.counts["grew_tree"] += max(0, prev[2] - now_[2])
                self.counts["grew_victims"] += self._revoked_now[g]
            self._prev[g] = now_
        self._revoked_now.clear()
        now = self.clock()
        if now - self._offer_at < float(self.opt["offer_min_s"]):
            return
        queued = self._queued
        count_below = getattr(kv_cache_manager.impl, "num_evictable_pages_below", None)
        pages, total = {}, {}
        for g in self.groups:
            st = stats[self._pg[g]]
            free, evictable, unavailable = int(st.free), int(st.evictable), int(st.unavailable)
            total[g] = t = free + evictable + unavailable
            # what a borrow at floor P_VICTIM may take: free slots and the evictable pages below it -- exactly, from
            # the manager (when it provides the count); else the evictable pages less this rank's own queued victims
            # (a page at >= P_VICTIM other than ours would be counted too: its borrow comes back empty,
            # victim_offer_miss)
            below = (
                int(count_below(g, P_VICTIM))
                if count_below is not None
                else max(0, evictable - queued[g])
            )
            pages[g] = max(0, free + below - int(float(self.opt["reserve"]) * t))
        moved = any(
            abs(pages[g] - self._offer_last.get(g, -(1 << 62)))
            >= float(self.opt["offer_step"]) * total[g]
            for g in self.groups
        )
        if not moved and now - self._offer_at < float(self.opt["offer_max_s"]):
            return
        self._offer_at, self._offer_last = now, dict(pages)
        p99 = {g: self.p99[g].p99(total[g]) for g in self.groups}
        self.send(
            "lend_offer",
            pages={str(g): n for g, n in pages.items()},
            total={str(g): n for g, n in total.items()},
            inflight_p99={str(g): n for g, n in p99.items()},
            step_s=self._step_p90(),
            step_bytes=int(self.opt["step_bytes"]),
        )
        self.counts["offers"] += 1

    def stats(self) -> dict:
        ms = sorted(self.tick_ms)
        q = (
            (lambda f: round(ms[min(len(ms) - 1, int(f * (len(ms) - 1) + 0.5))], 3))
            if ms
            else (lambda f: None)
        )
        return dict(
            self.counts,
            state=self.state,
            failed=self.failed,
            lent=len(self.lent),
            held=len(self.held),
            queued_moves=len(self.moves),
            active_moves=len(self.active),
            in_flight=len(self.pending),
            tick_ms_p50=q(0.5),
            tick_ms_p99=q(0.99),
            tick_ms_max=round(ms[-1], 3) if ms else None,
        )


__all__ = [
    "VictimLender",
    "InflightP99",
    "enabled",
    "options_from_env",
    "P_VICTIM",
    "STEP_MIB_ENV",
    "DEFAULTS",
]
