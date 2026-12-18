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
"""Holds: the pages a rank keeps for the directory after the engine released a request (``rankstate.Hold``), what the
directory tracks of them, and their release in bounded slices (the release queue) when the directory drops them.
Mixed into ``AtriumRank``.
"""

import collections
import time
from typing import Dict, Optional

import numpy as np

from .rankstate import Hold


class Holds:
    """The holds of ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ holds
    def _expect_slots(self, st, fa: np.ndarray) -> None:
        self._pending_slots.add(st, fa)

    def _forget_pending(self, st, slots) -> None:
        """Request st's entries leave the pending map (its hold exists now, or it is gone)."""
        self._pending_slots.forget(st, slots)

    def _apply_early(self, st, h: Hold) -> None:
        self._forget_pending(st, h.fa.tolist())
        # drops that reached a running request's pages count only after its prefill / claim ACK: the ACK's tracked
        # mask already reflects every drop the directory made before it (a page dropped and then reported again by
        # this request is tracked anew)
        if st.early_drops and st.tracked is not None:
            self._queue_release(h, np.asarray(sorted(st.early_drops), np.int64))
        st.early_drops = None

    def _new_hold(self, ref: str, cache, k: int, fa: Optional[np.ndarray] = None, released: int = 0) -> Hold:
        """``released``: its engine gave the pages of ordinals [0, released) back already (prefix streaming,
        prefixstream.py): the hold never keeps them."""
        handle = self.be.hold(cache, k, fa)
        self._hid += 1
        fa = np.asarray(handle.fa_slots, np.int64)
        h = Hold(self._hid, ref, handle, fa, np.ones(fa.size, bool))
        h.kept[:released] = False
        self._holds[h.hid] = h
        self._holds_by_ref[ref].append(h.hid)
        self._slot_holds.add(h.hid, fa[released:], np.arange(released, fa.size))
        self._held_blocks += fa.size - released
        self.counters["holds"] += 1
        if self.cfg.checksum and fa.size > released:
            sel = fa[released:][:: max(1, 4 * int(self.cfg.checksum))][:64]
            try:
                for sl, v in zip(sel.tolist(), self._digest(self.be.gpu_store(), self.fa_lg, sel).tolist()):
                    self._held_dg[int(sl)] = int(v)
            except Exception:  # noqa: BLE001 - a diagnostic only
                pass
        if fa.size == released:  # (nothing kept)
            self._close_hold(h)
        return h

    def _apply_tracked(self, h: Hold, tracked: np.ndarray) -> None:
        """Let go at once of the pages the directory does not track (it would never drop them)."""
        n = min(h.fa.size, tracked.size)
        untracked = np.flatnonzero(~tracked[:n])
        if n < h.fa.size:
            untracked = np.concatenate([untracked, np.arange(n, h.fa.size)])
        if untracked.size:
            self.counters["hold_untracked_blocks"] += int(untracked.size)
            self._queue_release(h, untracked)
        self._dedupe_hold(h)

    def _dedupe_hold(self, h: Hold) -> None:
        """One hold per kept page: a page this (newer) hold keeps and older holds keep too -- the reuse tree shares a
        prefix's pages between requests -- is let go by the older ones (the page stays allocated by this hold's
        reference; the directory tracks the slot, not the hold). Without it every hold sharing a page the directory
        never drops (a hot common prefix) stayed open for good with its KV cache object: ctx ranks were seen with 3,741
        open holds of ~4 kept blocks after an hour, the processes' anonymous memory +7-14 GiB each, an OOM kill."""
        per: Dict[int, list] = collections.defaultdict(list)
        for sl in self._slot_holds.shared(h.fa[np.flatnonzero(h.kept)]).tolist():  # (pages kept by several holds)
            for hid, j in self._slot_holds.entries(sl):
                if hid != h.hid:
                    per[hid].append(j)
        for hid, ords in per.items():
            old = self._holds.get(hid)
            if old is not None:
                self._queue_release(old, np.asarray(sorted(ords), np.int64))
                self.counters["hold_dedup_blocks"] += len(ords)

    def _check_held(self, n: int = 64) -> None:
        """Checksum mode: re-read up to n sampled pages atrium still holds; a page whose bytes changed since its hold
        was made was given to someone else while held (counted, logged)."""
        with self._hold_lock:
            self._check_held_locked(n)

    def _check_held_locked(self, n: int) -> None:
        items = [(sl, v) for sl, v in list(self._held_dg.items())[:n] if self._slot_holds.get(sl)]
        if not items:
            return
        got = self._digest(self.be.gpu_store(), self.fa_lg, np.asarray([x[0] for x in items], np.int64))
        bad = [sl for (sl, v), g in zip(items, got.tolist()) if int(g) != v]
        self.counters["held_checked"] += len(items)
        for sl, v in items:  # rotate: the next check reads other pages
            self._held_dg.pop(sl, None)
            if sl not in bad:
                self._held_dg[sl] = v
        if bad:
            self.counters["held_changed"] += len(bad)
            holders = [self._slot_holds.get(sl) for sl in bad[:3]]
            self._log("error", f"HELD PAGES CHANGED: {len(bad)} of {len(items)} sampled held FA pages differ from "
                               f"their bytes when held; first slots {bad[:3]} held by {holders}")

    def _queue_release(self, h: Hold, ordinals: np.ndarray) -> None:
        ordinals = self._unkeep(h, ordinals)
        if ordinals.size:
            self._to_release.append((h.hid, ordinals))

    def _unkeep(self, h: Hold, ordinals: np.ndarray) -> np.ndarray:
        """Ordinals of h it keeps among ``ordinals`` (sorted) are no longer kept: their slots leave the slot map (and
        the offer); the caller releases their pages."""
        ordinals = np.sort(ordinals[h.kept[ordinals]])
        if not ordinals.size:
            return ordinals
        h.kept[ordinals] = False
        slots = h.fa[ordinals]
        if self._held_dg:
            for sl in slots.tolist():
                self._held_dg.pop(int(sl), None)
        self._slot_holds.remove(h.hid, slots, ordinals)
        self.reclaim.forget(slots)
        return ordinals

    def _release_range(self, h: Hold, a: int, b: int) -> None:
        t0 = time.perf_counter()
        self.be.hold_release(h.handle, a, b)
        dt = time.perf_counter() - t0
        self.lat["release_call"].add(dt * 1e3)
        acc = self._rel_acc
        acc[0] += dt
        acc[1] += 1
        acc[2] += b - a
        self._mx_lock_wait(t0)
        self._held_blocks -= b - a
        self.counters["released_blocks"] += b - a

    def _lent_held(self, slots) -> np.ndarray:
        """Per FA slot: a page lent to a ctx-pool unit here."""
        return self._fa_lent.held(slots)

    def _unlend(self, slots) -> list:
        """(reclaim lock held) These lent pages leave _fa_lent; returns their tags (the caller gives them back)."""
        return self._fa_lent.take(slots)

    def _rest_held(self, slots) -> np.ndarray:
        """Per FA slot: kept here at rest for the pool (a hold's page, or a page lent to a ctx-pool unit)."""
        s = np.asarray(slots, np.int64).reshape(-1)
        held = self._slot_holds.held(s)
        if self._fa_lent and not held.all():
            held |= self._lent_held(s)
        return held

    def _release_rest_now(self, slots) -> int:
        """(hold lock held) Let go at once of the pages kept at rest at ``slots``: pages lent to ctx-pool units go
        back to the engine, holds' pages as _release_held_now. Returns the pages released."""
        s = np.asarray(slots, np.int64).reshape(-1)
        n = 0
        if self._fa_lent:
            with self.reclaim.lock:
                lent = self._lent_held(s)
                tags = self._unlend(s[lent]) if lent.any() else []
            if tags:
                t0 = time.perf_counter()
                self.be.release_pages(tags)
                acc = self._rel_acc  # (a reclaim's slow log line splits its time with it)
                acc[0] += time.perf_counter() - t0
                acc[1] += 1
                acc[2] += len(tags)
                self.counters["drop_fa_lent"] += len(tags)
                n += len(tags)
                s = s[~lent]
        if s.size:
            n += self._release_held_now(s)
        return n

    def _rel_us_per_page(self) -> str:
        sec, calls, pages, close_s = self._rel_acc
        return (f"({pages} pages in {calls} calls, {sec / pages * 1e6:.2f} us/page; closes {close_s * 1e3:.0f} ms)"
                if pages else "(no pages)")

    def _queued_release_pages(self) -> int:
        """Pages in the release queue: let go of, still counted in _held_blocks until the pump releases them."""
        return sum(int(o.size) for _, o in self._to_release)

    def _queue_held_release(self, slots) -> int:
        """(hold lock held) The pages the holds keep at ``slots`` are let go of (they leave the slot map and the
        offer now) and go to the release queue, which the pump drains ``release_slice`` pages at a time (the local
        reclaim's cap path, pool thread). Returns the pages queued."""
        n = 0
        for hid, ords in self._holders_of(slots).items():
            ords = self._unkeep(self._holds[hid], np.asarray(ords, np.int64))
            if ords.size:
                self._to_release.append((hid, ords))
                n += int(ords.size)
        return n

    def _release_held_now(self, slots) -> int:
        """(hold lock held) Let go at once of the pages the holds keep at ``slots`` (local reclaim). Returns the
        pages released."""
        per = self._holders_of(slots)
        n = 0
        for hid, ords in per.items():
            h = self._holds[hid]
            ords = self._unkeep(h, np.asarray(ords, np.int64))
            if not ords.size:
                continue
            brk = np.flatnonzero(np.diff(ords) != 1) + 1
            for run in np.split(ords, brk):
                self._release_range(h, int(run[0]), int(run[-1]) + 1)
                n += int(run.size)
            if not h.kept.any() and not any(x[0] == hid for x in self._to_release):
                self._close_hold(h)
        return n

    def _holders_of(self, slots) -> Dict[int, np.ndarray]:
        """hold id -> the ordinals it keeps at ``slots`` (every entry of every slot)."""
        s = np.asarray(slots, np.int64).reshape(-1)
        hid, ords = self._slot_holds.first(s)
        m = hid >= 0
        per: Dict[int, list] = {}
        if m.any():
            hm, om = hid[m], ords[m]
            order = np.argsort(hm, kind="stable")
            hm, om = hm[order], om[order]
            cut = np.flatnonzero(np.diff(hm)) + 1
            for part_h, part_o in zip(np.split(hm, cut), np.split(om, cut)):
                per[int(part_h[0])] = [part_o]
        for sl in self._slot_holds.shared(s[m]).tolist():  # (further entries of pages several holds keep)
            for h2, i in self._slot_holds.entries(sl)[1:]:
                per.setdefault(h2, []).append(np.asarray([i], np.int64))
        return {k: np.concatenate(v) for k, v in per.items()}

    def _release_some(self, budget: Optional[int] = None) -> int:
        """Pages the holds let go (the release queue), ``budget`` at most (default: release_slice per pump). Returns
        the pages released."""
        with self._hold_lock:
            return self._release_some_locked(self.cfg.release_slice if budget is None else int(budget))

    def _release_some_locked(self, budget: int, max_calls: Optional[int] = None) -> int:
        """At most ``budget`` pages of the release queue, in at most ``max_calls`` release calls (None: no limit)."""
        done = 0
        calls = 0
        while self._to_release and budget > 0 and (max_calls is None or calls < max_calls):
            hid, ords = self._to_release[0]
            h = self._holds.get(hid)
            if h is None:
                self._to_release.popleft()
                continue
            # one contiguous run of ordinals, at most `budget`
            brk = np.flatnonzero(np.diff(ords) != 1)
            end = int(brk[0]) + 1 if brk.size else ords.size
            end = min(end, budget)
            a, b = int(ords[0]), int(ords[end - 1]) + 1
            self._release_range(h, a, b)
            calls += 1
            budget -= b - a
            done += b - a
            rest = ords[end:]
            if rest.size:
                self._to_release[0] = (hid, rest)
            else:
                self._to_release.popleft()
            if not h.kept.any() and not any(x[0] == hid for x in self._to_release):
                self._close_hold(h)
        while self._snap_release and (self._snap_release[0][2] is None or self.be.done(self._snap_release[0][2])):
            tags, full, ev, _ = self._snap_release.popleft()
            if ev is not None:
                self.be.destroy(ev)
            if (self.role == "ctx" and len(self._snap_reserve) < self.snap_reserve_target
                    and len(tags) == self.win_blocks):
                with self._cv:
                    self._snap_reserve.append((tags, full))  # reused as is: no manager call
                self.counters["snap_recycled"] += 1
            else:
                self._set_forget(tags)
                self.be.release_window(tags)
                self.counters["snap_released"] += 1
        return done

    def _refill_reserve(self) -> bool:
        t0 = time.perf_counter()
        got = self._borrow_set(self.win_blocks)
        self.lat["snap_borrow"].add((time.perf_counter() - t0) * 1e3)
        if got is None:
            self.counters["snap_borrow_refused"] += 1
            return False
        with self._cv:
            self._snap_reserve.append((got[0], np.asarray(got[1], np.int64)))
        return True

    def _close_hold(self, h: Hold) -> None:
        t0 = time.perf_counter()
        self.be.hold_close(h.handle)
        self._rel_acc[3] += time.perf_counter() - t0
        self._holds.pop(h.hid, None)
        lst = self._holds_by_ref.get(h.ref)
        if lst is not None:
            if h.hid in lst:
                lst.remove(h.hid)
            if not lst:
                del self._holds_by_ref[h.ref]
        self.counters["holds_closed"] += 1
