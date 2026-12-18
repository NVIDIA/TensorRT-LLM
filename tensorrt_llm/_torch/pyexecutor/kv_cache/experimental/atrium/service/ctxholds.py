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
"""What a ctx engine keeps of the prompts it prefilled (its holds) and the sessions that stay on it (resident
sessions), as the service knows them.

A ctx engine whose cache is its own (core ``ctx_private_copies``) may keep the first blocks of a request's prompt
after the request left it, and says how many (CTX_FREE ``held``). The service lists them on the ctx's location as the
engine's private copies (core ``note_copy``) once the request left it in the directory (handed to a gen, or ended),
lets the oldest go by name when the ctx runs short (ORDERS ``drops`` {"req", "from"}), and hears when the engine cut
one on its own (EVICTED). A later turn's plan on that ctx says how many leading blocks its own cache has (PLAN
``local``). With resident sessions (core ``ctx_resident``) a conversation that comes back to its ctx within
``ctx_resident_gap_s`` may have its hold as the pool's only copy of its prompt: the ctx is asked to mark it (ORDERS
``marks``), and once it answered (MARKED) the host's copy goes (core ``promote_copy``). The resident blocks of a ctx
stay within ``ctx_resident_tokens``; a resident hold nobody used for ``ctx_resident_idle_s`` makes room for another.
Those three are the workload's priors (service settings, from its profile).

Every path here is idle unless ``ctx_private_copies`` is on and a ctx reports holds.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from . import protocol as P

#: the bytes of the holds a ctx was just told to let go count as free in its next FREE reports, this many: the first
#: may have been sent before the ctx applied the drops (counted in reports, not seconds: the ctx's report period is its
#: own)
FREEING_REPORTS = 2


class CtxHolds:
    """A ctx engine's holds and its resident sessions."""

    # ------------------------------------------------------------------ holds
    @staticmethod
    def _common(a, b, n) -> int:
        """Blocks two chains share from their start, at most n (a block's key names the whole prefix up to it)."""
        lo, hi = 0, min(n, len(a), len(b))
        while lo < hi:
            m = (lo + hi + 1) >> 1
            if a[m - 1] == b[m - 1]:
                lo = m
            else:
                hi = m - 1
        return lo

    def _hold_best(self, p, keys, n, skip=None) -> tuple:
        """(the leading blocks of keys[:n] that a hold of ctx p other than ``skip`` covers, that hold)."""
        best, at = 0, None
        for ref, (hk, k) in self.holds.get(p.name, {}).items():
            if ref != skip and k > best:
                c = self._common(hk, keys, min(k, n))
                if c > best:
                    best, at = c, ref
        return best, at

    def _hold_cover(self, p, keys, n, skip=None) -> int:
        return self._hold_best(p, keys, n, skip)[0]

    def _hold_add(self, p, ref, keys, k, now) -> None:
        """CTX_FREE {held: k}: the ctx keeps the first k blocks of request ``ref``. A hold whose whole path the new one
        continues is the same lock in the engine from now on (it merges them): one entry, the old request an alias."""
        hs = self.holds.setdefault(p.name, {})
        al = self.hold_alias.setdefault(p.name, {})
        ts = self.hold_t.setdefault(p.name, {})
        res = self.resident.get(p.name, {})
        hs.pop(ref, None)
        for o in [o for o, (hk, n) in hs.items() if self._common(hk, keys, min(n, k)) >= n]:
            del hs[o]
            al[o] = ref
            ts.pop(o, None)
            e = res.pop(o, None)
            if e is not None:  # (the ctx's mark went to the hold that took this one in, too)
                cur = res.setdefault(ref, [0, 0, now, 0])
                cur[0], cur[2], cur[3] = max(cur[0], e[0]), now, cur[3] + e[3]
        hs[ref] = (keys, k)
        ts[ref] = now
        self.counters["held"] += 1
        self.counters["held_blocks"] += k

    def _hold_ref(self, p, ref) -> str:
        """The hold ``ref`` is part of now (a merged hold's request names the hold that took it in)."""
        al = self.hold_alias.get(p.name, {})
        for _ in range(64):
            if ref not in al:
                break
            ref = al[ref]
        return ref

    def _hold_cut(self, p, ref, k, now, out, evicted=False) -> int:
        """Hold ``ref`` of ctx p is cut to its first k blocks (0: gone); of the blocks no other hold of that ctx covers:
        - ``evicted`` (the engine dropped the pages itself, EVICTED): everything at its location goes, as a lost part of
          it (core notify_evicted: where they were the pool's only copy the chain ends there, and ``out`` takes the
          drops of what came after them);
        - else (the service lets the hold go: the engine releases its lock on the pages, which a request there may
          still hold): only the engine's own copies go, its secondary ones (core release_copy), and the main copies
          of a resident hold, whose only holder it was (notify_evicted on those). Another request's working copy, or
          the prefilled copy of a request that has not left the ctx, stays.
        O(the hold's runs), but for a resident hold. Returns the blocks let go."""
        hs = self.holds.get(p.name, {})
        if ref not in hs:
            return 0
        hk, n = hs.pop(ref)
        sole = self.resident.get(p.name, {}).get(ref, (0,))[0]  # (its leading blocks that are the pool's only copy)
        if k <= 0:
            al = self.hold_alias.get(p.name, {})
            for o in [o for o, t in al.items() if t == ref]:
                del al[o]
            self.hold_t.get(p.name, {}).pop(ref, None)
            self.resident.get(p.name, {}).pop(ref, None)
        k = max(0, min(k, n))
        c = max(k, self._hold_cover(p, hk, n))
        if k:
            hs[ref] = (hk, k)
            e = self.resident.get(p.name, {}).get(ref)
            if e is not None:
                e[0], e[1] = min(e[0], k), 0
        if c < n and p.loc is not None and not p.lost:
            if evicted:
                self._route(self.core.notify_evicted(p.loc, hk[c:n], now), out)
            else:
                self._route(self.core.release_copy(hk[c:n], p.loc, now), out)
                if sole > c:
                    self._route(self.core.notify_evicted(p.loc, hk[c:sole], now), out)
        return n - c

    def _hold_left(self, p, ref) -> bool:
        """The request of hold ``ref`` has left ctx p in the directory (handed to a gen, or ended; or forgotten): its
        hold is listed there (_sync_hold). Before that its pages are the request's prefilled copy there."""
        r = self.reqs.get(ref)
        if r is None or r.ctx is not p:
            r = self.orphans.get((ref, p.name))
        return r is None or r.claimed is not None or r.finished

    def _sync_hold(self, r, now, out) -> None:
        """Request r has left its ctx in the directory (handed to a gen, or ended): the blocks of its prompt that a hold
        of that ctx covers are listed on the ctx's location as its engine's private copies (core note_copy; a plan
        leases the copies elsewhere all the same, and the engine reads what its cache still has). With resident
        sessions its hold may become the pool's only copy (_resident_try)."""
        p = r.ctx
        if not self.holds.get(p.name) or self.core is None or p.loc is None or p.lost or not r.keys:
            return
        if r.claimed is None and not r.finished:
            return
        c = self._hold_cover(p, r.keys, len(r.keys))
        if c:
            self._route(self.core.note_copy(r.keys[:c], p.loc, now), out)
        if self.cfg.policy.ctx_resident and r.ref in self.holds[p.name]:
            self._resident_try(r, now, out)

    def _hold_room(self, p, free, short, now, out) -> None:
        """A ctx's free FA pages (its allocator's and its cache's unlocked ones) are below its location's low watermark,
        or it is short: its oldest holds go by name, each down to what its other holds cover, until the high watermark
        is back. Only holds whose request has left the ctx (_hold_left); resident holds stay (the engine lets one go
        itself when nothing else is left). The bytes of drops just sent count as free in the ctx's next
        FREEING_REPORTS reports."""
        hs = self.holds.get(p.name)
        if not hs:
            return
        st = self.core.ls[p.loc]
        cap = st.fa_cap()
        pend, left = self.hold_freeing.get(p.name, (0.0, 0))
        if left <= 0:
            pend = 0.0
        self.hold_freeing[p.name] = (pend, left - 1)
        f = free + pend - short
        if f >= st.low * cap:
            return
        need, freed, drops = st.high * cap - f, 0.0, []
        res = self.resident.get(p.name, ())
        for ref in list(hs):
            if freed >= need:
                break
            if ref in res or not self._hold_left(p, ref):
                continue
            n = self._hold_cut(p, ref, 0, now, out)
            drops.append({"req": ref, "from": 0})
            freed += st.fa_bytes(n)
            self.counters["hold_drops"] += 1
            self.counters["hold_drop_blocks"] += n
        if freed:
            self.hold_freeing[p.name] = (pend + freed, FREEING_REPORTS)
        if drops:
            out.append((p.name, {"t": P.ORDERS, "drops": drops}))

    def _hold_free(self, p, free, short, now, out) -> dict:
        """A ctx with holds reports its free pages: its oldest holds go when it runs low (_hold_room). Its held pages
        are listed as secondary copies, which the directory counts as free space while the engine does not; its
        resident blocks are main copies the directory must not make room from (its pool is the service's to manage, by
        name): both count as free in its report. Returns the report's free bytes per pool."""
        self._hold_room(p, free.get(self.lc_of_lg[self.fa_lg], 0.0), short, now, out)  # (its FA pool's)
        st = self.core.ls[p.loc]
        for k in free:
            free[k] += st.secondary.get(k, 0.0)
        nres = sum(e[0] for e in self.resident.get(p.name, {}).values())
        for k, bpb in st.fa_pools:
            if nres and k in free:
                free[k] += nres * bpb
        return free

    def _on_evicted(self, name, msg, now, out):
        """EVICTED {req, k}: the ctx cut a hold to its first k blocks on its own (its fallback when the directory's
        drops come too late; a drop rounded down to a node of its cache)."""
        p = self.parts[name]
        self.counters["hold_evicted"] += 1
        if self.core is None:
            return
        ref, k = self._hold_ref(p, msg["req"]), int(msg.get("k", 0))
        e = self.resident.get(p.name, {}).get(ref)
        if e is not None and e[0] > k:  # (the pool's only copy of those blocks: the conversation computes again)
            self.counters["resident_lost"] += 1
            self.counters["resident_lost_blocks"] += e[0] - max(0, k)
        self.counters["hold_evicted_blocks"] += self._hold_cut(p, ref, k, now, out, evicted=True)

    def _ctx_freed_hold(self, name, msg, r, now, out) -> None:
        """CTX_FREE {held}: what the ctx keeps of the request it released. A hold the directory will not know (the
        switch is off, or the request is unknown) is let go: the ctx is told to drop it by name."""
        held = int(msg.get("held", 0) or 0)
        if not held:
            return
        if r is None or self.core is None or not self.cfg.policy.ctx_private_copies:
            out.append((name, {"t": P.ORDERS, "drops": [{"req": msg["req"], "from": 0}]}))
            self.counters["held_refused"] += 1
            return
        self._hold_add(r.ctx, r.ref, r.keys, min(held, len(r.keys)), now)

    def _forget_holds(self, p) -> None:
        """Ctx p is lost: its holds and resident sessions with it (the core cuts their chains where they were the
        pool's only copy)."""
        self.holds.pop(p.name, None)
        self.hold_alias.pop(p.name, None)
        self.hold_t.pop(p.name, None)
        for e in self.resident.pop(p.name, {}).values():
            self.counters["resident_lost"] += e[0] > 0
            self.counters["resident_lost_blocks"] += e[0]

    # ------------------------------------------------------------------ resident sessions
    def _resident_admit(self, r) -> None:
        """A request admitted on a ctx that holds its conversation's earlier prompt: how long the conversation was away,
        and the resident hold it counts on stays in use."""
        p = r.ctx
        c, ref = self._hold_best(p, r.keys, len(r.keys))
        if not c:
            return
        r.back_s = self._now - self.hold_t.get(p.name, {}).get(ref, self._now)
        e = self.resident.get(p.name, {}).get(ref)
        if e is not None:
            e[2], e[3], r.res = self._now, e[3] + 1, ref

    def _resident_done(self, r) -> None:
        if r.res is not None:
            e = self.resident.get(r.ctx.name, {}).get(self._hold_ref(r.ctx, r.res))
            if e is not None and e[3] > 0:
                e[3] -= 1
            r.res = None

    def _resident_reread(self, p, out) -> None:
        """The directory dropped a chain a part of which was this ctx's alone (a host made room from its root; it was
        cut at a lost block). The engine still has the pages, but the pool no longer counts on them: a resident hold
        with nothing left on the books is an ordinary hold again (the ctx's mark is taken back)."""
        res = self.resident.get(p.name, {})
        for ref, e in list(res.items()):
            hk, k = self.holds[p.name][ref]
            n = self.core.main_at(hk[:k], p.loc)
            if n < e[0]:
                self.counters["resident_unlisted"] += 1
                self.counters["resident_unlisted_blocks"] += e[0] - n
                e[0] = n
                if not n and not e[1]:
                    del res[ref]
                    out.append((p.name, {"t": P.ORDERS, "marks": [{"req": ref, "sole": 0}]}))

    def _resident_try(self, r, now, out) -> None:
        """The hold of request r (just listed; its request has left the ctx in the directory) may become, or grow as,
        the pool's only copy of its blocks: the ctx is asked to mark it; the host's copy goes once it answered."""
        p = r.ctx
        res = self.resident.setdefault(p.name, {})
        back = r.back_s
        if back == -1.0:
            return  # (asked once per request: at its claim or its end, whichever comes first)
        r.back_s = -1.0
        e = res.get(r.ref)
        if e is None and (back is None or back > self.ctx_resident_gap_s):
            return
        if e is not None and e[1]:
            return  # (a mark is out for it)
        hk, k = self.holds[p.name][r.ref]
        if e is not None:
            # (what the directory has of it as the ctx's alone: a host that dropped a chain's tail took the part of it
            # listed on the ctx along; the engine still has the pages, the pool does not count on them any more)
            e[0] = self.core.main_at(hk[:k], p.loc)
        have = e[0] if e is not None else 0
        want = k - have
        if want <= 0:
            return
        budget = int(self.ctx_resident_tokens // self.cfg.tokens_per_block)
        room = budget - sum(x[0] if ref == r.ref else max(x[0], x[1]) for ref, x in res.items())
        if room < want:
            # resident holds nobody has used for ctx_resident_idle_s go for it, the longest idle first (their
            # conversations compute again if they come back); none idle for less, and none if that is not enough
            idle = sorted((x[2], ref, x[0]) for ref, x in res.items() if ref != r.ref and not x[3] and not x[1]
                          and now - x[2] >= self.ctx_resident_idle_s)
            if have or room + sum(n for _, _, n in idle) >= want:
                for _, ref, n in idle:
                    if room >= want:
                        break
                    room += n
                    self.counters["resident_dropped"] += 1
                    self.counters["resident_dropped_blocks"] += n
                    self._hold_cut(p, ref, 0, now, out)
                    out.append((p.name, {"t": P.ORDERS, "drops": [{"req": ref, "from": 0}]}))
        if room < want and not have:  # a conversation becomes resident whole or not at all; one that is grows by
            self.counters["resident_full"] += 1  # what fits
            if e is not None:  # (it took in a hold whose mark was out: the ctx's mark is taken back)
                del res[r.ref]
                out.append((p.name, {"t": P.ORDERS, "marks": [{"req": r.ref, "sole": 0}]}))
            return
        want = min(want, room)
        if want <= 0:
            self.counters["resident_full"] += 1
            return
        if e is None:
            e = res[r.ref] = [0, 0, now, 0]
        e[1], e[2] = have + want, now
        self.counters["resident_marks"] += 1
        out.append((p.name, {"t": P.ORDERS, "marks": [{"req": r.ref, "sole": 1}]}))

    def _on_marked(self, name, msg, now, out):
        """MARKED {req, k}: the ctx holds k blocks under that name and will not let them go for room while other holds
        are left. Only now may the host's copy of those blocks go: the ctx's becomes the main one (core promote_copy)."""
        p = self.parts[name]
        if self.core is None:
            return
        ref = self._hold_ref(p, msg["req"])
        res = self.resident.get(p.name, {})
        e, h = res.get(ref), self.holds.get(p.name, {}).get(ref)
        if e is None or not e[1] or h is None:
            self.counters["marked_unknown"] += 1
            return
        goal, e[1] = min(e[1], int(msg.get("k", 0)), h[1]), 0
        if goal > e[0]:
            n, drops = self.core.promote_copy(h[0][:goal], p.loc, now)
            self._route(drops, out)
            e[0] = self.core.main_at(h[0][:h[1]], p.loc)
            self.counters["resident_made"] += n > 0
            self.counters["resident_blocks"] += n
        if not e[0]:  # nothing of it is the only copy (the ctx had let it go, or no host copy of it was at rest)
            del res[ref]
            self.counters["resident_none"] += 1
            if int(msg.get("k", 0)):
                out.append((name, {"t": P.ORDERS, "marks": [{"req": ref, "sole": 0}]}))
            return
        # how far the ctx's only copy reaches: short of room it lets the blocks past it go first (the pool has them
        # elsewhere). A hold is a prefix, so what lies before its last block that is the ctx's alone stays with it (a
        # conversation's first blocks are often another's too, their main copy not on this ctx)
        m = self._main_end(h[0], h[1], p.loc)
        if 0 < m < h[1]:
            self.counters["resident_marks_k"] += 1
            out.append((name, {"t": P.ORDERS, "marks": [{"req": ref, "sole": 1, "k": m}]}))

    def _main_end(self, keys, k, loc) -> int:
        """The end of the last of the chain's first ``k`` blocks whose main copy is at ``loc`` (0: none is): the
        shortest prefix with as many such blocks as all k (their count only grows with the prefix), by bisection."""
        n = self.core.main_at(keys[:k], loc)
        lo, hi = n, k
        while lo < hi:
            mid = (lo + hi) // 2
            if self.core.main_at(keys[:mid], loc) >= n:
                hi = mid
            else:
                lo = mid + 1
        return lo if n else 0

    def _ctx_free_missing(self, r) -> None:
        """Holds: request r ended on its gen, and its ctx never said it released it within the lease time-out (it was
        kept for that release, which says what the ctx holds of it): forgotten now."""
        self.counters["ctx_free_missing"] += 1
        r.ctx_freed = True
        self._resident_done(r)
        self._forget(r)
