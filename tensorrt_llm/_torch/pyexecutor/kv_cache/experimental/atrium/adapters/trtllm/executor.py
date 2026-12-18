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
"""The rank agent's executor-thread side: the hooks the engine's executor calls on its own thread (``exec_*``, the
scheduler's queries ``ctx_parked``, ``held_prompt_tokens``, ``reclaimable_pages``, ``holds_pages``, ``gen_init_wait``).

They read a few slot ids, queue snapshot copies on the execution stream, record one CUDA event at most and queue a job
for the pool thread: no message, no hashing (rank.py's module docstring has the threads). Mixed into ``AtriumRank``.
"""

import time
from typing import Dict, Optional

import numpy as np

from ...metrics import schema as MS
from ...metrics.engine import server_of

from . import launchahead
from .rankstate import CtxReq, GenReq, _mx_path


class ExecutorHooks:
    """The executor thread's hooks of ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ============================================================================== executor thread
    def exec_admit(self, rid: int, ref: str, tokens: np.ndarray, prompt_len: int, scope, salt,
                   expect_gen: bool, max_tokens: int = 0) -> None:
        """ctx: a new request reached this rank. Starts its lookup; it is held out of scheduling until it lands."""
        if self.degraded or not self.ready or (self.tpctx is not None and not self.tpctx.active):
            return  # (no service, or none yet: no READY, the directory has not built, or not every member is in)
        if self.stage_budget and self._stage_bind(rid, str(ref), tokens, int(prompt_len), salt):
            return
        if self.tpctx is not None and self.tpctx.activate(rid, str(ref), tokens, prompt_len, scope, salt, expect_gen,
                                                          max_tokens):
            return  # (a context member: looked up at enqueue)
        t0 = time.perf_counter()
        k = (int(prompt_len) - 1) // self.tpb
        st = CtxReq(rid, str(ref), tokens, int(prompt_len), max(k, 0), scope, salt, bool(expect_gen),
                    t0=time.monotonic(), max_tokens=int(max_tokens or 0))
        st.snap_lo = max(0, st.k - self.win_blocks)
        n = self._returned.get(rid)
        if n:
            st.land_after = st.t0 + self.readmit_s * 2 ** (n - 1)
            self.counters["land_backoffs"] += 1
        with self._cv:
            if rid in self._ctx:
                return
            self._ctx[rid] = st
            self._ctx_by_ref[st.ref] = st
            if self._mx is not None:
                self._mx.stage(st.t0, st.ref, MS.ST_FETCHED, self._own_dev, st.prompt_len)
            if st.k <= 0:
                st.state = "ready"
            else:
                self._jobs.append(("admit", st))
        if st.k > 0:
            self.ch.wake()
        self._exec_done("admit", t0)

    def exec_known(self, rid: int) -> bool:
        return rid in self._ctx

    def exec_seen(self, rids) -> None:
        """ctx (executor, every scheduler pass): the engine still holds these requests (its active ones, started or
        not). The sweep abandons only requests the engine stopped listing (lock-free: one float per request)."""
        now = time.monotonic()
        ctx = self._ctx
        for r in rids:
            st = ctx.get(r)
            if st is not None:
                st.seen_t = now

    def exec_ctx_pass(self, reasons) -> None:
        """ctx (executor, after every scheduler pass): {request id: why its first chunk was left out}; a page refusal
        marks the request for the starvation guard (``_ctx_starving``). Lock-free: one float per request."""
        now = time.monotonic()
        dt = now - self._t_ctx_pass
        if 0.0 < dt < 5.0:
            self._pass_dt += 0.1 * (dt - self._pass_dt)
        self._land_rate(dt)  # (the prefill rate on wall time: landadmit.py)
        self._t_ctx_pass = now
        ctx = self._ctx
        refused = False
        for rid, why in reasons.items():
            if why == "page_refused":
                refused = True
                st = ctx.get(rid)
                if st is not None:
                    st.refused_t = now
        if refused and self._staged:  # (land at enqueue: staged landings give their pages up first)
            with self._cv:
                if self._stage_pressure(self._chunk_bytes()):
                    self.counters["stage_pressure_refused"] += 1
            self.ch.wake()
        if refused and not self._free_soon:
            self._free_soon = True  # (the claim goes out now, not up to a report period later)
            self.ch.wake()
        # the window-pool breaker also when no first chunk is a candidate (a started prefill alone waits for window
        # pages: the gate, and _break_wedge with it, runs only for first-chunk candidates). Looked at only once no
        # chunk ran for ctx_wedge_s while work waits.
        if (self.ctx_wedge_s > 0 and self.win_lg is not None
                and now - max(self._t_ctx_chunk, self._t_wedge) >= self.ctx_wedge_s
                and now - self._t_wedge_look >= 0.1
                and (reasons or any(st.started and not st.prefill_sent for st in list(ctx.values())))):
            self._t_wedge_look = now
            with self._cv:
                acted = self._break_window_wedge([], self.be.room_bytes(), now)
            if acted:
                self.ch.wake()

    def ctx_parked(self, rid: int) -> bool:
        """ctx: the request is admitted here and not schedulable yet: its plan has not come back, its prefix is queued
        for landing or landing, or the hold-and-wait breaker is taking its landed prefix back (state "unland")
        (lock-free read: the engine asks for every unstarted request each round)."""
        s = self._ctx.get(rid)
        return (s is not None and s.state in ("new", "asked", "queued", "landing", "unland") and not s.started
                and not s.freed)

    def exec_pending(self, rids) -> set:
        """ctx: of `rids` (first-chunk candidates), those that may not be scheduled yet. Never waits: neither for a
        lookup still unanswered nor for a landing."""
        t0 = time.perf_counter()
        broke = False
        with self._cv:
            out = set()
            now = time.monotonic()
            if self.ctx_wedge_s > 0 and now - max(self._t_ctx_chunk, self._t_wedge) >= self.ctx_wedge_s:
                broke = self._break_wedge(rids, now)
            for r in rids:
                s = self._ctx.get(r)
                if s is None or s.state == "ready":
                    continue
                if s.state in ("new", "asked") and not s.planned and now - s.t0 > self.admit_timeout_s:
                    # no answer (service gone, message lost): the request computes; a late answer is refused
                    s.state = "ready"
                    self.counters["admit_timeout"] += 1
                    continue
                out.add(r)
                self.counters[f"gate_held_{s.state}"] += 1  # (per scheduler pass: what keeps first chunks back)
        if self.lockstep is not None:  # (a context member: its answers against what the last point decided)
            self.lockstep.dg.gate(rids, out)
        if broke:
            self.ch.wake()
        if self._mx is not None:
            now = time.monotonic()
            if self._mx_steps is not None:
                self._mx_steps.gate(now, rids, out, self._ctx, self.land_aged_s)
            for r in rids:
                st = self._ctx.get(r)
                if st is not None and r not in out and not st.mx_stamped & 1:
                    st.mx_stamped |= 1
                    self._mx.stage(now, st.ref, MS.ST_BATCHED, self._own_dev)
        self._exec_done("gate", t0)
        return out

    def exec_ready_view(self, rids) -> tuple:
        """ctx, read-only (the executor's min-batch waiter): of `rids` (first-chunk candidates), the new tokens of those
        that may be scheduled now (landed, or a miss), how many are still on their way (lookup, landing queue,
        landing, or a landed prefix being taken back), and how many atrium does not know yet. No side effects
        (exec_pending breaks wedges, counts and stamps metrics; this does none of that)."""
        ready = coming = unknown = 0
        with self._cv:
            for r in rids:
                s = self._ctx.get(r)
                if s is None:
                    unknown += 1
                elif s.state == "ready":
                    ready += max(0, int(s.prompt_len) - int(s.q) * self.tpb)
                elif s.state in ("new", "asked", "queued", "landing", "unland"):
                    coming += 1
        return ready, coming, unknown

    def _break_wedge(self, rids, now: float) -> bool:
        """ctx (executor, a scheduler pass with no context chunk run for ctx_wedge_s; under the lock): hold-and-wait
        breaker. Landed requests that have not started hold their prefixes' pages; when this GPU's FA pool has less
        room above the engine's resume floor than one chunk needs, nothing runs -- a started prefill cannot take its
        next chunk, a landed request cannot start (KvCache resume refuses above max_util_for_resume) -- and before this
        breaker nothing moved until the sweep abandoned the landed requests (up to 10 minutes). The newest landings
        among `rids` give up their receive caches, as many as one chunk needs (``_job_unland``): their pages go back to
        the engine (published ones stay in its reuse tree, evictable). Those requests compute their prompts and do not
        land again; both budgets count them whole. One action per ctx_wedge_s at most. True when it acted (the caller
        wakes the pool thread)."""
        if now - self._t_wedge_look < 0.1:
            return False
        self._t_wedge_look = now
        landed = [s for r in rids if (s := self._ctx.get(r)) is not None and s.state == "ready" and s.rs is not None
                  and not s.started and not s.freed]
        rooms = self.be.room_bytes()
        room = rooms.get(self.fa_lg, 0)
        need = self._chunk_bytes() - room
        if need > 0 and self._stage_pressure(need):  # (land at enqueue: staged landings go before active ones)
            self._t_wedge = self._wedge_open = now
            self.counters["ctx_wedge_unstaged"] += 1
            return True
        if not landed or need <= 0:
            return self._break_window_wedge(landed, rooms, now)
        page = self.be.page_bytes(self.fa_lg)
        landed.sort(key=lambda s: s.ready_t, reverse=True)  # the newest landing first
        took, pages = [], 0
        for s in landed:
            took.append(s)
            pages += int(s.q)
            if pages * page >= need:
                break
        for s in took:
            s.state = "unland"
            self._jobs.append(("unland", s))
        idle = now - self._t_ctx_chunk
        self._t_wedge = self._wedge_open = now
        self.counters["ctx_wedge_breaks"] += 1
        self.counters["ctx_wedge_unlanded"] += len(took)
        self.counters["ctx_wedge_pages"] += pages
        if self.counters["ctx_wedge_breaks"] <= 20:
            last = " (later ones counted only)" if self.counters["ctx_wedge_breaks"] == 20 else ""
            self._log("warning", f"hold-and-wait: no context chunk for {idle:.1f} s, {room // page} pages above the "
                                 f"resume floor for a chunk of {self._chunk_bytes() // page}; {len(took)} of "
                                 f"{len(landed)} landed requests give up their prefixes ({pages} pages) and compute "
                                 f"them{last}")
        return True

    def _break_window_wedge(self, landed, rooms: Dict[int, int], now: float) -> bool:
        """The hold-and-wait breaker for the window pool (``_break_wedge`` when the FA pool is not the one short;
        under the lock). The engine's page budget leaves out a window pool whose window is shorter than a chunk, so it
        never reports a window deficit. The directory keeps that pool within its watermarks, which can be below one
        chunk (16k-token chunks: 512 pages, and a ctx GPU held 501 free behind 16.1 GiB of snapshots for an hour).
        With less room there than one chunk needs and no chunk run for ctx_wedge_s:
        - the newest unstarted landings give up their receive caches (their window pages, as the FA breaker does);
        - what they do not cover is claimed in the window pool (FREE "pool_short"). The directory makes it with that
          pool's own units (its snapshots at rest here), by the usual demote / drop orders.
        Nothing with room for a chunk. True when it acted."""
        if self.win_lg is None:
            return False
        wpage = self.be.page_bytes(self.win_lg)
        need = self.chunk_tokens // self.tpb * wpage - rooms.get(self.win_lg, 0)
        if need <= 0:
            return False
        holders = sorted((s for s in landed if s.rs_win is not None and len(s.rs_win[1])), key=lambda s: s.ready_t,
                         reverse=True)  # the newest landing first
        took, pages = [], 0
        for s in holders:
            if pages * wpage >= need:
                break
            took.append(s)
            pages += len(s.rs_win[1])
        for s in took:
            s.state = "unland"
            self._jobs.append(("unland", s))
        short = int(need - pages * wpage)
        if short > 0:
            self._claim_pool[self.win_lg] = max(self._claim_pool.get(self.win_lg, 0), short)
            self.counters["ctx_wedge_win_claims"] += 1
            self.counters["ctx_wedge_win_claim_bytes"] += short
        idle = now - self._t_ctx_chunk
        self._t_wedge = self._wedge_open = now
        self.counters["ctx_wedge_win_breaks"] += 1
        self.counters["ctx_wedge_unlanded"] += len(took)
        if self.counters["ctx_wedge_win_breaks"] <= 20:
            self._log("warning", f"hold-and-wait (window pool): no context chunk for {idle:.1f} s, "
                                 f"{rooms.get(self.win_lg, 0) // wpage} window pages free for a chunk of "
                                 f"{self.chunk_tokens // self.tpb}; {len(took)} landed requests give up theirs "
                                 f"({pages} pages), {max(0, short) // wpage} pages claimed from the directory")
        return True

    def exec_chunk(self, rid: int, cache, pos_end: int, last: bool, req=None) -> None:
        """ctx: a context chunk ending at token `pos_end` was launched; called before its commit. The window snapshot
        at the prompt end (window + rewind tail) is copied block by block, on the execution stream, from pages this
        request (or its receive cache) still holds: a commit unlocks window pages that went stale, so the tail must be
        taken from the chunk that wrote it. ``req``: the engine's request (prefix streaming reads its parameters)."""
        now = time.monotonic()
        self._t_ctx_chunk = now
        if self._wedge_open:
            self.lat["ctx_wedge_recover_ms"].add((now - self._wedge_open) * 1e3)
            self._wedge_open = 0.0
        st = self._ctx.get(rid)
        if st is None or st.k <= 0 or st.prefill_sent or st.freed:
            return
        prev = st.pos_done or int(st.landed) * self.tpb
        tok = max(0, int(pos_end) - prev)
        self._alloc["chunks"] += tok * self.be.page_bytes(self.fa_lg) / self.tpb
        self._la_tok += tok  # (this pass's tokens: the prefill rate, landadmit._land_rate)
        if not st.started and self._returned:
            self._returned.pop(rid, None)
        self._ps_first_chunk(st, req, cache)  # (prefix streaming, at its first chunk: prefixstream.py)
        st.started = True
        st.pos_done = int(pos_end)
        if self._mx is not None and not st.mx_stamped & 2:
            st.mx_stamped |= 2
            self._mx.stage(time.monotonic(), st.ref, MS.ST_FIRST_CHUNK_LAUNCHED, self._own_dev, int(pos_end))
        if self.win_lg is None:
            return
        try:
            self._chunk_snapshots(st, cache, pos_end, last)
        except Exception as exc:  # noqa: BLE001 - a snapshot is an optimisation: never the executor's crash
            # (an IndexError here once hard-killed the ctx server); the request goes on without its snapshot
            st.snap_failed = True
            self.counters["snap_error"] += 1
            if self.counters["snap_error"] <= 5:
                import traceback

                self._log("error", f"snapshot copy of {st.ref} failed, the request goes on without it: {exc!r}\n"
                                   f"{traceback.format_exc()}")

    def _chunk_snapshots(self, st: CtxReq, cache, pos_end: int, last: bool) -> None:
        t0 = time.perf_counter()
        if st.forks:
            # fork points: their windows, from the chunk that wrote them (as the end snapshot below)
            for fk in st.forks:
                self._set_wait(fk[2][0], executor=True)
                self._win_copy(st, cache, fk[1], min(fk[0], pos_end // self.tpb), fk[2][1], fk[3])
        if st.snap_failed or pos_end < (st.snap_lo + 1) * self.tpb:
            return
        if st.snap_set is None:
            with self._cv:
                st.snap_set = self._snap_reserve.popleft() if self._snap_reserve else None
            if st.snap_set is None:
                # (the manager serializes its callers; on the executor's stream: its copies follow the borrow)
                got = self.be.borrow_window(self.win_blocks, stream=self.be.exec_stream())
                if got is not None:
                    st.snap_set = (got[0], np.asarray(got[1], np.int64))
                    self.counters["snap_borrow_exec"] += 1
            if st.snap_set is None:
                st.snap_failed = True
                self.counters["snap_no_reserve"] += 1
                return
            st.snap_lo = max(0, st.k - self.win_blocks)  # a set of the configured size
            st.snap_done = np.zeros(st.k - st.snap_lo, bool)
        self._set_wait(st.snap_set[0], executor=True)
        self._snap_copy(st, cache, min(st.k, pos_end // self.tpb))
        if last and not st.snap_done.all():
            st.snap_failed = True
            self.counters["snap_incomplete"] += 1
        self._exec_done("chunk", t0)

    def exec_prefill_end(self, rid: int, cache) -> None:
        """ctx: the last context chunk was committed. Reads the FA slots (after the commit: a commit may rebase a
        block onto the tree's page) and queues the prefill report; one CUDA event marks the forward and the snapshot
        copies on the execution stream."""
        st = self._ctx.get(rid)
        if st is None or st.k <= 0 or st.prefill_sent or st.freed:
            return
        t0 = time.perf_counter()
        if st.snap_set is not None and not st.snap_done.all():
            st.snap_failed = True
            self.counters["snap_incomplete"] += 1
        fa = self.be.cache_slots(cache, self.fa_lg, st.k)
        st.read_epoch = self._epoch_capture()  # (TRTLLM_ATRIUM_EXPORT_EPOCH: before anything can return its pages)
        if self.land_backfill:
            st.pf_t = time.monotonic()  # (TRTLLM_ATRIUM_LAND_BACKFILL: the hold time's start)
        ev = self.be.exec_event()
        st.prefill_sent = True
        with self._cv:  # (a context member's report: at the next lockstep point, tpctx.prefill_steps)
            (self._jobs if self.tpctx is None else self.lockstep.local).append(("prefill", st, fa, ev))
        self.ch.wake()
        if self._mx is not None:  # (the host queued it: the GPU runs it later, prefill_gpu_done)
            self._mx.stage(time.monotonic(), st.ref, MS.ST_PREFILL_LAUNCHED, self._own_dev,
                           int(st.prompt_len - st.landed * self.tpb))
        self._exec_done("prefill_end", t0)

    def exec_last_use(self, cache) -> None:
        """ctx: a request's last chunk was committed (after exec_prefill_end). With release_at_last_use, its cache
        moves onto a hold stream now, while the last work queued on the executor's stream that uses its pages is that
        chunk's forward and snapshot copies (backend.last_use)."""
        if not self._releases_at_last_use():
            if self.release_at_last_use and self.role == "ctx":
                self.counters["last_use_unengaged"] += 1  # (on, but its host is not measured ahead yet)
            return
        t0 = time.perf_counter()
        try:
            if self.be.last_use(cache):
                self.counters["last_use_moves"] += 1
            else:
                self.counters["last_use_inactive"] += 1  # (the cache is not active: nothing to move)
        except Exception as exc:  # noqa: BLE001 - the cache keeps the executor's stream: its releases wait longer
            self.counters["last_use_error"] += 1
            if self.counters["last_use_error"] <= 5:
                self._log("error", f"moving a cache to its release stream failed: {exc!r}")
        self._exec_done("last_use", t0)

    def _releases_at_last_use(self) -> bool:
        return launchahead.releases_at_last_use(self)

    def _launch_look(self, running: bool) -> None:
        launchahead.look(self, running)

    def _snap_copy(self, st: CtxReq, cache, upto: int) -> None:
        self._win_copy(st, cache, st.snap_lo, upto, st.snap_set[1], st.snap_done)

    def _win_copy(self, st: CtxReq, cache, lo: int, upto: int, dst_all, done: np.ndarray) -> None:
        """Window blocks [lo, upto) of a snapshot page set (its block lo at dst_all[0]) not copied yet, from the
        request's cache pages (or its receive cache's), on the execution stream."""
        if upto <= lo:
            return
        need = ~done[: upto - lo]
        if not need.any():
            return
        t0 = time.perf_counter()
        cur = self.be.cache_slots(cache, self.win_lg, upto)[lo:upto]
        src = np.where(need & (cur >= 0), cur, -1)
        if st.rs_win is not None:
            f, rsl = st.rs_win
            miss = np.flatnonzero(need & (src < 0))
            if miss.size:
                b = lo + miss
                ok = (b >= f) & (b < f + rsl.size)
                src[miss[ok]] = np.asarray(rsl)[b[ok] - f]
        take = src >= 0
        if not take.any():
            return
        dst = np.asarray(dst_all, np.int64)[: upto - lo]
        store = self.be.gpu_store()
        t1 = time.perf_counter()
        self.be.exec_copy(store, {self.win_lg: dst[take]}, store, {self.win_lg: src[take]})
        self.lat["chunk_slots"].add((t1 - t0) * 1e3)
        self.lat["chunk_copy"].add((time.perf_counter() - t1) * 1e3)
        done[: upto - lo] |= take
        self.counters["snap_copy_blocks"] += int(take.sum())

    def exec_adopt(self, rid: int, cache) -> bool:
        """The executor is releasing request `rid`'s cache. True: atrium keeps it (do not close it)."""
        if self.lockstep is not None and not self.lockstep.claims and self.tpctx is None:
            return False  # (a gen instance whose main copies stay on the ctx side: the engine frees its pages)
        if self.degraded or not self.ready:
            cache = None  # (no service, or none yet: the engine frees it; the request's own state here is let go)
        t0 = time.perf_counter()
        took = reported = False
        if self.role == "ctx":
            st = self._ctx.get(rid)
            if st is not None:
                reported = st.prefill_sent
                keep = st.prefill_sent and cache is not None
                if self.land_backfill and st.pf_t:
                    self._land_hold_note(time.monotonic() - st.pf_t)  # (TRTLLM_ATRIUM_LAND_BACKFILL: the hold time)
                fa = self._ps_adopt_slots(st, cache) if keep else None  # (prefix streaming: prefixstream.py)
                jobs = self.lockstep.local if self.lockstep is not None else self._jobs  # (a member: at a point)
                with self._cv:
                    self._ctx.pop(rid, None)
                    st.freed = True
                    if fa is not None:
                        jobs.append(("adopt_ctx", st, cache, fa))
                        took = True
                    else:
                        st.ps_spoiled = True  # (its pages go back to the engine: a push of them fails, prefixstream.py)
                        # (a cache whose slots cannot be read is left to the engine; what its prefill report named
                        # is reported lost)
                        jobs.append(("abandon", st, keep))
                        if st.landed and not st.started:
                            # its admission refused it after its landing: the engine admits it again (readmit_s)
                            self._returned[rid] = self._returned.pop(rid, 0) + 1
                            if len(self._returned) > 4096:
                                self._returned.popitem(last=False)
                            self.counters["landings_returned"] += 1
                self.ch.wake()
        else:
            g = self._gen.get(rid)
            if g is not None:
                reported = True
                keep = cache is not None
                fa = self._adopt_slots(cache, g.k) if keep else None
                with self._cv:
                    self._gen.pop(rid, None)
                    # (a TP member: the hold is made at the next lockstep point, on every member alike)
                    jobs = self.lockstep.local if self.lockstep is not None else self._jobs
                    if fa is not None:
                        if self.lockstep is not None:  # (a member: for gen_done_after_end; no clock read elsewhere)
                            g.t_end = time.monotonic()
                        jobs.append(("adopt_gen", g, cache, fa))
                        took = True
                    else:
                        jobs.append(("gen_abandon", g, keep))
                self.ch.wake()
        if took:
            self._exec_done("adopt", t0)
            if self._mx is not None and self.role == "gen":
                self._mx.stage(time.monotonic(), g.ref, MS.ST_DECODE_DONE, self._own_dev,
                               int(getattr(cache, "num_blocks", 0) or 0))
        elif reported:
            # the engine frees the cache when this returns: pages its report named (its prefill's, its claim's) may be
            # read under the current export epoch (TRTLLM_ATRIUM_EXPORT_EPOCH), which advances first
            self._epoch_invalidate("adopt")
        return took

    def exec_lockstep_payload(self) -> Optional[bytes]:
        """The lockstep channel, rank 0 of a TP instance: what the members apply at this iteration's lockstep point
        (None: nothing)."""
        return self.lockstep.payload() if self.lockstep is not None else None

    def exec_lockstep_apply(self, payload: Optional[bytes]) -> None:
        """The lockstep channel, every rank of a TP instance, at the same point of the same iteration."""
        if self.lockstep is not None:
            t0 = time.perf_counter()
            self.lockstep.apply(payload)
            self._exec_done("lockstep", t0)

    def exec_received(self, rid: int, ref: str, cache, prompt_len: int, tokens=None, salt=None) -> None:
        """gen: the prompt KV of `rid` arrived in its cache. ``tokens`` / ``salt`` (checksum mode): to digest the
        claimed pages at the blocks the ctx sampled."""
        if self.degraded or not self.ready or (self.lockstep is not None and not self.lockstep.claims):
            # (no service or none yet; an instance whose main copies stay on the ctx side: nothing to claim. A TP
            # member before READY has no lockstep channel: a claim held then would never be released on it)
            return
        if self._gl_received(rid):
            return  # (prefix streaming: a landing that failed after its ctx released the prefix; genlanding.py)
        t0 = time.perf_counter()
        k = (int(prompt_len) - 1) // self.tpb
        if k <= 0:
            return
        fa = self.be.cache_slots(cache, self.fa_lg, k)
        if fa.size != k or (fa < 0).any():
            self.counters["claim_bad_slots"] += 1
            return
        g = GenReq(rid, str(ref), k, fa, read_epoch=self._epoch_capture())  # (TRTLLM_ATRIUM_EXPORT_EPOCH)
        if (self.cfg.checksum or self.trace_keys) and tokens is not None and len(tokens) >= k * self.tpb:
            g.tokens = np.asarray(tokens[: k * self.tpb], np.int64).copy()
            g.salt = salt
        if self._mx is not None:  # (before the claim is queued: the service's hand-off must not precede it)
            self._mx.stage(time.monotonic(), g.ref, MS.ST_GEN_ADMIT, self._own_dev)
        with self._cv:
            self._gen[rid] = g
            if self.lockstep is not None:
                # a TP member: known by its reference at the next lockstep point, before any point can bring its
                # claim's ACK (registered there in pieces: never under the hold lock on the executor thread here)
                self.lockstep.local.append(("claim_reg", g))
            self._jobs.append(("claim", g))
        self.ch.wake()
        self._exec_done("received", t0)

    def _mx_register(self) -> None:
        """Metrics devices named as the directory names its locations (``ctx3.1``, ``gen6.0``, ``host3``)."""
        rec = self._mx
        for lid, x in self.locs.items():
            self._dev[lid] = rec.dev_id(f"{x['role']}{x['node']}.{x['device']}", "gpu", x["role"], x["node"])
        for lid, node in self.host_locs.items():
            self._dev[lid] = rec.dev_id(f"host{node}", "host", "none", node)
        self._own_dev = self._dev.get(self.loc, -1)
        if self._mx_steps is not None:
            per_node = sum(1 for x in self.locs.values() if x["node"] == self.node and x["role"] == self.role)
            srv = server_of(self.role, self.node, self._mx_steps.dist_rank, per_node or 4)
            self._mx_steps.bind(self._own_dev, rec.dev_id(srv, "server", self.role, self.node))
        kv = float(sum(self.be.capacity_bytes().values()))
        total = float(self.be.hbm_bytes()) if hasattr(self.be, "hbm_bytes") else float("nan")
        rec.device(time.monotonic(), self._own_dev, total, total - kv, kv)

    def _mx_landing(self, st, ok: int) -> None:
        """Transfer rows of a landing, one per source path."""
        now = time.monotonic()
        rec = self._mx
        for path, nb in (st.land_bytes or {}).items():
            src = self._dev.get(st.land_src.get(path, -1), -1) if st.land_src else -1
            rec.transfer(st.t0, st.slot_wait_t or st.land_t, now, src, self._own_dev, _mx_path(path), MS.R_LOAD, 0,
                         nb, 1, self._own_dev, st.ref, ok)
        if ok:
            rec.stage(now, st.ref, MS.ST_LANDED, self._own_dev)
            if st.slot_wait_t:
                rec.hist(self._mx_slot, int((st.slot_wait_t - st.land_t) * 1e9))

    def _borrow_set(self, n: int):
        """``n`` window pages for a snapshot set (pool thread), with the event its copies wait for (``_set_wait``)."""
        bs = getattr(self.be, "borrow_stream", None)
        ahead = getattr(self.be, "evict_ahead_window", None)
        evicted = ahead(n) if ahead is not None else 0
        if evicted:
            self.counters["snap_borrow_evicted_ahead"] += 1
            self.counters["snap_borrow_evicted_pages"] += int(evicted)
        got = self.be.borrow_window(n) if bs is None else self.be.borrow_window(n, stream=bs)
        if got is not None and len(got[0]):
            self._set_ev[int(got[0][0])] = self._record_on(bs)
        return got

    def _set_wait(self, tags, stream=None, executor: bool = False) -> bool:
        """Before the first copy into a borrowed set: ``stream`` (the backend's own when None; the executor's current
        one with ``executor``) waits for the set's borrow. True: the borrow (its slots' previous users) was not done
        yet."""
        ev = self._set_ev.pop(int(tags[0]), None) if len(tags) else None
        if ev is None:
            return False
        peek = getattr(self.be, "peek", None)  # (a read for the status line only: it must not move the event)
        pending = peek is not None and not peek(ev)
        self.be.wait_on(self.be.exec_stream() if executor else stream, ev)
        self.be.destroy(ev)
        return pending

    def _set_forget(self, tags) -> None:
        ev = self._set_ev.pop(int(tags[0]), None) if len(tags) else None
        if ev is not None:
            self.be.destroy(ev)

    def _digest(self, store, lg: int, slots) -> np.ndarray:
        """Checksum digests of pages (checksum mode), timed: the pool thread waits for them."""
        t0 = time.perf_counter()
        try:
            return self.be.checksum(store, lg, slots)
        finally:
            dt = time.perf_counter() - t0
            self.lat["digest"].add(dt * 1e3)
            if self._mx is not None:
                self._mx.hist(self._mx_digest, int(dt * 1e9))

    def _stamp(self, st, stage: int, now: Optional[float] = None) -> None:
        """A request stage on this rank (metrics on)."""
        if self._mx is not None:
            self._mx.stage(time.monotonic() if now is None else now, st.ref, stage, self._own_dev)

    def _mx_lock_wait(self, t0: float) -> None:
        if self._mx is not None:
            self._mx.hist(self._mx_lock, int((time.perf_counter() - t0) * 1e9))

    def exec_deficit(self, pool_group: int, pages: int, request=None) -> None:
        """gen (executor): generation admission lacks ``pages`` of ``pool_group``: a claim on the directory, which
        demotes (C2C to this node's host) or drops what this GPU holds at rest to make that room."""
        lg = self.be.lg_of_pool_group(pool_group) if hasattr(self.be, "lg_of_pool_group") else self.fa_lg
        nbytes = int(pages) * self.be.page_bytes(lg)
        with self._cv:
            self._claim_bytes = max(self._claim_bytes, nbytes)
        if lg == self.fa_lg:
            if self.lockstep is not None and request is not None:
                self.reclaim.note_refused(request)
            self.reclaim.exec_deficit(int(pages), time.monotonic())  # (the local reclaim: offered pages go at once)
        self.ch.wake()

    def exec_ctx_deficit(self, pool_group: int, pages: int) -> None:
        """ctx (executor, before a scheduler pass allocates context chunks): the engine could lack ``pages`` FA pages
        (its page budget counts the pages lent and held here as available). The units the directory offered this
        rank (local reclaim: secondary copies first, then the lowest-value units) go at once, on this thread -- never
        pages a move here reads or a landing holds -- and are reported to the directory as dropped; what is still
        missing is claimed. Counted: ctx_deficits (calls), ctx_deficit_drops / ctx_deficit_drop_bytes (calls that
        dropped, bytes), ctx_deficit_short (calls the offer did not cover); exec_ms ctx_deficit (the call) and
        reclaim_lock (its wait for the pool thread)."""
        t0 = time.perf_counter()
        lg = self.be.lg_of_pool_group(pool_group) if hasattr(self.be, "lg_of_pool_group") else self.fa_lg
        if lg != self.fa_lg or pages <= 0:
            return
        self.counters["ctx_deficits"] += 1
        freed = self.reclaim.exec_ctx_deficit(int(pages))
        page = self.be.page_bytes(self.fa_lg)
        if freed:
            self.counters["ctx_deficit_drops"] += 1
            self.counters["ctx_deficit_drop_bytes"] += freed * page
        if freed < pages and self._staged:  # (land at enqueue: staged landings give their pages up)
            with self._cv:
                if self._stage_pressure((int(pages) - freed) * page):
                    self.counters["stage_pressure_deficit"] += 1
        if freed < pages:
            self.counters["ctx_deficit_short"] += 1
            with self._cv:
                self._claim_bytes = max(self._claim_bytes, (int(pages) - freed) * page)
            self.ch.wake()
        self.exec_ms["ctx_deficit"].add((time.perf_counter() - t0) * 1e3)

    def exec_round(self, now: float) -> None:
        """gen (executor, every round): the engine's free floor (the cap on pages held at rest is the pool thread's:
        LocalReclaim.pool_round)."""
        self.reclaim.exec_round(now)

    def _queue_job(self, job: tuple) -> None:
        with self._cv:
            self._jobs.append(job)
        self.ch.wake()

    def gen_init_wait(self, now: float, waiting: Dict[int, int]) -> None:
        """gen (executor, every round): ``waiting`` = {request id: prompt tokens} of the requests bound here that have
        no pages yet (DISAGG_GENERATION_INIT). Those waiting gen_init_stall_s or longer claim their prompt bytes,
        doubled for every further gen_init_stall_s the oldest has waited, at most the pages held here at rest (what
        the directory can take away); one claim every gen_init_stall_s, none while nothing is held."""
        seen = self._init_seen
        for rid in [r for r in seen if r not in waiting]:
            del seen[rid]
        T = self.gen_init_stall_s
        if not waiting or T <= 0:
            return
        tok, oldest = 0, now
        for rid, n in waiting.items():
            t0 = seen.setdefault(rid, now)
            if now - t0 >= T:
                tok += n
                oldest = min(oldest, t0)
        if not tok or not self._held_blocks or now - self._t_init_claim < T:
            return
        self._t_init_claim = now
        page = self.be.page_bytes(self.fa_lg)
        k = min(max(int((now - oldest) / T) - 1, 0), 20)
        nbytes = int(min(-(-tok // self.tpb) * page * (1 << k), self._held_blocks * page))
        with self._cv:
            self._claim_bytes = max(self._claim_bytes, nbytes)
        self.counters["init_stall_claims"] += 1
        self.counters["init_stall_claim_bytes"] += nbytes
        self.ch.wake()

    def held_prompt_tokens(self, rid: int) -> int:
        """ctx (executor thread): prompt tokens whose pages this rank holds for request `rid`: its landed prefix (the
        receive cache holds blocks [0, q) until the prefill ends), until its first chunk."""
        st = self._ctx.get(rid)
        if st is None or st.rs is None or st.started or st.state != "ready":
            return 0
        return int(st.q) * self.tpb

    def reclaimable_pages(self, pool_group: int) -> int:
        """Pages of ``pool_group`` held here for no running request (released on a claim; on a ctx also the pages
        lent to ctx-pool units, which a claim demotes and a deficit drops when offered), less, on a ctx, those a
        queued landing's backfill reservation keeps from new first chunks (``landadmit._land_hide_pages``)."""
        pg = self.be.pool_group_of(self.fa_lg) if hasattr(self.be, "pool_group_of") else pool_group
        if int(pool_group) != int(pg):
            return 0
        if self.role == "ctx":  # (less a landing's reservation, TRTLLM_ATRIUM_LAND_BACKFILL: landadmit.py)
            return max(0, int(self._held_blocks) + len(self._fa_lent) - self._land_hide)
        return int(self._held_blocks)

    def _exec_done(self, name: str, t0: float) -> None:
        dt = time.perf_counter() - t0
        self.exec_ms[name].add(dt * 1e3)
        if not self.hooks_timed:
            self.hook_time(dt)

    def hook_time(self, dt: float) -> None:
        """Executor-thread seconds spent in atrium (metrics: exec_hook_*_ns per call, step_sec.hook_s)."""
        if self._mx is not None:
            self._mx.hist(self._mx_hook, int(dt * 1e9))
            if self._mx_steps is not None:
                self._mx_steps.hook_s += dt

    def holds_pages(self) -> bool:
        return bool(self._holds) or bool(self._win_tags)
