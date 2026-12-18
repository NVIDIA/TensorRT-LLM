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
"""A finished request's cache taken over: a ctx prefill's report (FA slots, window snapshots) and its ACK, a gen
claim, the adoption of a request's pages as a hold, an attention-TP member's lockstep steps of the same work, and what
happens when a takeover fails. Mixed into ``AtriumRank``.
"""

import collections
import time
from typing import Dict, List, Optional

import numpy as np

from ...metrics import schema as MS
from ...service import protocol as P

from . import failover
from .rankstate import LOCKSTEP_CHUNK, LOCKSTEP_DEDUPE_CHUNK, CtxReq, GenReq, Hold


class Takeover:
    """Taking finished requests over, for ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ ctx: prefill end, free
    def _sampled(self, keys: bytes, lo: int, hi: int) -> List[int]:
        n = self.cfg.checksum
        if not n or not keys:
            return []
        first = np.frombuffer(keys, np.uint8)[::P.KEY_BYTES]
        idx = np.arange(lo, hi)
        return [int(i) for i in idx[first[lo:hi] % n == 0]]

    def _snap_msg(self, q: int, used: np.ndarray) -> dict:
        """A snapshot of the prefill report: its resume position, slots and (checksum mode) digests."""
        d = {"q": q, "slots": P.pack(used)}
        if self.cfg.checksum:
            d["digests"] = P.pack(self._digest(self.be.gpu_store(), self.win_lg, used), np.uint64)
        return d

    def _job_prefill(self, st: CtxReq, fa: np.ndarray, ev) -> None:
        if self.degraded:
            return failover.prefill(self, st, ev)
        be = self.be
        running = ev is not None and not be.done(ev)
        if st.deferred_jobs is None:  # its first look (a deferred report is looked at again)
            self._launch_look(running)
        if running:
            # the report goes once the forward and the snapshot copies are done, without blocking this thread on the
            # executor's step: its digests (checksum mode) read the pages they wrote, and once the service has the
            # report it may order the snapshot moved, a copy on the landing stream or a NIC write, neither of which
            # waits for the executor's stream. Its later jobs (adopt, abandon) wait behind it: the service must see
            # the prefill report before the ctx free.
            if st.deferred_jobs is None:
                st.deferred_jobs = []
                self.counters["prefill_deferred"] += 1
            self._prefill_wait.append((st, fa, ev))
            return
        if self._mx is not None:  # (this thread's query just found the forward done: once, before the report)
            self._mx.stage(time.monotonic(), st.ref, MS.ST_PREFILL_GPU_DONE, self._own_dev)
        be.wait_event(ev)  # the forward and the snapshot copies come first on the executor-following stream
        if st.rs is not None:
            be.receive_close(st.rs)  # (its window pages may have been a snapshot copy's source: ordered by `ev`)
            st.rs = None
        msg = {"t": P.PREFILL, "req": st.ref, "k": st.k, "fa_slots": P.pack(fa)}
        if st.read_epoch is not None:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: read with its pages, at the prefill end)
            msg["read_epoch"] = st.read_epoch
        self._count_runs(fa, st.landed)
        if self.trace_keys and st.keys and P.trace_pick(st.keys, self.trace_keys):
            self._log("info", f"KEYS publish {st.ref} prompt_len {st.prompt_len} landed {st.landed} "
                              f"{P.trace_keys(st.keys)}")
        st.fa = fa
        self._expect_slots(st, fa)
        if st.snap_set is not None:
            tags, full = st.snap_set
            st.snap_set = None
            used = np.asarray(full, np.int64)[: st.k - st.snap_lo]
            rec = [tags, full, ev, used]  # a snapshot record: lent pages, their copy's event, the slots in use
            ev = None
            if st.snap_failed:
                self._snap_release.append(rec)
            else:
                st.snap = rec
                msg["snap"] = self._snap_msg(st.k, used)
        if st.forks:
            forks, recs = [], []
            for mq, lo, (tags, full), done in st.forks:
                used = np.asarray(full, np.int64)[: mq - lo]
                rec = [tags, full, None, used]
                if not done.all():
                    self._snap_release.append(rec)
                    self.counters["fork_snap_incomplete"] += 1
                    continue
                forks.append(self._snap_msg(mq, used))
                recs.append((mq, rec))
            st.forks = None
            if forks:
                msg["forks"] = forks
                st.fork_recs = recs
        if self.cfg.checksum:
            # every block, as this request's pages hold it: what it computed, its own tree's (matched at the landing,
            # or rebased onto at the publish: the landed bytes are then not what it uses), what it landed. The copy
            # that becomes the main copy at the hand-off has these bytes (otherwise rebased blocks kept the main copy's
            # digest and the gen-made copies "mismatched" whole chains)
            pos = self._sampled(st.keys, 0, st.k)
            if pos:
                got = self._digest(be.gpu_store(), self.fa_lg, fa[pos])
                msg["digests"] = {int(i): int(v) for i, v in zip(pos, got)}
        if ev is not None:
            be.destroy(ev)
        self.ch.send(msg)
        if self.cfg.trace:
            self._log("info", f"prefill {st.ref}: k {st.k} blocks, landed {st.landed}, snapshot "
                              f"{'yes' if 'snap' in msg else 'no'}, checksummed {len(msg.get('digests', {}))}")
        self.counters["prefills"] += 1
        self.counters["prefill_new_blocks"] += st.k - st.landed
        self.counters["snap_sent" if "snap" in msg else "snap_missing"] += 1

    def _prefill_reports(self) -> None:
        """(pump) The prefill reports waiting for their forward, looked at again (re-queued while it still runs); once
        one went, its request's jobs that came after it, in their order. One report's exception is its own, as a job's
        (``_run_job``): the other reports still go, and so do the jobs behind it (an adopt never run left its cache
        open: its pages never went back and no CTX_FREE was sent)."""
        waiting, self._prefill_wait = self._prefill_wait, []
        for st, fa, ev in waiting:
            try:
                self._job_prefill(st, fa, ev)
            except Exception as exc:  # noqa: BLE001 - as _run_job
                self._error("job_prefill", exc)
            if st.deferred_jobs is not None and not any(x[0] is st for x in self._prefill_wait):
                later, st.deferred_jobs = st.deferred_jobs, None
                for job in later:
                    self._run_job(job)

    def _on_ack(self, m: dict) -> None:
        if m.get("claim"):
            g = self._gen_by_ref.get(m["req"])
            if g is None:
                return
            g.tracked = self._mask(m, g.k)
            g.early_drops = None  # superseded by the ACK (see _apply_early)
            if g.hold is not None:
                self._apply_tracked(g.hold, g.tracked)
                self._gen_by_ref.pop(g.ref, None)
            return
        st = self._ctx_by_ref.get(m["req"])
        if st is None:
            return
        st.tracked = self._mask(m, st.k)
        st.early_drops = None  # superseded by the ACK (see _apply_early)
        st.snap_ok = bool(m.get("snap"))
        if st.fork_recs:
            ok = {int(x) for x in m.get("forks_ok") or ()}
            for mq, rec in st.fork_recs:
                if mq in ok:
                    for s in rec[3].tolist():
                        self._win_tags[int(s)] = rec
                    self.counters["fork_snaps"] += 1
                else:
                    self._snap_release.append(rec)
                    self.counters["fork_snaps_refused"] += 1
            st.fork_recs = None
        if st.snap is not None:
            rec = st.snap
            if st.snap_ok:
                for s in rec[3].tolist():
                    self._win_tags[int(s)] = rec
            else:
                self._snap_release.append(rec)
            st.snap = None
        if st.hold is not None:
            self._apply_tracked(st.hold, st.tracked)
        if st.hold is not None or st.abandoned:
            self._ctx_by_ref.pop(st.ref, None)

    @staticmethod
    def _mask(m: dict, k: int) -> np.ndarray:
        r = P.unpack(m.get("tracked"))
        mask = np.zeros(k, bool)
        end = min(int(m.get("fa_end", 0)), k)
        for a, b in zip(r[0::2], r[1::2]):
            mask[int(a):min(int(b), end)] = True
        return mask

    def _job_adopt_ctx(self, st: CtxReq, cache, fa: np.ndarray) -> None:
        if st.snap_set is not None or st.forks:  # (its prefill report failed before it took them: they go back)
            self._drop_snap_sets(st)
        h = None
        try:
            h = self._new_hold(st.ref, cache, st.k, *self._ps_hold(st, fa))  # (a released prefix: prefixstream.py)
            st.hold = h
            self._apply_early(st, h)
        except Exception as exc:  # noqa: BLE001 - the pages go back; the directory forgets what it tracked on them
            self._adopt_failed(st, h, cache, exc)
            self.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": st.expect_gen, "lost": self._lost(st)})
            return
        self.ch.send({"t": P.CTX_FREE, "req": st.ref, "expect_gen": st.expect_gen, **self._ps_free(st)})
        if st.tracked is not None:
            self._apply_tracked(h, st.tracked)
            self._ctx_by_ref.pop(st.ref, None)

    def _job_abandon(self, st: CtxReq, lost: bool = False) -> None:
        """A request whose cache atrium does not keep. ``lost``: it reported its prefill (the directory may track its
        pages here) and the engine frees them. Its report's slots leave the pending map; the snapshot records its report
        sent are its ACK's to keep or release, as an adopted request's (``_on_ack``): one still to come finds it."""
        if st.rs is not None and st.land_ev is not None:
            self._landing = [x for x in self._landing if x is not st]
        self._end_landing(st)
        self._drop_snap_sets(st)
        msg = {"t": P.CTX_FREE, "req": st.ref, "expect_gen": False}
        if lost and st.fa is not None:
            msg["expect_gen"] = st.expect_gen
            msg["lost"] = self._lost(st)
            self.counters["adopt_refused"] += 1
        if st.fa is not None:
            self._forget_pending(st, st.fa.tolist())
        self.ch.send(msg)
        self._forget_ctx(st)
        self.counters["abandoned"] += 1

    def _forget_ctx(self, st: CtxReq) -> None:
        """Request st, whose cache atrium does not keep, leaves ``_ctx_by_ref``; one whose prefill report's ACK is
        still to come stays for it (``abandoned``): the ACK keeps or releases the snapshot records that report sent, so
        none goes back while the directory may still name it, and then forgets the request (``_on_ack``)."""
        if self._ctx_by_ref.get(st.ref) is st:
            if st.fa is not None and st.tracked is None:
                st.abandoned = True
            else:
                del self._ctx_by_ref[st.ref]

    def _job_unland(self, st: CtxReq) -> None:
        """The hold-and-wait breaker's choice (``_break_wedge``): request st's landed prefix leaves its receive cache.
        Its pages go back to the engine (the published ones stay in its reuse tree, evictable: the request may still
        reuse what is not evicted by the time it starts); the request computes its prompt, which the engine's page
        budget (held_prompt_tokens 0) and the landing budget (``_owed``: the whole prompt) count from now on."""
        if st.freed or st.state != "unland" or st.rs is None:
            return  # (freed meanwhile: its abandon closes the receive cache)
        if st.land_ev is not None:
            self.be.sync(st.land_ev)
        self.be.receive_close(st.rs)
        with self._cv:
            st.rs, st.rs_win, st.land_ev = None, None, None
            st.landed = 0
            st.land_dg = None
            st.state = "ready"
            self._cv.notify_all()
        self.counters["ready_unlanded"] += 1

    def _sweep(self, now: float) -> None:
        """Requests admitted here that never ran and that the engine has not listed among its active requests for
        abandon_s (cancelled while waiting without a free) are abandoned. Never a started request, nor one the engine
        still lists however long it waits: the landing budget counts what they will still allocate (``_owed``), and
        forgetting one lets landings take the pages its prefill needs next (a 500k-token prefill once abandoned 600 s
        after its admission let five landings fill the GPU behind it: nothing could run for 9 minutes)."""
        stale = []
        with self._cv:
            for rid, st in list(self._ctx.items()):
                if (not st.prefill_sent and not st.started and st.state == "ready"
                        and now - max(st.t0, st.seen_t) > self.cfg.abandon_s):
                    stale.append(st)
                    del self._ctx[rid]
        for st in stale:
            self._job_abandon(st)

    # ------------------------------------------------------------------------------ gen
    def _job_claim(self, g: GenReq) -> None:
        if self.lockstep is None and self._gen_by_ref.get(g.ref) is not g:  # (a member's: its lockstep point)
            self._gen_by_ref[g.ref] = g
            self._expect_slots(g, g.fa)
        msg = {"t": P.CLAIM, "req": g.ref, "slots": P.pack(g.fa)}
        if g.read_epoch is not None:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: read with its pages, at their arrival)
            msg["read_epoch"] = g.read_epoch
        if g.tokens is not None and self.trace_keys:
            keys = P.chain_keys(g.tokens, self.tpb, g.k, g.salt)
            if P.trace_pick(keys, self.trace_keys):
                self._log("info", f"KEYS claim {g.ref} prompt_len {g.k * self.tpb}+ k {g.k} {P.trace_keys(keys)}")
        if g.tokens is not None and self.cfg.checksum:
            # checksum mode: the claimed pages' bytes as the transfer left them, at the blocks the ctx sampled (the
            # service compares them with the ctx's digests block by block)
            try:
                keys = P.chain_keys(g.tokens, self.tpb, g.k, g.salt)
                pos = self._sampled(keys, 0, g.k)
                if pos:
                    got = self._digest(self.be.gpu_store(), self.fa_lg, g.fa[np.asarray(pos, np.int64)])
                    g.claim_dg = {int(i): int(v) for i, v in zip(pos, got.tolist())}
                    if self.lockstep is None:
                        msg["digests"] = g.claim_dg
                        msg["rank"] = int(self.cfg.rank)
                    else:
                        # a member holds a head slice: its digests are not the ctx's whole pages' (the service would
                        # call every claim a mismatch). They stay for the decode-end check here; the instance's
                        # bytes are checked end to end where a ctx lands them, gathered, against the ctx's digests
                        self.counters["claim_digests_kept_local"] += len(pos)
                    self.counters["claim_digested_blocks"] += len(pos)
            except Exception as exc:  # noqa: BLE001 - a diagnostic only
                self._log("warning", f"claim digests of {g.ref} failed: {exc!r}")
            g.tokens = None
        self.ch.send(msg)
        self.counters["claims"] += 1

    def _job_adopt_gen(self, g: GenReq, cache, fa: np.ndarray) -> None:
        h = None
        try:
            h = self._new_hold(g.ref, cache, g.k, fa)
            g.hold = h
            self._check_adopt(g, h)
            self._apply_early(g, h)
        except Exception as exc:  # noqa: BLE001 - the pages go back; the directory forgets what it tracked on them
            # (an unreadable page index here left no hold while the directory kept its main copy on the claimed
            # pages; once the KV cache manager reused them, landings read other requests' bytes)
            self._adopt_failed(g, h, cache, exc)
            self.ch.send({"t": P.GEN_DONE, "req": g.ref, "lost": self._lost(g)})
            return
        self.ch.send({"t": P.GEN_DONE, "req": g.ref})
        self.counters["gen_dones"] += 1
        if g.t_end:
            self.lat["gen_done_after_end"].add((time.monotonic() - g.t_end) * 1e3)
        if g.tracked is not None:
            self._apply_tracked(h, g.tracked)
            self._gen_by_ref.pop(g.ref, None)

    def _check_adopt(self, g: GenReq, h) -> None:
        """gen, decode end: the cache's pages for the prompt's blocks must still be the claimed ones, with the bytes
        they had at claim (checksum mode). Moved pages / changed bytes are counted and logged."""
        n = min(h.fa.size, g.fa.size)
        moved = np.flatnonzero(h.fa[:n] != g.fa[:n])
        if moved.size or h.fa.size != g.fa.size:
            self.counters["adopt_slots_moved"] += int(moved.size) + abs(int(h.fa.size) - int(g.fa.size))
            self._log("error", f"ADOPT SLOTS MOVED {g.ref}: {moved.size} of {n} blocks' pages differ from the "
                               f"claimed ones (hold {h.fa.size}, claim {g.fa.size}); first {moved[:4].tolist()}: "
                               f"claim {g.fa[moved[:4]].tolist()} now {h.fa[moved[:4]].tolist()}")
        if g.claim_dg:
            pos = np.asarray(sorted(i for i in g.claim_dg if i < n), np.int64)
            pos = pos[h.kept[pos]] if pos.size else pos  # (a member checks later, on its pool thread: kept ones only)
            if pos.size:
                try:
                    got = self._digest(self.be.gpu_store(), self.fa_lg, g.fa[pos])
                except Exception:  # noqa: BLE001 - a diagnostic only
                    return
                ch = [int(i) for i, v in zip(pos.tolist(), got.tolist()) if int(v) != g.claim_dg[int(i)]]
                self.counters["adopt_digest_checked"] += int(pos.size)
                if ch:
                    self.counters["adopt_digest_changed"] += len(ch)
                    self._log("error", f"ADOPT BYTES CHANGED {g.ref}: {len(ch)} of {pos.size} sampled claimed pages "
                                       f"changed between claim and decode end; positions {ch[:6]} of k {g.k}, "
                                       f"slots {g.fa[np.asarray(ch[:6], np.int64)].tolist()}")
            g.claim_dg = None

    # ------------------------------------------------------------------------------ a TP member's lockstep work
    def ls_job_steps(self, job):
        """A TP member's lockstep work item of the engine's calls (lockstep.apply): a generator whose every step is one
        bounded piece (at most LOCKSTEP_CHUNK slots), run under the hold lock at lockstep points; what one point does
        not reach goes to the next, every member alike."""
        kind = job[0]
        if kind == "adopt_gen":
            yield from self._steps_adopt_gen(*job[1:])
        elif kind == "claim_reg":
            g = job[1]
            self._gen_by_ref[g.ref] = g
            for a in range(0, max(1, g.fa.size), LOCKSTEP_CHUNK):
                self._pending_slots.add(g, g.fa[a:a + LOCKSTEP_CHUNK], a)
                yield
        else:
            self._run_job(job)

    def _steps_adopt_gen(self, g: GenReq, cache, fa: np.ndarray):
        """_job_adopt_gen in pieces: the KV cache manager's change (the cache taken over: its window pages and the
        pages past the prompt go back) at the first step; the hold's bookkeeping in the next ones."""
        h = None
        try:
            handle = self.be.hold(cache, g.k, fa)
            yield
            self._hid += 1
            hfa = np.asarray(handle.fa_slots, np.int64)
            h = Hold(self._hid, g.ref, handle, hfa, np.ones(hfa.size, bool))
            self._holds[h.hid] = h
            self._holds_by_ref[g.ref].append(h.hid)
            g.hold = h
            for a in range(0, hfa.size, LOCKSTEP_CHUNK):
                b = min(hfa.size, a + LOCKSTEP_CHUNK)
                self._slot_holds.add(h.hid, hfa[a:b], np.arange(a, b))
                yield
            self._held_blocks += hfa.size
            self.counters["holds"] += 1
            if hfa.size == 0:
                self._close_hold(h)
            if self.cfg.checksum:
                # checksum mode (a diagnostic): the digests read the GPU, so they run on the pool thread, off the step
                with self._cv:
                    self._jobs.append(("adopt_digests", g, h))
            else:
                self._check_adopt(g, h)
            yield
            n = max(1, g.fa.size)
            for a in range(0, n, LOCKSTEP_CHUNK):  # (_apply_early: its claim's pending slots, then its early drops)
                self._pending_slots.forget(g, g.fa[a:a + LOCKSTEP_CHUNK], done=a + LOCKSTEP_CHUNK >= n)
                yield
            if g.early_drops and g.tracked is not None:
                self._queue_release(h, np.asarray(sorted(g.early_drops), np.int64))
            g.early_drops = None
        except Exception as exc:  # noqa: BLE001 - as _job_adopt_gen
            self._adopt_failed(g, h, cache, exc)
            self.ch.send({"t": P.GEN_DONE, "req": g.ref, "lost": self._lost(g)})
            return
        self.ch.send({"t": P.GEN_DONE, "req": g.ref})
        self.counters["gen_dones"] += 1
        if g.t_end:
            self.lat["gen_done_after_end"].add((time.monotonic() - g.t_end) * 1e3)
        if g.tracked is not None:
            yield
            yield from self._steps_apply_tracked(h, g.tracked)
            self._gen_by_ref.pop(g.ref, None)

    def _job_adopt_digests(self, g: GenReq, h: Hold) -> None:
        """Checksum mode, pool thread: a member's new hold's digests (_new_hold's) and its adopt check."""
        if h.handle is None or self._holds.get(h.hid) is not h:
            return
        if h.fa.size:
            sel = h.fa[:: max(1, 4 * int(self.cfg.checksum))][:64]
            sel = sel[h.kept[:: max(1, 4 * int(self.cfg.checksum))][:64]]
            try:
                for sl, v in zip(sel.tolist(), self._digest(self.be.gpu_store(), self.fa_lg, sel).tolist()):
                    self._held_dg[int(sl)] = int(v)
            except Exception:  # noqa: BLE001 - a diagnostic only
                pass
        self._check_adopt(g, h)

    def _steps_apply_tracked(self, h: Hold, tracked: np.ndarray):
        """_apply_tracked in pieces (the dedupe's Python steps at most LOCKSTEP_DEDUPE_CHUNK slots each)."""
        n = min(h.fa.size, tracked.size)
        untracked = np.flatnonzero(~tracked[:n])
        if n < h.fa.size:
            untracked = np.concatenate([untracked, np.arange(n, h.fa.size)])
        if untracked.size:
            self.counters["hold_untracked_blocks"] += int(untracked.size)
            for a in range(0, untracked.size, LOCKSTEP_CHUNK):
                self._queue_release(h, untracked[a:a + LOCKSTEP_CHUNK])
                yield
        shared = self._slot_holds.shared(h.fa[np.flatnonzero(h.kept)]).tolist()
        per: Dict[int, list] = collections.defaultdict(list)
        for a in range(0, len(shared), LOCKSTEP_DEDUPE_CHUNK):
            yield
            for sl in shared[a:a + LOCKSTEP_DEDUPE_CHUNK]:
                for hid, j in self._slot_holds.entries(sl):
                    if hid != h.hid:
                        per[hid].append(j)
        for hid, ords in per.items():
            old = self._holds.get(hid)
            if old is not None:
                o = np.sort(np.asarray(ords, np.int64))
                for a in range(0, o.size, LOCKSTEP_CHUNK):
                    yield
                    self._queue_release(old, o[a:a + LOCKSTEP_CHUNK])
                self.counters["hold_dedup_blocks"] += len(ords)

    def ls_ack_steps(self, m: dict):
        """A claim's ACK at a TP member's lockstep point (in pieces when the hold already exists)."""
        if not m.get("claim"):
            self._on_ack(m)
            return
        g = self._gen_by_ref.get(m["req"])
        if g is None:
            return
        g.tracked = self._mask(m, g.k)
        g.early_drops = None  # superseded by the ACK (see _apply_early)
        if g.hold is not None:
            yield
            yield from self._steps_apply_tracked(g.hold, g.tracked)
            self._gen_by_ref.pop(g.ref, None)

    def ls_orders_steps(self, m: dict):
        """_on_orders at a TP member's lockstep point, in its order, in pieces (a drop at most LOCKSTEP_CHUNK slots
        per step)."""
        if m.get("moving") or m.get("moved"):
            self.lockstep.mark(m.get("moving"), m.get("moved"))
            yield
        if m.get("offer") is not None:
            self.reclaim.on_offer(m["offer"])
            yield
        if m.get("unoffer") is not None:
            q = m["unoffer"]
            self.ch.send({"t": P.DONE, "id": int(q["id"]), "ok": self.reclaim.unoffer(P.unpack(q.get("slots")))})
            yield
        ref = m.get("release_req")
        if ref is not None:
            for hid in list(self._holds_by_ref.get(ref, ())):
                h = self._holds.get(hid)
                if h is not None:
                    kept = np.flatnonzero(h.kept)
                    for a in range(0, kept.size, LOCKSTEP_CHUNK):
                        self._queue_release(h, kept[a:a + LOCKSTEP_CHUNK])
                        yield
            self._gen_by_ref.pop(ref, None)
            self.counters["release_req"] += 1
        for d in m.get("drops") or ():
            slots = P.unpack(d["slots"])
            if d["kind"] == "fa":
                for a in range(0, max(1, slots.size), LOCKSTEP_CHUNK):
                    self._drop_fa(slots[a:a + LOCKSTEP_CHUNK])
                    yield
            else:
                self._drop_snap(slots)
                yield
        t_order = time.monotonic()
        for mv in m.get("moves") or ():
            self._start_move(mv, mv.get("_t_recv") or t_order)
            yield

    def _job_gen_abandon(self, g: GenReq, lost: bool = False) -> None:
        """A request whose cache atrium does not keep. ``lost``: it claimed its pages (the directory may track them
        here) and the engine frees them."""
        self._gen_by_ref.pop(g.ref, None)
        self._forget_pending(g, g.fa.tolist())
        msg = {"t": P.GEN_DONE, "req": g.ref}
        if lost:
            msg["lost"] = self._lost(g)
            self.counters["adopt_refused"] += 1
        self.ch.send(msg)

    # ------------------------------------------------------------------------------ failures while taking over
    def _adopt_slots(self, cache, k: int) -> Optional[np.ndarray]:
        """(executor thread, in take_over) The FA slots of blocks [0, k) of a cache atrium is about to keep, or None
        when they cannot be read or name no page (atrium then declines: the engine frees the cache). Read here, not on
        the pool thread: as soon as take_over returns, TensorRT-LLM detaches the cache from its index slot
        (KVCacheManagerV2._detach_index_slot: set_base_page_index_buf(None) replaces the page-index buffer), and
        get_base_page_indices takes no lock, so a read meanwhile can see a half-replaced buffer ('negative dimensions'
        on the pool thread, no hold, the directory's main copy on freed pages)."""
        try:
            fa = np.asarray(self.be.cache_slots(cache, self.fa_lg, k), np.int64)
        except Exception as exc:  # noqa: BLE001 - never into the executor: the engine frees the cache
            self._error("adopt_slots", exc)
            return None
        if fa.size != k or (fa < 0).any():
            self.counters["adopt_slots_bad"] += 1
            return None
        return fa

    def _adopt_failed(self, x, h: Optional[Hold], cache, exc: Exception) -> None:
        """Taking request x's cache over failed: whatever was made of the hold is let go, the cache closes (its pages
        go back to the KV cache manager) and the request's pending slots are forgotten; the caller reports its slots
        lost so the directory forgets its copies there."""
        self._error(f"adopt_{x.__class__.__name__}", exc)
        self.counters["adopt_failed"] += 1
        self._epoch_invalidate("adopt")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: its reported pages go back below)
        try:
            if h is not None:
                self._discard_hold(h)
            else:
                self.be.close_cache(cache)
        except Exception as exc2:  # noqa: BLE001
            self._error("adopt_close", exc2)
        x.hold = None
        self._forget_pending(x, x.fa.tolist() if x.fa is not None else ())
        if isinstance(x, CtxReq):
            self._forget_ctx(x)  # (its ACK still to come: its snapshot records are the ACK's to keep or release)
        else:
            self._gen_by_ref.pop(x.ref, None)

    def _discard_hold(self, h: Hold) -> None:
        """A hold atrium cannot keep: forgotten at once (its slots, its pending releases) and closed."""
        kept = np.flatnonzero(h.kept)
        if self._held_dg:
            for sl in h.fa[kept].tolist():
                self._held_dg.pop(int(sl), None)
        self._slot_holds.remove_hold(h.hid, h.fa[kept])
        self.reclaim.forget(h.fa[kept])
        queued = sum(int(x[1].size) for x in self._to_release if x[0] == h.hid)
        self._held_blocks -= int(kept.size) + queued  # (closing gives back the queued pages too)
        h.kept[:] = False
        self._to_release = collections.deque(x for x in self._to_release if x[0] != h.hid)
        self._close_hold(h)

    @staticmethod
    def _lost(x) -> bytes:
        """The slots a request's report named here (prefill report / claim): the directory forgets its copies on
        them."""
        return P.pack(np.asarray(x.fa if x.fa is not None else (), np.int64))

    def _run_job(self, job) -> None:
        try:
            with self._hold_lock:
                getattr(self, f"_job_{job[0]}")(*job[1:])
        except Exception as exc:  # noqa: BLE001 - one job's error is that job's, not the pass's
            self._error(f"job_{job[0]}", exc)

    def _job_lost(self) -> None:
        """gen: the pages dropped on the executor thread go to the directory (lost-page path) + the barrier."""
        self.reclaim.report()

    def _error(self, where: str, exc: Exception) -> None:
        """An exception atrium caught (it never reaches the executor nor stops the pool thread): counted per place and
        in all (stats line, metrics counter rank_errors); the first 20 of each place logged with their traceback."""
        n = self.counters[f"error_{where}"] = self.counters[f"error_{where}"] + 1
        self.counters["errors"] += 1
        if self._mx is not None:
            self._mx.count(self._mx_err, 1)
        if n <= 20:
            import traceback

            self._log("error", f"{where}: {exc!r}{' (later ones counted only)' if n == 20 else ''}\n"
                               f"{traceback.format_exc()}")

    def _count_runs(self, fa: np.ndarray, landed: int) -> None:
        """How scattered a finished prefill's FA pages are (ctx step tax): blocks and runs of consecutive slots,
        for the landed prefix (atrium's allocation) and the computed rest (the executor's, from the pool's recycled
        slots in release order). Mean run length = blocks / runs; 1 = every block in its own place."""
        fa = np.asarray(fa, np.int64)
        for name, part in (("landed", fa[:landed]), ("computed", fa[landed:])):
            part = part[part >= 0]
            if part.size:
                self.counters[f"runs_{name}_blocks"] += int(part.size)
                self.counters[f"runs_{name}"] += 1 + int(np.count_nonzero(np.diff(part) != 1))
