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
"""A ctx request's landing: its lookup's answer (PLAN), receive slots, the copies from each source (this GPU, a peer
GPU, a host arena over the copy engines or the NIC), their completion, the publish into the engine's reuse tree and the
checks after it. Mixed into ``AtriumRank``.
"""

import collections
import functools
import time
from typing import Dict, Optional

import numpy as np

from ...metrics import schema as MS
from ...service import protocol as P

from . import landslots, transfers
from .rankstate import CtxReq


class Landing:
    """The ctx landings of ``AtriumRank`` (a mixin: its state is the rank's)."""

    @staticmethod
    def _rs_stream(rs):
        """The stream a landing's receive cache runs on (its allocation, copies and completion event)."""
        return getattr(rs, "stream", None)

    def _record_on(self, stream):
        return self.be.record() if stream is None else self.be.record(stream)

    @staticmethod
    def _add(plan: dict, key: tuple, lg: int, dst: np.ndarray, src: np.ndarray) -> None:
        d, s = plan.setdefault(key, {}).setdefault(lg, ([], []))
        d.append(np.asarray(dst, np.int64))
        s.append(np.asarray(src, np.int64))

    def _add_src(self, plan, src_loc, lg, dst, src):
        """Split host sources by arena (global slot ids); GPU sources as they are."""
        if src_loc in self.host_locs:
            arena, slot = P.split_global_slot(src)
            for a in np.unique(arena):
                m = arena == a
                self._add(plan, (src_loc, int(a)), lg, dst[m], slot[m])
        else:
            self._add(plan, (src_loc, None), lg, dst, src)

    # ------------------------------------------------------------------------------ ctx: admission and landing
    def _job_admit(self, st: CtxReq) -> None:
        if self.tpctx is not None and st.state != "new":
            # an attention-TP context member: a lockstep point decided the request (the leader's verdict, from its
            # lookup at enqueue) before this pool-thread job ran; "asked" here would undo that state on this member
            # alone, its gate would hold the request while the others schedule it, and the instance would hang
            self.counters["tp_admit_decided"] += 1
            return
        st.keys = P.chain_keys(st.tokens, self.tpb, st.k, st.salt)
        if self.trace_keys and P.trace_pick(st.keys, self.trace_keys):
            self._log("info", f"KEYS lookup {st.ref} prompt_len {st.prompt_len} salt {st.salt!r} "
                              f"tok0 {st.tokens[:4].tolist()} {P.trace_keys(st.keys)}")
        st.state = "asked"
        msg = {"t": P.ADMIT, "req": st.ref, "keys": st.keys}
        if st.staged:
            msg["staged"] = 1  # (queued: no in-flight dedupe source until its ACTIVE, _stage_bind)
        if st.max_tokens and self._mx is not None:  # (metrics only: the service hands it to its recorder alone)
            msg["max_tokens"] = int(st.max_tokens)
        self.ch.send(msg)
        self.counters["admits"] += 1
        self._stamp(st, MS.ST_ADMIT_SENT)

    def _set_ready(self, st: CtxReq, how: str) -> None:
        if self.tpctx is not None and not self.tpctx.at_point and not self.degraded:
            return self.tpctx.queue_ready(st, how)  # (a context member: on every member at a lockstep point)
        with self._cv:
            st.state = "ready"
            st.ready_t = time.monotonic()
            self._cv.notify_all()
        self._stamp(st, MS.ST_READY, st.ready_t)
        if how == "hit" and self.land_backfill and st.land_t:
            self._land_note(st)  # (TRTLLM_ATRIUM_LAND_BACKFILL: the landing rate)
        self.counters[f"ready_{how}"] += 1
        if st.unfit:
            self.counters[f"claim_unfit_ready_{how}"] += 1  # (how a head whose claim was left out went on)
        self.lat[f"admit_to_ready_{how}"].add((time.monotonic() - st.t0) * 1e3)

    def _on_plan(self, m: dict) -> None:
        if self.tpctx is not None:
            return self.tpctx.on_plan(m)
        st = self._ctx_by_ref.get(m["req"])
        q = int(m.get("q", 0))
        if st is None or st.state != "asked":
            if q > 0:
                self.ch.send({"t": P.LANDED, "req": m["req"], "ok": False})
            self.counters["plan_orphan"] += 1
            return
        self.lat["admit_rtt"].add((time.monotonic() - st.t0) * 1e3)
        self._stamp(st, MS.ST_PLAN_RECV)
        st.planned = True
        if not st.freed and "snap_at" in m:
            self._snap_plan(st, m)
        if q <= 0 or st.freed:
            if q > 0:
                self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})
            self._set_ready(st, "miss")
            return
        self._enqueue_landing(st, m)

    def _snap_plan(self, st: CtxReq, m: dict) -> None:
        """Fork-point snapshots (core fork_snapshots): the fork points the plan says this request snapshots on its way.
        Their page sets are borrowed now (pool thread, before the request is scheduled); the executor's chunk hook fills
        them. A set that cannot be borrowed: no fork snapshot (counted)."""
        if self.win_lg is None or st.k <= 0 or st.snap_set is not None:
            return
        forks = []
        for mq in m.get("snap_at") or ():
            mq = int(mq)
            if not 0 < mq < st.k:
                continue
            lo = max(0, mq - self.win_blocks)
            got = self._borrow_set(mq - lo)
            if got is None:
                self.counters["fork_snap_refused"] += 1
                continue
            forks.append([mq, lo, (got[0], np.asarray(got[1], np.int64)), np.zeros(mq - lo, bool)])
        if forks:
            st.forks = forks
            self.counters["fork_snap_sets"] += len(forks)

    def _drop_snap_sets(self, st: CtxReq) -> None:
        """A request that will not report its prefill (or lets its landing go and asks again): its snapshot page sets
        go back, and its snapshot is the configured one again until a new plan says otherwise (a landing once released
        for the head request kept the adaptive tail's first block, 116 blocks before its end, then took a 96-block
        reserve set at its first chunk: IndexError in the executor's chunk hook, the ctx server died)."""
        if st.snap_set is not None:
            self._snap_release.append([st.snap_set[0], st.snap_set[1], None, None])
            st.snap_set = None
        for fk in st.forks or ():
            self._snap_release.append([fk[2][0], fk[2][1], None, None])
        st.forks = None
        st.snap_done = None
        st.snap_lo = max(0, st.k - self.win_blocks)

    def _retry_landings(self) -> None:
        """(pump) The landings due for another try (``_try_landing`` found no pages for their receive slots). One
        try's exception is its own, as a job's (``_run_job``): the others due still go."""
        now = time.monotonic()
        due = [x for x in self._landing_retry if x[2] <= now]
        if due:
            self._landing_retry = [x for x in self._landing_retry if x[2] > now]
            for st, m, _, deadline in due:
                try:
                    self._try_landing(st, m, deadline)
                except Exception as exc:  # noqa: BLE001 - one landing's error is that landing's, not the pass's
                    self._error("landing_retry", exc)

    def _try_landing(self, st: CtxReq, m: dict, deadline: float) -> None:
        if self.tpctx is not None:
            return self.tpctx.try_landing(st, m, deadline)
        if st.freed or st.state not in ("asked", "queued"):
            self.ch.send({"t": P.LANDED, "req": st.ref, "ok": False})  # (computing already, or gone)
            self.counters["landing_stale"] += 1
            return
        self._stamp(st, MS.ST_LAND_START)
        try:
            ok = self._start_landing(st, m)
        except Exception as exc:  # noqa: BLE001 - a landing that cannot start is a miss, never a stuck request
            self._log("error", f"landing of {st.ref} failed to start: {exc!r}")
            ok = False
        if ok == "retry" and time.monotonic() < deadline and not st.freed:
            # no pages for the receive slots now: a claim on the directory (what this GPU holds at rest makes room:
            # lent units, snapshots), and the landing again shortly
            need = int(m["q"]) * self.be.page_bytes(self.fa_lg)
            if self.win_lg is not None:
                need += self.win_blocks * self.be.page_bytes(self.win_lg)
            self._send_free(shortfall=need)
            self._landing_retry.append((st, m, time.monotonic() + self.landing_retry_s, deadline))
            self.counters["landing_claims"] += 1
            return
        if ok is not True:
            self.counters["landing_start_failed"] += 1
            self._fail_landing(st)

    def _start_landing(self, st: CtxReq, m: dict):
        """True: in flight; False: it cannot land (the request computes); "retry": no receive slots now (a claim, then
        again)."""
        be = self.be
        q = int(m["q"])
        t0 = time.perf_counter()
        # land the window from the snapshot's first block (its rewind tail included): the receive cache then holds it,
        # so this rank can resume anywhere in it and this request's own snapshot can take its tail from it
        # The local match is capped at the snapshot's first block, so the whole window tail is landed (and held) even
        # where this rank's tree has the chain: FA blocks the tree has are copied again and rebased at publish.
        snaps = [ld for ld in m["loads"] if ld["kind"] == "snap"]
        rewind, match_end = 0, q * self.tpb
        if snaps and self.win_lg is not None:
            first = int(snaps[0]["a"])
            rewind = max(0, self.tpb * (q - first) - self.be.window)
            match_end = min(match_end, first * self.tpb)
        tl = time.perf_counter()
        rs = be.receive_alloc(st.scope, st.tokens[: q * self.tpb], q * self.tpb, rewind, match_end)
        self._mx_lock_wait(tl)
        self.lat["receive_alloc"].add((time.perf_counter() - t0) * 1e3)
        if rs is None:
            self.counters["receive_alloc_refused"] += 1
            return "retry"
        st.rs = rs
        st.q = q
        lb = rs.local // self.tpb
        st.local_blocks = lb
        self._alloc["landings"] += max(0, q - lb) * self.be.page_bytes(self.fa_lg)
        fb = rs.first_block
        plan: dict = {}
        covered_fa = np.zeros(q, bool)
        covered_fa[:lb] = True
        need_win = 0
        covered_win = 0
        bytes_by_path: Dict[str, int] = collections.Counter()
        src_by_path: Dict[str, int] = {}
        check_pos, check_dst, check_src = [], [], []
        # a digest, or the list of valid ones (the main copy's first; recomputed copies' alternatives)
        digests = {int(i): (int(v) if not isinstance(v, (list, tuple)) else tuple(int(x) for x in v))
                   for i, v in (m.get("digests") or {}).items()}
        snap_digest = m.get("snap_digest")
        snap_dst = None
        for ld in m["loads"]:
            a, b, src_loc = int(ld["a"]), int(ld["b"]), int(ld["src"])
            slots = P.unpack(ld["slots"])
            if ld["kind"] == "fa":
                lo = max(a, lb)
                if lo >= b:
                    continue
                dst = rs.slots[self.fa_lg][lo - fb[self.fa_lg]: b - fb[self.fa_lg]]
                src = slots[lo - a: b - a]
                lg = self.fa_lg
                covered_fa[lo:b] = True
                for i in range(lo, b):
                    if i in digests:
                        check_pos.append(i)
                        check_dst.append(int(dst[i - lo]))
                        sl = int(src[i - lo])
                        lbl = self._path(src_loc, int(P.split_global_slot(np.asarray([sl]))[0][0])
                                         if src_loc in self.host_locs else None)
                        check_src.append((lbl, src_loc, sl))
            else:
                if self.win_lg is None:
                    continue
                f = fb[self.win_lg]
                lo, hi = max(a, f), min(b, q)
                if lo >= hi:
                    continue
                dst = rs.slots[self.win_lg][lo - f: hi - f]
                src = slots[lo - a: hi - a]
                lg = self.win_lg
                covered_win = hi - lo
                snap_dst = (lo - a, dst)
            if (dst < 0).any() or (src < 0).any() or dst.size != src.size:
                self.counters["landing_bad_slots"] += 1
                be.receive_close(rs)
                st.rs = None
                return False
            if src_loc in self.host_locs:
                arena, _ = P.split_global_slot(src)
                for ar in np.unique(arena):
                    n = int((arena == ar).sum())
                    path = self._path(src_loc, int(ar))
                    bytes_by_path[path] += n * be.page_bytes(lg)
                    src_by_path[path] = src_loc
            else:
                path = self._path(src_loc)
                bytes_by_path[path] += int(src.size) * be.page_bytes(lg)
                src_by_path[path] = src_loc
            self._add_src(plan, src_loc, lg, dst, src)
        if self.win_lg is not None and q - fb[self.win_lg] > 0:
            need_win = q - fb[self.win_lg]
        if not covered_fa.all() or (self.win_lg is not None and covered_win < need_win):
            self.counters["landing_not_covered"] += 1
            be.receive_close(rs)
            st.rs = None
            return False
        # every owner it reads granted under the boot of the handle it reads through (stores.py), before any post. A
        # context member never refuses alone: the leader decided for the instance on every member's handles (tpctx);
        # it reads each source through the handle of the granted boot, a retired one if a READY replaced the owner
        st.boots = self._grant_boots(m["loads"])
        bound = None
        if self.tpctx is not None and self.owner_boot:
            bound = self._bound_stores(plan, st.boots, (st.ref, st.plan_id))
            refused = bound is None
        else:
            refused = self.tpctx is None and bool(self._boot_refused(list(plan), st.boots))
        if refused:
            be.receive_close(rs)
            st.rs = None
            return False
        # (TRTLLM_ATRIUM_EXPORT_EPOCH: the owners' words granted, read once every transfer is in: _check_landing)
        st.epochs, st.ep_check = self._epoch_grants(m["loads"]), None
        if st.epochs is False:
            be.receive_close(rs)
            st.rs = None
            return False
        st.ep_keys = list(plan) if st.epochs else None
        # the landing's stream (the receive cache's own) is ordered after the fresh pages' previous users (often the
        # executor's forward in flight) by their allocation: when this event completes that wait is over and the
        # landing's own time starts (lat slot_wait / copy)
        ls = self._rs_stream(rs)
        try:
            st.gang = self.gang.split(plan, ls) if self.tpctx is None else None  # (head slices: gathered later)
        except Exception:
            self.counters["gather_unusable"] += 1
            raise
        st.slots_ev = self._record_on(ls)
        nic_plan = {key: v for key, v in plan.items() if self._needs_nic(*key)}
        try:
            # copy-engine copies: on the landing's stream, after its slots' previous users
            self._copy_into(be.gpu_store(), {key: v for key, v in plan.items() if key not in nic_plan}, stream=ls,
                            stores=bound)
        except Exception:
            be.sync(self._record_on(ls))
            raise
        if nic_plan:
            # a NIC write into the receive slots starts on the CPU once the slots are free of earlier work (often the
            # executor's forward in flight): _check_landings starts them when slots_ev is done (waiting for it here,
            # 0.5 s per landing at the median, held every other message, e.g. plans past the admit timeout). The
            # snapshot's share is copied once the NIC reads are in.
            st.nic_plan = nic_plan
        elif st.gang is None:
            self._snap_from_landing(st, rs, q)
        st.land_ev = self._record_on(ls)
        st.land_t = time.monotonic()
        st.land_bytes = dict(bytes_by_path)
        st.land_src = src_by_path
        st.landed = q
        st.land_check = (check_pos, check_dst, digests, snap_digest, snap_dst, check_src)
        ffa = fb[self.fa_lg]
        st.land_fa = (ffa, np.asarray(rs.slots[self.fa_lg][: q - ffa], np.int64).copy())
        st.land_dg = digests if self.cfg.checksum else None
        with self._cv:
            st.state = "landing"
            self._cv.notify_all()
        if self.tpctx is None:  # (a context member's landing is published at issue: tpctx.py)
            self._landing.append(st)
        self.lat["landing_issue"].add((time.perf_counter() - t0) * 1e3)
        return True

    def _snap_from_landing(self, st: CtxReq, rs, q: int) -> None:
        """The landed window blocks that this request's own snapshot (at its prompt end) needs are copied into its
        snapshot page set now, from the receive slots, while they are certainly held: after the publish the receive
        cache may no longer hold the rewind tail (and a block the tree had is rebased onto the tree's page). The
        executor's chunk hook copies the rest."""
        if self.win_lg is None or st.k <= 0:
            return
        f = rs.first_block.get(self.win_lg, q)
        store = self.be.gpu_store()
        ls = self._rs_stream(rs)
        kw = {} if ls is None else {"stream": ls}
        for mq, flo, fset, fdone in st.forks or ():
            lo, hi = max(flo, f), min(q, mq)
            if lo < hi:
                st.snap_pending |= bool(self._set_wait(fset[0], ls))
                src = np.asarray(rs.slots[self.win_lg][lo - f: hi - f], np.int64)
                dst = np.asarray(fset[1], np.int64)[lo - flo: hi - flo]
                self.be.copy(store, {self.win_lg: dst}, store, {self.win_lg: src}, **kw)
                fdone[lo - flo: hi - flo] = True
        if st.snap_failed:
            return
        lo, hi = max(st.snap_lo, f), min(q, st.k)
        if lo >= hi:
            return
        if st.snap_set is None:
            with self._cv:
                st.snap_set = self._snap_reserve.popleft() if self._snap_reserve else None
            if st.snap_set is None:
                got = self._borrow_set(self.win_blocks)
                if got is not None:
                    st.snap_set = (got[0], np.asarray(got[1], np.int64))
                    self.counters["snap_borrow_landing"] += 1
            if st.snap_set is None:
                self.counters["snap_no_reserve_landing"] += 1
                return
            st.snap_lo = max(0, st.k - self.win_blocks)  # a set of the configured size
            st.snap_done = np.zeros(st.k - st.snap_lo, bool)
            lo = max(st.snap_lo, f)
            if lo >= hi:
                return
        st.snap_pending |= bool(self._set_wait(st.snap_set[0], ls))
        src = np.asarray(rs.slots[self.win_lg][lo - f: hi - f], np.int64)
        dst = np.asarray(st.snap_set[1], np.int64)[lo - st.snap_lo: hi - st.snap_lo]
        self.be.copy(store, {self.win_lg: dst}, store, {self.win_lg: src}, **kw)
        st.snap_done[lo - st.snap_lo: hi - st.snap_lo] = True
        self.counters["snap_copy_landed_blocks"] += hi - lo

    def _nic_failed_landing(self, st: CtxReq) -> None:
        self._log("error", f"NIC read of the landing of {st.ref} failed; the request recomputes")
        self.be.destroy(st.land_ev)
        st.land_ev = self._record_on(self._rs_stream(st.rs))
        self._fail_landing(st)

    def _end_landing(self, st: CtxReq) -> None:
        """The landing's I/O is over (NIC reads drained, copies synced) and its receive cache closed. With
        TRTLLM_ATRIUM_EXPORT_EPOCH a receive cache NIC reads still write after the drain stays open until they end,
        and so does the slot of a word read still running (exportepoch.py)."""
        st.nic_plan = None
        if st.ep_check:
            self._epoch_drop(st.ep_check)
            st.ep_check = None
        left = [] if self.export_epoch else None
        if st.nic:
            self._nic_drain(st.nic, left=left)
            st.nic = None
        if st.gang is not None:
            st.gang.abort()
            st.gang = None
        if st.rs is not None:
            if st.land_ev is not None:
                self.be.sync(st.land_ev)
            if left:
                self._epoch_keep(left, functools.partial(self.be.receive_close, st.rs), "landing")
            else:
                self.be.receive_close(st.rs)
            st.rs = None

    def _fail_landing(self, st: CtxReq, why: Optional[str] = None) -> None:
        """``why``: "epoch" for a landing an owner's export epoch rejected (counters and logs only)."""
        self._end_landing(st)
        if self._mx is not None and st.land_bytes:
            self._mx_landing(st, 0)
        st.landed = 0
        msg = {"t": P.LANDED, "req": st.ref, "ok": False, **({"why": why} if why else {})}
        if self.tpctx is not None:  # (a context member: its part, at the point that applied the landing's verdict)
            msg.update(self.tpctx.part(st))
        if st.land_bad:
            msg["bad"] = list(st.land_bad)  # (checksum mode) the service logs where those blocks' copies came from
            st.land_bad = None
        self.ch.send(msg)
        self._set_ready(st, "failed")

    def _check_landings(self) -> None:
        if self._gl_live:
            self._gl_pump()  # (a generation rank's prefix landings: genlanding.py)
        if self.hshared is not None and self.hshared.busy():
            self.hshared.pump(time.monotonic())  # (lent host daemon arenas mapped, their daemons watched)
        if self._hung_landings:
            transfers.poll_landings(self)
        if self._ep_kept:
            self._epoch_kept_poll()  # (TRTLLM_ATRIUM_EXPORT_EPOCH: destinations kept until their transfers end)
        if self._retired:
            self._close_retired()  # (imports of replaced processes whose landings and moves have ended)
        if not self._landing:
            return
        keep = []
        now = time.monotonic()
        for st in self._landing:
            try:
                if self._check_landing(st, now) and not (self.move_deadline_s and transfers.landing(self, st, now)):
                    keep.append(st)
            except Exception as exc:  # noqa: BLE001 - one landing's error fails that landing, not the pump
                # (a publish once raised and left self._landing as it was; every pump after met the same
                # landings again, already verified, and raised again: the rank's pool thread never recovered)
                self.counters["landing_error"] += 1
                if self.counters["landing_error"] <= 5:
                    import traceback

                    self._log("error", f"landing of {st.ref} failed: {exc!r}; the request recomputes\n"
                                       f"{traceback.format_exc()}")
                try:
                    self._fail_landing(st)
                except Exception as exc2:  # noqa: BLE001
                    self._log("error", f"failing the landing of {st.ref}: {exc2!r}")
        self._landing = keep

    def _slots_ready(self, st: CtxReq, now: float) -> None:
        """The landing's fresh receive slots are free of their previous users (seen at ``now``)."""
        ms = (now - st.land_t) * 1e3
        self.lat["slot_wait"].add(ms)
        landslots.count_slot_wait(self.lat, self.counters, st.rs, self.fa_lg, ms, self.land_reserve)
        st.slot_wait_t = now
        self._stamp(st, MS.ST_SLOTS_READY, now)
        self.be.destroy(st.slots_ev)
        st.slots_ev = None

    def _check_landing(self, st: CtxReq, now: float) -> bool:
        """One landing in flight: True while it is not over (kept in self._landing)."""
        if st.slots_ev is not None and self.be.done(st.slots_ev):
            self._slots_ready(st, now)
        if st.nic_plan is not None:
            if st.slots_ev is not None:
                return True
            nic: list = []
            plan, st.nic_plan = st.nic_plan, None
            if self._boot_refused(list(plan), st.boots):  # (a READY since its start named another process)
                self._fail_landing(st)
                return False
            try:
                self._copy_into(self.be.gpu_store(), plan, nic, stream=self._rs_stream(st.rs))
            except Exception as exc:  # noqa: BLE001 - the request computes
                self._log("error", f"NIC reads of the landing of {st.ref} failed to start: {exc!r}")
                st.nic = nic
                self._nic_failed_landing(st)
                return False
            st.nic = nic
        if st.nic:
            st.nic, failed = self._nic_poll(st.nic)
            if failed:
                self.counters["nic_read_failed"] += failed
                st.nic_failed = True
            if st.nic:
                return True
            st.nic = None
            st.nic_done_t = now
            self._stamp(st, MS.ST_NIC_DONE)
            if st.nic_failed:
                self._nic_failed_landing(st)
                return False
            # the NIC bytes are in: the snapshot's share of the landing is copied now, behind the copy engines'
            # (with head slices to gather: after the gather)
            if st.gang is None:
                self._snap_from_landing(st, st.rs, st.q)
                self.be.destroy(st.land_ev)
                st.land_ev = self._record_on(self._rs_stream(st.rs))
        if st.gang is not None:
            res = st.gang.advance()
            if res == "busy":
                return True
            g, st.gang = st.gang, None
            self.counters[f"gather_landings_{res}"] += 1
            if res != "done":
                self.counters["nic_read_failed"] += g.failed
                self._nic_failed_landing(st)
                return False
            self.counters["gather_chunks"] += g.chunks
            self._snap_from_landing(st, st.rs, st.q)
            self.be.destroy(st.land_ev)
            st.land_ev = self._record_on(self._rs_stream(st.rs))
        if not self.be.done(st.land_ev):
            return True
        if st.epochs:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: every transfer is in; the owners' words, before any use)
            valid = self._epoch_landing(st)
            if valid is None:
                return True
            if not valid:
                self.be.destroy(st.land_ev)
                st.land_ev = None
                self._fail_landing(st, "epoch")
                return False
        t_done = time.monotonic()
        ms = (t_done - st.land_t) * 1e3
        if st.slots_ev is not None:
            self._slots_ready(st, t_done)
        self.lat["copy_after_slots"].add((time.monotonic() - (st.slot_wait_t or st.land_t)) * 1e3)
        if st.nic_done_t:
            # NIC reads in -> landed, by what the landed event also waited for: a snapshot set whose borrow was still
            # waiting for its slots' previous users, copy-engine parts (host / peer GPU sources), or neither
            kind = ("snap_pending" if st.snap_pending else
                    "c2c" if any(not k.startswith("nic") for k in st.land_bytes) else "plain")
            self.lat[f"nic_to_landed_{kind}"].add((t_done - st.nic_done_t) * 1e3)
        for path, nb in st.land_bytes.items():
            self.counters[f"load_bytes_{path}"] += nb
        if self._mx is not None:
            self._mx_landing(st, 1)
        self.lat["load_ms"].add(ms)
        if not self._verify_landing(st):
            self.be.destroy(st.land_ev)
            st.land_ev = None
            self._fail_landing(st)
            return False
        t0 = time.perf_counter()
        self.be.receive_publish(st.rs, st.land_ev, self.cfg.publish_slice)
        self._mx_lock_wait(t0)
        self.lat["receive_publish"].add((time.perf_counter() - t0) * 1e3)
        if self.win_lg is not None:
            # read after the publish: a commit may have rebased a landed page onto the tree's copy of the block
            st.rs_win = (0, self.be.receive_slots(st.rs, self.win_lg, st.q))
        self._landing_rebased(st)
        self.be.destroy(st.land_ev)
        st.land_ev = None
        self.ch.send({"t": P.LANDED, "req": st.ref, "ok": True})
        if self.cfg.trace:
            self._log("info", f"landed {st.ref}: slots ready after {(st.slot_wait_t - st.land_t) * 1e3:.1f} ms, "
                              f"prompt {st.prompt_len} tokens, resume {st.q * self.tpb}, local "
                              f"{st.rs.local if st.rs is not None else 0}, {ms:.2f} ms, bytes by path "
                              f"{ {k: v for k, v in st.land_bytes.items()} }, admit->ready "
                              f"{(time.monotonic() - st.t0) * 1e3:.1f} ms")
        self.counters["landed_blocks"] += st.q
        self.counters["landed_tokens"] += st.q * self.tpb
        self._set_ready(st, "hit")
        return False

    def _landing_rebased(self, st: CtxReq) -> None:
        """After a landing's publish: the landed FA blocks this rank's reuse tree already had are rebased onto the
        tree's pages, whose bytes come from an earlier computation (other last bits). The request computes on, and
        hands off, those bytes (its prefill report digests them). Counted; in checksum mode the ones whose bytes
        differ from the main copy's are counted and logged."""
        if st.land_fa is None or st.rs is None:
            return
        f, pre = st.land_fa
        st.land_fa = None
        post = self.be.receive_slots(st.rs, self.fa_lg, st.q)[f: f + pre.size]
        moved = np.flatnonzero((post != pre) & (pre >= 0) & (post >= 0))
        if not moved.size:
            st.land_dg = None
            return
        self.counters["landed_rebased_blocks"] += int(moved.size)
        dg, st.land_dg = st.land_dg, None
        if dg:
            pos = [int(f + j) for j in moved.tolist() if int(f + j) in dg]
            if pos:
                got = self._digest(self.be.gpu_store(), self.fa_lg, post[np.asarray(pos, np.int64) - f])
                diff = [i for i, v in zip(pos, got.tolist()) if int(v) not in
                        ((dg[i],) if isinstance(dg[i], int) else tuple(dg[i]))]
                if diff:
                    self.counters["landed_rebased_differ"] += len(diff)
                    self._log("warning", f"landed {st.ref}: {moved.size} blocks rebased onto this rank's tree pages at "
                                         f"publish, {len(diff)} of {len(pos)} checked hold other bytes than the main "
                                         f"(positions {diff[0]}..{diff[-1]}): the request uses those bytes")

    def _verify_landing(self, st: CtxReq) -> bool:
        pos, dst, digests, snap_digest, snap_dst, srcs = st.land_check
        st.land_check = None
        if not self.cfg.checksum:
            return True
        bad = 0
        where = collections.Counter()
        first_bad = []
        bad_pos = []
        if pos:
            got = self._digest(self.be.gpu_store(), self.fa_lg, np.asarray(dst, np.int64))
            for i, g, src in zip(pos, got, srcs):
                self.counters[f"checksum_fa_{src[0]}"] += 1
                want = digests[i]
                if (int(g) != want) if isinstance(want, int) else (int(g) not in want):
                    bad += 1
                    where[src[0]] += 1
                    self.counters[f"checksum_bad_{src[0]}"] += 1
                    bad_pos.append(i)
                    if len(first_bad) < 3:
                        first_bad.append((i, src[1], src[2]))
            self.counters["checksum_fa_blocks"] += len(pos)
        if snap_digest is not None and snap_dst is not None:
            off, dst = snap_dst
            want = P.unpack(snap_digest, np.uint64)[off: off + dst.size]
            got = self._digest(self.be.gpu_store(), self.win_lg, dst)
            self.counters["checksum_snap_blocks"] += int(dst.size)
            nbad = int((np.asarray(got, np.uint64) != want).sum()) if want.size == dst.size else int(dst.size)
            if nbad:
                bad += nbad
                self.counters["checksum_snap_bad"] += nbad
        if bad:
            self.counters["checksum_bad"] += bad
            self._log("error", f"CHECKSUM MISMATCH on the landing of {st.ref}: {bad} of {len(pos)} sampled blocks "
                               f"(+ snapshot) differ from the writer's; the request recomputes. Bad by path "
                               f"{dict(where)} (sampled {dict(collections.Counter(x[0] for x in srcs))}), first "
                               f"(position, source location, slot): {first_bad}; bad positions "
                               f"{min(bad_pos) if bad_pos else '-'}..{max(bad_pos) if bad_pos else '-'} of resume "
                               f"{st.q}, local {st.local_blocks}")
            st.land_bad = (bad_pos[0], bad_pos[-1]) if bad_pos else None
            return False
        return True
