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
"""The directory's orders to a rank: drops of FA blocks and snapshots it holds, and moves (spill, demote) of its
pages to another GPU or a host arena over the copy engines, the fabric or the NIC, with their completion reports.
Mixed into ``AtriumRank``.
"""

import functools
import time

import numpy as np

from ...metrics import schema as MS
from ...service import protocol as P

from . import transfers
from .rankstate import _MX_REASON, _NotHeld
from .stores import BootRefused


class Orders:
    """The directory's orders, for ``AtriumRank`` (a mixin: its state is the rank's)."""

    # ------------------------------------------------------------------------------ orders
    def _on_orders(self, m: dict) -> None:
        self._epoch_orders(m)  # (TRTLLM_ATRIUM_EXPORT_EPOCH: invalidate_export, before any page goes back)
        if self.lockstep is not None and (m.get("moving") or m.get("moved")):
            self.lockstep.mark(m.get("moving"), m.get("moved"))  # (a lockstep point: the instance's spills)
        if m.get("offer") is not None:
            self.reclaim.on_offer(m["offer"])
        if m.get("snap_offer") is not None:
            self._snap_offer_msg(m["snap_offer"])  # (TRTLLM_ATRIUM_LAND_RECLAIMABLE: landadmit.py)
        if m.get("unoffer") is not None:
            # a request will read offered pages: they leave the offer; the read may start if all were still here
            q = m["unoffer"]
            ok = self.reclaim.unoffer(P.unpack(q.get("slots")))
            if q.get("win") is not None:  # (an offered snapshot)
                ok = self._snap_unoffer(P.unpack(q["win"])) and ok
            self.ch.send({"t": P.DONE, "id": int(q["id"]), "ok": ok})
        ref = m.get("release_req")
        if ref is not None:
            for hid in list(self._holds_by_ref.get(ref, ())):
                h = self._holds[hid]
                self._queue_release(h, np.flatnonzero(h.kept))
            self._gen_by_ref.pop(ref, None)
            self.counters["release_req"] += 1
        for d in m.get("drops") or ():
            slots = P.unpack(d["slots"])
            if d["kind"] == "fa":
                self._drop_fa(slots)
            else:
                self._drop_snap(slots)
        t_order = time.monotonic()
        for mv in m.get("moves") or ():
            self._start_move(mv, mv.get("_t_recv") or t_order)  # (a member's part: when it arrived, before its mark)

    def _drop_fa(self, slots: np.ndarray) -> None:
        """(Vectorized over the slots: a demotion's drop is thousands of blocks.)"""
        missing = 0
        rc = self.reclaim
        s = np.asarray(slots, np.int64).reshape(-1)
        with rc.lock:  # (a ctx deficit drops lent pages on the executor under it)
            if rc.tomb:
                # dropped here already; the order was made before the directory knew, the page may hold another
                # request's blocks by now
                tomb = rc.tomb.has(s)
                nt = int(np.count_nonzero(tomb))
                if nt:
                    self.counters["drop_fa_tombstone"] += nt
                    missing += nt
                    s = s[~tomb]
            lent = self._lent_held(s)
            lent_tags = self._unlend(s[lent]) if lent.any() else []
            if lent_tags:
                rc.forget(s[lent])  # (no longer offered: the page may be lent again)
            s = s[~lent]
        held = self._slot_holds.held(s)
        pend = self._pending_slots.has(s) if self._pending_slots else np.zeros(s.size, bool)
        # a running request whose pages include this one (the reuse tree shares a page between an older hold and
        # a request still running): the directory's copy is gone, so its hold must not keep the page either
        if pend.any():  # (vectorized: a ctx rank's drops are nearly all early ones, millions an hour)
            for st, ords in self._pending_slots.by_request(s[pend]).values():
                if st.early_drops is None:
                    st.early_drops = set()
                st.early_drops.update(ords.tolist())
                self.counters["drop_fa_early"] += int(ords.size)
        unknown = int(np.count_nonzero(~held & ~pend))
        missing += unknown
        if unknown:
            self.counters["drop_fa_unknown_slots"] += unknown
        for hid, ords in self._holders_of(s[held]).items():
            self._queue_release(self._holds[hid], ords)
        if lent_tags:
            self.be.release_pages(lent_tags)
            self.counters["drop_fa_lent"] += len(lent_tags)
        self.counters["drop_fa_blocks"] += int(slots.size) - missing

    def _drop_snap(self, slots: np.ndarray) -> None:
        tomb = self.reclaim.tomb_win
        if tomb:  # (dropped here already: the order was made before the directory knew; a slot may hold another's)
            gone = tomb.has(slots)
            self.counters["drop_snap_tombstone"] += int(np.count_nonzero(gone))
            slots = slots[~gone]
        if self._snap_offered:
            self._snap_forget(slots)
        recs = {}
        for s in slots.tolist():
            rec = self._win_tags.pop(int(s), None)
            if rec is None:
                self.counters["drop_snap_unknown_slots"] += 1
                continue
            recs[id(rec)] = rec
        for rec in recs.values():
            self._snap_release.append(rec)
        self.counters["drop_snaps"] += len(recs)

    def _start_move(self, mv: dict, t_order: float = 0.0) -> None:
        be = self.be
        t_order = t_order or time.monotonic()
        src = P.unpack(mv["src_slots"])
        op = mv.get("op")
        dst = P.unpack(mv["dst_slots"]) if op != "pull" else None
        lg = self.fa_lg if mv["kind"] == "fa" else self.win_lg
        nic: list = []
        ev = None
        lent = None
        try:
            why = "_targets" in mv and self._write_replaced(mv)  # (a member's part, posted at its lockstep point)
            if why:
                raise BootRefused(f"move {mv['id']}: {why}")
            if op == "pull":
                lent = self._pull_pages(mv, lg, src)
                dst = lent[1]
                nbytes = self._pull_move(mv, lg, src, dst, nic)
                ev = be.record()
            elif src.size != dst.size:
                raise ValueError(f"move {mv['id']}: {src.size} source and {dst.size} destination slots")
            elif op == "push":
                nbytes, ev = self._ps_push(mv, lg, src, dst, nic)  # (prefix streaming, ctx push: prefixstream.py)
            elif op:
                nbytes = self._host_move(mv, lg, src, dst, nic)
            else:
                nbytes, ev = self._gpu_move(mv, lg, src, dst, nic)
        except Exception as exc:  # noqa: BLE001 - a move that cannot run is given up; the source stays the main copy
            if isinstance(exc, _NotHeld):
                # the rank let the pages go itself (a local drop) while the move was on its way: the drop report
                # settles the directory; not an error
                self.counters["move_not_held"] += 1
                self._log("info", f"move {mv['id']} not started: {exc}")
            elif isinstance(exc, BootRefused):  # (its grant names another process than this rank reads: counted)
                self._log("info", f"move {mv['id']} not started: {exc}")
            else:
                self._log("error", f"move {mv['id']} not started: {exc!r}")
            self.counters["move_failed"] += 1
            # nothing of it may still run when the service takes the destination slots back
            left = [] if self.export_epoch else None
            self.counters["nic_move_failed"] += self._nic_drain(nic, left=left) if nic else 0
            if op != "read" and op != "write":
                be.sync(be.record())
            if lent is not None and left:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: kept until the reads that write them end)
                self._epoch_keep(left, functools.partial(be.release_pages, lent[0]), "pull")
            elif lent is not None:
                be.release_pages(lent[0])
            self.reclaim.moved(mv["id"])  # (a source registered before the copy failed to start)
            self.ch.send({"t": P.DONE, "id": mv["id"], "ok": False})
            return
        self._moves.append([mv["id"], ev, time.monotonic(), nbytes, mv["reason"], nic, 0,
                            (t_order, mv.get("src", self.loc), mv["dst"], mv["kind"], op if op != "push" else None,
                             bool(nic)), lent])
        self._epoch_move_start(mv, src)  # (TRTLLM_ATRIUM_EXPORT_EPOCH: a granted read is checked before its DONE)
        self.counters[f"moves_{mv['reason']}"] += 1

    def _pull_pages(self, mv: dict, lg: int, src: np.ndarray):
        """ctx VRAM pool: pages lent outside the reuse tree for a unit moving into this GPU (tags, slots)."""
        if self.role != "ctx":
            raise ValueError(f"move {mv['id']}: a pull into a {self.role} GPU")
        got = self.be.borrow_pages(lg, int(src.size))
        if got is None:
            self.counters["pull_no_pages"] += 1
            raise RuntimeError(f"move {mv['id']}: no {src.size} free pages for the unit")
        return got

    def _pull_move(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list) -> int:
        """Copy a unit into this GPU's lent pages: from a host arena (copy engines; another gen node's over the
        NIC), from a gen GPU (NIC), from a peer ctx GPU (copy engines)."""
        be = self.be
        src_loc = int(mv["src"])
        plan: dict = {}
        self._add_src(plan, src_loc, lg, dst, src)
        why = self._boot_refused(list(plan), mv.get("boots") or {})
        if why:
            raise BootRefused(f"move {mv['id']}: {why}")
        if any(self._needs_nic(s, ar) for s, ar in plan):
            ev = be.record()  # the lent pages are free of earlier work before a NIC writes them
            be.sync(ev)
            be.destroy(ev)
        nbytes = self._copy_into(be.gpu_store(), plan, nic)
        self.counters[f"move_bytes_pull_{self._path(src_loc)}"] += nbytes
        return nbytes

    def _host_move(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list) -> int:
        """A move between two hosts' arenas over the NIC, this process's own arena on one side: "read" (own arena
        is the destination; the source may span several arenas of its node) or "write" (own arena is the source)."""
        op = mv["op"]
        mine, theirs = (dst, src) if op == "read" else (src, dst)
        own_loc = int(mv["dst"] if op == "read" else mv["src"])
        ma, ms = P.split_global_slot(mine)
        if self.own_arena is None or (ma != int(self.own_arena)).any():
            raise ValueError(f"move {mv['id']}: {op} side not in this process's arena {self.own_arena}")
        own_store = self._store(own_loc, int(self.own_arena))
        ta, ts = P.split_global_slot(theirs)
        why = op == "read" and self._boot_refused([(int(mv["src"]), int(a)) for a in np.unique(ta)],
                                                   mv.get("boots") or {})
        if why:
            raise BootRefused(f"move {mv['id']}: {why}")
        nbytes = 0
        for a in np.unique(ta):
            m = ta == a
            nic.append(self.be.nic_transfer(op, own_store, {lg: ms[m]}, self.arenas[int(a)], {lg: ts[m]}))
            nb = int(m.sum()) * self.be.page_bytes(lg)
            nbytes += nb
            self.counters[f"move_bytes_nic_host_{op}"] += nb
        return nbytes

    def _gpu_move(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list):
        """A move of this GPU's held blocks or snapshot to host arenas: copy engines, or the NIC for a generation
        node's host other than this one's. (bytes, what to wait for): the copy-engine part is one job of the
        backend's copy pacer (in slices, so the executor's own copies to host never queue behind it)."""
        be = self.be
        if mv["kind"] == "fa":
            # held for a finished request, or (ctx VRAM pool) a page lent to a unit pulled into this GPU (without
            # that case every demotion of such a unit failed here and was ordered again, 189,984 times in one run); not
            # a tombstone (dropped here already, ordered before the directory knew: the page may be another's now).
            # Vectorized; the first offending slot in order raises, as before.
            # The check and the registration as the move's source are one step under the reclaim lock: a ctx deficit
            # drops lent pages on the executor under that lock alone, and never a move's source.
            sv = np.asarray(src, np.int64).reshape(-1)
            with self.reclaim.lock:
                unheld = ~self._rest_held(sv)
                tomb = self.reclaim.tomb.has(sv) if self.reclaim.tomb else np.zeros(sv.size, bool)
                bad = np.flatnonzero(unheld | tomb)
                if bad.size:
                    k = int(bad[0])
                    if unheld[k]:
                        raise _NotHeld(f"move {mv['id']}: FA slot {int(sv[k])} is not held here")
                    self.counters["move_tombstone"] += 1
                    raise ValueError(f"move {mv['id']}: FA slot {int(sv[k])} was dropped here")
                if self.lockstep is None:  # (a member's are marked at a lockstep point: lockstep.mark)
                    self.reclaim.moving(mv["id"], sv)  # (its pages are read until the copy ends: never dropped here)
        else:
            tomb = self.reclaim.tomb_win
            for s in src.tolist():
                if int(s) not in self._win_tags or (tomb and tomb.has([s])[0]):
                    raise ValueError(f"move {mv['id']}: window slot {s} is not a snapshot here")
        return self._gpu_write(mv, lg, src, dst, nic)

    def _gpu_write(self, mv: dict, lg: int, src: np.ndarray, dst: np.ndarray, nic: list):
        """Pages ``src`` of this GPU into host slots ``dst``, per destination arena by its path (transport.py): the
        copy engines (one copy pacer job), else a NIC write. (bytes, what to wait for)."""
        be = self.be
        arena, slot = P.split_global_slot(dst)
        if self.lockstep is not None:
            arena = self.lockstep.map_arena(arena)  # (gang slots: this member's own arena)
        nbytes = 0
        parts = []
        for a in np.unique(arena):
            msk = arena == a
            nb = int(msk.sum()) * be.page_bytes(lg)
            if self._via_nic(int(a), write=True):  # (a lent host daemon arena this rank maps: still a NIC write)
                nic.append(be.nic_transfer("write", be.gpu_store(), {lg: src[msk]}, self.arenas[int(a)],
                                           {lg: slot[msk]}))
            else:
                parts.append((self._store(int(mv["dst"]), int(a)), {lg: slot[msk]}, be.gpu_store(), {lg: src[msk]}))
            nbytes += nb
            self.counters[f"move_bytes_{self._path(int(mv['dst']), int(a), write=True)}"] += nb
        if parts:
            return nbytes, be.copy_out(parts)
        return nbytes, be.record()

    def _check_moves(self) -> None:
        if not self._moves:
            return
        with self._hold_lock:
            self._check_moves_locked()

    def _check_moves_locked(self) -> None:
        keep = []
        for ent in self._moves:
            mid, ev, t0, nb, reason, nic, failed, info, lent = ent
            if self.move_deadline_s and transfers.move(self, ent, keep, time.monotonic()):
                continue
            if nic:
                ent[5], f = self._nic_poll(nic)
                ent[6] += f
                if ent[5]:
                    keep.append(ent)
                    continue
            if ev is not None and not self.be.done(ev):
                keep.append(ent)
                continue
            # (TRTLLM_ATRIUM_EXPORT_EPOCH: a granted read's owners' words, read once its transfers are in)
            valid = self._epoch_move(ent) if self._ep_moves and mid in self._ep_moves else True
            if valid is None:
                keep.append(ent)
                continue
            self.be.destroy(ev)
            self.reclaim.moved(mid)
            paced_err = getattr(ev, "error", None)  # a copy pacer job that failed
            if paced_err:
                self.counters["paced_copy_failed"] += 1
                self._log("error", f"move {mid}: paced copy failed: {paced_err}")
            ok = ent[6] == 0 and not paced_err and valid
            if reason == "stage":
                ok = self._ps_push_end(mid, ok)  # (a push whose pages its engine gave back meanwhile: prefixstream.py)
            done = {"t": P.DONE, "id": mid, "ok": ok}
            if self.lockstep is not None:  # (a member's part of a spill: ms waiting for its mark, ms copying)
                done["tq"] = round((t0 - info[0]) * 1e3, 3)
                done["tc"] = round((time.monotonic() - t0) * 1e3, 3)
            if lent is not None:
                if ok:
                    transfers.keep_lent(self, info[3], lent)
                    done["slots"] = P.pack(np.asarray(lent[1], np.int64))
                    self._epoch_put(done)  # (TRTLLM_ATRIUM_EXPORT_EPOCH: the value its lent pages are reported under)
                else:
                    self.be.release_pages(lent[0])
            if ok:
                self.counters[f"move_bytes_{reason}"] += nb
            elif ent[6]:
                self.counters["nic_move_failed"] += ent[6]
                self._log("error", f"move {mid}: {ent[6]} NIC transfers failed")
            if self._mx is not None:
                t_order, src, dst, kind, op, via_nic = info
                if op == "pull":
                    path = "nic_read" if via_nic else "c2c_in"
                elif op:
                    path = "nic_host"
                elif via_nic:
                    path = "nic_write"
                elif self.host_locs.get(int(dst)) == self.node:
                    path = "c2c_out"
                else:
                    path = "fabric_write"
                why = "promote" if op == "pull" else ("host_move" if op else _MX_REASON.get(reason, "other"))
                self._mx.transfer(t_order, t0, time.monotonic(), self._dev.get(int(src), -1),
                                  self._dev.get(int(dst), -1), MS.PATHS.index(path), MS.REASONS.index(why),
                                  0 if kind == "fa" else 1, nb, 1, self._own_dev, None, int(ok))
            self.ch.send(done)
        self._moves = keep

    def _reopen_log_handlers(self) -> None:
        from ...mover.nic import reopen_closed_log_handlers

        try:
            n = reopen_closed_log_handlers()
        except Exception as exc:  # noqa: BLE001 - logging repair must not stop the pump
            self._log("warning", f"[atrium] {self.cfg.name}: log handler check failed: {exc!r}")
            return
        if n:
            self.counters["log_handlers_reopened"] += n
            self._log("warning", f"[atrium] {self.cfg.name}: {n} closed TRT-LLM log handler(s) replaced")
