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
"""A request's path through the service: the ctx rank's admission (the lookup and its plan, an admit parked
behind a gen main copy or behind the request computing its blocks, the local reclaim's questions to gen ranks),
its landing and prefill report, the ctx's free, the gen's claim and its end.

A mixin of ``AtriumService`` (service.py): its methods read and change the service's state."""

from typing import Optional

from ..metrics import schema as MS
from . import protocol as P
from .records import SReq


class RequestFlow:
    """A request's admission, prefill, claim and end."""

    # ------------------------------------------------------------------------------------------ ctx admission
    def _on_admit(self, name, msg, now, out):
        req = msg["req"]
        p = self.parts[name]
        if self.core is None:
            self.counters["admit_not_ready"] += 1
            out.append((name, self._plan_id(p, {"t": P.PLAN, "req": req, "q": 0, "loads": []})))
            return
        old = self.reqs.get(req)
        if old is not None:
            if old.ctx is not p:
                # an earlier run of this request on another rank: an orphan until that rank frees it (its CTX_FREE
                # ends the orphan and its lease)
                self._orphan(old)
            else:
                del self.reqs[req]
                if not old.finished:
                    self.counters["admit_replaced"] += 1
                    self._keep_landing(old)
                    self._finish_core(old.core_ref, now, out)
        keys = P.key_list(msg["keys"])
        core = self.core
        if (msg.get("publish_only") and p.declares(P.CAP_PRIVATE_COPIES)
                and p.declares(P.CAP_SLICES) == P.SLICES_HEADS):
            r = SReq(req, keys, p)
            self.reqs[req] = r
            self.counters["admits"] += 1
            self.counters["admit_blocks"] += len(keys)
            dst = p.loc
            # Already computed pages need a working-copy registration, never a lookup or a read lease.
            lease = core.acquire(core.lookup([], now, _observe=False), dst, r.core_ref, now,
                                 keys=keys, dedupe_source=False)
            self._route(lease.drops + core.release(lease), out)
            self.counters["admit_publish_only"] += 1
            out.append((name, {"t": P.ACK, "req": req, "publish_only": True}))
            return
        # (not the private ctx GPUs: their copies never move, so nothing is worth a wait)
        excl = (() if self.gen_pool else ("gen",)) + self._sealed
        if self.excluded_wait_s > 0 and excl:
            # the chain's newest blocks whose main copy was still on a gen GPU nobody reads (the previous turn
            # decoding, or its GEN_DONE / spill not in yet; seen on hardware): the answer waits (bounded) for the spill
            cut0 = core.counters["lookup_cut_excluded"]
            pp = core.lookup(keys, now, _observe=False, exclude_roles=excl)
            until = msg.get("_parked_until")
            park = core.counters["lookup_cut_excluded"] > cut0 and (until is None or now < until)
            if self.instances:
                self._note_park(keys, pp, msg, now, park)
            if park:
                core.counters["lookup_cut_excluded"] -= 1  # (counted when it is answered)
                if until is None:
                    self.counters["admit_parked"] += 1
                self.parked.append((name, dict(msg, _parked_until=until if until is not None
                                               else now + self.excluded_wait_s)))
                return
        if (core.pc.dedupe and self.dedupe_wait_s > 0 and not msg.get("_dd_done")
                and self._dedupe_park(name, msg, keys, now)):
            return
        r = SReq(req, keys, p)
        self.reqs[req] = r
        self.counters["admits"] += 1
        self.counters["admit_blocks"] += len(keys)
        dst = p.loc
        dst_st = core.ls[dst]
        # gen HBM is not read: the plan resumes before blocks whose main copy is on a gen GPU (unless their spill is in
        # flight; the load then reads the spill's destination once it lands)
        # (resident sessions: what this ctx alone has of the chain is used in place, not excluded, for its own request)
        plan = core.lookup(keys, now, exclude_roles=self._unread(), at=dst if self.resident.get(name) else None)
        if self.instances:
            self._note_next_turn(keys, plan, msg, now)
        if self.trace_keys and P.trace_pick(msg["keys"], self.trace_keys):
            print(f"[atrium-svc] KEYS admit {req} from {name} {P.trace_keys(msg['keys'])}: matched "
                  f"{plan.matched_blocks}, resume {plan.resume_blocks}, sources "
                  f"{[(l.name, a, b) for l, a, b in plan.fa_sources][:4]}", flush=True)
        if msg.get("staged"):  # (queued: no lookup waits for it until it computes, _on_active)
            self.counters["admits_staged"] += 1
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys, dedupe_source=False)
        else:
            lease = core.acquire(plan, dst, r.core_ref, now, keys=keys)
        r.lease = lease
        if lease.drops:  # secondary copies reclaimed for the working copy's room
            self._route(lease.drops, out)
        mx = getattr(core, "_mx", None)
        if mx is not None and msg.get("max_tokens"):  # (the metrics recorder only: the directory never sees it)
            mx.note_osl(r.core_ref, int(msg["max_tokens"]))
        r.deferred = (plan, lease, dst_st)
        if lease.secure or lease.secure_snap is not None:
            self._secure(r, lease, out)
        if any(mv.after is not None and not mv.after.done for mv in lease.loads):
            for mv in lease.loads:
                if mv.after is not None and not mv.after.done:
                    self.waiting_on_move[mv.after.id].append(r)
            self.counters["admit_deferred"] += 1
            return
        if r.securing:
            self.counters["admit_deferred_secure"] += 1
            return
        self._answer_admit(r, out)

    def _secure(self, r, lease, out) -> None:
        """Local reclaim: the plan reads offered copies of gen ranks (they may drop them on their own any moment): each
        such rank is asked first (ORDERS "unoffer": it takes the units out of its offer and answers DONE with this
        negative id, ok = it still held every page). The plan goes out once every answer is in (_secure_done). An
        offered snapshot it reads (CAP_SNAP_OFFER) is asked for the same way, its window slots in the unoffer's "win"."""
        sn = lease.secure_snap
        secure = lease.secure if sn is None else {**lease.secure, sn.loc.loc: lease.secure.get(sn.loc.loc, ([], []))}
        for loc, (slots, _runs) in secure.items():
            g = self.by_loc.get(loc.id)
            if g is None or g.lost:
                self.core.secured(lease, loc, False)
                r.secure_failed = True
                continue
            sid = -next(self._secure_ids)
            self.secures[sid] = (r, lease, g)
            r.securing.add(sid)
            q = {"id": sid, "slots": P.pack(slots)}
            if sn is not None and sn.loc.loc is loc:
                q["win"] = P.pack([int(v) for v in sn.slots])
            out.append((g.name, {"t": P.ORDERS, "unoffer": q}))
            self.counters["secures_sent"] += 1

    def _secure_done(self, sid, ok, out) -> None:
        r, lease, g = self.secures.pop(sid)
        self.core.secured(lease, g.loc, ok)
        r.securing.discard(sid)
        if not ok:
            r.secure_failed = True
            self.counters["secures_failed"] += 1
        if r.deferred is None or r.finished or r.securing:
            return
        if any(mv.after is not None and not mv.after.done for mv in lease.loads):
            return  # (a move it reads after is still on its way: _resolve_waiters answers)
        self._answer_admit(r, out)

    def _on_active(self, name, msg, now, out):
        """A request admitted "staged" (the engine's queue; its landing started early) computes now: it becomes the
        in-flight dedupe source for its first block to compute, as a request admitted computing is from its admit. A
        request that does not compute never makes another wait for it. An admit of it still parked loses its mark."""
        req = msg["req"]
        for n, m in [x for lst in self.dd_parked.values() for x in lst] + self.parked:
            if n == name and m["req"] == req and m.pop("staged", None):
                self.counters["active_parked"] += 1
        r = self._ctx_req(name, req)
        if r is None or r.finished or r.prefilled or self.core is None:
            return
        if self.core.dedupe_source(r.core_ref):
            self.counters["dedupe_source_active"] += 1

    def _dedupe_park(self, name, msg, keys, now) -> bool:
        """In-flight dedupe: True when the admit waits for the registered request computing its next blocks."""
        core = self.core
        pp = core.lookup(keys, now, _observe=False, exclude_roles=self._unread())
        if pp.pending_ref is None or pp.pending_blocks * self.cfg.tokens_per_block < self.dedupe_min_tokens:
            return False
        # the quota counts the rank's active requests that wait (its rank would idle on them); a staged admit (a queued
        # request: ADMIT "staged") neither counts nor is held back by it: its wait is bounded by the rank's staging
        # budget and TTL, and it never takes a place an active request needs (once ACTIVE, it counts)
        staged = bool(msg.get("staged"))
        if not staged and sum(n == name and not m.get("staged") for lst in self.dd_parked.values()
                              for n, m in lst) >= self.dedupe_max_per_rank:
            self.counters["dedupe_rank_full"] += 1  # its rank would idle on waiters: computes
            return False
        if staged:
            self.counters["dedupe_parked_staged"] += 1
        self.counters["dedupe_parked"] += 1
        self.counters["dedupe_parked_blocks"] += int(pp.pending_blocks)
        self.dd_parked.setdefault(pp.pending_ref, []).append(
            (name, dict(msg, _dd_done=True, _dd_t0=now, _dd_until=now + self.dedupe_wait_s,
                        _dd_q0=pp.resume_blocks)))
        return True

    def _dedupe_release(self, ref, now, out, why: str) -> None:
        """Admits waiting for request `ref` (its prefill report came, it ended, or their wait ran out): looked up
        again."""
        lst = self.dd_parked.pop(ref, None)
        if not lst:
            return
        for name, msg in lst:
            self.counters[f"dedupe_released_{why}"] += 1
            self.counters["dedupe_wait_ms"] += int(1e3 * (now - msg["_dd_t0"]))
            before = self.counters["plan_hit_blocks"]
            self._on_admit(name, msg, now, out)
            if why == "prefill":  # the resume point it gained by waiting (its plan's q less the one before the wait)
                q = self.counters["plan_hit_blocks"] - before
                self.counters["dedupe_gained_blocks"] += max(0, q - msg.get("_dd_q0", 0))

    def _dedupe_drop(self, name, req) -> None:
        for ref in list(self.dd_parked):
            keep = [(n, m) for n, m in self.dd_parked[ref] if not (n == name and m["req"] == req)]
            if len(keep) < len(self.dd_parked[ref]):
                self.counters["dedupe_dropped"] += len(self.dd_parked[ref]) - len(keep)
                if keep:
                    self.dd_parked[ref] = keep
                else:
                    del self.dd_parked[ref]

    def _dedupe_expire(self, now, out) -> None:
        for ref in [k for k, lst in self.dd_parked.items() if any(m["_dd_until"] <= now for _, m in lst)]:
            lst = self.dd_parked.pop(ref)
            keep = [(n, m) for n, m in lst if m["_dd_until"] > now]
            if keep:
                self.dd_parked[ref] = keep
            for name, msg in lst:
                if msg["_dd_until"] <= now:
                    self.counters["dedupe_released_timeout"] += 1
                    self.counters["dedupe_wait_ms"] += int(1e3 * (now - msg["_dd_t0"]))
                    self._on_admit(name, msg, now, out)

    def _orphan(self, r: SReq) -> None:
        key = (r.ref, r.ctx.name)
        prev = self.orphans.pop(key, None)
        if prev is not None and self.core is not None and prev.core_ref in self.core.reqs:
            self.counters["orphan_replaced"] += 1
            self._route(self.core.finish(prev.core_ref, self._now), [])
        del self.reqs[r.ref]
        old_ref = r.core_ref
        if self.core is not None and r.core_ref in self.core.reqs:
            new = f"{r.ref}@{r.ctx.name}"
            self.core.rename_request(r.core_ref, new)
            r.core_ref = new
        else:
            r.core_ref = f"{r.ref}@{r.ctx.name}"
        if old_ref in self.dd_parked:  # (dedupe) admits waiting for its prefill follow it
            self.dd_parked[r.core_ref] = self.dd_parked.pop(old_ref)
        self.orphans[key] = r
        self.counters["orphaned"] += 1

    def _ctx_req(self, name: str, ref: str) -> Optional[SReq]:
        """The request a ctx rank's message is about: the registered one if that rank admitted it, else its orphan."""
        r = self.reqs.get(ref)
        if r is not None and r.ctx.name == name:
            return r
        return self.orphans.get((ref, name))

    def _answer_admit(self, r: SReq, out):
        plan, lease, dst_st = r.deferred
        r.deferred = None
        core = self.core
        q = plan.resume_blocks
        loads = []
        holds, local = bool(self.holds.get(r.ctx.name)), 0
        ok = not r.secure_failed  # (a gen rank had dropped offered pages the plan reads: it computes)
        if q > 0:
            # FA sources elsewhere: the lease's loads (a load following a spill reads the spill's target)
            for mv in lease.loads:
                if mv.after is None and mv.src.kind == "gpu" and mv.src.role == "gen" and not self.gen_pool:
                    ok = False
                    self.counters["load_from_gen_refused"] += 1
                    break
                if mv.kind != "fa":
                    continue
                sl = self._copy_slots(mv.run, mv.a, mv.b, core.ls[mv.src])
                if sl is None:
                    ok = False
                    self.counters["load_without_slots"] += 1
                    break
                granted, ep = self._grant(r.ctx, mv.src.id, sl, self._copy_labels(mv.run, mv.a, mv.b, core.ls[mv.src]))
                if not granted:
                    ok = False
                    break
                loads.append({"src": mv.src.id, "kind": "fa", "a": mv.a, "b": mv.b, "slots": P.pack(sl),
                              **({"epochs": ep} if ep else {}), **self._read_boots(r.ctx, mv.src.id, sl)})
                self._epoch_record(("plan", r), mv.src.id, sl, ep)
            # FA already at the destination (its main copy at rest there, or a secondary copy there): the receiver
            # copies it locally. These are the request's pins at the destination that no load fills.
            if ok:
                leased = {(id(r0), a0, b0) for r0, a0, b0, _ in lease.ranges}
                for r0, a, b, s0 in sorted(lease.req.pins, key=lambda x: x[1]) if holds else lease.req.pins:
                    if s0 is not dst_st or (id(r0), a, b) in leased or a >= q:
                        continue
                    b = min(b, q)
                    if holds:  # (in the ctx's own cache: its main copy there, no pages to name, nothing to read)
                        if a > local:
                            break  # ("local" is a prefix from block 0: past a gap the plan names its loads)
                        local = max(local, b)
                        continue
                    sl = self._copy_slots(r0, a, b, dst_st)
                    if sl is None:
                        ok = False
                        self.counters["local_without_slots"] += 1
                        break
                    loads.append({"src": dst_st.loc.id, "kind": "fa", "a": a, "b": b, "slots": P.pack(sl)})
            sn = plan._snap
            if ok and core.cfg.win:  # (no window lifecycle: the FA loads are the whole resume)
                if sn is None or sn.slots is None or sn.q < q:
                    ok = False
                    self.counters["snap_without_slots"] += 1
                else:
                    granted, ep = ((True, None) if sn.loc is dst_st else
                                   self._grant(r.ctx, sn.loc.loc.id, sn.slots, getattr(sn.slots, "e", None)))
                    ok = granted
                    if granted:
                        loads.append({"src": sn.loc.loc.id, "kind": "snap", "a": sn.q - len(sn.slots), "b": sn.q,
                                      "slots": P.pack(sn.slots), **({"epochs": ep} if ep else {}),
                                      **({} if sn.loc is dst_st else self._read_boots(r.ctx, sn.loc.loc.id, sn.slots))})
                        self._epoch_record(("plan", r), sn.loc.loc.id, sn.slots, ep)
        if not ok:
            loads, q = [], 0
            if self._open_grants:
                self._epoch_settle(("plan", r), out)  # (nothing is read: the plan computes)
            self._route(core.release(lease), out)
            r.lease = None
            if getattr(core, "_mx", None) is not None:
                core._mx.plan_failed(r.core_ref, MS.M_LOAD_FAILED)
        msg = self._plan_id(r.ctx, {"t": P.PLAN, "req": r.ref, "q": q, "loads": loads}, r)
        if holds:
            self._plan_holds(r, msg, ok, local, q)
        r.q = q
        pc = core.pc
        # the fork points the request snapshots during its prefill
        if pc.fork_snapshots and plan.snap_at:
            msg["snap_at"] = [int(x) for x in plan.snap_at]
            self.counters["plan_fork_points"] += len(plan.snap_at)
        if q > 0 and (self.digests or self.snap_digests):
            dg = {}
            for x in loads:
                if x["kind"] == "fa":
                    for i in range(x["a"], x["b"]):
                        v = self.digests.get(r.keys[i])
                        if v is not None:
                            alt = self.digests_alt.get(r.keys[i])
                            dg[i] = [v] + alt if alt else v
            msg["digests"] = dg
            sn = plan._snap
            sv = self.snap_digests.get((sn.run.keys[sn.q - 1 - sn.run.pos0], sn.q)) if sn is not None else None
            if sv is not None:
                msg["snap_digest"] = sv
        self.counters["plan_hits" if q > 0 else "plan_misses"] += 1
        self.counters["plan_hit_blocks"] += q
        for x in loads:
            src = self.by_loc.get(x["src"])
            kind = "host" if src is None else ("self" if src is r.ctx else src.role)
            self.counters[f"load_{x['kind']}_{kind}_blocks"] += x["b"] - x["a"]
        out.append((r.ctx.name, msg))

    def _plan_id(self, p, msg: dict, r: Optional[SReq] = None) -> dict:
        """PLAN ``msg`` to ctx ``p``, with a new plan id if ``p`` declares CAP_PLAN_ID (request ``r`` keeps it: the
        LANDED reports of that plan name it)."""
        if p is not None and p.declares(P.CAP_PLAN_ID):
            msg["plan_id"] = next(self._plan_ids)
            if r is not None:
                r.plan_id = msg["plan_id"]
        return msg

    def _plan_holds(self, r, msg, ok, local, q) -> None:
        """A plan of a ctx with holds (ctxholds.py): the leading blocks in its own cache (PLAN "local"); what its holds cover
        of the plan (counters); a resident session the request counts on."""
        if ok and local:  # (below "local" the plan names no source: without it in its cache the ctx computes)
            msg["local"] = local
            self.counters["plan_local"] += 1
            self.counters["plan_local_blocks"] += local
        if ok and q:  # what its holds cover of the plan: read only if the ctx let the hold go meanwhile
            c = self._hold_cover(r.ctx, r.keys, q)
            self.counters["plan_held"] += c > 0
            self.counters["plan_held_blocks"] += c
        if self.core.pc.ctx_resident:
            self._resident_admit(r)

    def _on_landed(self, name, msg, now, out):
        p = self.parts.get(name)
        if p is not None and p.role == "gen" and p.declares(P.CAP_GEN_PREFIX_LANDING):
            self._gen_landed(name, msg, now, out)  # (its own landing of a request's prefix: prefixstream.py)
            return
        lead = self._leader_of(name)
        kept = self._landing.get((lead, msg["req"]), ()) if p is not None and p.instance else ()
        if msg.get("plan_id") is not None:  # (CAP_PLAN_ID: the plan it names, an ended one kept for its parts or not)
            r = next((x for x in (*kept, self._ctx_req(lead, msg["req"]))
                      if x is not None and x.plan_id == msg["plan_id"]), None)
            if r is None:
                self.counters["landed_plan_gone"] += 1  # (its lease ended already: its time-out, the rank's loss)
        else:
            # (an ended request whose lease waits for this member, the oldest first: _keep_landing)
            r = next((x for x in kept if int(p.instance["member"]) not in x.landed_by), None)
            if r is None:
                r = self._ctx_req(lead, msg["req"])
        if r is None or r.lease is None:
            return
        group = self.instances.get(p.instance["name"]) if p is not None and p.instance else None
        n = min(int(msg.get("members", 1) or 1), len(group)) if group else 1
        if n > 1:
            # a group's member landed its part: the sources stay leased until that many members reported, each counted
            # once by its record (a report repeated does not stand for another member's), failed or not: a member
            # reports once its own reads ended, and one member's failure does not end the others' reads
            r.landed_by = (r.landed_by or set()) | {int(p.instance["member"])}
            r.landed_ok = r.landed_ok and bool(msg.get("ok", True))
            if msg.get("why") == "epoch":
                r.landed_why = "epoch"
            if len(r.landed_by) < n:
                self.counters["landed_member_wait"] += 1
                return
            msg = dict(msg, ok=r.landed_ok, **({"why": r.landed_why} if r.landed_why else {}))
        if msg.get("bad") and self.counters["landed_bad_logged"] < 20:
            self.counters["landed_bad_logged"] += 1
            self._log_bad(r, name, int(msg["bad"][0]), now)
        if not msg.get("ok", True):
            self.counters["landed_failed"] += 1
            if msg.get("why") == "epoch":  # (the owner's word had moved past the granted epoch)
                self.counters["epoch_rejected_landings"] += 1
            if getattr(self.core, "_mx", None) is not None:
                self.core._mx.plan_failed(r.core_ref, MS.M_NOT_LANDED)
        self.counters["landed"] += 1
        if self._open_grants:
            self._epoch_settle(("plan", r), out)  # (every member reported: none reads under it any more)
        self._route(self.core.release(r.lease), out)
        r.lease = None
        kept = self._landing.get((lead, r.ref))
        if kept and r in kept:
            kept.remove(r)
            if not kept:
                del self._landing[(lead, r.ref)]

    def _keep_landing(self, r) -> None:
        """Request r ends (its CTX_FREE, its gen's end, a new admission of it) while its ctx group's members may
        still land its plan: its plan was answered, it reads something, and not every member reported (LANDED, failed
        or not; none yet, too). Its lease outlives it (core keep_lease) until the last member's report, or the
        group's loss (_lose), whatever its end says: a member's failure, the request's end it brings, or a new
        admission of it before any report, do not end the other members' reads. A member's report goes to the
        oldest such plan of the request it has not reported yet, then to the request's current one."""
        if r.lease is None or not self._group_ctx(r.ctx):
            return
        if r.landed_by is None and (r.deferred is not None or not (r.lease.ranges or r.lease.loads)):
            return  # (its ctx never had the plan, or the plan reads nothing: no member reports it)
        if self.core.keep_lease(r.core_ref) is None:
            return
        if len(self._landing) > 4096:  # (reports that never came: their leases ran out, core lease_timeout_s)
            self._landing = {k: [x for x in xs if x.lease is not None and not x.lease.released]
                             for k, xs in self._landing.items()}
            self._landing = {k: xs for k, xs in self._landing.items() if xs}
        r.landed_by = r.landed_by or set()
        self._landing.setdefault((r.ctx.name, r.ref), []).append(r)
        self.counters["landing_kept_past_end"] += 1

    def _group_ctx(self, p) -> bool:
        """Participant p leads a ctx group of several members (each lands its own part of a plan)."""
        return bool(p.instance) and p.role == "ctx" and len(self.instances.get(p.instance["name"], ())) > 1

    # ------------------------------------------------------------------------------------------ ctx prefill / free
    def _on_prefill(self, name, msg, now, out):
        req = msg["req"]
        r = self._ctx_req(name, req)
        p = self.parts[name]
        if r is None or r.finished or self.core is None or r.ctx is not p:
            self.counters["prefill_unknown"] += 1
            out.append((name, {"t": P.ACK, "req": req, "fa_end": 0, "tracked": P.pack([]), "snap": False}))
            return
        core = self.core
        k = min(int(msg["k"]), len(r.keys))
        fa = P.unpack(msg["fa_slots"])[:k]
        before = core._match(r.keys, k) if k else 0
        st = core.ls[p.loc]
        # (resident sessions: what this ctx alone has of the chain stays its main copy at rest: published again as the
        # request's own it would follow the request to its gen at the hand-off and be written to a host after it)
        a0 = core.main_prefix(r.keys[:k], p.loc) if self.resident.get(p.name) else 0
        fa_slots = self._labelled(p, msg, P.SlotList(fa[a0:] if a0 else fa))
        self._route(core.publish_fa(r.keys, a0, k, p.loc, slots=fa_slots, req=r.core_ref, now=now), out)
        tracked = self._tracked(r.keys, k, st, fa)
        r.prefilled, r.k = True, k
        self.counters["prefills"] += 1
        self.counters["prefill_new_blocks"] += k - before
        self.counters["prefill_untracked_blocks"] += int((~tracked).sum())
        dg = msg.get("digests")
        if dg:
            r.prefill_dg = {int(i): int(v) for i, v in dg.items()}
            # blocks new to the directory: their digest now. Blocks it recomputed although the directory had them
            # (resumed earlier than the chain's end): their bytes differ in the last bits (batch-dependent MoE
            # numerics) and become the main copy at the hand-off: their digests then (keeping only the first writer's
            # digest made thousands of sampled blocks "mismatch" on hardware and refused their landings)
            pend = {}
            for i, v in dg.items():
                i = int(i)
                if before <= i < k:
                    self.digests[r.keys[i]] = int(v)
                    self.digest_src[r.keys[i]] = (r.ref, "prefill", round(now, 1), name)
                elif 0 <= i < before:
                    pend[i] = int(v)
            r.digests_pending = pend or None
        snap_ok = False
        sm = msg.get("snap")
        if sm and k > 0 and int(sm["q"]) == k:
            ss = self._labelled(p, msg, P.SlotList(P.unpack(sm["slots"])))
            self._route(core.publish_snapshot(r.keys, k, p.loc, slots=ss, req=r.core_ref, now=now), out)
            run = core.index.get(r.keys[k - 1])
            sn = run.snaps.get(k) if run is not None else None
            snap_ok = sn is not None and sn.loc is st and sn.slots == ss
            if snap_ok and sm.get("digests") is not None:
                self.snap_digests[(r.keys[k - 1], k)] = sm["digests"]
            self.counters["snap_published" if snap_ok else "snap_refused"] += 1
        forks_ok = []
        for f in msg.get("forks") or ():
            # the window at a fork point the plan named, taken during this prefill
            mq = int(f["q"])
            if not 0 < mq < k:
                continue
            ss = self._labelled(p, msg, P.SlotList(P.unpack(f["slots"])))
            self._route(core.publish_snapshot(r.keys, mq, p.loc, slots=ss, req=r.core_ref, now=now, kind="fork"), out)
            run = core.index.get(r.keys[mq - 1])
            sn = run.snaps.get(mq) if run is not None else None
            if sn is not None and sn.loc is st and sn.slots == ss:
                forks_ok.append(mq)
                if f.get("digests") is not None:
                    self.snap_digests[(r.keys[mq - 1], mq)] = f["digests"]
                self.counters["fork_snap_published"] += 1
            else:
                self.counters["fork_snap_refused"] += 1
        ack = {"t": P.ACK, "req": req, "fa_end": k, "tracked": self._ranges(tracked), "snap": snap_ok}
        if forks_ok:
            ack["forks_ok"] = forks_ok
        out.append((name, ack))
        self._dedupe_release(r.core_ref, now, out, "prefill")
        if r.pending_claim is not None:
            g, gslots, gepoch = r.pending_claim
            r.pending_claim = None
            self._claim(r, g, gslots, now, out, {"read_epoch": gepoch} if gepoch else {})
            if r.gen_done_pending is not None:
                # the gen finished decoding before this report: the request ends now (spill / at rest per policy)
                r.gen_done_pending = None
                self.counters["gen_dones"] += 1
                self.counters["gen_done_after_claim"] += 1
                self._finish(r, now, out)

    def _on_ctx_free(self, name, msg, now, out):
        if msg.get("lost") is not None:
            self._drop_lost(self.parts[name], msg["lost"], now, out)
        if msg.get("released") is not None:
            self._ps_ctx_released(name, msg, now, out)  # (its engine released them early: prefixstream.py)
        r = self._ctx_req(name, msg["req"])
        if r is not None:
            self._resident_done(r)
        if msg.get("held"):
            self._ctx_freed_hold(name, msg, r, now, out)  # (what the ctx keeps of it: a hold)
        if r is None:
            if self.dd_parked:  # (dedupe) its admit was still waiting: drop it
                self._dedupe_drop(name, msg["req"])
            if self.parked:  # its admit parked behind a gen main copy goes too (its wait's end would register it)
                keep = [(n, m) for n, m in self.parked if not (n == name and m["req"] == msg["req"])]
                self.counters["parked_dropped"] += len(self.parked) - len(keep)
                self.parked = keep
            return
        r.ctx_freed = True
        r.expect_gen = bool(msg.get("expect_gen", False))
        if self._ps or self._ps_dead:
            self._ps_ctx_freed(r, now, out)  # (prefix streaming: a kept grant, a request never claimed; prefixstream.py)
        if r.expect_gen and self.gen_none:
            # no gen is in the pool: nobody will claim it; it ends here like a request without a gen
            r.expect_gen = False
            self.counters["ctx_free_gen_none"] += 1
        if r.finished:
            self._sync_hold(r, now, out)
            self._forget(r)
            return
        if r.claimed is not None:
            self._sync_hold(r, now, out)
            return  # the gen ends it
        if r.expect_gen and r.prefilled:
            if self.reqs.get(r.ref) is r:
                r.claim_deadline = now + self.claim_timeout_s
                return
            # an orphan (its request admitted again on another rank): a claim goes to that admission, never to this
            # one, and the claim time-out reads registered requests only. It ends now, as one no claim will come for
            # (prefixstream.py _ps_unclaimed)
            self.counters["orphan_unclaimed_ended"] += 1
        self._finish(r, now, out)

    # ------------------------------------------------------------------------------------------ gen
    def _on_claim(self, name, msg, now, out):
        r = self.reqs.get(msg["req"])
        g = self.parts[name]
        slots = P.unpack(msg["slots"])
        if r is not None and msg.get("digests"):
            r.claim_dg = ({int(i): int(v) for i, v in msg["digests"].items()}, int(msg.get("rank", -1)))
        if r is None or r.finished or self.core is None:
            self.counters["claim_unknown"] += 1
            out.append((name, {"t": P.ACK, "req": msg["req"], "claim": True, "fa_end": 0, "tracked": P.pack([])}))
            return
        if not r.prefilled:
            r.pending_claim = (g, slots, msg.get("read_epoch"))
            self.counters["claim_buffered"] += 1
            return
        self._claim(r, g, slots, now, out, msg)

    def _traced(self, r) -> bool:
        """Key tracing (ATRIUM_TRACE_KEYS=M): the conversations protocol.trace_pick picks (the key of block
        min(n - 1, 64) decides)."""
        return bool(self.trace_keys) and r is not None and bool(r.keys) and \
            P.trace_pick(b"".join(r.keys[:65]), self.trace_keys)

    def _claim(self, r, g, slots, now, out, msg=None):
        core = self.core
        k = min(r.k, len(slots))
        if self._traced(r):
            print(f"[atrium-svc] KEYS claim {r.ref} by {g.name}: k {r.k}, slots {len(slots)}, prefilled "
                  f"{r.prefilled}, ctx {r.ctx.name if r.ctx else None}", flush=True)
        st = core.ls[g.loc]
        if r.claim_dg is not None:
            self._check_claim(r, g, slots, k)
        self._ps_claim(r, out)  # (prefix streaming: a ctx release its gen told of first; prefixstream.py)
        drops = core.transfer_main(r.core_ref, g.loc, now, slots=self._labelled(g, msg or {}, P.SlotList(slots[:k])))
        tracked = self._tracked(r.keys, k, st, slots[:k])
        if r.digests_pending:
            # blocks this request recomputed: their digests join the key's (whole chains were refused when the older
            # bytes stayed the main copy and only the new digest was kept, and when the new one replaced the old and a
            # spill then deduped onto a host copy of the old bytes)
            for i, v in r.digests_pending.items():
                self._add_digest(r.keys[i], v, (r.ref, "claim", round(now, 1), g.name))
            r.digests_pending = None
        r.claimed = g
        r.claim_deadline = None
        self.counters["claims"] += 1
        self.counters["claim_untracked_blocks"] += int((~tracked).sum())
        if (~tracked).any():
            # of those, the blocks the directory already has a copy of on that gen (another request's pages of a
            # shared prefix: the claim's own pages are let go after its decode, by design) and the rest
            dup = int((~tracked & self._held_at(r.keys, k, st)).sum())
            self.counters["claim_untracked_dup_blocks"] += dup
            self.counters["claim_untracked_other_blocks"] += int((~tracked).sum()) - dup
        self._route(drops, out)
        out.append((g.name, {"t": P.ACK, "req": r.ref, "claim": True, "fa_end": k, "tracked": self._ranges(tracked)}))
        if r.ctx_freed:
            self._sync_hold(r, now, out)

    def _add_digest(self, key, v, src) -> None:
        """Checksum mode: some copy of block `key` may hold a computation whose digest is v (see digests_alt)."""
        cur = self.digests.get(key)
        if cur is None:
            self.digests[key] = v
            self.digest_src[key] = src
            return
        if v == cur:
            return
        alt = self.digests_alt.setdefault(key, [])
        if v in alt:
            return
        alt.append(v)
        self.counters["digest_alts"] += 1
        if len(alt) > self.digest_alts_max:
            del alt[0]
            self.counters["digest_alts_evicted"] += 1

    def _check_claim(self, r, g, slots, k):
        """Checksum mode: the gen's claimed pages, digested at claim, against what the ctx had in those blocks: the
        ctx's own digest where it computed the block (its prefill report), else the directory's (it landed the block
        from there and checked it). Mismatches are counted and logged with where they are."""
        cdg, grank = r.claim_dg
        r.claim_dg = None
        pdg = r.prefill_dg or {}
        bad, n, unknown = [], 0, 0
        for i, v in cdg.items():
            if i >= k:
                continue
            want = pdg.get(i)
            if want is None:
                want = self.digests.get(r.keys[i])
                alts = self.digests_alt.get(r.keys[i]) or ()
            else:
                alts = ()
            if want is None:
                unknown += 1
                continue
            n += 1
            if v != want and v not in alts:
                bad.append(i)
        self.counters["claim_dg_checked"] += n
        self.counters["claim_dg_unknown"] += unknown
        if bad:
            self.counters["claim_dg_bad"] += len(bad)
            self.counters["claims_dg_bad"] += 1
            src = ["ctx" if i in pdg else "dir" for i in bad[:6]]
            print(f"[atrium-svc] CLAIM DIGEST MISMATCH {r.ref}: {len(bad)} of {n} sampled blocks on {g.name} "
                  f"(rank {grank}) differ from the ctx's ({r.ctx.name if r.ctx else '?'}, resumed at {r.q}, k {k}); "
                  f"bad positions {bad[:6]}..{bad[-1]} ({src}), their claimed slots "
                  f"{[int(slots[i]) for i in bad[:6]]}", flush=True)

    def _on_gen_done(self, name, msg, now, out):
        g = self.parts[name]
        if msg.get("req") is None:
            # local reclaim: the rank dropped offered pages on its own (its engine needed them): the lost-page path, for
            # those pages only; then its next offer
            lost = P.unpack(msg.get("lost"))
            self.counters["local_drops"] += 1
            self.counters["local_drop_blocks"] += int(lost.size)
            if self.core is not None and lost.size:
                self._route(self.core.drop_local(g.loc, lost, now), out)
                self._offer(g, now, out)
            if self.core is not None and msg.get("lost_win") is not None:  # (CAP_SNAP_OFFER: offered snapshots)
                win = P.unpack(msg["lost_win"])
                self.counters["local_snap_drop_slots"] += int(win.size)
                self._route(self.core.drop_local_snaps(g.loc, win, now), out)
            return
        r = self.reqs.get(msg["req"])
        if not self._gen_holds(r, g):
            # the gen claimed an earlier admission of the request, one admitted again on another rank since (an
            # orphan): that record holds the gen's claim in the core, and this GEN_DONE is its end
            o = next((o for (ref, _), o in self.orphans.items() if ref == msg["req"] and self._gen_holds(o, g)), None)
            if o is not None:
                r = o
                self.counters["gen_done_orphan"] += 1
        if msg.get("lost") is not None:
            self._drop_lost(g, msg["lost"], now, out)
            if r is not None and r.pending_claim is not None and r.pending_claim[0] is g:
                # its claim waits for the prefill report: it must not make those pages the main copy later
                r.pending_claim = r.gen_done_pending = None
                self.counters["claim_dropped_lost"] += 1
        if (r is not None and not r.finished and r.claimed is None and r.pending_claim is not None
                and r.pending_claim[0] is g):
            # its claim waits for the ctx's prefill report (the gen decoded faster than the ctx reported): the gen keeps
            # the pages until that claim's ACK; the request ends right after the claim. Answered "release" instead (as
            # it once was, for about half of the GEN_DONEs on hardware), the request never ended, its chain's main copy
            # stayed "in flight" on the gen (every later lookup cut there) and the late claim put its main copy on
            # released pages
            r.gen_done_pending = now
            self.counters["gen_done_buffered"] += 1
            return
        if r is None or r.claimed is not g or r.finished:
            self.counters["gen_done_untracked"] += 1
            if self.counters["gen_done_untracked"] <= 20:
                why = ("unknown" if r is None else "finished" if r.finished else
                       "claim pending elsewhere" if r.pending_claim is not None else
                       "not claimed" if r.claimed is None else f"claimed by {r.claimed.name}")
                print(f"[atrium-svc] GEN_DONE UNTRACKED {msg['req']} from {name}: {why} (prefilled "
                      f"{getattr(r, 'prefilled', None)}, ctx {getattr(getattr(r, 'ctx', None), 'name', None)}, "
                      f"orphan {any(k[0] == msg['req'] for k in self.orphans)})", flush=True)
            out.append((name, {"t": P.ORDERS, "release_req": msg["req"]}))
            return
        self.counters["gen_dones"] += 1
        if self._traced(r):
            print(f"[atrium-svc] KEYS gen_done {r.ref} by {name}", flush=True)
        self._finish(r, now, out)

    @staticmethod
    def _gen_holds(r, g) -> bool:
        """Record r is open and its claim is gen g's (made, or waiting for the prefill report)."""
        return r is not None and not r.finished and (
            r.claimed is g or (r.claimed is None and r.pending_claim is not None and r.pending_claim[0] is g))

    def _finish_core(self, req, now, out):
        core = self.core
        if req in core.reqs:
            self._route(core.finish(req, now), out)
        self._dedupe_release(req, now, out, "finish")

    def _finish(self, r, now, out):
        if self.instances and r.claimed is not None and r.claimed.instance:
            self._note_chain_end(r, now)
        r.finished = True
        r.claim_deadline = None
        self._keep_landing(r)
        self._finish_core(r.core_ref, now, out)
        if r.ctx_freed:
            self._sync_hold(r, now, out)
        held = self.cfg.policy.ctx_private_copies
        # (holds: a request that ended on its gen before its ctx released it is kept until that release, which says what
        # the ctx holds of it; a ctx that never says so is given the lease time-out)
        if r.ctx_freed or (r.claimed is not None and not held):
            self._forget(r)
        elif held and self.lease_timeout_s:
            r.claim_deadline = now + self.lease_timeout_s
        self._retry_parked(now, out)  # (its spill is ordered: an admit parked behind its gen main copy can be answered)

    def _forget(self, r):
        if not r.finished:
            return
        if self.reqs.get(r.ref) is r:
            del self.reqs[r.ref]
        elif self.orphans.get((r.ref, r.ctx.name)) is r:
            del self.orphans[(r.ref, r.ctx.name)]
