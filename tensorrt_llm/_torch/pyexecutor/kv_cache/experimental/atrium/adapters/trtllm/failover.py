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
"""A rank without its directory service: it serves as plain TensorRT-LLM until the service is back.

When to degrade (pool thread):
- the service has been silent for ``svc_timeout_s`` (``TRTLLM_ATRIUM_SERVICE_TIMEOUT_S``, default 60 s; 0: never)
  while the rank was ready. A ready rank pings the service every 10 s (CLOCK), so a live service is never silent that
  long; a restarted one answers the rank's first message with RESET at once;
- the service sends RESET: it restarted (it does not know this process) or it declared the rank lost.

Degraded (``rank.degraded``):
- everything the rank holds for the pool goes back to the KV cache manager: hand-off holds, pages lent to ctx-pool
  units, window snapshot sets (accepted, pending and the reserve). Landings in flight fail (their requests compute),
  requests waiting for a plan or the landing budget are released as misses, moves in flight are waited for (their
  pages are not reused under a copy) and dropped;
- new requests are not looked up, finished caches are not taken over, nothing is claimed: the executor serves exactly
  as without atrium (recompute, no pool). Requests already admitted finish on their own; whatever they leave (a hold
  made from a queued job, a snapshot set) is let go at the next pass;
- messages to the service are dropped except hello / bye (a dead service's socket would queue them without bound).

Rejoin (chosen over staying degraded): every ``rejoin_s`` the rank says hello again. A service that comes back (a new
process, or the old one after a partition) builds or re-adopts it and sends READY; the rank then leaves the degraded
mode with an empty pool view (the service dropped the old process's state on its rehello: ``AtriumService._lose``).
Requests that started while degraded stay invisible to atrium until they end.

The executor thread is never blocked: every step here runs on the rank's pool thread; the executor's hooks only read
``rank.degraded``.

**Members of an attention-TP instance** (lockstep.py) change their KV cache managers only at lockstep points, and
their hooks must answer alike on every member of an iteration. So for them:
- only the leader decides (the service's silence, or its RESET); a follower never degrades on its own (a RESET to it
  is counted and ignored: the instance is lost as a whole in the service, so the leader is answered RESET too);
- the leader's decision travels in the lockstep channel; every member degrades at the same lockstep point (flags,
  muted channel, every page held for the pool released), and while degraded lets go of stragglers at each point;
- an instance does not rejoin (the service refuses it, its members would have to switch back at one point, each with
  its READY in hand): the members keep saying hello (a restarted service can then build), and stay degraded;
- members that disagree at a lockstep point (the leader's agreement check, lockdigest.py) lose the instance the same
  way (``lose_instance``): the leader's BYE, then the degrade at the next point.
"""

import functools
import time

from ...service import protocol as P

__all__ = ["degrade_at_point", "lose_instance", "prefill", "pump", "rejoined", "reset"]

#: what a degraded rank still sends
_PASS = frozenset((P.HELLO, P.BYE))


class _Muted:
    """The rank's channel while degraded: hello / bye go out, everything else is counted and dropped."""

    def __init__(self, ch, counters):
        self._ch, self._counters = ch, counters

    def send(self, msg: dict) -> None:
        if msg.get("t") in _PASS:
            self._ch.send(msg)
        else:
            self._counters["degraded_msgs_dropped"] += 1

    def __getattr__(self, name):
        return getattr(self._ch, name)


def pump(rank, now: float) -> None:
    """Once per pool-thread pass: degrade when the service went silent; while degraded, let go of stragglers and
    say hello again now and then."""
    if not rank.degraded:
        if rank.ready and rank.svc_timeout_s > 0 and now - rank._t_svc > rank.svc_timeout_s:
            why = f"no message from the service for {now - rank._t_svc:.0f} s"
            if rank.lockstep is not None:
                _request(rank, why)
            else:
                _degrade(rank, why)
        return
    if rank.lockstep is None:
        _release(rank)  # (a member lets go of stragglers at its lockstep points)
    if now - rank._t_rejoin >= rank.rejoin_s:
        rank._t_rejoin = now
        rank.counters["rejoin_hellos"] += 1
        rank.hello()


def reset(rank) -> None:
    """The service does not know this process (it restarted, or declared the rank lost): degrade, and say hello now."""
    rank.counters["resets"] += 1
    if rank.lockstep is not None:
        if not rank.lockstep.leader:
            rank.counters["member_reset_ignored"] += 1  # (the leader decides for the instance)
            return
        if not rank.degraded:
            _request(rank, "the service sent RESET")
    elif not rank.degraded:
        _degrade(rank, "the service sent RESET")
    rank._t_rejoin = time.monotonic()
    rank.hello()


def rejoined(rank) -> None:
    """READY from the service while degraded: the pool is in use again (empty: the service dropped what the old
    incarnation held). Not for a member of an attention-TP instance: it stays degraded (module doc)."""
    if rank.cfg.instance:
        rank.counters["member_rejoin_refused"] += 1
        return
    rank.degraded = False
    rank.ch = rank._ch_live
    rank.snap_reserve_target = rank._snap_reserve_target_live
    rank._t_svc = time.monotonic()
    rank.counters["rejoined"] += 1
    rank._log("warning", "rejoined the atrium service: the pool is in use again")


def lose_instance(rank, why: str) -> None:
    """The leader of an instance found its members disagree at a lockstep point (lockdigest.py): the instance is lost
    as any instance is when one of its members goes. The directory drops it now (BYE: its pages are read no more, the
    plans reading them fail and those requests compute), without waiting for a point the hung collective may never
    reach, and every member degrades at the next lockstep point (its requests compute, served without the pool)."""
    rank.counters["instance_lost_diverged"] += 1
    if rank.ready and not rank.degraded:
        rank.ch.send({"t": P.BYE, "why": "lockstep diverged"})
    _request(rank, why)


def _request(rank, why: str) -> None:
    """The leader of an instance decided to degrade: every member does at the next lockstep point."""
    if rank.lockstep.queue_degrade(why):
        rank.counters["degrade_requested"] += 1
        rank._log("error", f"degrading the instance at its next lockstep point ({why})")


def degrade_at_point(rank, why: str) -> None:
    """At a lockstep point (executor thread, under the hold lock), on every member alike."""
    if not rank.degraded:
        _degrade(rank, why)
    else:
        _release_locked(rank)


def _degrade(rank, why: str) -> None:
    rank.counters["degraded"] += 1
    rank._log("error", f"degraded ({why}): pages held for the pool go back to the KV cache manager, requests are "
                       f"served without the pool until the service is back")
    if rank.ready:
        rank.ch.send({"t": P.BYE, "why": "degraded"})  # (a live but slow service drops this rank's state first)
    rank.degraded = True
    rank.ready = False
    rank._ch_live = rank.ch
    rank.ch = _Muted(rank.ch, rank.counters)
    rank._snap_reserve_target_live = rank.snap_reserve_target
    rank.snap_reserve_target = 0
    rank._t_rejoin = time.monotonic()
    with rank._cv:
        rank._claim_bytes = 0
    # (TRTLLM_ATRIUM_EXPORT_EPOCH: the pages and the host arena it exported may be read under the current value; the
    # next directory starts the arena afresh)
    rank._epoch_invalidate("degrade", host=True)
    _release(rank)


def _release(rank) -> None:
    """Everything the rank holds for the pool goes back (idempotent: run every pass while degraded)."""
    with rank._hold_lock:
        _release_locked(rank)


def _release_locked(rank) -> None:
    be = rank.be
    rank._epoch_invalidate("degrade")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: a page reported since the degrade's advance)
    for st in list(rank._landing):
        rank._fail_landing(st)  # (waits for its copies; the request computes)
    rank._landing = []
    for st, _m in rank._land_queue:
        rank._set_ready(st, "miss")
    rank._land_queue = []
    for st, *_rest in rank._landing_retry:
        rank._set_ready(st, "miss")
    rank._landing_retry = []
    with rank._cv:
        waiting = [st for st in rank._ctx.values() if st.state in ("new", "asked") and not st.freed]
    for st in waiting:
        rank._set_ready(st, "miss")
    for ent in rank._moves:
        mid, ev, _t0, _nb, _reason, nic, _failed, _info, lent = ent
        left = [] if rank.export_epoch else None
        if nic:
            rank._nic_drain(nic, left=left)
        if ev is not None:
            be.sync(ev)
            be.destroy(ev)
        rank._epoch_move_end(mid)
        if lent is not None and left:  # (TRTLLM_ATRIUM_EXPORT_EPOCH: kept until the reads that write them end)
            rank._epoch_keep(left, functools.partial(be.release_pages, lent[0]), "pull")
        elif lent is not None:
            be.release_pages(lent[0])
    rank._moves = []
    if rank.lockstep is not None:
        rank.lockstep.parts = []  # (move parts not started: their directory is gone)
    if rank._holds:
        for h in list(rank._holds.values()):
            rank._close_hold(h)
        rank.counters["degraded_holds_released"] += 1
    rank._to_release.clear()
    rank._slot_holds.clear()
    rank._held_blocks = 0
    rank.reclaim.reset()
    rank._held_dg.clear()
    rank._pending_slots.clear()
    with rank.reclaim.lock:
        tags = rank._fa_lent.values()
        rank._fa_lent.clear()
    if tags:
        be.release_pages(tags)
    recs = {id(r): r for r in rank._win_tags.values()}
    rank._win_tags.clear()
    for x in list(rank._ctx_by_ref.values()) + list(rank._gen_by_ref.values()):
        if getattr(x, "snap", None) is not None:
            recs[id(x.snap)] = x.snap
            x.snap = None
        for _q, rec in getattr(x, "fork_recs", None) or ():
            recs[id(rec)] = rec
        if getattr(x, "fork_recs", None):
            x.fork_recs = None
    rank._snap_release.extend(recs.values())  # (released once their copy event is done)
    while rank._snap_reserve:
        tags, _slots = rank._snap_reserve.popleft()
        be.release_window(tags)
    with rank._cv:
        live = set(id(st) for st in rank._ctx.values())
    rank._ctx_by_ref = {ref: st for ref, st in rank._ctx_by_ref.items() if id(st) in live}
    rank._gen_by_ref.clear()


def prefill(rank, st, ev) -> None:
    """A prefill report while degraded: nothing is reported; the receive cache closes and the snapshot sets go back
    once the forward (and its snapshot copies) are done."""
    be = rank.be
    be.wait_event(ev)
    rank._epoch_invalidate("degrade")  # (TRTLLM_ATRIUM_EXPORT_EPOCH: nothing is reported while degraded: a no-op)
    if st.rs is not None:
        be.receive_close(st.rs)
        st.rs = None
    if st.snap_set is not None:
        rank._snap_release.append([st.snap_set[0], st.snap_set[1], ev, None])
        st.snap_set = None
        ev = None
    for fk in st.forks or ():
        rank._snap_release.append([fk[2][0], fk[2][1], None, None])
    st.forks = None
    if ev is not None:
        be.destroy(ev)
    rank.counters["degraded_prefills"] += 1
