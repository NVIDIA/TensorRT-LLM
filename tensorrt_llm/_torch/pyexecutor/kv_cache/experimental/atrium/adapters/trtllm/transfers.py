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
"""A rank's transfers in flight: the lent pages a pulled unit keeps, and the deadline on transfers that never end.

The deadline is the service's policy ``move_deadline_s`` (0: off), sent in READY. A transfer that never ends (seen on
hardware: one context node completed no incoming transfer for half an hour) kept its move open and its source pinned:
the host the units were leaving could not make room, and the generation GPU waiting for that room ran out of pages.
With the deadline, a move or a landing still in flight past it fails now, and the memory it writes into is kept apart
until it ends:
- a move: DONE ``hung`` (the service fails it for its source and keeps its destination's host slots); a pull's lent
  pages stay borrowed; when its transfers end, DONE ``ended`` and the lent pages go back;
- a landing: LANDED not ok (the request computes, the service releases its lease); its receive cache stays open until
  its transfers end, then closes.
Counters: move_deadline (+ _bytes), move_deadline_ended, landing_deadline, landing_deadline_ended.
"""

import numpy as np

from ...service import protocol as P

__all__ = ["configure", "init", "keep_lent", "landing", "move", "poll_landings"]


def init(rank) -> None:
    rank.move_deadline_s = 0.0
    rank._hung_moves = set()  # move ids reported hung, their transfers still running
    rank._hung_landings = []  # [NIC handles, slots event, landed event, receive slots] of failed landings


def configure(rank, ready: dict) -> None:
    """READY: the deadline (absent: off)."""
    rank.move_deadline_s = float(ready.get("move_deadline_s", 0) or 0)


def keep_lent(rank, kind: str, lent) -> None:
    """A pulled unit's lent pages, kept until the directory drops them: FA slots in _fa_lent, a snapshot as a
    snapshot record (its drop goes through _drop_snap)."""
    tags, slots = lent
    if kind == "fa":
        with rank.reclaim.lock:
            rank._fa_lent.lend(slots, tags)
        rank.counters["lent_fa_blocks"] += len(tags)
    else:
        rec = [list(tags), np.asarray(slots, np.int64), None, np.asarray(slots, np.int64)]
        for s in rec[3].tolist():
            rank._win_tags[int(s)] = rec
        rank.counters["lent_snaps"] += 1


def move(rank, ent: list, keep: list, now: float) -> bool:
    """One move in _check_moves (``ent``: its entry): True when the deadline handled it (kept in ``keep``, or ended
    after it was reported hung), False for the usual path (in time, or it ended by now)."""
    mid, ev, t0 = ent[0], ent[1], ent[2]
    hung = mid in rank._hung_moves
    if not hung and now - t0 <= rank.move_deadline_s:
        return False
    if ent[5]:
        ent[5], _ = rank._nic_poll(ent[5])
    # (TRTLLM_ATRIUM_EXPORT_EPOCH: a word read of its verdict is one of its transfers)
    pending = bool(ent[5]) or (ev is not None and not rank.be.done(ev)) or rank._epoch_move_pending(mid)
    if not hung:
        if not pending:
            return False
        rank._hung_moves.add(mid)
        rank.counters["move_deadline"] += 1
        rank.counters["move_deadline_bytes"] += int(ent[3])
        rank.reclaim.moved(mid)  # (its source may go: what it still reads of it only reaches its own destination)
        rank._ps_push_end(mid, False)  # (a push, prefixstream.py: failed, no staged copy is made of it)
        rank.ch.send({"t": P.DONE, "id": mid, "ok": False, "hung": True})
        if rank.counters["move_deadline"] <= 20:
            rank._log("warning", f"move {mid} still in flight after {now - t0:.0f} s: failed; its destination is kept "
                                 f"until it ends")
        keep.append(ent)
        return True
    if pending:
        keep.append(ent)
        return True
    rank._hung_moves.discard(mid)
    rank._epoch_move_end(mid)
    rank.be.destroy(ev)
    if ent[8] is not None:
        rank.be.release_pages(ent[8][0])  # (a pull's lent pages: the directory gave the unit up)
    rank.counters["move_deadline_ended"] += 1
    rank.ch.send({"t": P.DONE, "id": mid, "ended": True})
    return True


def landing(rank, st, now: float) -> bool:
    """One landing in _check_landing: True when it is past the deadline and was failed here (out of the list)."""
    if now - st.land_t <= rank.move_deadline_s or st.gang is not None:
        return False
    rank.counters["landing_deadline"] += 1
    rank._hung_landings.append([st.nic or [], st.slots_ev, st.land_ev, st.rs])
    st.nic, st.nic_plan, st.slots_ev, st.land_ev, st.rs = None, None, None, None, None
    if rank.counters["landing_deadline"] <= 20:
        rank._log("warning", f"landing of {st.ref} still in flight after {now - st.land_t:.0f} s: failed, the "
                             f"request computes; its receive slots are kept until its transfers end")
    rank._fail_landing(st)
    return True


def poll_landings(rank) -> None:
    """Failed landings whose transfers were still running: their receive caches close once those ended."""
    keep = []
    for ent in rank._hung_landings:
        if ent[0]:
            ent[0], _ = rank._nic_poll(ent[0])
        if ent[0] or any(e is not None and not rank.be.done(e) for e in ent[1:3]):
            keep.append(ent)
            continue
        for e in ent[1:3]:
            if e is not None:
                rank.be.destroy(e)
        if ent[3] is not None:
            rank.be.receive_close(ent[3])
        rank.counters["landing_deadline_ended"] += 1
    rank._hung_landings = keep
