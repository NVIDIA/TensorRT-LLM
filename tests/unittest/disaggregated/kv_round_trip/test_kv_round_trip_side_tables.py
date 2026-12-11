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
"""Pipeline side tables of the context core and the touch range.

- The first rank's group view (``_group``) and a follower's parked release decision (``_pp_release_in``) end
  with the record; follower reports about a rid the first rank no longer holds are counted and ignored.
- The first rank's ``touch`` outcome covers only the blocks its land found still attached.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState

N_BLOCKS = F.HANDOFF_BLOCKS
N_PROMPT = F.HANDOFF_PROMPT


def _fields(line):
    return dict(f.split("=", 1) for f in line.split() if "=" in f)


def _table():
    return np.arange(N_BLOCKS, dtype=np.int64) + F.HANDOFF_BASE_PAGE


def _plan(p, rid, snapshot=True):
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
        if snapshot:
            c.ctx_snapshot(rid, {g: F.gen_peer(g, _table()) for g in range(len(p.gen))})
    caches = []
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], N_PROMPT, _table())
        g.gen_mark_verified(rid, True)
        caches.append(F.kv_cache(N_BLOCKS))
    return caches


def _exchange(p, rounds=1):
    for _ in range(rounds):
        F.pp_exchange(p)


def _step_all(p):
    for c in p.ctx:
        c.ctx_step()
    for g in p.gen:
        g.gen_step()


def _assert_bounded(p):
    leader, followers = p.ctx[0], p.ctx[1:]
    assert len(leader.ledger) == 0 and not leader._group, leader._group
    for f in followers:
        assert len(f.ledger) == 0 and not f._pp_release_in
        assert not f._group


def _hand_off(p, rid):
    """A whole hand-off: release on every stage, the return, the follower reports, the first rank's land."""
    caches = F.start_handoff(p, rid)
    for g, cache in zip(p.gen, caches):
        g.gen_free(rid, cache)
    p.lb.pump()
    for c in p.ctx:
        c.ctx_step()
    _exchange(p)
    p.ctx[0].ctx_step()
    for g in p.gen:
        g.gen_step()


def _ready_before_any_release(p, rid):
    """The generation side frees before any stage released: every stage keeps its copy."""
    caches = _plan(p, rid)
    for g, cache in zip(p.gen, caches):
        g.gen_free(rid, cache)
    p.lb.pump()
    for c in p.ctx:
        c.ctx_release(rid)
    _step_all(p)
    _exchange(p)


def _ready_before_follower_release(p, rid):
    """The first rank released; the READY reaches the followers while they still plan (decision parked)."""
    caches = _plan(p, rid)
    p.ctx[0].ctx_release(rid)
    decision = p.ctx[0].pp_decision()
    for f in p.ctx[1:]:
        f.pp_apply(decision)
        assert rid in f._pp_release_in
    for g, cache in zip(p.gen, caches):
        g.gen_free(rid, cache)
    p.lb.pump()
    _step_all(p)
    for f in p.ctx[1:]:
        f.ctx_release(rid)  # the stage's cache closes after its record ended
    _exchange(p, 2)
    _step_all(p)
    _exchange(p)
    for _ in range(3):
        _step_all(p)
        _exchange(p)


def _not_sent(p, rid):
    """No consensus completion: every stage ends the plan at its release (``not_sent``)."""
    _plan(p, rid, snapshot=False)
    for c in p.ctx:
        c.ctx_release(rid)
    _exchange(p)


# ---- side tables end with the record -------------------------------------------------------------------


def test_pp4_side_tables_stay_bounded_after_many_hand_offs():
    p = F.make_pair(n_ctx=4, n_gen=1, pp=True)
    leader = p.ctx[0]
    rid = 0
    for _ in range(25):
        rid += 1
        _hand_off(p, rid)
        rid += 1
        _ready_before_any_release(p, rid)
        rid += 1
        _ready_before_follower_release(p, rid)
        rid += 1
        _not_sent(p, rid)
    _exchange(p, 2)
    _assert_bounded(p)
    assert leader.stats["returns_landed"] == 50  # the hand-offs and the first-rank-only releases
    assert leader.stats["ready_before_release"] == 25
    assert all(f.stats["cancelled_ready_before_release"] == 50 for f in p.ctx[1:])
    assert leader.stats["cancelled_not_sent"] == 25
    # The follower reports of every record the first rank ended first were recognised as late.
    assert leader.stats["late_follower_report"] > 0
    assert leader.stats["unknown_follower_report"] == 0
    assert not leader._group
    assert len(leader._recent_finalized) == 100


def test_first_rank_that_released_nothing_keeps_no_group_view():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    leader, follower = p.ctx
    p.kv[0].kept_below = N_BLOCKS  # nothing releasable on the first rank: b0 < 0
    F.start_handoff(p, 7)
    assert leader.stats["released_none"] == 1
    assert leader.ledger.get(7) is None and 7 not in leader._group
    _exchange(p, 2)
    assert (
        follower.ledger.get(7) is None and follower.stats["cancelled_leader_released_nothing"] == 1
    )
    assert not leader._group and leader.stats["late_follower_report"] >= 1


def test_follower_parked_release_decision_ends_with_a_planned_cancel():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    leader, follower = p.ctx
    caches = _plan(p, 7)
    leader.ctx_release(7)
    follower.pp_apply(leader.pp_decision())
    assert follower._pp_release_in == {7: (0, N_BLOCKS)}
    p.gen[0].gen_free(7, caches[0])
    p.lb.pump()
    follower.ctx_step()
    assert follower.ledger.get(7) is None and not follower._pp_release_in
    follower.ctx_release(7)
    assert not follower._pp_release_in and len(follower.ledger) == 0


def test_late_dropped_reports_with_group_drop_leave_no_group_view():
    """A follower that drops without a destination makes the first rank drop with the group.

    Reports that reach the first rank after its record ended (here a repeated ``dropped``) re-create nothing.
    """
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs={"group_drop": True})
    leader, follower = p.ctx
    fkv = p.kv[1]
    fkv.reserve, fkv.room, fkv.host = None, False, None
    for rid in (7, 8, 9):
        caches = F.start_handoff(p, rid)
        p.gen[0].gen_free(rid, caches[0])
        p.lb.pump()
        for c in p.ctx:
            c.ctx_step()
        _exchange(p)
        leader.ctx_step()
        p.gen[0].gen_step()
        assert follower.stats["dropped_no_dest"] == rid - 6
        assert leader.ledger.get(rid) is None
        leader.pp_accept_report(1, {"released": {}, "terminal": {rid: "dropped"}})
    assert leader.stats["dropped_group_dropped"] == 3 and leader.stats["returns_landed"] == 0
    assert leader.stats["late_follower_report"] == 3
    assert not leader._group and not follower._pp_release_in
    # A rid the first rank never tracked is told apart.
    leader.pp_accept_report(1, {"released": {12345: -1}, "terminal": {}})
    assert leader.stats["unknown_follower_report"] == 1 and not leader._group


def test_report_for_a_live_first_rank_record_still_builds_its_view():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    leader = p.ctx[0]
    F.start_handoff(p, 7)
    assert leader._group[7] == {0: 0, 1: 0}
    assert leader._followers_settled(7) is False
    assert leader.stats["late_follower_report"] == 0


def test_single_rank_keeps_no_pipeline_side_tables():
    p = F.make_pair()
    ctx = p.ctx[0]
    for rid in range(1, 6):
        caches = F.start_handoff(p, rid)
        p.gen[0].gen_free(rid, caches[0])
        p.lb.pump()
        ctx.ctx_step()
        p.gen[0].gen_step()
    assert ctx.stats["returns_landed"] == 5
    assert not ctx._group and not ctx._recent_finalized and not ctx._pp_release_in


def test_recently_finalized_rids_are_capped(monkeypatch):
    monkeypatch.setattr(F.round_trip_module("ctx_release"), "_MAX_RECENT_FINALIZED", 4)
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True)
    for rid in range(1, 11):
        _not_sent(p, rid)
    assert list(p.ctx[0]._recent_finalized) == [7, 8, 9, 10]


# ---- the touch covers what the first rank still holds --------------------------------------------------


def _orphan_tail(handle, first_orphan):
    """Make ``handle.land`` find every ordinal at or past ``first_orphan`` detached from the tree."""
    plain = handle.land

    def land(dest, copy_stream, lbv, reserve):
        lost = [o for o in dest.ordinals if o >= first_orphan and o in handle.away_set]
        handle.away_set.difference_update(lost)
        res = plain(dest, copy_stream, lbv, reserve)
        res["skipped_not_away"] -= len(lost)
        res["skipped_orphan"] = len(lost)
        return res

    handle.land = land


@pytest.mark.parametrize("first_orphan", [None, 4])
def test_touch_outcome_stops_at_the_first_rank_attached_end(first_orphan):
    p = F.make_pair(
        n_ctx=2,
        n_gen=1,
        pp=True,
        config_kwargs={"keep_away_tail": ("touch",)},
    )
    leader, follower = p.ctx
    lines = []
    leader._debug = lines.append
    caches = F.start_handoff(p, 7)
    if first_orphan is not None:
        _orphan_tail(p.kv[0].handles[leader.ledger.get(7).tag], first_orphan)
    ftag = follower.ledger.get(7).tag
    p.gen[0].gen_free(7, caches[0])
    p.lb.pump()
    for c in p.ctx:
        c.ctx_step()
    leader.pp_accept_report(1, follower.pp_report())
    leader.ctx_step()
    assert leader.ledger.get(7) is None and leader.stats["returns_landed"] == 1
    decision = leader.pp_decision()
    end = N_BLOCKS if first_orphan is None else first_orphan
    assert decision["touch"] == [(7, 0, end)]
    follower.pp_apply(decision)
    assert p.kv[1].handles[ftag].calls[-1] == f"touch(0,{end})"
    orphan_lines = [_fields(ln) for ln in lines if ln.startswith("[kv-round-trip-land-orphan]")]
    if first_orphan is None:
        assert leader.stats["touch_trimmed"] == 0 and not orphan_lines
    else:
        assert leader.stats["land_skipped_orphan"] == N_BLOCKS - first_orphan
        assert leader.stats["touch_trimmed"] == 1
        assert leader.stats["touch_trimmed_blocks"] == N_BLOCKS - first_orphan
        assert len(orphan_lines) == 1 and orphan_lines[0]["attached_end"] == str(first_orphan)
        assert orphan_lines[0]["skipped_orphan"] == str(N_BLOCKS - first_orphan)
