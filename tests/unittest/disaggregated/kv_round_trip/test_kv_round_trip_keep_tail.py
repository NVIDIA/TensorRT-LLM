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
"""``KvRoundTripConfig.keep_away_tail`` against CPU fakes.

Covers the idle child-chain demotion re-attached after a land (``idle_drop``), the followers' touch of a chain at
the first rank's land (``touch``).
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import round_trip_fakes as F  # noqa: E402

pytestmark = pytest.mark.cpu_only

CtxState = F.records.CtxState
runtime = F.round_trip_module("runtime")

N_PROMPT = 32 * 6 - 5
N_BLOCKS = 6
ALL = {"keep_away_tail": ("idle_drop", "touch")}


def _plan(p, rid=7, release=True, **plan_kw):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen", **plan_kw)
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    caches = []
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], N_PROMPT, table)
        g.gen_mark_verified(rid, True)
        caches.append(F.kv_cache(N_BLOCKS))
    if release:
        for c in p.ctx:
            c.ctx_release(rid)
    return caches


def _tag(core, rid=7):
    return core.ledger.get(rid).tag


# ---- knob ----


def test_parts_default_on_and_are_checked():
    c = F.config.KvRoundTripConfig()
    assert (
        c.keep_away_tail == ("idle_drop", "touch") and c.idle_drop_reattach_on and c.group_touch_on
    )
    c = F.cfg()
    assert c.keep_away_tail == () and not (c.idle_drop_reattach_on or c.group_touch_on)
    c = F.cfg(keep_away_tail=("touch",))
    assert c.group_touch_on and not c.idle_drop_reattach_on
    for bad in (("diag",), ("idle_drop", "bogus")):
        with pytest.raises(ValueError):
            F.cfg(keep_away_tail=bad)


# ---- idle_drop: re-attach after the land ----


def test_idle_drop_reattach_runs_once_per_land_of_a_tracked_chain():
    p = F.make_pair(config_kwargs=ALL)
    ctx = p.ctx[0]
    seen = []
    ctx._idle_drop_reattach = lambda rec: seen.append((rec.rid, rec.idle_drop_key)) or "absorbed"
    (cache,) = _plan(p, idle_drop_from_block=3, idle_drop_key="child-1")
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.stats["returns_landed"] == 1
    assert seen == [(7, "child-1")]
    assert ctx.stats["idle_drop_reattached"] == 1 and ctx.stats["idle_drop_reattach_absorbed"] == 1
    # A chain the tracker does not follow (no plan start) is not handed over.
    (cache,) = _plan(p, rid=8)
    p.gen[0].gen_free(8, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert seen == [(7, "child-1")] and ctx.stats["returns_landed"] == 2


def test_idle_drop_reattach_counts_outcomes_that_demote_nothing():
    p = F.make_pair(config_kwargs=ALL)
    ctx = p.ctx[0]
    ctx._idle_drop_reattach = lambda rec: "untracked"
    (cache,) = _plan(p, idle_drop_from_block=0, idle_drop_key="child-1")
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    ctx.ctx_step()
    assert ctx.stats["idle_drop_reattach_untracked"] == 1 and ctx.stats["idle_drop_reattached"] == 0


class _Tracker:
    def __init__(self, anchor):
        self._anchor = anchor
        self.reattached = []

    def anchor(self, key):
        return self._anchor

    def reattach(self, key, handle):
        self.reattached.append((key, handle))
        return "absorbed"


def test_runtime_plans_the_landed_chain_from_the_anchor():
    tracker = _Tracker(anchor=2)
    fake_rt = SimpleNamespace(kv=SimpleNamespace(idle_drop_tracker=lambda: tracker))
    kv = F.FakeKv()
    rec = SimpleNamespace(
        idle_drop_key="child-1", idle_drop_from_block=5, b0=1, handle=F.FakeHandle(kv, 6, 1)
    )
    assert runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec) == "absorbed"
    # The release also covered the blocks of earlier turns: plan from the anchor, not this commit's start.
    assert tracker.reattached == [("child-1", ("demote", 2))]
    tracker._anchor = None
    runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec)
    assert tracker.reattached[-1] == ("child-1", ("demote", 5))
    assert (
        runtime.KvRoundTripRuntime._idle_drop_reattach(
            SimpleNamespace(kv=SimpleNamespace(idle_drop_tracker=lambda: None)), rec
        )
        == "off"
    )
    rec.handle.plan_chain_demote = lambda b: None
    assert runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec) == "none"


# ---- touch: followers age the chain from the first rank's land ----


def _pp2_ready_before_follower_release(config_kwargs):
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=config_kwargs)
    (cache,) = _plan(p)
    leader, follower = p.ctx
    tag = _tag(follower)
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    follower.ctx_step()  # the READY came first here: this stage keeps its copy
    leader.ctx_step()  # the leader's copy is complete, but it waits for the follower
    assert leader.ledger.get(7) is not None
    follower.pp_apply(leader.pp_decision())
    leader.pp_accept_report(1, follower.pp_report())
    leader.ctx_step()
    assert leader.ledger.get(7) is None and leader.stats["returns_landed"] == 1
    return p, leader, follower, p.kv[1].handles[tag]


def test_follower_that_kept_its_copy_touches_it_at_the_first_rank_land():
    p, leader, follower, handle = _pp2_ready_before_follower_release(ALL)
    assert follower.stats["cancelled_ready_before_release"] == 1
    assert follower.stats["touch_parked"] == 1 and handle.state == 0  # kept planned, not released
    decision = leader.pp_decision()
    assert decision["touch"] == [(7, 0, N_BLOCKS)]
    follower.pp_apply(decision)
    assert handle.calls[-1] == f"touch(0,{N_BLOCKS})"
    assert handle.state == 4  # released once touched
    s = follower.stats
    assert (
        s["touch_applied"] == 1
        and s["touch_fa_pages"] == N_BLOCKS
        and s["touch_window_pages"] == N_BLOCKS
    )
    assert len(follower._touch_parked) == 0


def test_without_touch_the_follower_releases_its_plan_at_once_and_no_touch_is_sent():
    p, leader, follower, handle = _pp2_ready_before_follower_release({})
    assert handle.state == 4 and not any(c.startswith("touch") for c in handle.calls)
    assert "touch" not in leader.pp_decision()


def test_follower_that_landed_first_is_touched_again_from_the_first_rank_ordinal():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    p.kv[0].kept_below = 2  # the first rank releases from ordinal 2
    (cache,) = _plan(p)
    leader, follower = p.ctx
    follower.pp_apply(leader.pp_decision())
    tag = _tag(follower)
    leader.pp_accept_report(1, follower.pp_report())
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    follower.ctx_step()
    assert follower.stats["returns_landed"] == 1 and follower.stats["touch_parked"] == 1
    leader.ctx_step()
    leader.pp_accept_report(1, follower.pp_report())
    leader.ctx_step()
    assert leader.stats["returns_landed"] == 1 and leader.stats["land_bound_unsettled"] == 0
    decision = leader.pp_decision()
    assert decision["touch"] == [(7, 2, N_BLOCKS)]
    follower.pp_apply(decision)
    assert p.kv[1].handles[tag].calls[-1] == f"touch(2,{N_BLOCKS})"
    assert follower.stats["touch_applied"] == 1 and follower.stats["touch_fa_pages"] == N_BLOCKS - 2


def test_first_rank_that_kept_its_copy_tells_the_followers_to_forget():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    # The READY reaches both stages before either released.
    (cache,) = _plan(p, rid=9, release=False)
    leader, follower = p.ctx
    tag = _tag(follower, 9)
    p.gen[0].gen_free(9, cache, "finished")
    p.lb.pump()
    for c in p.ctx:
        c.ctx_step()
    assert leader.stats["cancelled_ready_before_release"] == 1
    assert follower.stats["touch_parked"] == 1 and p.kv[1].handles[tag].state == 0
    decision = leader.pp_decision()
    assert decision["touch"] == [(9, -1, 0)]
    follower.pp_apply(decision)
    assert p.kv[1].handles[tag].state == 4 and follower.stats["touch_forgot"] == 1
    assert 9 not in follower._touch_parked


def test_first_rank_release_of_nothing_drops_a_parked_follower_handle():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    _plan(p, rid=5, release=False)
    follower = p.ctx[1]
    rec = follower.ledger.get(5)
    handle = p.kv[1].handles[rec.tag]
    follower._finish_cancelled(rec, "ready_before_release")
    assert handle.state == 0
    follower.pp_apply({"release": [(5, -1, N_BLOCKS)]})
    assert handle.state == 4 and follower.stats["touch_forgot"] == 1


def test_bound_land_counts_unsettled_and_the_follower_lands_on_its_own():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs={**ALL, "hold_iters": 1})
    (cache,) = _plan(p)
    leader, follower = p.ctx
    follower.pp_apply(leader.pp_decision())  # the follower released, and never reports
    p.gen[0].gen_free(7, cache, "finished")
    p.lb.pump()
    for _ in range(3):
        leader.ctx_step()
    assert leader.stats["returns_landed"] == 1 and leader.stats["land_bound_unsettled"] == 1
    decision = leader.pp_decision()
    follower.pp_apply({"release": [], "touch": decision["touch"]})
    assert follower.stats["touch_live"] == 1


def test_parked_handles_are_capped_and_given_up_at_reset(monkeypatch):
    monkeypatch.setattr(F.round_trip_module("ctx_group"), "_MAX_TOUCH_PARKED", 2)
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    follower = p.ctx[1]
    handles = []
    for rid in (1, 2, 3):
        _plan(p, rid=rid, release=False)
        rec = follower.ledger.get(rid)
        handles.append(p.kv[1].handles[rec.tag])
        follower._finish_cancelled(rec, "ready_before_release")
    assert follower.stats["touch_park_capped"] == 1 and handles[0].state == 4
    assert list(follower._touch_parked) == [2, 3]
    follower.reset()
    assert not follower._touch_parked and all(h.state == 4 for h in handles)
