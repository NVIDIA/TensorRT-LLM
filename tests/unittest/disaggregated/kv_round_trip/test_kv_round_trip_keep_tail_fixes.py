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
"""``KvRoundTripConfig.keep_away_tail`` edge paths against CPU fakes.

Covers a parked handle without ``touch()`` (counted as an error, the plan released), the ``idle_drop`` plan start on
a partly released chain, and the follower's parked handles (no park once the outcome came, age-out after the
away TTL).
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

N_BLOCKS = F.HANDOFF_BLOCKS
N_PROMPT = F.HANDOFF_PROMPT
PARTS = ("idle_drop", "touch")
ALL = {"keep_away_tail": PARTS}


def _plan_unreleased(p, rid):
    table = np.arange(N_BLOCKS, dtype=np.int64) + 100
    for c in p.ctx:
        c.ctx_plan(rid, F.kv_cache(N_BLOCKS), N_PROMPT, gen_instance="gen")
        c.ctx_snapshot(rid, {g: F.gen_peer(g, table) for g in range(len(p.gen))})
    for g in p.gen:
        g.gen_track(rid, [F.ctx_peer(r) for r in range(len(p.ctx))], N_PROMPT, table)
        g.gen_mark_verified(rid, True)


# ---- a handle without touch() ----


def test_touch_without_the_method_is_counted_as_an_error_and_releases_the_plan():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    follower = p.ctx[1]
    lines = []
    follower._log = lines.append
    released = []
    old_style = SimpleNamespace(state=0, release=lambda: released.append(1))  # no touch()
    follower._touch_parked[3] = (old_style, p.clock())
    follower.pp_apply({"release": [], "touch": [(3, 0, N_BLOCKS)]})
    assert follower.stats["touch_errors"] == 1 and released == [1]
    assert 3 not in follower._touch_parked
    assert lines and "AttributeError" in lines[0]


# ---- idle_drop plan start ----


class _Tracker:
    def __init__(self, anchor):
        self._anchor = anchor
        self.reattached = []

    def anchor(self, key):
        return self._anchor

    def reattach(self, key, handle):
        self.reattached.append((key, handle))
        return "absorbed"


def test_idle_drop_plans_from_the_deeper_of_the_anchor_and_the_first_released_ordinal():
    tracker = _Tracker(anchor=2)
    fake_rt = SimpleNamespace(kv=SimpleNamespace(idle_drop_tracker=lambda: tracker))
    rec = SimpleNamespace(
        idle_drop_key="child-1", idle_drop_from_block=5, b0=4, handle=F.FakeHandle(F.FakeKv(), 6, 1)
    )
    # Blocks [2, 4) never left: their references in the tracked handle are still alive.
    runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec)
    assert tracker.reattached[-1] == ("child-1", ("demote", 4))
    # A release below the anchor (shared prefix away too): the chain's own blocks start at the anchor.
    rec.b0 = 0
    runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec)
    assert tracker.reattached[-1] == ("child-1", ("demote", 2))
    # No anchor any more: this commit's plan start, still not below b0.
    tracker._anchor, rec.b0 = None, 3
    runtime.KvRoundTripRuntime._idle_drop_reattach(fake_rt, rec)
    assert tracker.reattached[-1] == ("child-1", ("demote", 5))


# ---- parked handles ----


def test_no_park_once_the_first_rank_outcome_already_came():
    for b0 in (0, -1):  # a touch, or a forget
        p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
        follower = p.ctx[1]
        _plan_unreleased(p, 5)
        rec = follower.ledger.get(5)
        handle = p.kv[1].handles[rec.tag]
        follower.pp_apply({"release": [], "touch": [(5, b0, N_BLOCKS)]})
        assert follower.stats["touch_live"] == 1
        follower._finish_cancelled(rec, "ready_before_release")
        assert 5 not in follower._touch_parked and handle.state == 4
        assert follower.stats["touch_park_answered"] == 1 and follower.stats["touch_parked"] == 0
        assert 5 not in follower._touch_answered


def test_parked_handles_age_out_after_the_away_ttl():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs={**ALL, "away_ttl_s": 60})
    follower = p.ctx[1]
    _plan_unreleased(p, 5)
    rec = follower.ledger.get(5)
    handle = p.kv[1].handles[rec.tag]
    follower._finish_cancelled(rec, "ready_before_release")
    assert 5 in follower._touch_parked and handle.state == 0
    p.clock.t += 59
    follower.ctx_step()
    assert 5 in follower._touch_parked and follower.stats["touch_park_expired"] == 0
    p.clock.t += 2
    follower.ctx_step()
    assert 5 not in follower._touch_parked and handle.state == 4
    assert follower.stats["touch_park_expired"] == 1 and not follower._touch_parked
    # A late outcome finds nothing parked.
    follower.pp_apply({"release": [], "touch": [(5, 0, N_BLOCKS)]})
    assert follower.stats["touch_missing"] == 1 and follower.stats["touch_applied"] == 0


def test_reset_clears_the_answered_rids():
    p = F.make_pair(n_ctx=2, n_gen=1, pp=True, config_kwargs=ALL)
    follower = p.ctx[1]
    follower.pp_apply({"release": [], "touch": [(9, 0, N_BLOCKS)]})
    assert 9 in follower._touch_answered
    follower.reset()
    assert not follower._touch_answered
