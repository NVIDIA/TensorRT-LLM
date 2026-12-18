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
"""Inner ends' windows evicted alone (kv_pool/directory.py `evict_inner`): an inner end -- ends hang from
it, no live end continues it -- is the LRU's by its own use (`hit`), never refreshed by a lookup passing through it to
an end below; its eviction takes its window, its rows stay with the ends below. Off (the default): as before -- a
lookup of the end below keeps it young, a branch point is never a victim."""

__extra_import_path__ = ["."]

from collections import deque

import pytest
from directory_fakes import Pool, chain

from tensorrt_llm._torch.pyexecutor.kv_pool import directory as kd

pytestmark = pytest.mark.cpu_only


def window_landing(p: Pool):
    """r1's end A at 8; r2 continues the chain without resuming at A (bound at 0): K at 16 below A, A stranded."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    p.turn("r2", c2, hit=0)
    return c1, c2, p.unit(c1, 8), p.unit(c2, 16)


def branch(p: Pool):
    """A at 8, then two turns bound at 0 over two chains through it: F and K hang from A, a branch point."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    cf, c2 = chain("f", 16, c1), chain("s", 16, c1)
    p.turn("f1", cf, hit=0)
    p.turn("r2", c2, hit=0)
    a = p.unit(c1, 8)
    assert a is not None and len(a.kids) == 2
    return c1, c2, a, p.unit(c2, 16), p.unit(cf, 16)


def used_through(p: Pool, c: bytes, times: int = 3) -> None:
    """Lookups of chain `c` over the next seconds: each touches every end on its path."""
    for i in range(times):
        p.t += 10.0
        p.lookup(f"look{p.t}", c)


@pytest.mark.parametrize("mode", ["", "age", "value"])
def test_a_lookup_through_an_inner_end_keeps_it_young_only_with_the_switch_off(mode):
    """The defect, and the fix: K's chain looked up again and again touches A too. Off, A is as young as K and the
    tail goes first (K); on, A's age is its own use -- older than K's -- and A's window goes, K stays whole."""
    p = Pool(evict_inner=mode)
    c1, c2, a, k = window_landing(p)
    hit_a = a.hit
    used_through(p, c2)
    assert (
        a.hit == hit_a and a.last_use > hit_a
    )  # (a lookup passing through: last use, never its own use)
    arena = a.win.host.arena
    top = p.d._heap_top(arena)
    if not mode:
        assert top is k
        return
    assert top is a and p.d._inner(a)
    assert p.d._evict_one(arena)
    assert p.unit(c1, 8) is None and k.live and k.parent is None
    assert all(p.d.segs.get(x.key) is x for x in k.path)  # (its rows: K's, whole)
    assert p.d.counts.get("evicted_inner") == 1 and not p.d.counts.get("evicted_inner_branch")
    assert (
        p.lookup("next", chain("s", 24, c2))["resume"] == 16
    )  # (K's next turn resumes at K as before)
    assert (
        p.lookup("fork", chain("f", 16, c1))["resume"] == 0
    )  # (a fork at A's end: nothing above it, from 0)


@pytest.mark.parametrize("mode", ["", "age"])
def test_a_branch_point_is_a_victim_only_with_the_switch_on(mode):
    p = Pool(evict_inner=mode)
    c1, c2, a, k, f = branch(p)
    cf = chain("f", 16, c1)
    for _ in range(3):  # (both branches used since: A is touched by every lookup, used by none)
        used_through(p, c2, 1)
        used_through(p, cf, 1)
    arena = a.win.host.arena
    assert p.d._evictable(a) == bool(mode)
    if mode:
        assert p.d._heap_top(arena) is a and p.d._evict_one(arena)
        assert p.d.counts.get("evicted_inner_branch") == 1 and k.live and f.live
        assert k.parent is None and f.parent is None


def test_a_bind_resuming_at_an_inner_end_is_its_own_use():
    p = Pool(evict_inner="age")
    c1, c2, a, k = window_landing(p)
    p.t += 50.0
    cf = chain("f", 16, c1)
    p.prefill("f1", cf, hit=8)  # (a fork resumes at A)
    assert a.hit == p.t


def test_an_end_a_live_end_continues_a_landing_one_and_a_kept_tenant_are_no_inner_ends():
    p = Pool(evict_inner="age")
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    a = p.prefill("r2", c2, hit=8)
    p.handoff("r2", c2, 8)
    x, b = p.unit(c1, 8), p.unit(c2, 16)
    assert (
        x.succ == 1 and x.kids == {b.uid} and not p.d._inner(x)
    )  # (I13's predecessor: not this switch's)
    assert b.pending and not p.d._inner(b)
    assert a["status"] == "ok"


def test_the_resume_below_an_inner_end_is_the_nearest_live_end_above_or_its_own_point_in_a_kids_tail():
    p = Pool(evict_inner="value")
    c0 = chain("s", 4)
    p.turn("r0", c0)
    c1 = chain("s", 8, c0)
    p.turn("r1", c1, hit=0)
    c2 = chain("s", 16, c1)
    p.turn("r2", c2, hit=0)
    z, a, k = p.unit(c0, 4), p.unit(c1, 8), p.unit(c2, 16)
    assert a.parent is z and k.parent is a
    assert p.d._resume_below(a) == 4  # (Z above it: a resume at 8 recomputes [4, 8))
    k.win.tail = 8  # (K's own tail reaches A's end: K's window holds the point 8)
    assert p.d._resume_below(a) == 8 and p.d._inner_density(a, False) == 0.0
    k.win.tail = 2
    assert p.d._resume_below(a) == 4
    p.d._void(z, "evicted")
    assert p.d._resume_below(a) == 0


def test_value_orders_an_inner_end_older_by_its_worth_against_the_evicted_leaves():
    p = Pool(evict_inner="value", tokens_per_block=32)
    c1, c2, a, k = window_landing(p)
    key = a.win.host.arena.key
    assert p.d._inner_shift(a) == 0.0  # (nothing measured yet: its own use, as `age`)
    d = p.d._inner_density(a, False)
    assert d > 0
    p.d._evict_age_by[key] = deque([100.0, 200.0, 300.0])
    p.d._leaf_density[key] = deque([4 * d])
    p.t += 2.0  # (past INNER_REF_S: A and d_ref measured anew)
    assert p.d._inner_shift(a) == pytest.approx(200.0 * (1 - 0.25))
    p.d._leaf_density[key] = deque([d / 2])  # (worth more than the leaves evicted: its own use)
    p.t += 2.0
    assert p.d._inner_shift(a) == 0.0


def test_the_switch_is_off_by_default_and_checked():
    assert kd.DEFAULTS["evict_inner"] == "" and kd.EVICT_INNER == (
        "",
        "age",
        "value",
        "latest_only",
    )
    with pytest.raises(ValueError):
        Pool(evict_inner="lfu")


@pytest.mark.parametrize("mode", ["", "latest_only"])
def test_latest_only_takes_a_predecessor_first_even_before_an_older_newest_end(mode):
    """The user's rule: only the newest ends are normal. L, an older leaf of another conversation, is normal; A, the
    end r2 continues (I13's predecessor, its successor B still landing), is discardable: the eviction takes A first,
    B still completes. Off: A is no victim while B lands, L (the oldest leaf) goes."""
    p = Pool(evict_inner=mode)
    cl = chain("l", 8)
    p.turn("l1", cl)
    leaf = p.unit(cl, 8)
    p.t += 10.0
    c1 = chain("s", 8)
    p.turn("r1", c1)
    p.t += 10.0
    c2 = chain("s", 16, c1)
    p.prefill("r2", c2, hit=8)
    p.handoff("r2", c2, 8)
    a, b = p.unit(c1, 8), p.unit(c2, 16)
    assert a.succ == 1 and a.kids == {b.uid} and b.pending
    arena = a.win.host.arena
    top = p.d._heap_top(arena)
    if not mode:
        assert top is leaf and not p.d._evictable(a)
        return
    assert p.d._inner(a) and top is a and p.d._evict_one(arena)
    assert p.unit(c1, 8) is None and leaf.live and p.d.counts.get("evicted_inner_pred") == 1
    p.land_all("r2")
    assert p.unit(c2, 16) is not None and p.unit(c2, 16).pending == 0


def test_latest_only_orders_the_discardable_ones_by_their_own_use():
    p = Pool(evict_inner="latest_only")
    c1, c2, a, k = window_landing(p)
    p.t += 10.0
    d1 = chain("d", 8)
    p.turn("q1", d1)
    d2 = chain("d", 16, d1)
    p.turn("q2", d2, hit=0)
    a2 = p.unit(d1, 8)
    used_through(p, c2)
    used_through(p, d2)
    assert p.d._inner(a) and p.d._inner(a2) and a.hit < a2.hit
    assert p.d._heap_top(a.win.host.arena) is a
