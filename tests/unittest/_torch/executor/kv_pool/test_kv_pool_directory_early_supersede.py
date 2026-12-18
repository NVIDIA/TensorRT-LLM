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
"""The old end's early retire and the anchor half on its own (kv_pool/directory.py `early_supersede`, `keep_anchor`;
The old ends' windows held until their successor landed whole -- 192 GiB in one run -- plus
the superseded tenants -- 23 GiB, 8 hits for 58,853 kept).

early_supersede: once a turn's end is readable whole where it is -- its window landed on the host, each row landed or
held by a gen rank whose gen_end named the pages, every block signed -- the end it continued is superseded at once
(the retire I13 does at the landing, sooner; no eviction order changes). The turn lost before it landed whole leaves
neither end: counted superseded_early_lost(_blocks), the switch's cost. Over early_demote when both are on. Off: the
end stays until its successor landed whole, as before, and the stats line has no early_supersede entry.

keep_anchor: keep_superseded's anchor half (a first prompt's end never superseded, an LRU end of its own) on its own.
None: as keep_superseded (as before). keep_anchor on with keep_superseded off: anchors stay, superseded ends go at
once (no tenants)."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only


def a_and_b(p: Pool, sign: bool = True, win: bool = True):
    """r1's end A at 8, landed whole; r2 continues it to B at 16 (inclusive: its new blocks are its rank's), its
    decode ended (pages named), nothing of [8, 16) landed. `sign` / `win`: r2's writer sig and window are in (as
    test_kv_pool_directory_early.py)."""
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    p.lookup("r2", c2)
    b, _ = p.bind("r2", 8)
    if b.get("grant"):
        p.load_done("r2", b["grant"])
    if sign:
        p.sign("r2", c2, 8, 8)
    if win:
        p.win("r2", b["write"])
    p.handoff("r2", c2, 8, max_new=None, signed_from=8)
    p.gen_end("r2", 0, generation=7, pages={"1": [-1] * 8 + list(range(100, 108))})
    return c1, c2, b


def test_off_by_default_the_end_stays_until_its_successor_landed_whole():
    p = Pool()
    assert p.d.early_supersede is False and p.d.keep_anchor is None
    c1, c2, _ = a_and_b(p)
    assert p.unit(c1, 8) is not None and p.unit(c2, 16).pending
    assert not p.d.counts.get("superseded") and not p.d.counts.get("superseded_early")
    assert "early_supersede" not in p.d.stats()
    p.land_all("r2")
    assert (
        p.unit(c1, 8) is None
        and p.d.counts["superseded"] == 1
        and not p.d.counts.get("superseded_early")
    )


def test_on_an_end_readable_whole_supersedes_the_one_it_continued_at_once():
    p = Pool(early_supersede=True)
    c1, c2, _ = a_and_b(p)
    b = p.unit(c2, 16)
    assert p.unit(c1, 8) is None and b.pending and b.early == 8 and b.source is None
    assert p.d.counts["superseded"] == 1 and p.d.counts["superseded_early"] == 1
    assert not p.d.counts.get(
        "early_demoted"
    )  # (no demotion: the eviction order is the LRU's as before)
    assert p.d.stats()["early_supersede"] == {
        "mode": "readable",
        "superseded": 1,
        "lost": 0,
        "lost_blocks": 0,
        "fork": 0,
        "fork_blocks": 0,
    }
    assert p.d.stats()["dup_old_end_win_bytes"] == {
        "bytes": 0,
        "ends": 0,
    }  # (no old end's window held)
    p.land_all("r2")  # (its landing completes it: nothing more to supersede)
    assert b.pending == 0 and b.early is None and p.d.counts["superseded"] == 1
    assert p.lookup("r3", chain("s", 24, c2))["resume"] == 16
    p.d.check_invariants()


def test_on_a_late_sig_and_a_late_window_trigger_it():
    p = Pool(early_supersede=True)
    c1, c2, _ = a_and_b(p, sign=False)
    assert p.unit(c1, 8) is not None  # (a block unsigned: not readable whole)
    p.sign("r2", c2, 8, 8)
    assert p.unit(c1, 8) is None and p.d.counts["superseded_early"] == 1
    p = Pool(early_supersede=True)
    c1, c2, b = a_and_b(p, win=False)
    assert p.unit(c1, 8) is not None  # (its window not on the host yet)
    p.win("r2", b["write"])
    assert p.unit(c1, 8) is None and p.d.counts["superseded_early"] == 1


def test_on_the_successor_lost_before_it_landed_whole_leaves_neither_end_and_is_counted():
    """r2 lost before [8, 16) landed: B goes, A went at B's readable-whole moment -- r3 resumes nowhere; the cost is
    counted (superseded_early_lost 1, 8 blocks: A's end), as a lost resume point, not as bad data."""
    p = Pool(early_supersede=True)
    c1, c2, _ = a_and_b(p)
    p.lost("r2", peer="gen0")
    assert p.unit(c1, 8) is None and p.unit(c2, 16) is None
    c = p.d.counts
    assert c["superseded_early_lost"] == 1 and c["superseded_early_lost_blocks"] == 8
    assert p.d.stats()["early_supersede"] == {
        "mode": "readable",
        "superseded": 1,
        "lost": 1,
        "lost_blocks": 8,
        "fork": 0,
        "fork_blocks": 0,
    }
    assert p.lookup("r3", chain("s", 16, c1))["resume"] == 0
    p.d.check_invariants()


def test_on_with_early_demote_too_the_supersede_wins():
    p = Pool(early_supersede=True, early_demote=True)
    c1, c2, _ = a_and_b(p)
    assert (
        p.unit(c1, 8) is None
        and p.d.counts["superseded_early"] == 1
        and not p.d.counts.get("early_demoted")
    )


def test_on_what_it_shared_with_the_end_it_superseded_moves_no_sooner_than_before():
    """r3 resumes at B before B landed whole: [0, 8) -- shared with A, superseded early -- stays on the host at r3's
    bind (`_moves`: no row below the end superseded early moves until B landed whole), as with early_demote."""
    p = Pool(early_supersede=True)
    c1, c2, _ = a_and_b(p)
    c3 = chain("s", 24, c2)
    p.lookup("r3", c3)
    b3, _ = p.bind("r3", 16, max_new=1)
    assert b3["status"] == "ok" and b3["gen_reads"], b3
    assert sum(r[1] for r in b3["reads"] if r[4]) == 0


def three_turns(p: Pool):
    """r0's first prompt end at 4 (an anchor), r1's at 8 continuing it, r2's at 12 continuing r1's, each landed
    whole."""
    c0 = chain("a", 4)
    p.turn("r0", c0)
    c1 = chain("a", 8, c0)
    p.turn("r1", c1)
    c2 = chain("a", 12, c1)
    p.turn("r2", c2)
    return c0, c1, c2


@pytest.mark.parametrize("keep", [False, True])
def test_keep_anchor_none_follows_keep_superseded(keep):
    p = Pool(keep_superseded=keep)
    c0, c1, _ = three_turns(p)
    u0 = p.unit(c0, 4)
    assert (u0 is not None and u0.anchor == 2) == keep
    assert p.d.counts.get("anchor_kept", 0) == (1 if keep else 0)
    assert p.d.counts.get("superseded_kept", 0) == (1 if keep else 0)


def test_keep_anchor_without_keep_superseded_keeps_anchors_and_no_tenants():
    """keep_anchor on, keep_superseded off: r0's end (an anchor) stays an LRU end, stranded under r1's, and a fork
    inside the sibling's prompt resumes from it; r1's end, superseded by r2's, goes at once -- no tenant."""
    p = Pool(keep_superseded=False, keep_anchor=True)
    c0, c1, _ = three_turns(p)
    u0 = p.unit(c0, 4)
    assert u0 is not None and u0.anchor == 2 and u0.superseded is None and u0.uid not in p.d._sup_of
    assert p.unit(c1, 8) is None and not p.d._sup_of and not p.d.counts.get("superseded_kept")
    assert p.d.counts["anchor_kept"] == 1 and p.d.counts["superseded"] == 1
    assert (
        p.d._stranded(u0) and p.d._evictable(u0) and u0.order == u0.last_use
    )  # (an LRU end at its own age)
    assert (
        p.lookup("q1", chain("sib1", 8, c0))["resume"] == 4 and p.d.counts["anchor_kept_hits"] == 1
    )
    p.d.check_invariants()


def test_keep_superseded_without_keep_anchor_keeps_tenants_and_no_anchor():
    """keep_superseded on, keep_anchor off: r0's end is superseded like any other -- a tenant (it landed whole), not
    an LRU end -- and r1's too."""
    p = Pool(keep_superseded=True, keep_anchor=False)
    c0, c1, _ = three_turns(p)
    u0, u1 = p.unit(c0, 4), p.unit(c1, 8)
    assert not p.d.counts.get("anchor_kept") and p.d.counts["superseded"] == 2
    for u in (u0, u1):
        assert u is not None and u.superseded is not None and u.uid in p.d._sup_of
    p.d.check_invariants()


def test_early_supersede_with_keep_anchor_keeps_the_first_prompts_end():
    """Both on: r2 continues r1's first prompt end A (an anchor) to B; at B's readable-whole moment A is kept as an
    LRU end (anchor_kept), not superseded -- nothing to lose if B goes."""
    p = Pool(early_supersede=True, keep_anchor=True)
    c1, c2, _ = a_and_b(p)
    a = p.unit(c1, 8)
    assert (
        a is not None
        and a.anchor == 2
        and p.d.counts["anchor_kept"] == 1
        and not p.d.counts.get("superseded")
    )
    p.lost("r2", peer="gen0")
    assert p.unit(c1, 8) is a and a.live and not p.d.counts.get("superseded_early_lost")
    assert p.lookup("r3", chain("s", 16, c1))["resume"] == 8
