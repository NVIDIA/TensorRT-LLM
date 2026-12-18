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
"""Early demotion (kv_pool/directory.py, `early_demote`; gap audit #4): once a turn's end is readable whole where it
is -- its window landed, each row landed or held by a gen rank whose gen_end named the pages, every block signed --
the end it continued is demoted: kept, window and rows, but the LRU's at its own age less demote_predecessor_s
(first in line under pressure, ahead of normal ends of its age), however many ends hang from it -- so no
predecessor window is pinned through the pulls (about 55-70 GiB at 11 machines) or a lazy hold. The turn's landing
supersedes it (I13); the turn's loss before that restores it (early_restored): its next turn resumes there. I53
ablated: it goes at once, and a loss leaves neither end (superseded_early_lost). Triggered by the window's landing,
a late sig, the gen_end's pages. Until the turn's end landed whole, what it shares with the end it continued stays
where it is at a next turn's bind (no more moves than before). The stats line: early_demote, the audit's
demoted_pred_*."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES


def a_and_b(p: Pool, sign: bool = True, win: bool = True):
    """r1's end A at 8, landed whole; r2 continues it to B at 16 (inclusive: its new blocks are its rank's), its
    decode ended (pages named), nothing of [8, 16) landed. `sign` / `win`: r2's writer sig and window are in."""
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


def test_an_end_readable_whole_demotes_the_one_it_continued():
    p = Pool(early_demote=True)
    c1, c2, _ = a_and_b(p)
    a, b = p.unit(c1, 8), p.unit(c2, 16)
    assert a is not None and b.pending and b.early == 8 and a.demoted is b and p.d._demoted(a)
    assert p.d.counts["early_demoted"] == 1 and not p.d.counts.get("superseded")
    assert (
        p.d._evictable(a) and a.order == a.last_use - p.d.demote_predecessor_s
    )  # (the LRU's, first in line)
    st = p.d.stats()
    assert (
        st["early_demote"] == {"demoted": 1, "restored": 0, "evicted": 0}
        and st["demoted_pred_units"] == 1
    )
    assert st["demoted_pred_win_bytes"] == a.win.pages * p.d.win_grains * kp.GRAIN_BYTES
    p.land_all("r2")
    assert (
        b.pending == 0
        and b.early is None
        and p.unit(c1, 8) is None
        and p.d.counts["superseded"] == 1
    )


def test_off_the_end_stays_unevictable_until_its_successor_landed_whole():
    p = Pool(early_demote=False)
    c1, c2, _ = a_and_b(p)
    a = p.unit(c1, 8)
    assert a is not None and not p.d._demoted(a) and not p.d._evictable(a)
    assert not p.d.counts.get("early_demoted")
    p.land_all("r2")
    assert p.unit(c1, 8) is None and p.d.counts["superseded"] == 1


def test_a_late_sig_and_a_late_window_trigger_it():
    p = Pool(early_demote=True)
    c1, c2, b = a_and_b(p, sign=False)
    assert not p.d._demoted(p.unit(c1, 8))  # (a block unsigned: not readable)
    p.sign("r2", c2, 8, 8)
    assert p.d._demoted(p.unit(c1, 8)) and p.d.counts["early_demoted"] == 1
    p = Pool(early_demote=True)
    c1, c2, b = a_and_b(p, win=False)
    assert not p.d._demoted(p.unit(c1, 8))  # (its window still landing)
    p.win("r2", b["write"])
    assert p.d._demoted(p.unit(c1, 8)) and p.d.counts["early_demoted"] == 1


@pytest.mark.parametrize("ablate", [False, True])
def test_a_successor_lost_before_it_landed_whole_restores_the_end_it_continued(ablate):
    """r2 is lost before [8, 16) landed: A is an end again (early_restored), not demoted, and r3's lookup resumes at
    8. I53 ablated: A went at r2's readable-whole moment, and r3 resumes nowhere (superseded_early_lost)."""
    p = Pool(ablate=("I53",) if ablate else (), early_demote=True)
    c1, c2, _ = a_and_b(p)
    p.lost("r2", peer="gen0")
    a = p.unit(c1, 8)
    assert p.unit(c2, 16) is None
    if ablate:
        assert a is None and p.d.counts["superseded_early_lost"] == 1
        assert p.d.counts["superseded_early_lost_blocks"] == 8
    else:
        assert a is not None and not p.d._demoted(a) and p.d.counts["early_restored"] == 1
    assert p.lookup("r3", chain("s", 16, c1))["resume"] == (0 if ablate else 8)


def test_a_demoted_end_goes_first_and_counts_its_real_age():
    """A, demoted, last used now; N, a normal leaf, last used 100 s before: under pressure in A's window's arena A goes
    first (its order demote_predecessor_s earlier), counted evicted_demoted_pred (not evicted_demoted: a small
    end's), its real age its age (never evicted_young)."""
    p = Pool(min_age_s=30.0, early_demote=True)
    n = chain("n", 8)
    p.turn("rn", n)
    p.t += 100.0
    c1, c2, _ = a_and_b(p)
    a, leaf = p.unit(c1, 8), p.unit(n, 8)
    assert p.d._demoted(a) and leaf.last_use < a.last_use
    arena = a.win.host.arena
    assert p.d._heap_top(arena) is a and p.d._evict_one(arena)
    assert p.unit(c1, 8) is None and p.unit(n, 8) is not None and p.unit(c2, 16) is not None
    c = p.d.counts
    assert (
        c["evicted_demoted_pred"] == 1
        and not c.get("evicted_demoted")
        and not c.get("evicted_young")
    )
    assert p.d.stats()["early_demote"]["evicted"] == 1
    p.land_all("r2")  # (its successor lands later: nothing left to supersede)
    assert p.unit(c2, 16).pending == 0 and not p.d.counts.get("superseded")


def test_what_it_shares_with_the_end_it_demoted_moves_no_sooner_than_before():
    """r3 resumes at B before B landed whole, exclusive: B's own [8, 16) is on r2's rank (read there, d2h: never
    taken along); [0, 8) -- shared with A, demoted and waiting to be superseded by B -- stays on the host: nothing
    moves, as before demotion."""
    p = Pool(early_demote=True)
    c1, c2, _ = a_and_b(p)
    c3 = chain("s", 24, c2)
    p.lookup("r3", c3)
    b3, _ = p.bind("r3", 16, max_new=1)
    assert b3["status"] == "ok" and b3["gen_reads"], b3
    assert sum(r[1] for r in b3["reads"] if r[4]) == 0
