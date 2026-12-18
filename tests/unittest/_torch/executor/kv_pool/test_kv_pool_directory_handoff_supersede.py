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
"""The old end's retire at its successor's hand-off (kv_pool/directory.py `early_supersede="handoff"`,
TRTLLM_KV_POOL_EARLY_SUPERSEDE=handoff; in one run 152 GiB of old ends' windows wait on successors not
yet readable, 0 successors were lost before landing, the forks at those ends cost ~0.1 % of the ctx's work).

The end a turn continued goes as that turn's end registers at its hand-off -- mainline's rule (its store deletes the
old end when the new one is saved) -- readable or not; a first prompt's end stays under keep_anchor. The turn lost
before it landed whole leaves the end it continued gone: counted superseded_early_lost(_blocks), its next turn resumes
at the nearest end above with a window (a kept anchor). A later bind that would have resumed at an end retired early
(a fork, a retry) counts superseded_early_fork(_blocks). Off, or True (readable whole): as before."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain

pytestmark = pytest.mark.cpu_only

HANDOFF = "handoff"


def continue_to(p: Pool, rid: str, c: bytes, prev: bytes, **handoff_fields):
    """`rid` continues the end at the end of `prev` to the end of `c`: everything up to and including its hand-off
    (nothing of its new blocks landed, no gen_end). `handoff_fields`: Pool.handoff's (max_new=None: inclusive)."""
    a = p.prefill(rid, c)
    assert a["hit"] == len(prev) // len(chain("x", 1)), a
    p.handoff(rid, c, a["hit"], **handoff_fields)
    return a


def test_handoff_mode_retires_the_old_end_as_the_new_one_registers():
    p = Pool(early_supersede=HANDOFF)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    continue_to(p, "r2", c2, c1)
    b = p.unit(c2, 16)
    assert p.unit(c1, 8) is None and b.pending and b.early == 8 and b.source is None
    c = p.d.counts
    assert c["superseded_early"] == 1 and c["superseded_handoff"] == 1 and c["superseded"] == 1
    assert p.d.stats()["early_supersede"] == {
        "mode": "handoff",
        "superseded": 1,
        "lost": 0,
        "lost_blocks": 0,
        "fork": 0,
        "fork_blocks": 0,
    }
    p.land_all("r2")
    p.gen_end("r2")
    assert (
        b.pending == 0 and b.early is None and p.d.counts["superseded"] == 1
    )  # (its landing: nothing more to retire)
    assert p.lookup("r3", chain("s", 24, c2))["resume"] == 16
    p.d.check_invariants()


@pytest.mark.parametrize("mode", [False, True])
def test_off_or_readable_the_old_end_stays_through_the_hand_off(mode):
    p = Pool(early_supersede=mode)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    continue_to(p, "r2", c2, c1)
    assert p.unit(c1, 8) is not None and not p.d.counts.get("superseded_early")
    assert not p.d.counts.get("superseded_handoff")
    assert ("early_supersede" in p.d.stats()) == bool(mode)


def test_handoff_mode_keeps_a_first_prompts_end_under_keep_anchor():
    """r0's first prompt end (an anchor) stays as r1 continues it (anchor_kept); r1's end goes at r2's hand-off; a
    sibling fork inside r0's prompt resumes from the anchor."""
    p = Pool(early_supersede=HANDOFF, keep_anchor=True)
    c0 = chain("a", 4)
    p.turn("r0", c0)
    c1 = chain("a", 8, c0)
    continue_to(p, "r1", c1, c0)
    u0 = p.unit(c0, 4)
    assert (
        u0 is not None
        and u0.anchor == 2
        and p.d.counts["anchor_kept"] == 1
        and not p.d.counts.get("superseded")
    )
    p.land_all("r1")
    p.gen_end("r1")
    c2 = chain("a", 12, c1)
    continue_to(p, "r2", c2, c1)
    assert p.unit(c1, 8) is None and p.d.counts["superseded"] == 1 and p.unit(c0, 4) is u0
    assert p.lookup("q1", chain("sib", 8, c0))["resume"] == 4
    p.d.check_invariants()


@pytest.mark.parametrize("keep_anchor", [True, False])
def test_handoff_mode_a_successor_lost_before_landing_falls_back_and_is_counted(keep_anchor):
    """r2 is lost before its new blocks landed: its end goes, and the end it continued went at its hand-off -- the
    cost, counted (superseded_early_lost, 8 blocks: that end's). The next turn resumes at the nearest end above with a
    window: the anchor kept (keep_anchor), else nowhere."""
    p = Pool(early_supersede=HANDOFF, keep_anchor=keep_anchor)
    c0 = chain("s", 4)
    p.turn("r0", c0)
    c1 = chain("s", 8, c0)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    continue_to(p, "r2", c2, c1)
    assert p.unit(c1, 8) is None
    p.lost("r2", peer="gen0")
    assert p.unit(c2, 16) is None
    c = p.d.counts
    assert c["superseded_early_lost"] == 1 and c["superseded_early_lost_blocks"] == 8
    assert p.d.stats()["early_supersede"]["lost"] == 1
    assert p.lookup("r3", chain("s", 16, c1))["resume"] == (4 if keep_anchor else 0)
    p.d.check_invariants()


def test_a_bind_that_misses_an_end_retired_at_the_hand_off_counts_a_fork():
    """r3 forks right at r1's end (a retry, a parallel branch) after r2's hand-off retired it: its rows [0, 8) are on
    the host (r2 inclusive: nothing moved) but no end resumes them -- one fork, 8 blocks. Off, r3 resumes at 8 and
    counts none. (r2 scored, [0, 8) moves to its generation rank: r3 misses them as not landed either way.)"""
    for mode in (HANDOFF, False):
        p = Pool(early_supersede=mode)
        c1 = chain("s", 8)
        p.turn("r1", c1)
        c2 = chain("s", 16, c1)
        continue_to(p, "r2", c2, c1, max_new=None)
        a = p.prefill("r3", chain("fork", 12, c1))
        c = p.d.counts
        if mode:
            assert (
                a["hit"] == 0
                and c["superseded_early_fork"] == 1
                and c["superseded_early_fork_blocks"] == 8
            )
            assert p.d.stats()["early_supersede"]["fork"] == 1
        else:
            assert a["hit"] == 8 and not c.get("superseded_early_fork")


def test_an_end_registered_again_where_one_was_retired_early_is_no_fork_any_more():
    """The key of an end retired early is forgotten once an end registers there again (as `_gone_end`)."""
    p = Pool(early_supersede=HANDOFF)
    c1 = chain("s", 8)
    p.turn("r1", c1)
    c2 = chain("s", 16, c1)
    continue_to(p, "r2", c2, c1)
    assert c1[-len(chain("x", 1)) :] in p.d._early_gone
    p.turn("r4", c1, hit=0)  # (the same prompt again, from the root: its end registers at 8)
    assert p.unit(c1, 8) is not None and c1[-len(chain("x", 1)) :] not in p.d._early_gone


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="early_supersede"):
        Pool(early_supersede="sometimes")
