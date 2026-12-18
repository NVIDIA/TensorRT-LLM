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
"""Why rows the pool owns past a lookup's resume point have no end to resume them at (kv_pool/directory.py
`no_end_why`, TRTLLM_KV_POOL_NO_END_WHY=1; off by default: the lookup answer as before).

D's no_end_unit: blocks the pool held and the next turn recomputed, for want of an end (a window snapshot) where the
turn's chain leaves the tables. The lookup names the cause once per lookup -- superseded (the end there was
superseded: keep_superseded off, or its kept end needed for room since), given_up (evicted or lost, or its window
leaving), outside_tail (a rewind point no deeper end's own tail holds), never_end (no end there ever) -- and counts it
(lookup_no_end_<why>). It decides nothing."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kp

pytestmark = pytest.mark.cpu_only

H = kp.HASH_BYTES
TAIL = 3


def lookup(p: Pool, rid: str, c: bytes, **fields) -> dict:
    return p.ask({"op": "lookup", "peer": "ctx0", "rid": rid, **fields}, c)[0]


def two_turns(**options):
    """r1's end at 8, then r2's at 12 continuing it, both landed whole: r1's end superseded."""
    p = Pool(no_end_why=True, **options)
    c1 = chain("a", 8)
    p.turn("r1", c1)
    p.turn("r2", chain("a", 12, c1))
    return p, c1


def test_off_the_answer_is_as_before():
    p = Pool()
    c1 = chain("a", 8)
    p.turn("r1", c1)
    p.turn("r2", chain("a", 12, c1))
    look = lookup(p, "r3", chain("x", 12, c1))
    assert look["resume"] == 0 and "no_end_why" not in look
    assert not any(k.startswith("lookup_no_end_") for k in p.d.counts)


def test_a_superseded_end_is_named_and_a_kept_one_resumes():
    p, c1 = two_turns()
    look = lookup(p, "r3", chain("x", 12, c1))
    assert (look["resume"], look["no_end_why"]) == (0, "superseded") and p.d.counts[
        "lookup_no_end_superseded"
    ] == 1
    q, c1 = two_turns(
        keep_superseded=True
    )  # (r1's end, a first prompt's, kept: the fork resumes there)
    look = lookup(q, "r3", chain("x", 12, c1))
    assert (look["resume"], look["no_end_why"]) == (8, None) and q.d.counts["anchor_kept_hits"] == 1


def test_an_evicted_or_lost_end_is_given_up():
    p = Pool(no_end_why=True)
    c1 = chain("a", 8)
    p.turn("r1", c1)
    u = p.unit(c1, 8)
    p.d._evict(u, "local", "m0")
    look = lookup(p, "r3", chain("x", 12, c1))
    assert (look["fa"], look["no_end_why"]) == (
        0,
        None,
    )  # (its own rows went with it: nothing owned past 0)
    c2 = chain("b", 8)
    p.turn("r4", c2)
    p.turn(
        "r5", chain("c", 12, c2), hit=0
    )  # (recomputed, not resumed: r4's end stays, r5's rows share [0, 8))
    p.d._void(p.unit(c2, 8), "lost")  # (its window gone, its rows r5's too)
    look = lookup(p, "r6", chain("x", 12, c2))
    assert (look["fa"], look["resume"], look["no_end_why"]) == (8, 0, "given_up")
    assert p.d.counts["lookup_no_end_given_up"] == 1


def test_a_point_past_every_tail_is_outside_tail_and_without_one_never_end():
    p = Pool(no_end_why=True, segments=4)
    a = chain("a", 12)
    p.turn("ra", a)  # one end, at 12: rows [0, 12)
    past = chain(
        "past", 16, a[: (12 - TAIL - 1) * H]
    )  # the chain leaves the tables at 8, one past the tail's edge
    got = lookup(p, "q", past, tail=TAIL)
    assert (got["fa"], got["resume"], got["no_end_why"]) == (8, 0, "outside_tail")
    got = lookup(p, "x", past)  # no tail: no end at 8 ever
    assert (got["fa"], got["resume"], got["no_end_why"]) == (8, 0, "never_end")
    inside = lookup(
        p, "in", chain("in", 16, a[: 10 * H]), tail=TAIL
    )  # inside the tail: resumed, nothing to name
    assert (inside["resume"], inside["no_end_why"]) == (10, None)
    assert p.d.counts["lookup_no_end_outside_tail"] == p.d.counts["lookup_no_end_never_end"] == 1


def test_an_end_past_the_clients_max_end_is_not_named():
    p = Pool(no_end_why=True)
    c1 = chain("a", 8)
    p.turn("r1", c1)
    got = lookup(p, "r2", chain("x", 12, c1), max_end=4)
    assert (got["fa"], got["resume"], got["no_end_why"]) == (8, 0, None)
