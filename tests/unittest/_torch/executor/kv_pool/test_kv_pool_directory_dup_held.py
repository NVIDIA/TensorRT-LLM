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
"""dup_gen_held_bytes (kv_pool/directory.py, a measurement on the stats line): per generation rank, the pool-owned
blocks of chains whose decode ended and which the rank still holds for the pool -- the dup_gen_* of a chain past its
decode (about 546 GiB of gen HBM in no counter). Event-maintained -- a request's end tracked
at its gen_end (or its hand-off, gen_end first), each owner change of a row on it O(1), untracked when the end goes or
the request is done -- and held to its slow walk (`_dup_held_walk`) by check_invariants."""

__extra_import_path__ = ["."]

import pytest
from directory_fakes import Pool, chain, kd

pytestmark = pytest.mark.cpu_only


def held(p: Pool) -> dict:
    got = p.d.dup_gen_held_bytes()
    assert got == p.d._dup_held_walk() and got == p.d.stats()["dup_gen_held_bytes"]
    p.d.check_invariants()
    return got


def continued(p: Pool):
    """r0's end at 8 landed (host-owned); r1 continues it to 16, inclusive (no move: [0, 8) stays the host's), its new
    blocks [8, 16) its rank's. Returns r1's chain."""
    base = chain("s", 8)
    p.turn("r0", base)
    c = chain("s1", 16, base)
    b = p.prefill("r1", c)
    p.handoff("r1", c, b["hit"], max_new=None)
    return c


def land_one(p: Pool) -> None:
    """r1's rank pre-copies one segment (a plan of 4 pages) and its check passes."""
    task = p.plan("r1", pages=4)["tasks"][0]
    p.copied("r1", [task[0]])
    p.land(task[0])


def test_a_chain_past_its_decode_counts_its_host_blocks_until_the_pool_released_it():
    p = Pool()
    page = p.d.fa_page_bytes
    c = continued(p)
    assert held(p) == {}  # (decoding: dup_gen_inclusive's, not this)
    p.gen_end("r1", generation=1, pages={"1": [100 + k for k in range(16)]})
    assert held(p) == {"g/0": 8 * page}  # (its rank holds [0, 16); [0, 8) the host's too)
    land_one(p)
    assert p.seg(c, 8).owner == "host" and p.seg(c, 12).owner == "gen"
    assert held(p) == {"g/0": 12 * page}  # (landed: four blocks more the pool owns too)
    p.land_all("r1")
    assert "r1" not in p.d.reqs and held(p) == {}  # (all landed: done, released)


def test_an_end_that_goes_leaves_the_count():
    p = Pool()
    c = continued(p)
    p.gen_end("r1", generation=1, pages={"1": [100 + k for k in range(16)]})
    assert held(p)
    p.d._void(p.unit(c, 16), "lost")
    assert held(p) == {}


def test_gen_end_before_the_hand_off_counts_from_the_hand_off():
    p = Pool()
    base = chain("s", 8)
    p.turn("r0", base)
    c = chain("s1", 12, base)
    b = p.prefill("r1", c)
    p.gen_end("r1", generation=1, pages={"1": [100 + k for k in range(12)]})
    assert held(p) == {}  # (not handed off: no end of it yet)
    p.handoff("r1", c, b["hit"], max_new=None)
    assert held(p) == {"g/0": 8 * p.d.fa_page_bytes}


def test_the_slow_walk_catches_an_owner_change_the_events_missed(monkeypatch):
    """The reverse: with no owner change counted (`_dup_held_owner` a no-op), the landing of a held chain's rows
    leaves the count behind its walk -- check_invariants (after every message in debug mode) says so."""
    monkeypatch.setattr(kd.Directory, "_dup_held_owner", lambda self, s, delta: None)
    p = Pool()
    continued(p)
    p.gen_end("r1", generation=1, pages={"1": [100 + k for k in range(16)]})
    with pytest.raises(AssertionError, match="dup_gen_held_bytes"):
        land_one(p)  # (the directory's debug mode checks its tables after every message)
