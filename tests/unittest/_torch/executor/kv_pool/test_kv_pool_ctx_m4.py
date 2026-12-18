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
"""M4 load-is-move on a context rank (TRTLLM_KV_POOL_LOAD_IS_MOVE; spec 2.2 rule 4, I14): the real CtxPool and the
real Directory (ctx_fakes.World). A continuing request's private segments leave the host once its pages are the
verified one copy -- its load passed a read-back of every page AND a prefill pass of it ran -- and its `moved` said so;
the hand-off hands them to the generation rank. Before that nothing moves: a load still waiting to compute keeps its
host copy (X9), and at a read-back share below 1 nothing moves early (load_move_skipped_readback). Each page-freeing
path before the hand-off (2.7: send failure, cancel, error, timeout; and a restart) loses what moved -- its units void,
recomputed, counted by cause -- and never leaves a segment owned by pages the rank freed. Off is M1: no `moved`."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, World, chain, page_data, snapshot_blocks  # noqa: E402
from test_kv_pool_ctx_side import save_pass, second_turn  # noqa: E402

pytestmark = pytest.mark.cpu_only

CTX = "ctx"


def m4(**kw):
    return World(load_is_move=True, **kw)


def own(w, rid):
    """The directory's segments the context request `rid` owns through `moved` (no host copy, no task)."""
    return [s for s in w.d.segs.values() if s.owner == CTX and s.rid == str(rid) and s.task is None]


def host_free(w):
    return sum(a.free for a in w.d.arenas.values())


def continued(w, rid, urid, hashes, end):
    """The next turn of a stored chain: its load at end unit `end`, read back and judged; no pass of it yet."""
    result, placed = second_turn(w, rid, hashes, end, urid=urid)
    assert result.ok, result
    w.pump()
    assert w.pool.verdict(rid) is not None and w.pool.verdict(rid).ok
    return placed


def test_a_verified_load_moves_its_private_segments_once_its_first_pass_ran():
    w = m4()
    try:
        hashes = chain(12, 31)
        data = w.store(hashes, 6)
        unit = w.unit(hashes, 6)
        continued(w, 10, 110, hashes, 6)
        free0 = host_free(w)  # (its bind placed the new end's window already)
        assert not w.sent("moved") and not own(
            w, 110
        )  # verified, but no pass yet: the host copy stays pinned
        assert all(s.owner == "host" for s in w.d.segs.values() if s.units == {unit.uid})
        new = save_pass(w, 10, hashes, range(6, 9), seed=7, base=20)  # its first prefill pass
        w.pump()
        (moved,) = w.sent("moved")
        assert moved["rid"] == "110" and moved["grants"]
        owned = own(w, 110)
        assert sum(s.n for s in owned) == 6 and all(
            s.state == "landing" and s.host is None for s in owned
        )
        assert host_free(w) == free0 + 6 * w.gpp[FA]  # the six blocks' host grains are free again
        stats = w.d.stats()["load_move"]
        assert (stats["extents"], stats["blocks"]) == (len(owned), 6)
        assert stats["bytes_now"] == stats["bytes_peak"] == 6 * w.d.fa_page_bytes
        assert w.pool.counts["moved_sent"] == 1 and w.pool.counts["moved_blocks"] == 6
        new.update(save_pass(w, 10, hashes, range(9, 12), seed=8, base=20))
        save_pass(w, 10, hashes, snapshot_blocks(12), seed=9, group=0, base=20)
        w.pool.complete_saves()
        assert w.pool.handoff(10, [("g", 0, 110)], max_new=32)
        w.pump()
        assert (
            not own(w, 110) and w.d.stats()["load_move"]["bytes_now"] == 0
        )  # the generation rank's now
        assert all(s.owner == "gen" for s in owned)
        w.gen.land("110", {**{b: data[(FA, b)] for b in range(6)}, **new})
        landed = w.unit(hashes, 12)
        assert (
            landed is not None and not landed.pending
        )  # written back through the generation rank, whole
        assert w.d.counts["load_move_handed_blocks"] == 6 and w.reads_held() == 0
    finally:
        w.close()


def test_off_nothing_moves_early_and_the_directory_ignores_a_moved():
    for pool_on, dir_on in ((False, True), (True, False), (False, False)):
        w = World(load_is_move=pool_on, dir_load_is_move=dir_on)
        try:
            hashes = chain(12, 32)
            w.store(hashes, 6)
            continued(w, 10, 110, hashes, 6)
            save_pass(w, 10, hashes, range(6, 9), seed=7, base=20)
            w.pump()
            assert bool(w.sent("moved")) == pool_on and not own(w, 110), (pool_on, dir_on)
            assert w.d.counts.get("moved_ignored", 0) == int(pool_on)
            assert (
                "load_move" not in w.d.stats()
                or not dir_on
                or not w.d.stats()["load_move"]["extents"]
            )
        finally:
            w.close()


def test_at_a_read_back_share_below_1_nothing_moves_and_the_rank_says_why():
    w = m4(readback=0.5)
    try:
        hashes = chain(12, 33)
        w.store(hashes, 6)
        continued(w, 10, 110, hashes, 6)
        save_pass(w, 10, hashes, range(6, 9), seed=7, base=20)
        w.pump()
        assert not w.sent("moved") and not own(w, 110)
        assert w.pool.counts["load_move_skipped_readback"] == 1  # the switch is on, inert
    finally:
        w.close()


@pytest.mark.parametrize("path", ["cancelled", "send_failed", "timeout", "error", "restart"])
def test_each_page_freeing_path_after_moved_loses_what_moved_and_counts_it(path):
    """Spec 2.7's paths, each injected once the request's pages are the one copy: the unit it continued is void (its
    next turn recomputes those blocks), nothing stays owned by the freed pages; a restart keeps the request."""
    w = m4()
    try:
        hashes = chain(12, 34)
        w.store(hashes, 6)
        continued(w, 10, 110, hashes, 6)
        save_pass(w, 10, hashes, range(6, 9), seed=7, base=20)
        w.pump()
        assert own(w, 110) and w.unit(hashes, 6) is not None
        if path in ("send_failed", "timeout"):
            w.pool.note_end(10, path)  # (the coordinator names these)
        known = w.pool.release(10, "freed" if path == "error" else path, keep=path == "restart")
        w.pump()
        assert known
        lost = [f for f in w.sent("lost") if f["rid"] == "110"]
        assert len(lost) == 1 and (lost[0].get("scope") == "moved") == (path == "restart"), lost
        assert (
            not own(w, 110) and w.unit(hashes, 6) is None
        )  # void: recomputed next turn, never served stale
        cause = "restart" if path == "restart" else ("freed" if path == "error" else path)
        assert w.d.counts["load_move_lost_blocks"] == 6
        assert w.d.counts[f"load_move_lost_blocks_{cause}"] == 6
        assert w.d.stats()["load_move"]["bytes_now"] == 0
        if path == "restart":
            assert "110" in w.d.reqs and not w.d._tombstoned(
                "110"
            )  # it runs again under the same id
            assert w.pool.counts["moved_lost_restart"] == 1
        else:
            assert w.d._tombstoned("110") and w.pool.counts["moved_lost"] == 1
    finally:
        w.close()


def test_a_load_still_waiting_to_compute_keeps_its_host_copy_and_its_cancel_loses_nothing():
    """X9: a verified load whose request never ran a pass (a prefetch still waiting) never moved: cancelled, the end
    unit it would continue stays whole on the host."""
    w = m4()
    try:
        hashes = chain(12, 35)
        data = w.store(hashes, 6)
        continued(w, 10, 110, hashes, 6)
        assert w.pool.release(10, "cancelled")
        w.pump()
        unit = w.unit(hashes, 6)
        assert unit is not None and not unit.pending and not w.sent("moved")
        assert "load_move_lost_blocks" not in w.d.counts
        arena, runs = w.host_page(hashes, 3)
        assert arena is not None and runs and data[(FA, 3)] == page_data(FA, 1 * 1000 + 3)
    finally:
        w.close()


def test_the_scheduler_s_admission_is_the_first_pass_too():
    w = m4()
    try:
        hashes = chain(12, 36)
        w.store(hashes, 6)
        continued(w, 10, 110, hashes, 6)
        w.pool.note_admission(
            [], [10]
        )  # the V2 scheduler scheduled it: its prefill starts this pass
        w.pump()
        assert len(w.sent("moved")) == 1 and sum(s.n for s in own(w, 110)) == 6
    finally:
        w.close()
