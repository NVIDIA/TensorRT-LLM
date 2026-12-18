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
"""`used` on a context rank's load_done, moved and handoff (the real CtxPool, the real Directory: ctx_fakes.World).

A bind grants [0, hit) while the scheduler loads only [first, hit): what the rank serves from its own reuse tree below
`first` is never written from the pool. In one run the directory moved (M4) and handed over the whole grant -- a
request's own recompute became the one copy under another writer's signatures, every pull of it a mismatch. So every
load_done, moved and handoff names the full-attention blocks the request's loads actually wrote, `[[first, count],
...]` ([] when nothing came from the pool): a load_done its load's, moved and handoff the union of its loads since it
last ran again. Reuse below `first`, in the middle of a chain, a load cut short, two loads in one run, a failed load,
a stale grant and a request that loads nothing are each checked. The hand-off's `local` names what the rank's own
reuse tree served -- below its bind's `first`, else below note_unit's first `computed_from` -- never a block in
`used` (the directory counts only what is in neither as recomputed)."""

__extra_import_path__ = ["."]

import pytest

pytest.importorskip("xxhash")
from ctx_fakes import FA, WIN, World, chain, snapshot_blocks  # noqa: E402
from test_kv_pool_ctx_side import save_pass  # noqa: E402

from tensorrt_llm._torch.pyexecutor.kv_pool import ctx_side as kc  # noqa: E402

pytestmark = pytest.mark.cpu_only

OPS = ("load_done", "moved", "handoff")


def every_message_says_used(w):
    """Every load_done, moved and handoff the rank sent carries `used` in the wire form."""
    for op in OPS:
        for fields in w.sent(op):
            assert "used" in fields, (op, fields)
            used = fields["used"]
            assert isinstance(used, list) and all(
                isinstance(r, list) and len(r) == 2 for r in used
            ), (op, used)
            assert [tuple(r) for r in used] == list(kc.merge_runs(used)), (
                op,
                used,
            )  # sorted, disjoint


def resume(w, rid, urid, hashes, first, end, fa_blocks=None, *, window=True, lookup=True):
    """The next turn of a stored chain the way the scheduler binds it: bind(first, end), then a load of the FA pages
    `fa_blocks` (default [first, end): below `first` the rank's own reuse tree served it) and the end's window
    (`lookup` False: a bind again of a request already looked up)."""
    if lookup:
        w.pool.lookup_ahead(rid, urid, hashes, len(hashes) - 1)
        w.pump()
        w.pool.note_unit(rid, len(hashes), snapshot_blocks(len(hashes)), bind=False)
    win = snapshot_blocks(end)
    w.pool.bind(rid, first, end, {WIN: win} if window else {}, snapshot=win)
    w.pump()
    fa = list(range(first, end)) if fa_blocks is None else list(fa_blocks)
    pages = [(FA, hashes[b], b) for b in fa] + (
        [(WIN, hashes[b], b) for b in win] if window else []
    )
    result = w.pool.load(rid, pages, w.load_copier)
    w.pump()
    return result


def hand_off(w, rid, urid, hashes, frm):
    """Its prefill from block `frm` (signed), the window snapshot, and the hand-off."""
    save_pass(w, rid, hashes, range(frm, len(hashes)), seed=7, base=0)
    save_pass(w, rid, hashes, snapshot_blocks(len(hashes)), seed=9, group=WIN, base=0)
    w.pool.complete_saves()
    w.pump()
    assert w.pool.handoff(rid, [("g", 0, urid)], max_new=32)
    w.pump()


def one(w, op, rid="110"):
    """The one `op` message of request `rid` (the chain's first turn sent its own)."""
    (got,) = [f for f in w.sent(op) if f["rid"] == rid]
    return got


def test_reuse_below_first_is_never_in_used_and_m4_moves_only_what_the_load_wrote():
    """The incident's shape: a bind over [0, 8), blocks [0, 5) from the rank's own tree, [5, 8) loaded."""
    w = World(load_is_move=True)
    try:
        hashes = chain(12, 51)
        w.store(hashes, 8)
        result = resume(w, 10, 110, hashes, 5, 8)
        assert result.ok, result
        assert w.pool.verdict(10).ok
        assert [d["used"] for d in w.sent("load_done") if d["rid"] == "110"] == [[[5, 3]]]
        assert w.pool.counts["bound_unloaded_blocks"] == 5  # bound, served from the tree
        save_pass(w, 10, hashes, range(8, 10), seed=7, base=0)  # its first pass: M4's `moved`
        w.pump()
        moved = one(w, "moved")
        assert moved["used"] == [[5, 3]] and moved["grants"]
        assert w.pool.counts["moved_blocks"] == 3  # the move pages it loaded, not the bind's 8
        hand_off(w, 10, 110, hashes, 10)
        assert one(w, "handoff")["used"] == [[5, 3]]
        assert one(w, "handoff")["local"] == [[0, 5]]  # a run's R: [[0, 3062]]
        every_message_says_used(w)
    finally:
        w.close()


def test_reuse_in_the_middle_of_a_chain_leaves_a_hole_in_used():
    """Whatever shape the loaded pages have, `used` names exactly them: [0, 3) and [6, 8) loaded, [3, 6) not."""
    w = World()
    try:
        hashes = chain(12, 52)
        w.store(hashes, 8)
        result = resume(w, 10, 110, hashes, 0, 8, fa_blocks=[0, 1, 2, 6, 7])
        assert result.ok, result
        assert [d["used"] for d in w.sent("load_done") if d["rid"] == "110"] == [[[0, 3], [6, 2]]]
        assert w.pool.counts["bound_unloaded_blocks"] == 3
        hand_off(w, 10, 110, hashes, 8)
        assert one(w, "handoff")["used"] == [[0, 3], [6, 2]]
        assert one(w, "handoff")["local"] == []  # bound from 0: nothing below `first`
        every_message_says_used(w)
    finally:
        w.close()


def test_a_load_cut_short_names_only_the_pages_it_wrote():
    """A bind to block 8 whose load writes FA [2, 6) only (the rest computed by its chunked prefill)."""
    w = World()
    try:
        hashes = chain(12, 53)
        w.store(hashes, 8)
        result = resume(w, 10, 110, hashes, 2, 8, fa_blocks=range(2, 6))
        assert result.ok, result
        assert [d["used"] for d in w.sent("load_done") if d["rid"] == "110"] == [[[2, 4]]]
        hand_off(w, 10, 110, hashes, 6)
        assert one(w, "handoff")["used"] == [[2, 4]]
        every_message_says_used(w)
    finally:
        w.close()


def test_two_loads_in_one_run_each_load_done_names_its_own_and_the_handoff_their_union():
    w = World()
    try:
        hashes = chain(12, 54)
        w.store(hashes, 4)
        w.store(hashes, 8, seed=2, first=4)  # two end units: at 4, and at 8 over it
        assert resume(w, 10, 110, hashes, 0, 4).ok
        assert resume(
            w, 10, 110, hashes, 6, 8, lookup=False
        ).ok  # bound again for another range, loaded
        mine = [d["used"] for d in w.sent("load_done") if d["rid"] == "110"]
        assert mine == [[[0, 4]], [[6, 2]]], mine
        hand_off(w, 10, 110, hashes, 8)
        assert one(w, "handoff")["used"] == [[0, 4], [6, 2]]
        every_message_says_used(w)
    finally:
        w.close()


def test_a_failed_load_says_nothing_used_and_its_run_again_starts_from_nothing():
    w = World()
    try:
        hashes = chain(12, 55)
        w.store(hashes, 8)
        w.load_stream.fail_on_call = w.load_stream.calls + 1
        result = resume(w, 10, 110, hashes, 0, 8)
        w.load_stream.fail_on_call = None
        assert not result.ok
        assert [d["used"] for d in w.sent("load_done") if d["rid"] == "110"] == [[]]
        assert w.pool.release(10, "restart", keep=True)  # it runs again under the same id
        w.pump()
        assert resume(w, 10, 110, hashes, 3, 8).ok
        assert [d["used"] for d in w.sent("load_done") if d["rid"] == "110"][-1] == [[3, 5]]
        hand_off(w, 10, 110, hashes, 8)
        assert one(w, "handoff")["used"] == [[3, 5]]
        every_message_says_used(w)
    finally:
        w.close()


def test_a_restart_after_a_good_load_forgets_what_that_load_wrote():
    """A request that loaded, then runs again (a restart keeps it), and the second time loads nothing: its hand-off
    names nothing -- its pages hold no byte of the first load any more."""
    w = World()
    try:
        hashes = chain(12, 56)
        w.store(hashes, 8)
        assert resume(w, 10, 110, hashes, 0, 8).ok
        assert w.pool.release(10, "restart", keep=True)
        w.pump()
        w.pool.note_unit(
            10, len(hashes), snapshot_blocks(len(hashes))
        )  # the run again computes everything
        w.pump()
        hand_off(w, 10, 110, hashes, 0)
        assert one(w, "handoff")["used"] == []
        every_message_says_used(w)
    finally:
        w.close()


def test_a_request_released_while_binding_and_one_that_loads_nothing_say_used_empty():
    w = World()
    try:
        hashes = chain(12, 57)
        w.store(hashes, 8)
        w.pool.lookup_ahead(10, 110, hashes, len(hashes) - 1)
        w.pump()
        w.pool.note_unit(10, len(hashes), snapshot_blocks(len(hashes)), bind=False)
        w.pool.bind(10, 0, 8, {WIN: snapshot_blocks(8)}, snapshot=snapshot_blocks(8))
        w.pool.release(
            10, "cancelled"
        )  # released while its bind is queued: the grant comes back unloaded
        w.pump()
        assert all(d["used"] == [] for d in w.sent("load_done") if d["rid"] == "110")
        h2 = chain(12, 58)  # a request with nothing in the pool: its own prefill, its hand-off
        w.pool.lookup_ahead(20, 120, h2, len(h2) - 1)
        w.pump()
        w.pool.note_unit(20, len(h2), snapshot_blocks(len(h2)))
        w.pump()
        hand_off(w, 20, 120, h2, 0)
        assert one(w, "handoff", "120")["used"] == []
        every_message_says_used(w)
    finally:
        w.close()


def test_runs_merge_sorted_and_disjoint():
    assert kc.block_runs([7, 3, 4, 5, 9, 3]) == ((3, 3), (7, 1), (9, 1))
    assert kc.block_runs([]) == ()
    assert kc.merge_runs([(5, 3)], [(0, 2), (2, 1)], [(7, 4)]) == ((0, 3), (5, 6))
    assert kc.merge_runs([(4, 0)], []) == ()
    assert kc.used_field(((0, 3), (5, 6))) == [[0, 3], [5, 6]]


def test_a_request_without_a_load_names_what_it_did_not_compute_local_and_one_never_told_says_nothing():
    """A request whose tree covered the pool's resume point binds no load: note_unit's first `computed_from` (the
    scheduler's computed position) is where its prefill started -- later ones (each pass's) change nothing."""
    w = World()
    try:
        hashes = chain(12, 59)
        w.store(hashes, 6)
        w.pool.lookup_ahead(10, 110, hashes, len(hashes) - 1)
        w.pump()
        w.pool.note_unit(10, len(hashes), snapshot_blocks(len(hashes)), computed_from=7)
        w.pool.note_unit(
            10, len(hashes), snapshot_blocks(len(hashes)), computed_from=9
        )  # a later pass's
        w.pump()
        hand_off(w, 10, 110, hashes, 7)
        got = one(w, "handoff")
        assert got["used"] == [] and got["local"] == [[0, 7]]
        w.pool.lookup_ahead(
            20, 120, chain(12, 60), 11
        )  # the connector never told it: no `local` at all
        w.pump()
        w.pool.note_unit(20, 12, snapshot_blocks(12))
        w.pump()
        hand_off(w, 20, 120, chain(12, 60), 0)
        assert "local" not in one(w, "handoff", "120")
        every_message_says_used(w)
    finally:
        w.close()


def test_a_run_again_forgets_where_the_first_run_started():
    w = World()
    try:
        hashes = chain(12, 61)
        w.store(hashes, 8)
        assert resume(w, 10, 110, hashes, 5, 8).ok
        assert w.pool.release(10, "restart", keep=True)
        w.pump()
        w.pool.note_unit(
            10, len(hashes), snapshot_blocks(len(hashes)), computed_from=2
        )  # it runs again from 2
        w.pump()
        hand_off(w, 10, 110, hashes, 2)
        got = one(w, "handoff")
        assert got["used"] == [] and got["local"] == [[0, 2]]
    finally:
        w.close()
