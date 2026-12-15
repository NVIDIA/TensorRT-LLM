# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a long context chunk is split over the attention-DP ranks (``ctx_split_plan``)."""

import pytest

from tensorrt_llm._torch.pyexecutor import ctx_split_plan as plan

pytestmark = pytest.mark.cpu_only

PAGE = 128
BUDGET = 16384
MIN_SLICE = 1024


def check_plan(slices, chunk_start, chunk_len, owner, page=PAGE):
    """The slices tile the chunk, end on the owner, and every interior boundary is a page multiple (no page has two
    writers)."""
    assert slices
    assert slices[0].start == chunk_start
    assert slices[-1].rank == owner and slices[-1].end == chunk_start + chunk_len
    for a, b in zip(slices, slices[1:]):
        assert a.end == b.start
        assert b.start % page == 0
        assert a.rank != b.rank
    assert all(s.length > 0 for s in slices)
    pages = [(s.start // page, (s.end + page - 1) // page) for s in slices]
    for (_, e0), (s1, _) in zip(pages, pages[1:]):
        assert e0 <= s1


def row(load, entries=(), flags=plan.FLAG_HELPER, room=plan.NO_ROOM_LIMIT, width=3):
    return plan.pack_row(load, list(entries), width, flags, room)


def cand(load, rid, pos, chunk, plen):
    return plan.Announcement(load, plan.KIND_CANDIDATE, rid, pos, chunk, plen)


def regd(load, rid, pos, chunk, plen):
    return plan.Announcement(load, plan.KIND_REGISTERED, rid, pos, chunk, plen)


def test_one_heavy_rank_is_water_filled_over_the_idle_ranks():
    slices = plan.plan_chunk_split(0, 16384, 0, [0, 1, 1, 1], BUDGET, [1, 2, 3], PAGE, MIN_SLICE)
    check_plan(slices, 0, 16384, 0)
    assert [s.rank for s in slices] == [1, 2, 3, 0]
    loads = [0, 1, 1, 1]
    for s in slices:
        loads[s.rank] += s.length
    # every rank ends within a page of the others
    assert max(loads) - min(loads) <= PAGE
    assert max(loads) < 16384


def test_unaligned_chunk_keeps_its_last_partial_page_on_the_owner():
    slices = plan.plan_chunk_split(300, 9000, 2, [0, 0, 0, 0], BUDGET, [0, 1, 3], PAGE, MIN_SLICE)
    check_plan(slices, 300, 9000, 2)
    owner = slices[-1]
    assert owner.start % PAGE == 0
    assert owner.end == 9300


def test_no_split_without_helpers_or_with_busy_ranks():
    whole = [plan.Slice(0, 0, 4096)]
    assert plan.plan_chunk_split(0, 4096, 0, [0, 0], BUDGET, [], PAGE, MIN_SLICE) == whole
    # the others are as busy as the owner: no split lowers the busiest rank
    assert (
        plan.plan_chunk_split(0, 4096, 0, [0, 4096, 4096], BUDGET, [1, 2], PAGE, MIN_SLICE) == whole
    )


def test_slices_below_min_slice_are_dropped():
    # 1500 tokens: each helper's share is under min_slice
    slices = plan.plan_chunk_split(0, 1500, 0, [0, 0, 0, 0], BUDGET, [1, 2, 3], PAGE, MIN_SLICE)
    assert slices == [plan.Slice(0, 0, 1500)]


def test_helpers_stay_within_their_budget():
    loads = [0, 15000, 15000, 15000]
    slices = plan.plan_chunk_split(0, 16384, 0, loads, BUDGET, [1, 2, 3], PAGE, MIN_SLICE)
    for s in slices:
        if s.rank != 0:
            assert loads[s.rank] + s.length <= BUDGET


def test_multi_split_tiles_each_chunk_and_lowers_the_busiest_rank():
    chunks = [(0, 0, 16384), (1, 4096, 12288)]
    loads = [16384, 12288, 0, 0]
    plans = plan.plan_multi_split(chunks, loads, BUDGET, PAGE, MIN_SLICE)
    after = [0, 0, 0, 0]
    for (o, start, n), slices in zip(chunks, plans):
        check_plan(slices, start, n, o)
        for s in slices:
            after[s.rank] += s.length
    assert max(after) < max(loads)
    assert sum(after) == sum(loads)


def test_multi_split_only_non_helpers_keep_their_own_load():
    chunks = [(0, 0, 16384), (1, 0, 16384)]
    plans = plan.plan_multi_split(chunks, [16384, 16384, 0, 0], BUDGET, PAGE, MIN_SLICE, [0, 1, 2])
    assert all(s.rank != 3 for slices in plans for s in slices)


def test_pack_and_unpack_row_round_trip():
    entries = [regd(9, 7, 1024, 4096, 20000), cand(9, 8, 0, 8192, 30000)]
    r = plan.pack_row(9, entries, 3, plan.FLAG_HELPER, 77)
    assert len(r) == plan.ROW_HEAD + 3 * plan.ENTRY_INTS
    load, got = plan.unpack_row(r)
    assert load == 9 and got == entries
    assert r[1] == plan.FLAG_HELPER and r[2] == 77


def test_decide_picks_the_busiest_ranks_candidate_and_registers_it():
    rows = [
        row(1),
        row(16384, [cand(16384, 11, 0, 16384, 40000)]),
        row(1),
        row(1),
    ]
    ended, decisions = plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE)
    assert ended == []
    (d,) = decisions
    assert (d.request_id, d.owner, d.chunk_start, d.chunk_end, d.sync_from, d.registers) == (
        11,
        1,
        0,
        16384,
        0,
        True,
    )
    check_plan(list(d.slices), 0, 16384, 1)


def test_decide_skips_a_candidate_with_too_long_a_prefix():
    rows = [row(1), row(16384, [cand(16384, 11, 200000, 16384, 400000)]), row(1), row(1)]
    assert plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE) == ([], [])


def test_only_helper_ranks_take_slices():
    rows = [
        row(16384, [cand(16384, 11, 0, 16384, 40000)]),
        row(1, flags=0),
        row(1),
        row(1, flags=0),
    ]
    _, (d,) = plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE)
    assert {s.rank for s in d.slices} == {0, 2}


def test_registration_continues_ends_and_syncs():
    reg = plan.Registration(11, 1, 40000, 16384)
    rows = [row(1), row(16384, [regd(16384, 11, 16384, 16384, 40000)]), row(1), row(1)]
    ended, (d,) = plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE)
    assert ended == [] and not d.registers and d.sync_from == 16384
    # the owner no longer announces it
    rows = [row(1), row(1), row(1), row(1)]
    assert plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE) == ([11], [])
    # an unsplit chunk left the copies too far behind
    far = 16384 + 131072 + 1
    rows = [row(1), row(16384, [regd(16384, 11, far, 16384, 400000)]), row(1), row(1)]
    assert plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE)[0] == [11]


def test_registered_request_not_scheduled_this_step_is_not_split_but_kept():
    reg = plan.Registration(11, 1, 40000, 16384)
    rows = [row(1), row(1, [regd(1, 11, 16384, 0, 40000)]), row(1), row(1)]
    assert plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE) == ([], [])


def test_copy_bound_passes_over_a_candidate_and_ends_a_registration():
    rows = [row(1), row(16384, [cand(16384, 11, 0, 16384, 40000)]), row(1), row(1)]
    # the candidate needs 128 pages on every other rank
    assert (
        plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE, max_copy_pages=127)[1] == []
    )
    assert plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE, max_copy_pages=128)[1]
    reg = plan.Registration(11, 1, 40000, 16384)
    rows = [row(1), row(16384, [regd(16384, 11, 16384, 16384, 40000)]), row(1), row(1)]
    assert plan.decide_many(
        rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE, max_copy_pages=200
    ) == (
        [11],
        [],
    )


def test_kv_room_limits_growth_and_negative_room_frees_the_copies():
    rows = [row(1, room=100), row(16384, [cand(16384, 11, 0, 16384, 40000)]), row(1), row(1)]
    assert plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE)[1] == []
    reg = plan.Registration(11, 1, 40000, 16384)
    rows = [
        row(1, room=-1),
        row(1, [regd(1, 11, 16384, 0, 40000)]),
        row(1),
        row(1),
    ]
    assert plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE) == ([11], [])
    # the owner's own room does not count against its request
    rows = [row(1), row(16384, [regd(16384, 11, 16384, 16384, 40000)], room=-5), row(1), row(1)]
    assert plan.decide_many(rows, [reg], BUDGET, 131072, MIN_SLICE, 2, PAGE)[1]


def test_two_requests_split_in_one_step():
    rows = [
        row(16384, [cand(16384, 11, 0, 16384, 40000)]),
        row(16384, [cand(16384, 12, 0, 16384, 50000)]),
        row(1),
        row(1),
    ]
    _, decisions = plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 2, PAGE)
    assert sorted(d.request_id for d in decisions) == [11, 12]
    for d in decisions:
        check_plan(list(d.slices), d.chunk_start, d.chunk_end - d.chunk_start, d.owner)
    # max_requests 1: only the busiest rank's candidate joins (lowest rank on ties), and splitting it alone cannot
    # lower the step while rank 1 runs its own full chunk
    _, decisions = plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 1, PAGE)
    assert decisions == []
    rows[1] = row(8192, [cand(8192, 12, 0, 8192, 50000)])
    _, decisions = plan.decide_many(rows, [], BUDGET, 131072, MIN_SLICE, 1, PAGE)
    assert [d.request_id for d in decisions] == [11]


def test_settle_step_registers_ends_and_keeps_grown_copies():
    d1 = plan.Decision(11, 1, 40000, 0, 16384, (), 0, True)
    regs, freed = plan.settle_step({}, [d1], ())
    assert regs == {11: plan.Registration(11, 1, 40000, 16384, 16384)} and freed == []
    d2 = plan.Decision(11, 1, 40000, 16384, 32768, (), 16384, False)
    d3 = plan.Decision(12, 0, 30000, 0, 16384, (), 0, True)
    # 12 failed: its first-split copies end; 11 keeps its registration with the grown capacity
    regs, freed = plan.settle_step(regs, [d2, d3], {12})
    assert freed == [12]
    assert regs[11].synced == 16384 and regs[11].held == 32768 and regs[11].held_end == 32768
    # the prompt ends
    d4 = plan.Decision(11, 1, 40000, 32768, 40000, (), 16384, False)
    regs, freed = plan.settle_step(regs, [d4], ())
    assert regs == {} and freed == [11]


def test_move_pages_lists_each_ranks_pages():
    slices = [plan.Slice(2, 100, 1948), plan.Slice(0, 2048, 1000)]
    assert plan.move_pages(slices, 4, PAGE) == [(16, 24), (0, 0), (0, 16), (0, 0)]
