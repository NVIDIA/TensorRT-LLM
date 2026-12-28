# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token placement of attention context parallelism."""

import pytest

from tensorrt_llm._torch.modeling_v2.models.deepseek_v41.flash_nvfp4__sm_103__cep2.cp_plan import (
    AttentionCpEntry,
    build_attention_cp_plan,
)

pytestmark = pytest.mark.cpu_only


def _plan(
    contexts,
    generations=(),
    *,
    cp_size=4,
    cp_rank=0,
    min_split_tokens=8,
    alignment=2,
    replay_ends=None,
):
    return build_attention_cp_plan(
        [start for start, _, _ in contexts],
        [length for _, length, _ in contexts],
        [key for _, _, key in contexts],
        [start for start, _, _ in generations],
        [length for _, length, _ in generations],
        [key for _, _, key in generations],
        cp_size=cp_size,
        cp_rank=cp_rank,
        min_split_tokens=min_split_tokens,
        alignment=alignment,
        context_replay_ends=replay_ends,
    )


def _covered_rows(plan, request):
    rows = []
    for rank_entries in plan.entries:
        entry = rank_entries[request]
        rows.extend(range(entry.start, entry.start + entry.length))
    return sorted(rows)


# Even and odd chunk boundaries; a group size that does not divide the chunk, and a large one.
@pytest.mark.parametrize("cp_size", [3, 8])
@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("length", [64, 1001])
def test_split_chunk_covers_every_row_once_with_aligned_interiors(cp_size, start, length):
    plan = _plan([(start, length, 5)], cp_size=cp_size, min_split_tokens=16)
    assert _covered_rows(plan, 0) == list(range(start, start + length))
    for rank_entries in plan.entries:
        entry = rank_entries[0]
        end = entry.start + entry.length
        if entry.length and entry.start != start:
            assert entry.start % 2 == 0
        if entry.length and end != start + length:
            assert end % 2 == 0
    # Near-equal slices: alignment moves each boundary by at most one row.
    rows = [rank_entries[0].length for rank_entries in plan.entries]
    assert max(rows) - min(rows) <= 3


def test_split_rotates_tail_with_request_key():
    tails = set()
    for key in range(4):
        plan = _plan([(0, 4096, key)], cp_size=4)
        tails.add(plan.logits_owners[0])
        tail_entry = plan.entries[plan.logits_owners[0]][0]
        assert tail_entry.start + tail_entry.length == 4096
    assert tails == {0, 1, 2, 3}


def test_short_chunks_run_whole_on_least_loaded_rank():
    contexts = [(0, 4000, 0), (0, 100, 1), (50, 300, 2), (10, 200, 3), (7, 5, 4)]
    # Recovery rows inside a short chunk do not split it.
    plan = _plan(contexts, cp_size=4, min_split_tokens=1024, replay_ends=[0, 0, 250, 10, 7])
    loads = plan.rank_num_rows
    assert sum(loads) == sum(length for _, length, _ in contexts)
    for request, (start, length, _) in enumerate(contexts[1:], start=1):
        owners = [rank for rank in range(4) if plan.entries[rank][request].length]
        assert len(owners) == 1
        assert plan.logits_owners[request] == owners[0]
        for rank in range(4):
            expected = length if rank == owners[0] else 0
            assert plan.entries[rank][request] == AttentionCpEntry(start, expected)
    # 4000 rows split into four, then 300, 200, 100 and 5 fill the lightest ranks.
    assert max(loads) - min(loads) <= 300


def test_generation_rows_are_replicated_with_rotating_logits_owner():
    plan = _plan([(0, 64, 0)], [(70, 1, 9), (90, 1, 10)], cp_size=4)
    for rank_entries in plan.entries:
        assert rank_entries[1:] == (AttentionCpEntry(70, 1), AttentionCpEntry(90, 1))
    assert plan.logits_owners[1:] == (1, 2)


@pytest.mark.parametrize("cp_rank", range(4))
def test_local_rows_and_logits_rows_follow_packed_group_batch(cp_rank):
    contexts = [(10, 40, 1), (0, 6, 2), (100, 33, 3)]
    generations = [(500, 1, 5)]
    plan = _plan(contexts, generations, cp_size=4, cp_rank=cp_rank, min_split_tokens=16)
    # Every rank derives the same placement.
    reference = _plan(contexts, generations, cp_size=4, min_split_tokens=16)
    assert (plan.entries, plan.logits_owners) == (reference.entries, reference.logits_owners)
    group_offsets = [0, 40, 46, 79]
    local = []
    for request, entry in enumerate(plan.local_entries):
        offset = group_offsets[request] + entry.start - plan.group_starts[request]
        local.extend(range(offset, offset + entry.length))
    ranges = plan.group_row_ranges()
    assert [row for begin, length in ranges for row in range(begin, begin + length)] == local
    assert len(local) == plan.num_local_rows

    for row in plan.local_logits_rows():
        group_row = local[row]
        request = max(r for r, offset in enumerate(group_offsets) if offset <= group_row)
        assert plan.logits_owners[request] == cp_rank
        assert group_row == group_offsets[request] + plan.group_lengths[request] - 1


def test_logits_gather_order_inverts_rank_major_concatenation():
    contexts = [(0, 64, key) for key in range(6)]
    plan = _plan(contexts, [(80, 1, 3)], cp_size=4)
    counts, order = plan.logits_gather_order()
    assert sum(counts) == plan.num_requests
    gathered = [
        request
        for rank in range(4)
        for request in range(plan.num_requests)
        if plan.logits_owners[request] == rank
    ]
    assert [gathered[index] for index in order] == list(range(plan.num_requests))


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="rank"):
        _plan([(0, 8, 0)], cp_size=2, cp_rank=2)
    with pytest.raises(ValueError, match="at least one row"):
        _plan([(0, 0, 0)])
    with pytest.raises(ValueError, match="nonnegative"):
        _plan([(-1, 8, 0)])
    # Recovery rows before or after the chunk, and one recovery end for two chunks.
    with pytest.raises(ValueError, match="recovery rows"):
        _plan([(10, 64, 0)], replay_ends=[9])
    with pytest.raises(ValueError, match="recovery rows"):
        _plan([(10, 64, 0)], replay_ends=[75])
    with pytest.raises(ValueError, match="recovery rows"):
        _plan([(10, 64, 0), (0, 8, 1)], replay_ends=[20])


# A 4-way first slice (256 rows) covers the recovery rows; an 8-way one (128) covers only one.
# Odd and even recovery ends probe the alignment round-up.
@pytest.mark.parametrize("cp_size", [4, 8])
@pytest.mark.parametrize("start", [0, 1])
@pytest.mark.parametrize("replay", [1, 139, 140, 141])
def test_recovery_rows_stay_in_the_first_slice(cp_size, start, replay):
    """The rank starting at the reconstruction boundary covers every recovery row."""
    length = 1024
    plan = _plan(
        [(start, length, 3)],
        cp_size=cp_size,
        min_split_tokens=1024,
        replay_ends=[start + replay],
    )
    assert _covered_rows(plan, 0) == list(range(start, start + length))
    first = [
        entries[0] for entries in plan.entries if entries[0].start == start and entries[0].length
    ]
    assert len(first) == 1
    assert first[0].start + first[0].length >= start + replay
    for entries in plan.entries:
        entry = entries[0]
        end = entry.start + entry.length
        if entry.length and entry.start != start:
            assert entry.start % 2 == 0
        if entry.length and end != start + length:
            assert end % 2 == 0
    # The other slices split the rows after the first one near-equally.
    rest = sorted(entries[0].length for entries in plan.entries if entries[0] is not first[0])
    assert rest[-1] - rest[0] <= 3
    # Recovery rows that the equal split's first slice covers change nothing.
    equal = _plan([(start, length, 3)], cp_size=cp_size, min_split_tokens=1024)
    (equal_first,) = [e[0] for e in equal.entries if e[0].start == start and e[0].length]
    if equal_first.start + equal_first.length >= start + replay:
        assert plan.entries == equal.entries


def test_recovery_reaching_the_chunk_end_runs_the_chunk_on_one_rank():
    plan = _plan([(0, 300, 2)], cp_size=4, min_split_tokens=16, replay_ends=[299])
    rows = [entries[0].length for entries in plan.entries]
    assert sorted(rows) == [0, 0, 0, 300]
    owner = rows.index(300)
    assert plan.logits_owners[0] == owner
    assert all(entries[0].start in (0, 300) for entries in plan.entries)
