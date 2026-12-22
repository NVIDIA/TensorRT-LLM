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
"""The placement arithmetic that every transfer rule reads."""

import itertools
import math

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.base.role_layout import RankTopology
from tensorrt_llm._torch.disaggregation.native.transfer import _at_pages
from tensorrt_llm._torch.disaggregation.resource.placement import (
    ATTENTION_PLACEMENT,
    DKV_PLACEMENT,
    HEAD_SHARDED_PLACEMENT,
    REPLICATED_PLACEMENT,
    EntryLayout,
    Placement,
    Shard,
    connected,
    connected_senders,
    entry_layout,
    heads_overlap,
    implied_placement,
    owns_replica,
    pages_overlap,
    pair_pages,
    request_group_size,
    shard_of,
    share_offsets,
    uncovered_part,
)
from tensorrt_llm.mapping import CpType, Mapping

pytestmark = pytest.mark.cpu_only


def _topology(tp: int, tp_rank: int, cp: int = 1, cp_rank: int = 0) -> RankTopology:
    return RankTopology(tp_size=tp, tp_rank=tp_rank, cp_size=cp, cp_rank=cp_rank)


def test_grid_flattens_tp_major_cp_minor():
    topology = _topology(4, 2, 3, 1)
    assert shard_of(topology, ("tp", "cp")) == Shard(12, 2 * 3 + 1)
    assert shard_of(topology, ("cp",)) == Shard(3, 1)
    assert shard_of(topology, ()) == Shard(1, 0)
    assert request_group_size(topology) == 12
    attention_dp = RankTopology(tp_size=4, tp_rank=2, dp_size=4, dp_rank=2, attention_dp=True)
    assert shard_of(attention_dp, ("tp",)) == Shard(1, 0)


def test_placement_rejects_unknown_or_repeated_dimensions():
    with pytest.raises(ValueError, match="at most once"):
        Placement(head_dims=("pp",))
    with pytest.raises(ValueError, match="at most once"):
        Placement(head_dims=("tp",), page_dims=("tp",))
    assert str(ATTENTION_PLACEMENT) == "heads over tp, pages over cp"
    assert str(REPLICATED_PLACEMENT) == "heads whole, pages whole"


def _find_overlap(self_val, peer_val, self_rank):
    """The connection rule along one dimension that ``connected`` replaces."""
    if self_val <= peer_val:
        overlap = peer_val // self_val
        return range(self_rank * overlap, self_rank * overlap + overlap)
    return range(self_rank // (self_val // peer_val), self_rank // (self_val // peer_val) + 1)


@pytest.mark.parametrize("count, peer_count", [(1, 4), (4, 1), (2, 8), (8, 2), (4, 4), (3, 6)])
def test_connected_equals_mains_overlap_rule(count, peer_count):
    for index in range(count):
        assert connected(Shard(count, index), peer_count) == _find_overlap(count, peer_count, index)


def test_connected_senders_stay_in_the_senders_request_group():
    sender = RankTopology(tp_size=8, tp_rank=5, dp_size=4, dp_rank=2, attention_dp=True)
    receiver = _topology(1, 0, 2, 1)
    senders = connected_senders(receiver, sender)
    assert [(s.tp_rank, s.cp_rank, s.dp_rank) for s in senders] == [(4, 0, 2), (5, 0, 2)]


@pytest.mark.parametrize("count, peer_count", [(2, 4), (4, 2), (3, 2), (8, 6), (5, 5)])
def test_pages_overlap_iff_a_global_page_is_held_by_both(count, peer_count):
    for index, peer_index in itertools.product(range(count), range(peer_count)):
        shared = any(
            g % count == index and g % peer_count == peer_index
            for g in range(math.lcm(count, peer_count))
        )
        assert pages_overlap(Shard(count, index), Shard(peer_count, peer_index)) == shared


@pytest.mark.parametrize("count, peer_count", [(1, 4), (4, 1), (2, 8), (8, 2), (4, 4)])
def test_heads_overlap_matches_interval_intersection(count, peer_count):
    for index, peer_index in itertools.product(range(count), range(peer_count)):
        local = set(range(index * peer_count, (index + 1) * peer_count))
        peer = set(range(peer_index * count, (peer_index + 1) * count))
        assert heads_overlap(Shard(count, index), Shard(peer_count, peer_index)) == bool(
            local & peer
        )


@pytest.mark.parametrize("senders, receivers", [(4, 1), (4, 2), (8, 2), (2, 4), (1, 4)])
def test_replica_election_picks_one_connected_sender(senders, receivers):
    window = max(1, senders // receivers)
    for receiver, key in itertools.product(range(receivers), range(3)):
        connected = (
            range(receiver * window, (receiver + 1) * window)
            if senders >= receivers
            else range(receiver * senders // receivers, receiver * senders // receivers + 1)
        )
        owners = [
            sender
            for sender in connected
            if owns_replica(
                _topology(senders, sender), _topology(receivers, receiver), ("tp",), key
            )
        ]
        assert len(owners) == 1


def test_replica_election_spans_tp_and_cp_windows():
    receiver = _topology(1, 0)
    owners = [
        (tp, cp)
        for tp, cp in itertools.product(range(2), range(4))
        if owns_replica(_topology(2, tp, 4, cp), receiver, ("tp", "cp"), receiver_dp_rank=5)
    ]
    assert owners == [divmod(5 % 8, 4)]


def test_implied_placements_are_mains_implicit_rules():
    assert implied_placement(CacheKind.PAGED, attention_dp=False, tp_size=4) == ATTENTION_PLACEMENT
    assert implied_placement(CacheKind.STATE, attention_dp=False, tp_size=4) == (
        HEAD_SHARDED_PLACEMENT
    )
    assert implied_placement(CacheKind.STATE, attention_dp=True, tp_size=1) == (
        HEAD_SHARDED_PLACEMENT
    )
    assert implied_placement(CacheKind.STATE, attention_dp=True, tp_size=4) == REPLICATED_PLACEMENT


def test_placements_match_when_they_differ_only_in_single_rank_dimensions():
    plain_tp = _topology(4, 1)
    assert HEAD_SHARDED_PLACEMENT.matches(ATTENTION_PLACEMENT, plain_tp)
    helix = _topology(1, 0, 4, 2)
    assert not HEAD_SHARDED_PLACEMENT.matches(ATTENTION_PLACEMENT, helix)
    assert not DKV_PLACEMENT.matches(ATTENTION_PLACEMENT, plain_tp)
    assert ATTENTION_PLACEMENT.whole_heads() == Placement(head_dims=(), page_dims=("cp",))


def test_placement_round_trips_through_dict():
    placement = Placement(head_dims=("cp",), page_dims=("tp",))
    assert Placement.from_dict(placement.to_dict()) == placement


def _main_head_indices(self_heads, peer_heads, self_kv_heads, peer_kv_heads):
    """The HND head offsets that ``share_offsets`` replaces."""
    if self_heads.count == peer_heads.count:
        return 0, 0
    if self_heads.count < peer_heads.count:
        total = self_kv_heads * self_heads.count
        return (peer_heads.index * total) // peer_heads.count % self_kv_heads, 0
    total = peer_kv_heads * peer_heads.count
    return 0, (self_heads.index * total) // self_heads.count % peer_kv_heads


def _main_mamba_offsets(self_count, peer_count, self_index, peer_index, transfer_bytes):
    """The recurrent-state offsets that ``share_offsets`` replaces."""
    if self_count == peer_count:
        return 0, 0
    ratio = max(self_count, peer_count) // min(self_count, peer_count)
    if self_count < peer_count:
        return (peer_index % ratio) * transfer_bytes, 0
    return 0, (self_index % ratio) * transfer_bytes


@pytest.mark.parametrize("total_heads", [1, 2, 6, 8])
@pytest.mark.parametrize("count, peer_count", [(1, 4), (4, 1), (2, 8), (8, 2), (4, 4), (2, 4)])
def test_share_offsets_equal_mains_head_and_state_offsets(total_heads, count, peer_count):
    local_heads = max(1, -(-total_heads // count))
    peer_heads = max(1, -(-total_heads // peer_count))
    for index, peer_index in itertools.product(range(count), range(peer_count)):
        local, peer = Shard(count, index), Shard(peer_count, peer_index)
        assert share_offsets(
            local, peer, local_units=local_heads, peer_units=peer_heads
        ) == _main_head_indices(local, peer, local_heads, peer_heads)
        if total_heads % max(count, peer_count) == 0:
            # Recurrent shards never duplicate: offsets in bytes of the finer share.
            unit = 3
            assert share_offsets(
                local, peer, local_units=local_heads * unit, peer_units=peer_heads * unit
            ) == _main_mamba_offsets(
                count, peer_count, index, peer_index, min(local_heads, peer_heads) * unit
            )


@pytest.mark.parametrize(
    "layout",
    [
        EntryLayout(Shard(1, 0)),
        EntryLayout(Shard(4, 0)),
        EntryLayout(Shard(4, 3)),
        EntryLayout(Shard(1, 0), pages_per_entry=4),
        EntryLayout(Shard(3, 1), pages_per_entry=1),
    ],
)
def test_entry_layout_counts_and_spans(layout):
    for num_pages in range(0, 20):
        shard = layout.page_shard
        held = [g for g in range(num_pages) if g % shard.count == shard.index]
        assert layout.held_pages(num_pages) == len(held)
        entries = math.ceil(len(held) / layout.pages_per_entry)
        assert layout.num_entries(num_pages) == entries
        assert layout.complete_entries(num_pages) == len(held) // layout.pages_per_entry
        assert num_pages in layout.prompt_lengths_with(entries)
        all_entries = np.arange(entries + 2)
        assert layout.valid_pages(all_entries, num_pages) == len(held)
        if held:
            entry, offset, holds = layout.locate(np.array(held))
            assert holds.all()
            np.testing.assert_array_equal(layout.global_pages(entry, offset), held)
        for start, end in itertools.combinations(range(num_pages + 1), 2):
            completed = range(entries)[layout.entries_completed(start, end, num_pages)]
            for entry in range(entries):
                pages = held[entry * layout.pages_per_entry : (entry + 1) * layout.pages_per_entry]
                assert (entry in completed) == (start <= pages[-1] < end)


def _old_pairing(src, dst, start):
    """The ordinal pairing that ``pair_pages`` replaces, for single-page, undealt tables."""
    mask = (src >= 0) & (dst >= 0)
    mask[:start] = False
    idx = np.flatnonzero(mask)
    return src[idx], dst[idx]


def test_pairing_equals_mains_ordinal_intersection_by_default():
    rng = np.random.default_rng(0)
    layout = EntryLayout(Shard(1, 0))
    for size in range(0, 12):
        for _ in range(10):
            src = np.where(rng.random(size) < 0.3, -1, rng.integers(0, 100, size))
            dst = np.where(rng.random(size) < 0.3, -1, rng.integers(0, 100, size))
            start = int(rng.integers(0, size + 1))
            pairs = pair_pages(src, layout, dst, layout, end_page=size, first_page=start)
            old_src, old_dst = _old_pairing(src, dst, start)
            np.testing.assert_array_equal(pairs.src_slots, old_src)
            np.testing.assert_array_equal(pairs.dst_slots, old_dst)


@pytest.mark.parametrize("cp", [2, 3, 4])
def test_pairing_to_helix_receiver_equals_strided_source(cp):
    num_pages = 11
    src = np.arange(100, 100 + num_pages)
    for cp_rank in range(cp):
        dst_layout = EntryLayout(Shard(cp, cp_rank))
        dst = np.arange(dst_layout.num_entries(num_pages))
        pairs = pair_pages(src, EntryLayout(Shard(1, 0)), dst, dst_layout, end_page=num_pages)
        np.testing.assert_array_equal(pairs.src_slots, src[cp_rank::cp])
        np.testing.assert_array_equal(pairs.dst_slots, dst)
        np.testing.assert_array_equal(pairs.global_pages, np.arange(cp_rank, num_pages, cp))


def test_pairing_rejects_tables_of_different_prompts():
    layout = EntryLayout(Shard(1, 0))
    with pytest.raises(ValueError, match="different prompts"):
        pair_pages(np.arange(3), layout, np.arange(4), layout, end_page=4)


def test_pairing_offsets_pages_inside_multi_page_entries():
    src_layout = EntryLayout(Shard(1, 0), pages_per_entry=1)
    dst_layout = EntryLayout(Shard(1, 0), pages_per_entry=4)
    pairs = pair_pages(np.arange(10, 16), src_layout, np.array([7, 9]), dst_layout, end_page=6)
    np.testing.assert_array_equal(pairs.global_pages, np.arange(6))
    np.testing.assert_array_equal(pairs.src_slots, np.arange(10, 16))
    np.testing.assert_array_equal(pairs.src_offsets, np.zeros(6))
    np.testing.assert_array_equal(pairs.dst_slots, [7, 7, 7, 7, 9, 9])
    np.testing.assert_array_equal(pairs.dst_offsets, [0, 1, 2, 3, 0, 1])


def test_uncovered_part_names_pages_outside_the_connected_senders():
    receiver = _topology(2, 0, 2, 0)
    senders = connected_senders(receiver, _topology(4, 0))
    assert [sender.tp_rank for sender in senders] == [0, 1]
    assert uncovered_part(senders, DKV_PLACEMENT, receiver, ATTENTION_PLACEMENT) == "pages 2 mod 4"
    every_sender = [_topology(4, rank) for rank in range(4)]
    assert (
        uncovered_part(every_sender, DKV_PLACEMENT, _topology(1, 0, 2, 1), ATTENTION_PLACEMENT)
        is None
    )


def _ulysses(tp, cp, rank):
    return Mapping(
        world_size=tp * cp, rank=rank, tp_size=tp, cp_size=cp, cp_config={"cp_type": CpType.ULYSSES}
    )


def test_attention_ranks_fold_ulysses_cp_into_tp():
    for rank in range(8):
        mapping = _ulysses(2, 4, rank)
        assert mapping.attn_tp_size == 8
        assert mapping.attn_tp_rank == mapping.tp_rank * 4 + mapping.cp_rank
        assert (mapping.attn_cp_size, mapping.attn_cp_rank) == (1, 0)
    helix = Mapping(world_size=4, rank=3, tp_size=2, cp_size=2, cp_config={"cp_type": CpType.HELIX})
    assert (helix.attn_tp_rank, helix.attn_cp_rank) == (helix.tp_rank, helix.cp_rank)


def test_attention_ranks_reject_an_overridden_split():
    mapping = Mapping(
        world_size=4,
        rank=1,
        tp_size=1,
        cp_size=4,
        cp_config={"cp_type": CpType.HELIX},
        attn_tp_size=4,
        attn_cp_size=1,
    )
    with pytest.raises(ValueError, match="override"):
        _ = mapping.attn_tp_rank


def test_uncovered_part_names_heads_outside_the_connected_senders():
    receiver = _topology(2, 0)
    sender = Placement(head_dims=("tp",))
    narrow = [_topology(4, 0)]
    assert uncovered_part(narrow, sender, receiver, ATTENTION_PLACEMENT) == (
        "head shard 0 of 2 in pages 0 mod 1"
    )
    assert uncovered_part([_topology(4, 0), _topology(4, 1)], sender, receiver, sender) is None


def test_entry_layout_rejects_ledger_blocks_of_partial_pages():
    with pytest.raises(ValueError, match="do not hold whole pages"):
        entry_layout(
            HEAD_SHARDED_PLACEMENT, _topology(1, 0), ledger_tokens_per_block=6, tokens_per_page=4
        )


def test_page_offsets_need_a_page_stride():
    """A mapper that copies whole entries cannot move to a page inside an entry."""
    with pytest.raises(ValueError, match="copies whole entries"):
        _at_pages(None, np.array([0, 1]), None)
