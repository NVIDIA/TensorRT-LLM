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
"""Placement routing keeps the routing and the wire bytes of layouts without placements.

``_routing_before_placements`` restates the rules that ``AttentionPolicy.should_send``,
``MambaPolicy.should_send``, ``_owns_tp_fan_in`` and ``MambaPolicy.is_paired`` applied
before layer groups carried placements.
"""

import itertools
from dataclasses import replace

import msgpack
import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native import rank_info as rank_info_module
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    CacheKind,
    KVCachePageTable,
    LocalLayer,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.placement import (
    ATTENTION_PLACEMENT,
    DKV_PLACEMENT,
    HEAD_SHARDED_PLACEMENT,
    REPLICATED_PLACEMENT,
)

pytestmark = pytest.mark.cpu_only

TOTAL_STATE_HEADS = 16
HEAD_BYTES = 16


def _tp_per_dp(ri: RankInfo) -> int:
    return ri.tp_size // ri.dp_size if ri.attention.enable_attention_dp else ri.tp_size


def _mamba_tp(ri: RankInfo) -> tuple[int, int]:
    attention_dp = ri.attention.enable_attention_dp
    if ri.cp_size > 1:
        if attention_dp:
            return (ri.cp_size, ri.cp_rank) if ri.tp_size == 1 else (1, 0)
        return ri.tp_size * ri.cp_size, ri.tp_rank * ri.cp_size + ri.cp_rank
    if attention_dp:
        return 1, 0
    return ri.tp_size, ri.tp_rank


def _routing_before_placements(sender, receiver, kind, mapper_kind, sender_heads, peer_heads):
    def fan_in():
        ratio = max(1, _tp_per_dp(sender) // _tp_per_dp(receiver))
        return (sender.tp_rank % _tp_per_dp(sender)) % ratio == receiver.dp_rank % ratio

    if kind == CacheKind.PAGED:
        if mapper_kind == MapperKind.REPLICATED:
            return fan_in()
        dup = max(1, (sender_heads * _tp_per_dp(sender)) // (peer_heads * _tp_per_dp(receiver)))
        return dup <= 1 or receiver.dp_rank % dup == (sender.tp_rank % _tp_per_dp(sender)) % dup
    shards, rank = _mamba_tp(sender)
    peer_shards, peer_rank = _mamba_tp(receiver)
    owns = fan_in() if mapper_kind == MapperKind.REPLICATED or shards == 1 else True
    if shards <= peer_shards:
        paired = peer_rank // (peer_shards // shards) == rank
    else:
        paired = rank // (shards // peer_shards) == peer_rank
    return owns and paired


def _rank_info(name, *, tp, tp_rank, cp=1, cp_rank=0, adp=False, total_heads=8):
    mla = total_heads == 1
    kv_tp = 1 if adp else tp
    heads = -(-total_heads // kv_tp)
    info = RankInfo(
        instance_name=name,
        instance_rank=tp_rank * cp + cp_rank,
        tp_size=tp,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        cp_size=cp,
        cp_rank=cp_rank,
        dp_size=tp if adp else 1,
        dp_rank=tp_rank if adp else 0,
        attention=AttentionInfo(heads, 4, 8, 1, adp, mla),
    )
    info.page_table = _page_table(info, heads, kv_factor=1 if mla else 2)
    return info


def _page_table(info: RankInfo, heads: int, *, kv_factor: int) -> KVCachePageTable:
    """A paged layer with K/V and an index-K side cache, and a recurrent layer."""
    kv_bytes = heads * 4 * 8
    shards = _mamba_tp(info)[0]
    state_bytes = TOTAL_STATE_HEADS // shards * HEAD_BYTES
    paged = AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(0, 0)],
        kv_head_num_per_rank=heads,
        pool_views=[
            PoolView(
                pool_idx=0,
                buffer_entries=np.array(
                    [(0, i * kv_bytes, kv_bytes) for i in range(kv_factor)],
                    dtype=BUFFER_ENTRY_DTYPE,
                ),
                pool_role=frozenset({"key", "value"} if kv_factor == 2 else {"key"}),
                mapper_kind=MapperKind.HND,
                bytes_per_layer=kv_factor * kv_bytes,
                num_kv_heads=heads,
            ),
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(0, kv_factor * kv_bytes, 64)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"index_key"}),
                mapper_kind=MapperKind.REPLICATED,
                bytes_per_layer=64,
            ),
        ],
    )
    state = MambaLayerGroup(
        pool_group_idx=1,
        local_layers=[LocalLayer(1, 1)],
        pool_views=[
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(1, 0, state_bytes)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"ssm_state"}),
                mapper_kind=MapperKind.INDEXED,
                bytes_per_layer=state_bytes,
                bytes_per_head=HEAD_BYTES,
            ),
            PoolView(
                pool_idx=0,
                buffer_entries=np.array([(1, state_bytes, 8)], dtype=BUFFER_ENTRY_DTYPE),
                pool_role=frozenset({"side_state"}),
                mapper_kind=MapperKind.REPLICATED,
                bytes_per_layer=8,
            ),
        ],
    )
    pools = [
        PhysicalPoolGroup(
            pools=[
                PhysicalPool(
                    base_address=1 << 20, slot_bytes=kv_factor * kv_bytes + 64, num_slots=4
                )
            ]
        ),
        PhysicalPoolGroup(
            pools=[PhysicalPool(base_address=1 << 22, slot_bytes=state_bytes + 8, num_slots=2)]
        ),
    ]
    return KVCachePageTable(tokens_per_block=4, layer_groups=[paged, state], pool_groups=pools)


def _instance(name, *, tp, cp=1, adp=False, total_heads=8):
    return [
        _rank_info(name, tp=tp, tp_rank=t, cp=cp, cp_rank=c, adp=adp, total_heads=total_heads)
        for t, c in itertools.product(range(tp), range(cp))
    ]


def _with_builder_placements(info: RankInfo) -> RankInfo:
    """Set the placements that the page-table builder gives these layouts."""
    paged, state = info.page_table.layer_groups
    table = replace(
        info.page_table,
        layer_groups=[
            replace(paged, placement=ATTENTION_PLACEMENT),
            replace(
                state,
                placement=REPLICATED_PLACEMENT
                if _mamba_tp(info)[0] == 1
                else HEAD_SHARDED_PLACEMENT,
            ),
        ],
    )
    return replace(info, page_table=table)


_LAYOUTS = [
    dict(tp=tp, cp=cp, adp=adp)
    for tp, cp, adp in itertools.product((1, 2, 4, 8), (1, 2), (False, True))
    if not (adp and tp == 1 and cp == 1)
]


@pytest.mark.parametrize("total_heads", [1, 2, 8], ids=["mla", "gqa2", "gqa8"])
@pytest.mark.parametrize("builder_placements", [False, True], ids=["wire", "builder"])
def test_routing_matches_the_rules_before_placements(total_heads, builder_placements):
    compared = 0
    for ctx_layout, gen_layout in itertools.product(_LAYOUTS, repeat=2):
        if ctx_layout["cp"] > 1:
            continue  # Context Helix workers are not deployed; see the replay tests.
        senders = _instance("ctx", total_heads=total_heads, **ctx_layout)
        receivers = _instance("gen", total_heads=total_heads, **gen_layout)
        for sender in senders:
            local = _with_builder_placements(sender) if builder_placements else sender
            registrar = PeerRegistrar(local, KVRegionExtractorV1(local.page_table))
            for receiver in receivers:
                overlap = registrar.get_peer_overlap(receiver, receiver.dp_rank)
                if receiver.instance_rank in overlap.ranks:
                    registrar.register("gen", receiver.instance_rank, receiver)
                    compared += _compare_views(registrar, overlap, sender, receiver)
    assert compared > 1000


def _compare_views(registrar, overlap, sender, receiver) -> int:
    """Compare the send decision of every matched view with the rules before placements."""
    compared = 0
    local = registrar.self_rank_info
    for (lg, pi), _ in registrar.get_pool_mapping(receiver).items():
        group = local.page_table.layer_groups[lg]
        view = group.pool_views[pi]
        if (
            group.kind == CacheKind.STATE
            and receiver.cp_size > 1
            and (view.mapper_kind == MapperKind.REPLICATED or _mamba_tp(sender)[0] == 1)
        ):
            continue  # Placements change this case; test_placement_transfer checks it.
        expected = _routing_before_placements(
            sender,
            receiver,
            group.kind,
            view.mapper_kind,
            sender.attention.kv_heads_per_rank,
            receiver.attention.kv_heads_per_rank,
        )
        assert registrar.should_send_pool(overlap, receiver, lg, pi) == expected, (
            sender,
            receiver.instance_rank,
            lg,
            pi,
        )
        compared += 1
    return compared


def test_aux_election_matches_the_rule_before_placements():
    """One connected sender writes aux; it rotates by the receiver's DP rank like index-K views."""
    for ctx_layout, gen_layout in itertools.product(_LAYOUTS, repeat=2):
        if ctx_layout["cp"] > 1:
            continue
        # Only the context DP group that serves the request sends it.
        senders = [sender for sender in _instance("ctx", **ctx_layout) if sender.dp_rank == 0]
        for receiver in _instance("gen", **gen_layout):
            writers = []
            for sender in senders:
                registrar = PeerRegistrar(sender, KVRegionExtractorV1(sender.page_table))
                registrar.register("gen", receiver.instance_rank, receiver)
                overlap = registrar.get_peer_overlap(receiver, receiver.dp_rank)
                if receiver.instance_rank not in overlap.ranks:
                    continue
                sends = registrar.should_send_aux(receiver)
                if not receiver.attention.enable_attention_dp:
                    ratio = max(1, _tp_per_dp(sender) // _tp_per_dp(receiver))
                    assert sends == ((sender.tp_rank % _tp_per_dp(sender)) % ratio == 0)
                assert sends == registrar.should_send_pool(overlap, receiver, 0, 1)
                writers.append(sends)
            assert writers.count(True) == 1


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_default_layouts_keep_their_wire_bytes(layout):
    """Builder placements that equal the implied ones stay off the wire."""
    for info in _instance("gen", **layout):
        implied_bytes = info.to_bytes()
        assert b"placement" not in implied_bytes
        assert _with_builder_placements(info).to_bytes() == implied_bytes


def test_new_placements_reach_the_peer_and_not_an_older_release(monkeypatch):
    info = _rank_info("ctx", tp=4, tp_rank=1, total_heads=1)
    paged, state = info.page_table.layer_groups
    info.page_table.layer_groups = [replace(paged, placement=DKV_PLACEMENT), state]
    data = info.to_bytes()
    decoded = RankInfo.from_bytes(data)
    paged, state = decoded.page_table.layer_groups
    assert decoded.placement(paged) == DKV_PLACEMENT
    assert decoded.placement(state) == HEAD_SHARDED_PLACEMENT
    raw = msgpack.unpackb(data, strict_map_key=False)
    assert raw["layer_group_placements"] == {0: DKV_PLACEMENT.to_dict()}
    assert all("placement" not in group for group in raw["page_table"]["layer_groups"])
    # A release without placements reads the key as an unknown RankInfo field.
    monkeypatch.setattr(rank_info_module, "_PLACEMENTS_KEY", "a key that this release lacks")
    with pytest.raises(ValueError, match="does not define.*layer_group_placements"):
        RankInfo.from_bytes(data)
