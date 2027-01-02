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
"""Draft head placement, peer compatibility and physical K/V page transfers."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import TokenRange
from tensorrt_llm._torch.disaggregation.base.region import MemRegionGroup
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.native.transfer import KVSendTask, RecvReqInfo, Sender
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import (
    KVRegionExtractorV1,
    build_page_table_from_manager,
)
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    DisaggDraftLayout,
    KVCachePageTable,
    LocalLayer,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.utils import (
    get_pool_view_slot_bytes,
    is_standalone_draft_group,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.runtime.kv_cache_manager_v2 import AttnLifeCycle, BufferId, CacheTier

pytestmark = pytest.mark.cpu_only

DRAFT_HEADS = 4
DRAFT_BASE = 0x100000
BYTES_PER_HEAD = 128


def _group(
    *,
    cp_as_tp: bool,
    total_heads=DRAFT_HEADS,
    heads=1,
    bytes_per_layer: int = 4096,
    layer_id=1,
    window=2048,
) -> AttentionLayerGroup:
    views = [
        PoolView(
            pool_idx=0,
            buffer_entries=np.array(
                [(0, plane * bytes_per_layer, bytes_per_layer)], dtype=BUFFER_ENTRY_DTYPE
            ),
            pool_role=frozenset({role}),
            bytes_per_layer=bytes_per_layer,
            num_kv_heads=heads,
        )
        for plane, role in enumerate(("key", "value"))
    ]
    return AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(local_layer_id=0, global_layer_id=layer_id)],
        pool_views=views,
        kv_head_num_per_rank=heads,
        cp_as_tp=cp_as_tp,
        total_kv_head_num=total_heads if cp_as_tp else None,
        draft_window_size=window if cp_as_tp else None,
    )


def _page_table(group: AttentionLayerGroup, tokens_per_block: int = 32) -> KVCachePageTable:
    pool = PhysicalPool(
        base_address=DRAFT_BASE,
        slot_bytes=sum(get_pool_view_slot_bytes(view) for view in group.pool_views),
        num_slots=2,
    )
    return KVCachePageTable(
        tokens_per_block=tokens_per_block,
        layer_groups=[group],
        pool_groups=[PhysicalPoolGroup(pools=[pool])],
    )


def test_plain_attention_group_serializes_without_draft_keys() -> None:
    group = _group(cp_as_tp=False)
    data = group.to_dict()

    assert not {"cp_as_tp", "total_kv_head_num", "draft_window_size"} & data.keys()
    restored = AttentionLayerGroup.from_dict(data)
    assert not is_standalone_draft_group(restored)
    assert restored.total_kv_head_num is None


def test_standalone_draft_group_round_trips() -> None:
    restored = AttentionLayerGroup.from_dict(_group(cp_as_tp=True).to_dict())

    assert restored.total_kv_head_num == DRAFT_HEADS
    assert restored.draft_window_size == 2048
    assert is_standalone_draft_group(restored)
    assert not is_standalone_draft_group(MambaLayerGroup(pool_group_idx=0))


def _rank_info(
    *, tp=1, tp_rank=0, cp=1, cp_rank=0, attention_dp=False, page_table=None, head_tp=None
):
    return RankInfo(
        instance_name="gen" if cp > 1 or attention_dp else "ctx",
        instance_rank=tp_rank * cp + cp_rank,
        tp_size=tp,
        tp_rank=tp_rank,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[2],
        sender_endpoints=[],
        self_endpoint="",
        transfer_engine_info=b"",
        dp_size=tp if attention_dp else 1,
        dp_rank=tp_rank if attention_dp else 0,
        cp_size=cp,
        cp_rank=cp_rank,
        attention=AttentionInfo(
            kv_heads_per_rank=1,
            tokens_per_block=32,
            dims_per_head=576,
            element_bytes=1,
            enable_attention_dp=attention_dp,
            is_mla=True,
        ),
        page_table=page_table,
        head_tp=head_tp,
    )


def _transfer_table(width, *, cp=1, draft_layer_id=1):
    # The target stripes pages across ranks. Each draft head keeps all positions.
    heads = DRAFT_HEADS // width
    draft = _group(
        cp_as_tp=True, heads=heads, bytes_per_layer=BYTES_PER_HEAD * heads, layer_id=draft_layer_id
    )
    table = _page_table(draft, tokens_per_block=32 * cp)
    target = _group(cp_as_tp=False, layer_id=0)
    target.pool_group_idx = 1
    target.pool_views[1].pool_role = frozenset({"index_key"})
    target.pool_views[1].mapper_kind = MapperKind.REPLICATED
    table.layer_groups.append(target)
    table.pool_groups.append(
        PhysicalPoolGroup(pools=[PhysicalPool(base_address=0x200000, slot_bytes=8192, num_slots=2)])
    )
    return table


def _check_draft_copy(registrar, peer, plane, shared):
    key = (0, plane)
    mapper = registrar.get_kv_map(peer, key, key)
    src = registrar.self_extractor.extract(np.array([0]), *key)
    dst = registrar.peer_extractor(peer.instance_name, peer.instance_rank).extract(
        np.array([1]), *key
    )
    pair = mapper.map(src, dst)
    # Slot 0 at the sender maps to slot 1 at the receiver. Each slot holds K then V.
    for region, slot, width in (
        (pair.src, 0, registrar.self_rank_info.tp_size),
        (pair.dst, 1, peer.cp_size),
    ):
        local_heads = DRAFT_HEADS // width
        offset = (2 * slot + plane) * local_heads + min(shared) % local_heads
        np.testing.assert_array_equal(region.memory.ptrs, [DRAFT_BASE + BYTES_PER_HEAD * offset])
        assert region.memory.bytes_per_region == len(shared) * BYTES_PER_HEAD


@pytest.mark.parametrize(
    "ctx_size, dp, cp",
    [
        pytest.param(2, 2, 1, id="attention-dp"),
        pytest.param(2, 1, 2, id="equal-widths"),
        pytest.param(2, 1, 4, id="fan-out"),
        pytest.param(4, 2, 2, id="helix-dp-fan-in"),
    ],
)
def test_request_group_receives_target_pages_draft_heads_and_aux(ctx_size, dp, cp):
    def head_range(rank, width):
        count = DRAFT_HEADS // width
        return range(rank * count, (rank + 1) * count)

    senders = []
    for rank in range(ctx_size):
        ctx = _rank_info(
            tp=ctx_size,
            tp_rank=rank,
            head_tp=(ctx_size, rank),
            page_table=_transfer_table(ctx_size),
        )
        ctx.dkv_size = ctx_size
        senders.append(PeerRegistrar(ctx, KVRegionExtractorV1(ctx.page_table)))

    group = dp - 1
    for h in range(cp):
        peer = _rank_info(
            tp=dp,
            tp_rank=group,
            cp=cp,
            cp_rank=h,
            attention_dp=dp > 1,
            page_table=_transfer_table(cp, cp=cp),
            head_tp=(cp, h),
        )
        peer = RankInfo.from_bytes(peer.to_bytes())
        receiver = PeerRegistrar(peer, KVRegionExtractorV1(peer.page_table))
        dst_heads = set(head_range(h, cp))
        for rank, sender in enumerate(senders):
            ctx = RankInfo.from_bytes(sender.self_rank_info.to_bytes())
            assert ctx.dkv_size == ctx_size
            sender.register(peer.instance_name, peer.instance_rank, peer)
            receiver.register(ctx.instance_name, ctx.instance_rank, ctx)
            overlap = sender.get_peer_overlap(peer, group)
            assert overlap.ranks == list(range(group * cp, (group + 1) * cp))
            assert receiver.get_peer_overlap(ctx, 0).ranks == list(range(ctx_size))
            assert sender.should_send_aux(peer) == (rank == 0)

            shared = dst_heads.intersection(head_range(rank, ctx_size))
            shares_pages = rank % min(ctx_size, cp) == h % min(ctx_size, cp)
            for plane in (0, 1):
                assert sender.should_send_pool(overlap, peer, 1, plane) == shares_pages
                assert sender.should_send_pool(overlap, peer, 0, plane) == bool(shared)
                if shared:
                    _check_draft_copy(sender, peer, plane, shared)


def test_registration_rejects_different_standalone_draft_layer_ids() -> None:
    ctx = _rank_info(tp=2, head_tp=(2, 0), page_table=_transfer_table(2))
    ctx.dkv_size = 2
    gen = _rank_info(cp=2, head_tp=(2, 0), page_table=_transfer_table(2, cp=2, draft_layer_id=2))
    ctx.num_draft_layers = gen.num_draft_layers = 1

    for local, peer in ((ctx, gen), (gen, ctx)):
        registrar = PeerRegistrar(local, KVRegionExtractorV1(local.page_table))
        with pytest.raises(ValueError, match="Standalone draft layer IDs differ"):
            registrar.register(peer.instance_name, peer.instance_rank, peer)


def test_pipeline_stage_can_receive_only_its_target_layer() -> None:
    ctx = _rank_info(head_tp=(1, 0), page_table=_transfer_table(1))
    # The first pipeline stage owns the target. The other stage owns the draft.
    stage = _transfer_table(1)
    stage.layer_groups.pop(0)
    gen = _rank_info(page_table=stage)
    gen.instance_name = "gen"
    gen.pp_size = 2
    gen.layer_num_per_pp = [1, 1]

    registrar = PeerRegistrar(ctx, KVRegionExtractorV1(ctx.page_table))
    registrar.register(gen.instance_name, gen.instance_rank, gen)
    assert registrar.get_pool_mapping(gen) == {(1, 0): (0, 0), (1, 1): (0, 1)}


def test_helix_receives_one_target_page_and_both_draft_positions() -> None:
    """Replay the sender's writes into CPU buffers for the second Helix rank."""

    def buffers(table: KVCachePageTable) -> tuple[np.ndarray, np.ndarray]:
        draft, target = [group.pools[0] for group in table.pool_groups]
        target.base_address = draft.base_address + 2 * draft.slot_bytes
        data = np.zeros(2 * (draft.slot_bytes + target.slot_bytes), dtype=np.uint8)
        return data, data.reshape(-1, 2 * BYTES_PER_HEAD)[:4]

    ctx = _rank_info(tp=2, tp_rank=1, head_tp=(2, 1), page_table=_transfer_table(2))
    ctx.dkv_size = 2
    gen = _rank_info(cp=2, cp_rank=1, head_tp=(2, 1), page_table=_transfer_table(2, cp=2))
    source, draft = buffers(ctx.page_table)
    target, received = buffers(gen.page_table)
    draft[:] = np.arange(1, 5)[:, None]
    target_start = draft.nbytes
    target_bytes = ctx.page_table.pool_groups[1].pools[0].slot_bytes
    source[target_start : target_start + target_bytes] = 5

    sender = object.__new__(Sender)
    sender._shutdown = True
    sender._sessions_lock = threading.Lock()
    sender._registrar = PeerRegistrar(ctx, KVRegionExtractorV1(ctx.page_table))
    sender._registrar.register(
        gen.instance_name, gen.instance_rank, RankInfo.from_bytes(gen.to_bytes())
    )
    chunk = Chunk(
        [np.array([0, 1]), np.array([-1, 0])],
        [group.kind for group in ctx.page_table.layer_groups],
        TokenRange(0, 64),
        True,
    )
    task = KVSendTask(chunk, DisaggregatedParams(disagg_request_id=7), 0, 64)
    task._unique_rid = 7
    request = RecvReqInfo(1, "gen", 1, [np.array([1, 0]), np.array([0])], 7)
    writes = sender._build_kv_write_meta(task, request)
    for src, dst, length in zip(writes.src_ptrs, writes.dst_ptrs, writes.sizes, strict=True):
        start, end = dst - DRAFT_BASE, dst - DRAFT_BASE + length
        assert not target[start:end].any()
        target[start:end] = source[src - DRAFT_BASE : src - DRAFT_BASE + length]
    np.testing.assert_array_equal(received, draft[[2, 3, 0, 1]])
    np.testing.assert_array_equal(target[target_start:], source[target_start:])


def test_validate_peer_compatible_accepts_matching_draft_groups() -> None:
    local = _page_table(_group(cp_as_tp=True))
    # Different page sizes can have the same byte count per token.
    peer_64 = _page_table(_group(cp_as_tp=True, bytes_per_layer=8192), tokens_per_block=64)
    AttentionPolicy.validate_peer_compatible(local, peer_64, 32, 64)
    # Plain groups skip the draft layout check.
    AttentionPolicy.validate_peer_compatible(
        _page_table(_group(cp_as_tp=False)), _page_table(_group(cp_as_tp=False, bytes_per_layer=1))
    )


@pytest.mark.parametrize(
    ("peer_group", "match"),
    [
        (_group(cp_as_tp=False), "disagree on standalone draft storage"),
        (_group(cp_as_tp=True, total_heads=2), "different global KV head counts"),
        (_group(cp_as_tp=True, window=1024), "different drafter history windows"),
        (_group(cp_as_tp=True, bytes_per_layer=2048), "draft KV dtype"),
    ],
)
def test_validate_peer_compatible_rejects_mismatched_draft_groups(peer_group, match) -> None:
    local = _page_table(_group(cp_as_tp=True))

    with pytest.raises(ValueError, match=match):
        AttentionPolicy.validate_peer_compatible(local, _page_table(peer_group), 32, 32)


@pytest.mark.parametrize("window", [0, None])
def test_draft_peer_requires_a_positive_window(window):
    data = _group(cp_as_tp=True).to_dict()
    data["draft_window_size"] = window
    with pytest.raises(ValueError, match="positive history window"):
        AttentionLayerGroup.from_dict(data)


@pytest.mark.parametrize(
    "head_tp, message",
    [(None, "head TP"), ((2, 0), "exactly one owner"), ((8, 0), "exactly one owner")],
)
def test_registration_requires_one_owner_per_draft_head(head_tp, message):
    table = _page_table(_group(cp_as_tp=True))
    sender = _rank_info(tp=DRAFT_HEADS, head_tp=(DRAFT_HEADS, 0), page_table=table)
    receiver = _rank_info(cp=DRAFT_HEADS, head_tp=head_tp, page_table=table)
    with pytest.raises(ValueError, match=message):
        PeerRegistrar(sender, KVRegionExtractorV1(table)).register("gen", 0, receiver)


def test_registration_rejects_duplicate_draft_owners_with_valid_head_counts() -> None:
    table = _page_table(_group(cp_as_tp=True, total_heads=1))
    receiver = _rank_info(cp=1, head_tp=(1, 0), page_table=table)
    sender = _rank_info(tp=2, tp_rank=1, head_tp=(1, 0), page_table=table)
    with pytest.raises(ValueError, match="exactly one owner"):
        PeerRegistrar(receiver, KVRegionExtractorV1(table)).register("ctx", 1, sender)


def _draft_manager(expansion):
    heads = DRAFT_HEADS // expansion
    page_bytes = 64 * heads * 64 * 2
    buffers = [BufferId(layer, role) for layer in (2, 3) for role in (Role.KEY, Role.VALUE)]
    variant = SimpleNamespace(
        layer_group_id=0,
        coalesced_buffers=[
            SimpleNamespace(buffer_ids=buffers, single_buffer_size=expansion * page_bytes)
        ],
    )
    pool = SimpleNamespace(
        base_address=DRAFT_BASE,
        slot_bytes=len(buffers) * expansion * page_bytes,
        storage_medium=CacheTier.GPU_MEM,
    )
    desc = SimpleNamespace(
        pool_group_index=0, num_slots=3, pools=[pool], slot_desc=SimpleNamespace(variants=[variant])
    )

    class DraftManager(KVCacheManagerV2):
        def get_disagg_global_layer_ids(self, layer_group_id: int) -> list[int]:
            return [61, 62]

        def get_draft_page_indices(self, layer: int, slots: list[int]) -> list[int]:
            return [
                slot * len(buffers) * expansion + i if slot >= 0 else -1
                for slot in slots
                for i in range(expansion)
            ]

        def get_disagg_draft_layout(self) -> DisaggDraftLayout:
            return DisaggDraftLayout(
                layer_ids=frozenset({2, 3}),
                num_kv_heads=np.int64(DRAFT_HEADS),
                window_size=np.int64(2048),
                pages_per_block=expansion,
            )

    manager = object.__new__(DraftManager)
    manager.tokens_per_block = 64
    life_cycles = {0: AttnLifeCycle(window_size=4096, num_sink_blocks=0)}
    manager.impl = SimpleNamespace(
        init_config=SimpleNamespace(tokens_per_block=64 * expansion, layers=[None] * 4),
        get_group_life_cycle=life_cycles.__getitem__,
        pool_group_descs=[desc],
        buffer_grouping=[buffers],
    )
    manager.pp_layers = [0]
    manager.layer_offsets = {0: 0, 61: 2, 62: 3}
    manager.num_kv_heads_per_layer = [1, 0, heads, heads]
    return manager


@pytest.mark.parametrize("expansion", [1, 4])
def test_draft_transfer_preserves_each_physical_page(expansion):
    """Both K and V include the partial final page of each local head."""
    manager = _draft_manager(expansion)
    page_bytes = 64 * (DRAFT_HEADS // expansion) * 64 * 2
    table = build_page_table_from_manager(manager)
    (group,) = RankInfo.from_bytes(_rank_info(page_table=table).to_bytes()).page_table.layer_groups
    assert isinstance(group, AttentionLayerGroup)
    assert is_standalone_draft_group(group)
    assert group.total_kv_head_num == DRAFT_HEADS
    assert group.sliding_window_size == 4096
    assert group.draft_window_size == 2048
    assert [layer.global_layer_id for layer in group.local_layers] == [61, 62]
    # Slot 2 follows two slots of four buffers each. The last page uses slot 0.
    first_page = 2 * 4 * expansion
    indices = np.array([*range(first_page, first_page + expansion), 0])
    extractor = KVRegionExtractorV1(table)
    assert len(group.pool_views) == 2
    for plane, view in enumerate(group.pool_views):
        assert len(view.buffer_entries) == 2
        assert get_pool_view_slot_bytes(view) == 2 * page_bytes
        regions = extractor.extract(indices, 0, plane).memory
        assert isinstance(regions, MemRegionGroup)
        assert regions.bytes_per_region == page_bytes
        for layer, entry in enumerate(view.buffer_entries):
            expected = DRAFT_BASE + (indices + (2 * layer + plane) * expansion) * page_bytes
            np.testing.assert_array_equal(regions.ptrs + entry["offset"], expected)


def test_draft_registration_requires_page_mapping() -> None:
    manager = _draft_manager(expansion=1)
    manager.get_draft_page_indices = None
    with pytest.raises(ValueError, match="physical page mapping"):
        build_page_table_from_manager(manager)


def test_draft_pages_must_cover_the_ledger_block():
    manager = _draft_manager(expansion=4)
    manager.impl.init_config.tokens_per_block *= 2
    with pytest.raises(ValueError, match="all positions"):
        build_page_table_from_manager(manager)
