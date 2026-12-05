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

import threading
from types import SimpleNamespace
from unittest.mock import ANY, Mock

import numpy as np
import pytest

import tensorrt_llm._torch.disaggregation.native.peer as peer_module
from tensorrt_llm._torch.disaggregation.base.region import MemRegionGroup, SpecRegion
from tensorrt_llm._torch.disaggregation.native.auxiliary import (
    AuxBufferMeta,
    build_aux_transfer_layout,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import (
    AttentionPolicy,
    HNDHeadMismatchMapper,
    IntactMapper,
    NHDHeadMismatchMapper,
    ReplicatedMapper,
    RingMapper,
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import (
    ConvStateMismatchMapper,
    MambaHeadMatchMapper,
    MambaPolicy,
)
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap, PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    NATIVE_TRANSFER_PROTOCOL_VERSION,
    RankInfo,
)
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    MAMBA_CONV_ROLE,
    MAMBA_SSM_ROLE,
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

pytestmark = pytest.mark.cpu_only


def make_page_table(
    pool_ptrs=None, block_bytes=None, global_layer_ids=None, mamba_tp=2, kv_heads=2
):
    """Create a KVCachePageTable for testing.

    ``mamba_tp`` is the TP degree the synthetic recurrent-state group is
    sharded for: per-rank sizes are the ``mamba_tp`` shard of a fixed global
    state, so page tables built for different TP degrees stay
    peer-compatible under MambaPolicy's global (TP-aggregated) size check.
    Pass the rank's effective mamba TP (``make_rankinfo`` defaults to
    ``tp_size=2``).
    """
    if pool_ptrs is None:
        pool_ptrs = [1234]
    if block_bytes is None:
        block_bytes = [1024]
    if global_layer_ids is None:
        global_layer_ids = [0, 1]

    local_layers = [
        LocalLayer(local_layer_id=i, global_layer_id=gid) for i, gid in enumerate(global_layer_ids)
    ]
    # Build buffer entries: K + V per local layer, sized so the layers fill
    # the pool slot (keeps entry geometry consistent with slot_bytes).
    pool_views = []
    for pi, bs in enumerate(block_bytes):
        buffer_size = bs // (len(global_layer_ids) * 2)
        entries = []
        for i in range(len(global_layer_ids)):
            base_offset = i * buffer_size * 2
            entries.append((i, base_offset, buffer_size))
            entries.append((i, base_offset + buffer_size, buffer_size))
        pool_views.append(
            PoolView(
                pool_idx=pi,
                buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE),
                num_kv_heads=kv_heads,
            )
        )
    physical_pools = [
        PhysicalPool(base_address=ptr, slot_bytes=bs, num_slots=128)
        for ptr, bs in zip(pool_ptrs, block_bytes)
    ]

    attn_lg = AttentionLayerGroup(
        pool_group_idx=0,
        kv_head_num_per_rank=kv_heads,
        sliding_window_size=None,
        local_layers=local_layers,
        pool_views=pool_views,
    )
    conv_slot_bytes = 4096 // mamba_tp
    ssm_slot_bytes = 8192 // mamba_tp
    sorted_lids = [0, 1]
    mamba_local_layers = [
        LocalLayer(local_layer_id=0, global_layer_id=100),
        LocalLayer(local_layer_id=1, global_layer_id=101),
    ]
    mamba_pool_views = [
        PoolView(
            pool_idx=0,
            buffer_entries=np.array(
                [(lid, 0, conv_slot_bytes) for lid in sorted_lids], dtype=BUFFER_ENTRY_DTYPE
            ),
            pool_role=MAMBA_CONV_ROLE,
            mapper_kind=MapperKind.SECTIONED,
            bytes_per_layer=conv_slot_bytes,
            section_bytes=[1024 // mamba_tp, 512 // mamba_tp, 512 // mamba_tp],
        ),
        PoolView(
            pool_idx=1,
            buffer_entries=np.array(
                [(lid, 0, ssm_slot_bytes) for lid in sorted_lids], dtype=BUFFER_ENTRY_DTYPE
            ),
            pool_role=MAMBA_SSM_ROLE,
            mapper_kind=MapperKind.INDEXED,
            bytes_per_layer=ssm_slot_bytes,
            bytes_per_head=64,
        ),
    ]
    mamba_lg = MambaLayerGroup(
        pool_group_idx=1,
        local_layers=mamba_local_layers,
        pool_views=mamba_pool_views,
    )
    conv_pool = PhysicalPool(base_address=0xA000, slot_bytes=conv_slot_bytes, num_slots=128)
    ssm_pool = PhysicalPool(base_address=0xB000, slot_bytes=ssm_slot_bytes, num_slots=128)
    pool_groups = [
        PhysicalPoolGroup(pools=physical_pools),
        PhysicalPoolGroup(pools=[conv_pool, ssm_pool]),
    ]

    return KVCachePageTable(
        tokens_per_block=16,
        layer_groups=([attn_lg] if kv_heads else []) + [mamba_lg],
        pool_groups=pool_groups,
    )


def make_rankinfo(
    instance_name="self",
    instance_rank=0,
    tp_size=2,
    tp_rank=0,
    pp_size=1,
    pp_rank=0,
    dp_size=1,
    dp_rank=0,
    cp_size=1,
    cp_rank=0,
    kv_heads_per_rank=2,
    tokens_per_block=16,
    dims_per_head=8,
    element_bytes=2,
    is_mla=False,
    enable_attention_dp=False,
    layer_num_per_pp=None,
    page_table=None,
):
    if layer_num_per_pp is None:
        layer_num_per_pp = [2] * pp_size
    return RankInfo(
        instance_name=instance_name,
        instance_rank=instance_rank,
        tp_size=tp_size,
        tp_rank=tp_rank,
        pp_size=pp_size,
        pp_rank=pp_rank,
        dp_size=dp_size,
        dp_rank=dp_rank,
        cp_size=cp_size,
        cp_rank=cp_rank,
        device_id=0,
        layer_num_per_pp=layer_num_per_pp,
        self_endpoint="",
        transfer_engine_info=b"",
        attention=AttentionInfo(
            kv_heads_per_rank=kv_heads_per_rank,
            tokens_per_block=tokens_per_block,
            dims_per_head=dims_per_head,
            element_bytes=element_bytes,
            enable_attention_dp=enable_attention_dp,
            is_mla=is_mla,
        ),
        aux_meta=None,
        page_table=page_table,
        sender_endpoints=[],
    )


def _make_peer_registrar_and_peer_ri(self_ri, peer_ri):
    pt = make_page_table(kv_heads=self_ri.attention.kv_heads_per_rank)
    real_kv_extractor = KVRegionExtractorV1(pt)
    reg = PeerRegistrar(self_ri, real_kv_extractor)
    if peer_ri.page_table is None:
        peer_ri = make_rankinfo(
            instance_name=peer_ri.instance_name,
            instance_rank=peer_ri.instance_rank,
            tp_size=peer_ri.tp_size,
            tp_rank=peer_ri.tp_rank,
            pp_size=peer_ri.pp_size,
            pp_rank=peer_ri.pp_rank,
            dp_size=peer_ri.dp_size,
            dp_rank=peer_ri.dp_rank,
            cp_size=peer_ri.cp_size,
            cp_rank=peer_ri.cp_rank,
            kv_heads_per_rank=peer_ri.attention.kv_heads_per_rank,
            tokens_per_block=peer_ri.attention.tokens_per_block,
            dims_per_head=peer_ri.attention.dims_per_head,
            element_bytes=peer_ri.attention.element_bytes,
            is_mla=peer_ri.attention.is_mla,
            enable_attention_dp=peer_ri.attention.enable_attention_dp,
            layer_num_per_pp=peer_ri.layer_num_per_pp,
            page_table=make_page_table(kv_heads=peer_ri.attention.kv_heads_per_rank),
        )
    return reg, peer_ri


def test_basic_overlap():
    self_ri = make_rankinfo(
        "self",
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[2],
    )
    peer_ri = make_rankinfo(
        "peer",
        pp_size=2,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[1, 1],
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, peer_dp_rank=0)
    assert overlap.overlap_pp_size == 2
    assert overlap.overlap_tp_size == 1
    assert overlap.ranks == [0, 1]


def test_no_overlap():
    self_ri = make_rankinfo(
        "self",
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[0],
    )
    peer_ri = make_rankinfo(
        "peer",
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[2],
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, 0)
    assert overlap.overlap_pp_size == 0
    assert overlap.ranks == []


@pytest.mark.parametrize(
    ("self_heads", "peer_heads"),
    [(0, 0), (0, 2), (2, 0)],
)
def test_attention_free_stage_has_no_head_duplication(
    self_heads: int,
    peer_heads: int,
) -> None:
    self_ri = make_rankinfo(
        "self",
        tp_size=2,
        tp_rank=0,
        kv_heads_per_rank=self_heads,
        layer_num_per_pp=[2],
    )
    peer_ri = make_rankinfo(
        "peer",
        tp_size=2,
        tp_rank=0,
        kv_heads_per_rank=peer_heads,
        layer_num_per_pp=[2],
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)

    overlap = reg.get_peer_overlap(peer_ri, peer_dp_rank=0)

    assert overlap.duplicate_head_factor == 1
    assert overlap.peer_duplicate_head_factor == 1
    assert overlap.ranks == [0]


def test_pp_ratio_peer_smaller():
    self_ri = make_rankinfo(
        "self",
        pp_size=2,
        pp_rank=1,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[1, 2],
    )
    peer_ri = make_rankinfo(
        "peer",
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        cp_size=1,
        cp_rank=0,
        layer_num_per_pp=[3],
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, 0)
    assert overlap.overlap_pp_size > 0
    assert all(r >= 0 for r in overlap.ranks)


def test_tp_overlap():
    self_ri = make_rankinfo(
        "self", tp_size=2, tp_rank=1, pp_size=1, pp_rank=0, cp_size=1, cp_rank=0
    )
    peer_ri = make_rankinfo(
        "peer", tp_size=4, tp_rank=0, pp_size=1, pp_rank=0, cp_size=1, cp_rank=0
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, 0)
    assert overlap.overlap_tp_size in [1, 2]
    assert all(isinstance(r, int) for r in overlap.ranks)


def test_cp_overlap():
    self_ri = make_rankinfo(
        "self", cp_size=2, cp_rank=1, pp_size=1, pp_rank=0, tp_size=1, tp_rank=0
    )
    peer_ri = make_rankinfo(
        "peer", cp_size=4, cp_rank=0, pp_size=1, pp_rank=0, tp_size=1, tp_rank=0
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, 0)
    assert overlap.overlap_cp_size in [1, 2]
    assert all(isinstance(r, int) for r in overlap.ranks)


def test_multiple_overlap():
    self_ri = make_rankinfo(
        "self",
        pp_size=2,
        pp_rank=1,
        tp_size=2,
        tp_rank=1,
        cp_size=2,
        cp_rank=1,
        layer_num_per_pp=[1, 2],
    )
    peer_ri = make_rankinfo(
        "peer",
        pp_size=4,
        pp_rank=2,
        tp_size=4,
        tp_rank=3,
        cp_size=4,
        cp_rank=0,
        layer_num_per_pp=[1, 1, 1, 1],
    )
    reg, peer_ri = _make_peer_registrar_and_peer_ri(self_ri, peer_ri)
    overlap = reg.get_peer_overlap(peer_ri, peer_dp_rank=0)
    expected_overlap = PeerOverlap(
        overlap_pp_size=2,
        overlap_tp_size=2,
        overlap_cp_size=2,
        duplicate_head_factor=1,
        peer_duplicate_head_factor=2,
        ranks=[26, 27, 30, 31, 42, 43, 46, 47],
    )
    assert overlap == expected_overlap


def _make_peer_registrar(self_rankinfo, *, requires_embedded_dspark_kv_match: bool = False):
    pt = self_rankinfo.page_table or make_page_table(
        kv_heads=self_rankinfo.attention.kv_heads_per_rank
    )
    real_kv_extractor = KVRegionExtractorV1(pt)
    reg = PeerRegistrar(
        self_rankinfo,
        real_kv_extractor,
        requires_embedded_dspark_kv_match=requires_embedded_dspark_kv_match,
    )
    return reg


def _make_per_view_page_table(head_counts, mapper_kind):
    """Two-token K/V buffers with four bytes per token/head."""
    views = []
    pools = []
    for layer, heads in enumerate(head_counts):
        buffer_bytes = 8 * heads
        views.append(
            PoolView(
                pool_idx=layer,
                buffer_entries=np.array(
                    [(layer, 0, buffer_bytes), (layer, buffer_bytes, buffer_bytes)],
                    dtype=BUFFER_ENTRY_DTYPE,
                ),
                mapper_kind=mapper_kind,
                num_kv_heads=heads,
            )
        )
        pools.append(
            PhysicalPool(
                base_address=0x1000 * (layer + 1), slot_bytes=2 * buffer_bytes, num_slots=8
            )
        )
    return KVCachePageTable(
        tokens_per_block=2,
        layer_groups=[
            AttentionLayerGroup(
                pool_group_idx=0,
                kv_head_num_per_rank=head_counts[0],
                sliding_window_size=None,
                local_layers=[LocalLayer(layer, layer) for layer in range(len(head_counts))],
                pool_views=views,
            )
        ],
        pool_groups=[PhysicalPoolGroup(pools=pools)],
    )


@pytest.mark.parametrize("mapper_kind", [MapperKind.INDEXED, MapperKind.NHD])
def test_per_view_heads_select_correct_transfer_bytes(mapper_kind):
    # TP4 -> TP1: the eight-head view shards all ranks, while the two-head
    # view duplicates each head on two ranks. Rank 2 sends its second head.
    self_ri = make_rankinfo(
        tp_size=4,
        tp_rank=2,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([2, 1], mapper_kind),
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        kv_heads_per_rank=8,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([8, 2], mapper_kind),
    )
    reg = _make_peer_registrar(self_ri)
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 1), (0, 1))
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=16)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=32)),
    )

    if mapper_kind == MapperKind.NHD:
        assert isinstance(mapper, NHDHeadMismatchMapper)
        assert pair.src.memory.ptrs.tolist() == [1000, 1004, 1008, 1012]
        assert pair.dst.memory.ptrs.tolist() == [2004, 2012, 2020, 2028]
        assert pair.src.memory.bytes_per_region == 4
    else:
        assert isinstance(mapper, HNDHeadMismatchMapper)
        assert pair.src.memory.ptrs.tolist() == [1000, 1008]
        assert pair.dst.memory.ptrs.tolist() == [2008, 2024]
        assert pair.src.memory.bytes_per_region == 8
    assert pair.dst.memory.bytes_per_region == pair.src.memory.bytes_per_region


@pytest.mark.parametrize("mapper_kind", [MapperKind.INDEXED, MapperKind.NHD])
@pytest.mark.parametrize(
    "view_idx,peer_tp_rank,src_head_idx",
    [
        (0, 0, 0),
        (0, 1, 2),
        (0, 2, 4),
        (0, 3, 6),
        (1, 0, 0),
        (1, 1, 0),
        (1, 2, 1),
        (1, 3, 1),
    ],
)
def test_per_view_heads_select_correct_transfer_bytes_with_larger_gen_tp(
    mapper_kind: MapperKind, view_idx: int, peer_tp_rank: int, src_head_idx: int
) -> None:
    # TP1 -> TP4: the eight-head view sends two heads per receiver; the
    # two-head view sends head 0 to ranks 0/1 and head 1 to ranks 2/3.
    self_ri = make_rankinfo(
        tp_size=1,
        kv_heads_per_rank=8,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([8, 2], mapper_kind),
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=4,
        tp_rank=peer_tp_rank,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([2, 1], mapper_kind),
    )
    reg = _make_peer_registrar(self_ri)
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, view_idx), (0, view_idx))
    src_heads = [8, 2][view_idx]
    dst_heads = [2, 1][view_idx]
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=16 * src_heads)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=16 * dst_heads)),
    )

    if mapper_kind == MapperKind.NHD:
        assert isinstance(mapper, NHDHeadMismatchMapper)
        # Four bytes per token/head, with a fragment for each K/V token.
        expected_src_ptrs = [1000 + 4 * src_head_idx + 4 * src_heads * i for i in range(4)]
        expected_dst_ptrs = [2000 + 4 * dst_heads * i for i in range(4)]
        expected_fragment_bytes = 4 * dst_heads
    else:
        assert isinstance(mapper, HNDHeadMismatchMapper)
        # Eight bytes per head across both tokens, with one fragment per K/V.
        expected_src_ptrs = [1000 + 8 * src_head_idx, 1000 + 8 * src_heads + 8 * src_head_idx]
        expected_dst_ptrs = [2000, 2000 + 8 * dst_heads]
        expected_fragment_bytes = 8 * dst_heads
    assert pair.src.memory.ptrs.tolist() == expected_src_ptrs
    assert pair.dst.memory.ptrs.tolist() == expected_dst_ptrs
    assert pair.src.memory.bytes_per_region == expected_fragment_bytes
    assert pair.dst.memory.bytes_per_region == expected_fragment_bytes


def test_per_view_head_duplication_elects_senders_independently():
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        kv_heads_per_rank=8,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([8, 2], MapperKind.INDEXED),
    )
    ownership = [[], []]
    for rank in range(4):
        self_ri = make_rankinfo(
            tp_size=4,
            tp_rank=rank,
            kv_heads_per_rank=2,
            tokens_per_block=2,
            dims_per_head=2,
            page_table=_make_per_view_page_table([2, 1], MapperKind.INDEXED),
        )
        reg = _make_peer_registrar(self_ri)
        overlap = reg.get_peer_overlap(peer_ri, peer_dp_rank=0)
        assert overlap.duplicate_head_factor == 1
        assert overlap.duplicate_head_factors_for((0, 0)) == (1, 1)
        assert overlap.duplicate_head_factors_for((0, 1)) == (2, 1)
        for view in range(2):
            ownership[view].append(reg.should_send_pool(overlap, peer_ri, 0, view))

    assert ownership == [[True, True, True, True], [True, False, True, False]]


@pytest.mark.parametrize("mapper_kind", [MapperKind.INDEXED, MapperKind.NHD])
@pytest.mark.parametrize("invalid_heads", [None, 0, -1])
@pytest.mark.parametrize("invalid_sides", [("local",), ("peer",), ("local", "peer")])
def test_per_view_rejects_missing_or_invalid_head_counts(
    mapper_kind: MapperKind, invalid_heads: int | None, invalid_sides: tuple[str, ...]
) -> None:
    self_ri = make_rankinfo(
        tp_size=1,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([2, 1], mapper_kind),
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=2,
        page_table=_make_per_view_page_table([2, 1], mapper_kind),
    )
    # This view matches the rank-wide count: a fallback would silently accept it.
    for side, ri in (("local", self_ri), ("peer", peer_ri)):
        if side in invalid_sides:
            ri.page_table.layer_groups[0].pool_views[0].num_kv_heads = invalid_heads
    reg = _make_peer_registrar(self_ri)
    with pytest.raises(ValueError, match="must publish a positive num_kv_heads"):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_registrar_rejects_peer_whose_dp_size_does_not_divide_tp_size() -> None:
    """Its overlap would divide by a zero TP size per DP group on the executor thread."""
    reg = _make_peer_registrar(make_rankinfo())
    peer_ri = make_rankinfo(instance_name="peer", tp_size=1, dp_size=2, enable_attention_dp=True)

    with pytest.raises(ValueError, match="does not divide"):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    with pytest.raises(KeyError):
        reg.get_peer_rank_info(peer_ri.instance_name, peer_ri.instance_rank)


def _make_receiver_for_view_validation(
    monkeypatch: pytest.MonkeyPatch,
    registrar: PeerRegistrar,
    sender_infos: dict[str, RankInfo],
    enforce_physical_ownership: bool,
) -> tuple:
    import tensorrt_llm._torch.disaggregation.native.transfer as transfer_module

    messengers = {}

    def make_messenger(*, mode: str, endpoint: str | None = None) -> Mock:
        messenger = Mock()
        messenger.endpoint = endpoint or "tcp://receiver"
        if endpoint in sender_infos:
            messenger.receive.return_value = [sender_infos[endpoint].to_bytes()]
        messengers[endpoint] = messenger
        return messenger

    messenger_factory = Mock(side_effect=make_messenger)
    monkeypatch.setattr(transfer_module, "ZMQMessenger", messenger_factory)
    receiver = transfer_module.Receiver(
        registrar,
        Mock(),
        enforce_physical_ownership=enforce_physical_ownership,
    )
    receiver._build_recv_req_info = Mock()
    receiver._request_sender_data = Mock()
    return receiver, messengers, messenger_factory


@pytest.mark.parametrize("enforce_physical_ownership", [False, True])
@pytest.mark.parametrize(
    ("mismatch", "diagnostic"),
    [
        ("missing_heads", "must publish a positive num_kv_heads"),
        ("pool_roles", "has no peer view with the same roles"),
        ("draft_layers", "unified draft KV layer count differs (local=5, peer=0)"),
    ],
)
def test_receiver_rejects_view_mismatch_before_registration(
    monkeypatch: pytest.MonkeyPatch,
    enforce_physical_ownership: bool,
    mismatch: str,
    diagnostic: str,
) -> None:
    from tensorrt_llm._torch.disaggregation.base import TokenRange
    from tensorrt_llm._torch.disaggregation.native.extent import Chunk
    from tensorrt_llm._torch.disaggregation.native.transfer import (
        KVRecvTask,
        MessageType,
        PeerIncompatibleError,
        TaskStatus,
    )

    local_ri, bad_ri, good_ri = [
        make_rankinfo(
            instance_name=name,
            tp_size=1,
            tokens_per_block=2,
            dims_per_head=2,
            page_table=_make_per_view_page_table([2, 1], MapperKind.INDEXED),
        )
        for name in ("receiver", "bad-sender", "good-sender")
    ]
    bad_view = bad_ri.page_table.layer_groups[0].pool_views[1]
    if mismatch == "missing_heads":
        bad_view.num_kv_heads = None
    elif mismatch == "pool_roles":
        bad_view.pool_role = frozenset({"other_kv"})
    else:
        # A generation worker sharing draft KV with a context worker that has no draft layers
        # (no speculative_config, or the launcher's TRTLLM_DISAGG_SHARED_DRAFT_KV=0).
        local_ri.num_draft_layers = good_ri.num_draft_layers = 5
    bad_ri.sender_endpoints = ["tcp://bad-sender"]
    good_ri.sender_endpoints = ["tcp://good-sender"]
    bad_endpoint = "tcp://bad-info"
    good_endpoint = "tcp://good-info"
    registrar = _make_peer_registrar(local_ri)
    receiver, messengers, messenger_factory = _make_receiver_for_view_validation(
        monkeypatch,
        registrar,
        {bad_endpoint: bad_ri, good_endpoint: good_ri},
        enforce_physical_ownership,
    )
    chunk = Chunk(
        block_ids_per_layer_groups=[np.array([], dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=0),
        is_last=True,
    )

    try:
        for rid in (1, 2):
            params = SimpleNamespace(ctx_info_endpoint=bad_endpoint, ctx_dp_rank=0)
            task = KVRecvTask(rid, chunk, slice_id=0, params=params, aux_slot=None)
            task._enforce_physical_ownership = enforce_physical_ownership
            if enforce_physical_ownership:
                task.begin_publication()

            receiver.dispatch_task(task)

            assert task.status == TaskStatus.ERROR
            assert task.is_done
            assert isinstance(task._exception, PeerIncompatibleError)
            assert diagnostic in str(task._exception)
            if mismatch == "draft_layers":
                assert "TRTLLM_DISAGG_SHARED_DRAFT_KV=0" in str(task._exception)
                assert "speculative_config" in str(task._exception)
            if enforce_physical_ownership:
                assert task.resources_drained

        assert bad_endpoint in receiver._incompatible_peers
        assert bad_endpoint not in receiver._sender_ep_instance_map
        assert receiver._dealers == {}
        assert messenger_factory.call_count == 2  # Receiver listener and one info lookup.
        receiver._request_sender_data.assert_not_called()
        messengers[bad_endpoint].send.assert_called_once_with([MessageType.REQUEST_INSTANCE_INFO])
        messengers[bad_endpoint].receive.assert_called_once_with(timeout_ms=ANY)
        messengers[bad_endpoint].stop.assert_called_once_with()
        with pytest.raises(KeyError):
            registrar.get_peer_rank_info(bad_ri.instance_name, bad_ri.instance_rank)

        # The same receiver can still register a different, compatible sender.
        good_params = SimpleNamespace(ctx_info_endpoint=good_endpoint, ctx_dp_rank=0)
        sender_info = receiver._get_sender_info(good_params)
        assert sender_info.instance_name == good_ri.instance_name
        assert registrar.get_pool_mapping(sender_info) == {(0, 0): (0, 0), (0, 1): (0, 1)}
        messengers["tcp://good-sender"].send.assert_called_once_with(
            [MessageType.REGISTER_RANK_INFO, local_ri.to_bytes()]
        )
        assert receiver._get_sender_info(good_params) is sender_info
        assert messenger_factory.call_count == 4  # One more info lookup and one sender dealer.
        messengers[good_endpoint].receive.assert_called_once_with(timeout_ms=ANY)
        with pytest.raises(KeyError):
            registrar.get_peer_rank_info(good_ri.instance_name, good_ri.instance_rank)
    finally:
        receiver.shutdown()


def test_receiver_registers_with_sender_lacking_layers(monkeypatch: pytest.MonkeyPatch) -> None:
    # A generation rank with a drafter layer the context server does not send
    # still registers; only the shared layers are transferred.
    from tensorrt_llm._torch.disaggregation.native.transfer import MessageType

    local_ri, sender_ri = [
        make_rankinfo(
            instance_name=name,
            tp_size=1,
            tokens_per_block=2,
            dims_per_head=2,
            layer_num_per_pp=layers,
            page_table=_make_per_view_page_table([2, 1], MapperKind.INDEXED),
        )
        for name, layers in (("receiver", [3]), ("sender", [2]))
    ]
    sender_ri.sender_endpoints = ["tcp://sender"]
    registrar = _make_peer_registrar(local_ri)
    receiver, messengers, _ = _make_receiver_for_view_validation(
        monkeypatch, registrar, {"tcp://info": sender_ri}, enforce_physical_ownership=False
    )
    try:
        params = SimpleNamespace(ctx_info_endpoint="tcp://info", ctx_dp_rank=0)
        sender_info = receiver._get_sender_info(params)
        assert sender_info.layer_num_per_pp == [2]
        assert receiver._incompatible_peers == {}
        messengers["tcp://sender"].send.assert_called_once_with(
            [MessageType.REGISTER_RANK_INFO, local_ri.to_bytes()]
        )
    finally:
        receiver.shutdown()


def test_workers_without_auth_key_accept_each_others_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers without an auth key accept each other's metadata.

    A generation request naming a compatible context server passes every peer
    check and is sent, and the context side accepts the generation worker's
    registration and REQUEST_DATA.
    """
    from tensorrt_llm._torch.disaggregation.base import TokenRange
    from tensorrt_llm._torch.disaggregation.native.extent import Chunk
    from tensorrt_llm._torch.disaggregation.native.transfer import (
        KVRecvTask,
        MessageType,
        RecvReqInfo,
        TaskStatus,
    )
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    local_ri, sender_ri = [
        make_rankinfo(
            instance_name=name,
            tp_size=1,
            tokens_per_block=2,
            dims_per_head=2,
            page_table=_make_per_view_page_table([2, 1], MapperKind.INDEXED),
        )
        for name in ("receiver", "sender")
    ]
    sender_ri.sender_endpoints = ["tcp://sender"]
    receiver, messengers, _ = _make_receiver_for_view_validation(
        monkeypatch,
        _make_peer_registrar(local_ri),
        {"tcp://info": sender_ri},
        enforce_physical_ownership=False,
    )
    assert receiver._rank_info_auth_key is None
    del receiver._build_recv_req_info  # Build the real REQUEST_DATA.
    receiver._get_session = Mock(
        return_value=Mock(
            _sender_endpoints=set(),
            _enforce_physical_ownership=False,
            _publication_lock=threading.Lock(),
        )
    )
    params = DisaggregatedParams(
        request_type="generation_only",
        ctx_request_id=7,
        disagg_request_id=8,
        ctx_dp_rank=0,
        ctx_info_endpoint="tcp://info",
    )
    chunk = Chunk(
        block_ids_per_layer_groups=[np.array([], dtype=np.int64)],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(start=0, end=0),
        is_last=True,
    )
    task = KVRecvTask(8, chunk, slice_id=0, params=params, aux_slot=None)
    try:
        receiver.dispatch_task(task)

        assert task.status != TaskStatus.ERROR
        ((endpoint, request_data, _),) = [
            sent.args for sent in receiver._request_sender_data.call_args_list
        ]
        assert endpoint == "tcp://sender"
        request_info = RecvReqInfo.from_bytes(request_data)
        assert (request_info.sender_req_id, request_info.unique_rid) == (7, 8)
        (registration,) = [
            sent.args[0][1]
            for sent in messengers["tcp://sender"].send.call_args_list
            if sent.args[0][0] == MessageType.REGISTER_RANK_INFO
        ]
        context_registrar = _make_peer_registrar(sender_ri)
        context_registrar.register("receiver", 0, RankInfo.from_bytes(registration))
        assert context_registrar.get_peer_rank_info("receiver", 0).instance_name == "receiver"
    finally:
        receiver.shutdown()


def test_view_validation_allows_nonoverlapping_pp_stage() -> None:
    local_page_table = _make_per_view_page_table([2, 1], MapperKind.INDEXED)
    local_page_table.layer_groups[0].local_layers = [LocalLayer(0, 2), LocalLayer(1, 3)]
    local_ri = make_rankinfo(
        tp_size=1,
        pp_size=2,
        pp_rank=1,
        instance_rank=1,
        page_table=local_page_table,
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        pp_size=2,
        page_table=_make_per_view_page_table([2, 1], MapperKind.INDEXED),
    )
    registrar = _make_peer_registrar(local_ri)

    registrar.validate_view_head_geometry(peer_ri)

    assert registrar.get_pool_mapping(peer_ri) == {}
    with pytest.raises(KeyError):
        registrar.get_peer_rank_info(peer_ri.instance_name, peer_ri.instance_rank)


@pytest.mark.parametrize(
    ("local_replay", "peer_replay"),
    [(False, False), (True, True), (False, True), (True, False)],
)
def test_peer_registrar_register_and_get(local_replay: bool, peer_replay: bool) -> None:
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.bounded_replay_on_generation = local_replay
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    peer_ri.bounded_replay_on_generation = peer_replay
    if local_replay != peer_replay:
        with pytest.raises(
            ValueError,
            match=f"bounded_replay_on_generation.*local={local_replay}, peer={peer_replay}",
        ):
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
        with pytest.raises(KeyError):
            reg.get_peer_rank_info("peer", 1)
        return

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info("peer", 1) == peer_ri


def test_peer_registrar_unregister():
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    reg.unregister(peer_ri.instance_name, peer_ri.instance_rank)
    with pytest.raises(KeyError):
        reg.get_peer_rank_info("peer", 1)


def test_a_copy_reusing_a_peer_name_gets_its_own_overlap() -> None:
    """Overlaps follow the RankInfo copy, not only its peer name and rank.

    The generation side picks a context peer's sender endpoints by these
    ranks, so an overlap computed for another copy with the same name and
    rank could name ranks the copy does not have.
    """
    self_ri = make_rankinfo("self", tp_size=1, layer_num_per_pp=[2])
    reg, two_stages = _make_peer_registrar_and_peer_ri(
        self_ri, make_rankinfo("ctx", tp_size=1, pp_size=2, layer_num_per_pp=[1, 1])
    )
    _, one_stage = _make_peer_registrar_and_peer_ri(
        self_ri, make_rankinfo("ctx", tp_size=1, layer_num_per_pp=[2])
    )

    assert reg.compute_peer_overlap(two_stages, 0).ranks == [0, 1]
    assert reg._overlap_cache == {}
    assert reg.get_peer_overlap(two_stages, 0).ranks == [0, 1]
    assert reg.get_peer_overlap(one_stage, 0).ranks == [0]
    assert reg.get_peer_overlap(two_stages, 0).ranks == [0, 1]


def _peer_copies(count: int) -> list[RankInfo]:
    """Copies of one peer rank that differ only in their pool address."""
    return [
        make_rankinfo(
            instance_name="peer", instance_rank=1, page_table=make_page_table(pool_ptrs=[ptr])
        )
        for ptr in range(1234, 1234 + count)
    ]


def _derived_entries(reg: PeerRegistrar) -> list:
    """The overlaps and KV maps derived for every peer, overlaps first."""
    overlaps = [peer.overlap for peer in reg._registered.values()]
    overlaps += [
        entry for _, by_dp_rank in reg._overlap_cache.values() for entry in by_dp_rank.values()
    ]
    return overlaps + [entry for maps in reg._kv_map_cache.values() for entry in maps.values()]


def _build_every_kv_map(reg: PeerRegistrar, peer_ri: RankInfo) -> None:
    """Look up the KV map of every pool pair, as the sends to this peer do."""
    for self_pool_key, peer_pool_key in reg.get_pool_mapping(peer_ri).items():
        reg.get_kv_map(peer_ri, self_pool_key, peer_pool_key)


def test_re_registration_replaces_the_derived_geometry() -> None:
    """A re-registered peer's overlap and KV maps are rebuilt for the new copy.

    Registration drops the overlap and the KV maps derived from the copy it
    replaces.
    """
    reg = _make_peer_registrar(make_rankinfo(instance_name="local"))
    original, replacement = _peer_copies(2)
    reg.register("peer", 1, original)
    _build_every_kv_map(reg, original)
    replaced = _derived_entries(reg)
    assert len(replaced) == 1 + len(reg.get_pool_mapping(original))

    reg.register("peer", 1, replacement)

    assert reg.get_peer_rank_info("peer", 1) is replacement
    # Only the overlap computed for the new copy at its registration.
    (overlap,) = _derived_entries(reg)
    assert all(overlap is not entry for entry in replaced)
    _build_every_kv_map(reg, replacement)
    rebuilt = _derived_entries(reg)
    assert len(rebuilt) == len(replaced)
    assert not any(new is old for new in rebuilt for old in replaced)


def test_rejected_replacement_keeps_the_registered_geometry() -> None:
    """A replacement that fails a registration check keeps the registered copy.

    The copy registered before it keeps its registration, its overlap and the
    KV maps built for it.
    """
    reg = _make_peer_registrar(make_rankinfo(instance_name="local"))
    current, replacement = _peer_copies(2)
    reg.register("peer", 1, current)
    _build_every_kv_map(reg, current)
    published = _derived_entries(reg)
    assert len(published) == 1 + len(reg.get_pool_mapping(current))
    reg.compute_peer_overlap = Mock(side_effect=ValueError("overlap names ranks the peer lacks"))

    with pytest.raises(ValueError, match="overlap names ranks the peer lacks"):
        reg.register("peer", 1, replacement)

    assert reg.get_peer_rank_info("peer", 1) is current
    kept = _derived_entries(reg)
    assert len(kept) == len(published) and all(a is b for a, b in zip(kept, published))


def test_a_kv_map_that_cannot_be_built_fails_the_send_with_one_result() -> None:
    """A KV map is built at the first send, where its error fails only that send.

    Registration builds no KV map, so a generation peer whose map cannot be
    built registers, and its REQUEST_DATA is kept. Its send fails at that map
    and gives the peer one FAILED result at once, so its request does not wait
    out the KV transfer timeout.
    """
    import queue

    from tensorrt_llm._torch.disaggregation.base import TokenRange
    from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
    from tensorrt_llm._torch.disaggregation.native.extent import Chunk
    from tensorrt_llm.disaggregated_params import DisaggregatedParams

    registrar = _make_peer_registrar(make_rankinfo(instance_name="ctx"))
    gen_ri = make_rankinfo(instance_name="gen", page_table=make_page_table())
    gen_ri.self_endpoint = "tcp://gen"
    registrar.register("gen", 0, gen_ri)
    assert registrar._kv_map_cache == {}
    get_kv_map = Mock(side_effect=ValueError("cache region size mismatch"))
    registrar.get_kv_map = get_kv_map

    sender = object.__new__(transfer_mod.Sender)
    sender._registrar = registrar
    sender._enforce_physical_ownership = False
    sender._sessions_lock, sender._sessions = threading.Lock(), {}
    sender._pre_cancelled_rids, sender._routed_cancels, sender._retired_rids = {}, {}, {}
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests, sender._peer_requests_timestamps = {}, {}
    sender._instance_rank = 3
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    blocks = [np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)]
    token = b"report-token-123"
    request_info = transfer_mod.RecvReqInfo(
        sender_req_id=42,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=blocks,
        unique_rid=42,
        slice_id=0,
    )

    sender._respond_with_kv(
        b"gen", [transfer_mod.MessageType.REQUEST_DATA, request_info.to_bytes(), token]
    )
    assert set(sender._get_req_info(42)) == {0}

    task = transfer_mod.KVSendTask(
        Chunk(
            block_ids_per_layer_groups=blocks,
            kind_per_layer_group=[CacheKind.PAGED, CacheKind.STATE],
            token_range=TokenRange(start=0, end=16),
            is_last=True,
        ),
        DisaggregatedParams(disagg_request_id=42),
        slice_id=0,
        prompt_len=16,
    )
    with pytest.raises(ValueError, match="cache region size mismatch"):
        sender.dispatch_task(task)

    get_kv_map.assert_called_once()
    assert task.status == transfer_mod.TaskStatus.ERROR
    endpoint, message = sender._send_task_queues[0].get_nowait()
    assert sender._send_task_queues[0].empty()
    assert endpoint == "tcp://gen"
    assert message[0] == transfer_mod.MessageType.KV_AGENT_RESULT and message[2] == token
    peer_rank, rid, slice_id, is_last, status, size = transfer_mod._KV_RESULT_FRAME.unpack(
        message[1]
    )
    assert (peer_rank, rid, slice_id, is_last, size) == (3, 42, 0, True, 0)
    assert status == transfer_mod._AGENT_RESULT_CODE[transfer_mod.AgentResult.FAILED]


def test_registrations_whose_name_and_rank_concatenate_alike_stay_apart() -> None:
    reg = _make_peer_registrar(make_rankinfo(instance_name="local"))
    first, second = [
        make_rankinfo(instance_name=name, instance_rank=rank, page_table=make_page_table())
        for name, rank in (("gen1", 1), ("gen", 11))
    ]
    reg.register("gen1", 1, first)
    reg.register("gen", 11, second)

    assert reg.get_peer_rank_info("gen1", 1) is first
    assert reg.get_peer_rank_info("gen", 11) is second


def test_peer_registrar_caches_and_invalidates_aux_transfer_layout():
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.aux_meta = AuxBufferMeta(
        ptrs=np.array([0x1000, 0, 0x3000, 0x4000], dtype=np.int64),
        size=np.array([1024, 0, 128, 128], dtype=np.int64),
        item_sizes=np.array([4, 0, 8, 8], dtype=np.int64),
    )
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    peer_ri.aux_meta = AuxBufferMeta(
        ptrs=np.array([0x5000, 0, 0x7000, 0x8000], dtype=np.int64),
        size=np.array([1024, 0, 128, 128], dtype=np.int64),
        item_sizes=np.array([4, 0, 8, 8], dtype=np.int64),
    )

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    assert reg.get_aux_transfer_layout("peer", 1) is None
    layout = build_aux_transfer_layout(self_rankinfo.aux_meta, peer_ri.aux_meta)
    reg.cache_aux_transfer_layout("peer", 1, layout)
    np.testing.assert_array_equal(layout.src_base_ptrs, [0x1000, 0x3000, 0x4000])
    np.testing.assert_array_equal(layout.dst_base_ptrs, [0x5000, 0x7000, 0x8000])
    assert reg.get_aux_transfer_layout("peer", 1) is layout

    replacement_peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    replacement_peer_ri.aux_meta = AuxBufferMeta(
        ptrs=np.array([0x9000, 0, 0xB000, 0xC000], dtype=np.int64),
        size=np.array([1024, 0, 128, 128], dtype=np.int64),
        item_sizes=np.array([4, 0, 8, 8], dtype=np.int64),
    )
    reg.register(
        replacement_peer_ri.instance_name,
        replacement_peer_ri.instance_rank,
        replacement_peer_ri,
    )

    assert reg.get_aux_transfer_layout("peer", 1) is None
    replacement_layout = build_aux_transfer_layout(
        self_rankinfo.aux_meta, replacement_peer_ri.aux_meta
    )
    reg.cache_aux_transfer_layout("peer", 1, replacement_layout)
    assert replacement_layout is not layout
    np.testing.assert_array_equal(replacement_layout.dst_base_ptrs, [0x9000, 0xB000, 0xC000])

    reg.unregister("peer", 1)
    assert reg.get_aux_transfer_layout("peer", 1) is None


def test_peer_registration_allows_asymmetric_aux_layout_for_context_first():
    # Peer registration is request-independent. Context-first requests do not
    # transfer aux data, so differing draft-token capacities must remain valid.
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.aux_meta = AuxBufferMeta(
        ptrs=np.array([0x1000, 0x2000], dtype=np.int64),
        size=np.array([1024, 1024], dtype=np.int64),
        item_sizes=np.array([8, 8], dtype=np.int64),
    )
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    peer_ri.aux_meta = AuxBufferMeta(
        ptrs=np.array([0x3000, 0], dtype=np.int64),
        size=np.array([1024, 0], dtype=np.int64),
        item_sizes=np.array([8, 0], dtype=np.int64),
    )

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    assert reg.get_peer_rank_info("peer", 1) is peer_ri
    assert reg.get_aux_transfer_layout("peer", 1) is None


def test_peer_registrar_incompatible_peer_raises():
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer", instance_rank=3, is_mla=True, page_table=make_page_table()
    )
    with pytest.raises(ValueError):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_peer_registrar_rejects_mismatched_protocol_version():
    # A peer whose native transfer protocol version differs is rejected at
    # registration, before any other RankInfo field is trusted.
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(instance_name="peer", instance_rank=4, page_table=make_page_table())
    peer_ri.protocol_version = NATIVE_TRANSFER_PROTOCOL_VERSION + 1
    with pytest.raises(ValueError, match="protocol version"):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


@pytest.mark.parametrize(("self_layers", "peer_layers"), [([3], [2]), ([2], [3]), ([3], [1, 1])])
def test_peer_registrar_layer_count_mismatch_warns(monkeypatch, self_layers, peer_layers):
    # Either side may hold layers the other lacks, e.g. a drafter whose cache the
    # context server does not transfer; only the shared layers are mapped.
    reg = _make_peer_registrar(make_rankinfo(instance_name="gen", layer_num_per_pp=self_layers))
    peer_ri = make_rankinfo(
        instance_name="ctx",
        instance_rank=1,
        pp_size=len(peer_layers),
        layer_num_per_pp=peer_layers,
        page_table=make_page_table(),
    )
    warnings = []
    monkeypatch.setattr(peer_module.logger, "warning", lambda *message: warnings.append(message))

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    assert reg.get_peer_rank_info("ctx", 1) is peer_ri
    assert [m for m in warnings if "layer count differs" in " ".join(map(str, m))] == [
        (
            "PeerRegistrar: layer count differs "
            f"(local={sum(self_layers)}, peer={sum(peer_layers)}), "
            "allowing partial layer transfer.",
        )
    ]


def test_peer_registrar_self_rank_info_property():
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    assert reg.self_rank_info == self_rankinfo


def test_peer_registrar_get_kv_map_identity():
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    # Full contiguous overlap: one whole-region fragment per block.
    assert isinstance(mapper, IntactMapper)
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=1024)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=1024)),
    )
    assert not isinstance(pair, list)
    assert pair.src.memory.ptrs.tolist() == [1000]
    assert pair.src.memory.bytes_per_region == 1024


def test_peer_registrar_get_kv_map_head_match():
    self_pt = make_page_table(global_layer_ids=[0, 1])
    peer_pt = make_page_table(global_layer_ids=[1], block_bytes=[512])

    self_rankinfo = make_rankinfo(instance_name="local", page_table=self_pt)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=2,
        pp_size=2,
        pp_rank=1,
        layer_num_per_pp=[1, 1],
        tokens_per_block=16,
        dims_per_head=8,
        page_table=peer_pt,
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    # Partial layer overlap with matching heads: a single shifted fragment.
    assert isinstance(mapper, IntactMapper)
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=1024)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=512)),
    )
    # Overlap is global layer 1: self slot holds layers [0, 1] (512B each),
    # peer slot holds only layer 1.
    assert pair.src.memory.ptrs.tolist() == [1512]
    assert pair.dst.memory.ptrs.tolist() == [2000]
    assert pair.src.memory.bytes_per_region == 512


def test_peer_registrar_get_kv_map_head_mismatch():
    self_rankinfo = make_rankinfo(instance_name="local", page_table=make_page_table())
    reg = _make_peer_registrar(self_rankinfo)
    # Twice the KV heads per rank -> twice the slot bytes on the peer side.
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=3,
        pp_size=1,
        pp_rank=0,
        tp_size=1,
        tp_rank=0,
        kv_heads_per_rank=4,
        tokens_per_block=16,
        dims_per_head=8,
        layer_num_per_pp=[2],
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1, kv_heads=4),
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, HNDHeadMismatchMapper)


def test_peer_registrar_get_kv_map_uses_physical_offset_order():
    """The layer byte offset must follow physical buffer order, not sorted global id.

    ``self`` lays out its two global layers in physical order ``[5, 3]`` (layer 3
    sits at physical slot 1); ``peer`` holds only layer 3. The transfer must copy
    ``self``'s slot at byte offset 512 -- a sort-by-global-id would wrongly pick
    offset 0 (layer 5's bytes). The entries-driven mapper resolves each layer's
    offset from the view's buffer entries, so no ordering convention is involved.
    """
    self_pt = make_page_table(global_layer_ids=[5, 3])
    peer_pt = make_page_table(global_layer_ids=[3], block_bytes=[512])

    self_rankinfo = make_rankinfo(instance_name="local", page_table=self_pt)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=2,
        layer_num_per_pp=[1],
        page_table=peer_pt,
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, IntactMapper)
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=1024)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=512)),
    )
    # Layer 3 (512B) sits at physical slot 1 on self and slot 0 on peer.
    assert pair.src.memory.ptrs.tolist() == [1512]
    assert pair.dst.memory.ptrs.tolist() == [2000]
    assert pair.src.memory.bytes_per_region == 512


def test_peer_registrar_get_kv_map_non_contiguous_overlap_splits_fragments():
    """Shared layers that are not a contiguous slot run transfer as separate fragments.

    ``self`` holds layers ``[0, 1, 2]`` and ``peer`` holds ``[0, 2]``: the overlap
    ``{0, 2}`` is not contiguous within ``self``'s slot, so a single contiguous
    fragment transfer would corrupt layer 1's bytes. The entries-driven mapper
    selects layers by explicit per-layer byte offsets, so it must emit one
    correctly-shifted fragment per contiguous run instead of rejecting (or
    silently corrupting) the transfer.
    """
    self_pt = make_page_table(global_layer_ids=[0, 1, 2], block_bytes=[1536])
    peer_pt = make_page_table(global_layer_ids=[0, 2])

    self_rankinfo = make_rankinfo(instance_name="local", page_table=self_pt)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=2,
        layer_num_per_pp=[2],
        page_table=peer_pt,
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, IntactMapper)
    pairs = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=1536)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=1024)),
    )
    # Layer 0: self offset 0 -> peer offset 0; layer 2: self offset 1024 ->
    # peer offset 512. Non-adjacent on self, so two fragments.
    assert [p.src.memory.ptrs.tolist() for p in pairs] == [[1000], [2024]]
    assert [p.dst.memory.ptrs.tolist() for p in pairs] == [[2000], [2512]]
    assert [p.src.memory.bytes_per_region for p in pairs] == [512, 512]


def test_peer_registrar_get_kv_map_merges_non_monotonic_contiguous_layout():
    """Physically contiguous layers merge into one fragment despite global-id order.

    Both peers lay out global layers in physical order ``[5, 3]``: byte-contiguous
    on both sides, just not monotonic in global id. Iterating the overlap in
    self's physical order keeps the offset arrays adjacent, so the mapper merges
    the two layers into a single 1024B fragment; a sorted-by-global-id iteration
    would visit offsets ``[512, 0]`` and split the copy into two fragments.
    """
    self_pt = make_page_table(global_layer_ids=[5, 3])
    peer_pt = make_page_table(global_layer_ids=[5, 3])

    self_rankinfo = make_rankinfo(instance_name="local", page_table=self_pt)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=2,
        layer_num_per_pp=[2],
        page_table=peer_pt,
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, IntactMapper)
    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=1024)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=1024)),
    )
    assert not isinstance(pair, list)
    assert pair.src.memory.ptrs.tolist() == [1000]
    assert pair.dst.memory.ptrs.tolist() == [2000]
    assert pair.src.memory.bytes_per_region == 1024


def test_nhd_head_mismatch_mapper_slices_each_token():
    self_ri = make_rankinfo(
        instance_name="local",
        tp_size=2,
        tp_rank=0,
        dp_size=2,
        dp_rank=0,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=2,
        element_bytes=2,
        enable_attention_dp=True,
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=2,
        tp_rank=0,
        kv_heads_per_rank=1,
        tokens_per_block=2,
        dims_per_head=2,
        element_bytes=2,
    )
    mapper = NHDHeadMismatchMapper(
        src_layer_offsets=[0],
        dst_layer_offsets=[0],
        self_ri=self_ri,
        peer_ri=peer_ri,
        self_kv_heads=self_ri.attention.kv_heads_per_rank,
        peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
        self_bytes_per_layer=32,
        peer_bytes_per_layer=16,
        self_buffers_per_layer=2,
        peer_buffers_per_layer=2,
    )

    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=32)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=16)),
    )

    # Source NHD has two heads per token: select head 0 at offsets 0 and 8
    # for K, then 16 and 24 for V. Destination has one head per token.
    assert pair.src.memory.ptrs.tolist() == [1000, 1008, 1016, 1024]
    assert pair.dst.memory.ptrs.tolist() == [2000, 2004, 2008, 2012]
    assert pair.src.memory.bytes_per_region == 4
    assert pair.dst.memory.bytes_per_region == 4


def test_nhd_head_mismatch_mapper_uses_scale_pool_geometry():
    self_ri = make_rankinfo(
        tp_size=2,
        kv_heads_per_rank=2,
        tokens_per_block=2,
        dims_per_head=128,
        element_bytes=0.5,
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        kv_heads_per_rank=1,
        tokens_per_block=2,
        dims_per_head=128,
        element_bytes=0.5,
    )
    mapper = NHDHeadMismatchMapper(
        src_layer_offsets=[0],
        dst_layer_offsets=[0],
        self_ri=self_ri,
        peer_ri=peer_ri,
        self_kv_heads=self_ri.attention.kv_heads_per_rank,
        peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
        self_bytes_per_layer=8,
        peer_bytes_per_layer=4,
        self_buffers_per_layer=2,
        peer_buffers_per_layer=2,
    )

    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=8)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=4)),
    )

    assert pair.src.memory.ptrs.tolist() == [1000, 1002, 1004, 1006]
    assert pair.dst.memory.ptrs.tolist() == [2000, 2001, 2002, 2003]
    assert pair.src.memory.bytes_per_region == 1
    assert pair.dst.memory.bytes_per_region == 1


def test_replicated_mapper_ignores_kv_head_mismatch():
    self_pt = make_page_table(global_layer_ids=[0])
    peer_pt = make_page_table(global_layer_ids=[0])
    for page_table in (self_pt, peer_pt):
        view = page_table.layer_groups[0].pool_views[0]
        view.pool_role = frozenset({"index_key"})
        view.mapper_kind = MapperKind.REPLICATED

    self_rankinfo = make_rankinfo(instance_name="local", kv_heads_per_rank=1, page_table=self_pt)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=3,
        tp_size=1,
        kv_heads_per_rank=8,
        layer_num_per_pp=[1],
        page_table=peer_pt,
    )
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, ReplicatedMapper)


@pytest.mark.parametrize("peer_dp_rank", [0, 1, 3, 7])
def test_replicated_pool_owner_rotates_by_destination_dp_rank(peer_dp_rank):
    """Exactly one owner per fan-in group, rotated by destination DP rank.

    Mirrors the C++ MLACacheFormatter::needSendCache pairing so the
    replicated traffic spreads across local ranks for multi-DP generation.
    """
    page_table = make_page_table(global_layer_ids=[0])
    view = page_table.layer_groups[0].pool_views[0]
    view.mapper_kind = MapperKind.REPLICATED

    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=8,
        dp_size=8,
        dp_rank=peer_dp_rank,
        enable_attention_dp=True,
        page_table=page_table,
        layer_num_per_pp=[1],
    )
    overlap = PeerOverlap()
    ownership = []
    for tp_rank in range(8):
        self_ri = make_rankinfo(
            instance_name="local",
            tp_size=8,
            tp_rank=tp_rank,
            page_table=page_table,
            layer_num_per_pp=[1],
        )
        reg = _make_peer_registrar(self_ri)
        ownership.append(reg.should_send_pool(overlap, peer_ri, 0, 0))

    # ratio = self_tp(8) / peer_tp_per_dp(1) = 8: exactly one owner, at the
    # slot selected by the destination dp rank.
    assert sum(ownership) == 1
    assert ownership.index(True) == peer_dp_rank % 8


@pytest.mark.parametrize(
    "peer_block_bytes,expected_mapper",
    [(1344, RingMapper), (1024, ReplicatedMapper)],
    ids=["ring_sizes_differ", "ring_sizes_match"],
)
def test_ring_views_move_positions_only_when_ring_sizes_differ(peer_block_bytes, expected_mapper):
    """A 16-slot ring feeding a 21-slot ring needs the position-wise mapper.

    Equal rings keep every position in the same slot, so the region copy is
    already exact and stays in use.
    """
    self_pt = make_page_table(global_layer_ids=[0], block_bytes=[1024])
    peer_pt = make_page_table(global_layer_ids=[0], block_bytes=[peer_block_bytes])
    for page_table in (self_pt, peer_pt):
        view = page_table.layer_groups[0].pool_views[0]
        view.pool_role = frozenset({"mla_hp_tail"})
        view.mapper_kind = MapperKind.REPLICATED
        view.ring_slot_bytes = 64

    reg = _make_peer_registrar(
        make_rankinfo(instance_name="local", kv_heads_per_rank=1, page_table=self_pt)
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=4,
        tp_size=1,
        kv_heads_per_rank=1,
        layer_num_per_pp=[1],
        page_table=peer_pt,
    )
    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert type(mapper) is expected_mapper
    if expected_mapper is RingMapper:
        assert (mapper.src_num_slots, mapper.dst_num_slots) == (16, 21)
        assert mapper.retained_positions == 16


def test_ring_mapper_splits_positions_where_either_ring_wraps():
    """Positions 30..45 of a 16-slot ring land in their slots of a 21-slot ring."""
    mapper = RingMapper([0, 100], [0, 200], slot_bytes=2, src_num_slots=16, dst_num_slots=21)
    pairs = mapper.map_positions(np.array([1000]), np.array([5000]), [(30, 46)])

    moved = {}
    for pair in pairs:
        size = pair.src.memory.bytes_per_region
        assert pair.dst.memory.bytes_per_region == size
        for src, dst in zip(pair.src.memory.ptrs.tolist(), pair.dst.memory.ptrs.tolist()):
            for i in range(size // 2):
                moved[src + 2 * i] = dst + 2 * i
    expected = {
        1000 + layer_src + (p % 16) * 2: 5000 + layer_dst + (p % 21) * 2
        for layer_src, layer_dst in ((0, 0), (100, 200))
        for p in range(30, 46)
    }
    assert moved == expected
    # Runs break at src slot 16 (p=32) and dst slot 21 (p=42): 2 + 10 + 4.
    assert sorted(pair.src.memory.bytes_per_region // 2 for pair in pairs) == [2, 4, 10]

    with pytest.raises(ValueError, match="positions both rings retain"):
        mapper.map_positions(np.array([1000]), np.array([5000]), [(29, 46)])
    with pytest.raises(NotImplementedError):
        mapper.map(None, None)


def test_peer_registrar_tpb_divisible_warns_but_compatible():
    # local=16, peer=32: 32 % 16 == 0 → compatible with warning, register succeeds
    self_rankinfo = make_rankinfo(instance_name="local", tokens_per_block=16)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=5,
        tokens_per_block=32,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info(peer_ri.instance_name, peer_ri.instance_rank) is not None


def test_peer_registrar_tpb_not_divisible_raises():
    # local=16, peer=24: 24 % 16 != 0 → incompatible, register raises ValueError
    self_rankinfo = make_rankinfo(instance_name="local", tokens_per_block=16)
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=6,
        tokens_per_block=24,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    with pytest.raises(ValueError):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


@pytest.mark.parametrize("mapper_kind", [MapperKind.NHD, MapperKind.REPLICATED])
def test_peer_registrar_exact_tpb_mapper_rejects_divisible_mismatch(mapper_kind):
    self_pt = make_page_table()
    peer_pt = make_page_table()
    self_pt.layer_groups[0].pool_views[0].mapper_kind = mapper_kind
    peer_pt.layer_groups[0].pool_views[0].mapper_kind = mapper_kind
    self_ri = make_rankinfo(page_table=self_pt, tokens_per_block=16)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=7,
        page_table=peer_pt,
        tokens_per_block=32,
    )
    reg = _make_peer_registrar(self_ri)

    with pytest.raises(ValueError):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_intact_mapper_region_size_mismatch_raises():
    with pytest.raises(ValueError, match="cache region size mismatch"):
        IntactMapper([0], [0], 256, 128)


def test_replicated_mapper_per_layer_size_mismatch_raises():
    with pytest.raises(ValueError, match="Replicated cache region size mismatch"):
        ReplicatedMapper(
            src_layer_offsets=[0, 128],
            dst_layer_offsets=[0, 64],
            self_bytes_per_layer=128,
            peer_bytes_per_layer=64,
        )


def test_replicated_mapper_selects_partial_layer_range():
    """PP mismatch selects the overlap layers via explicit offsets.

    The peer slot holds a superset of layers; only the overlap moves, and
    contiguous layers on both sides merge into one fragment.
    """
    mapper = ReplicatedMapper(
        src_layer_offsets=[0, 128],  # self slot: 2 layers x 128B
        dst_layer_offsets=[128, 256],  # peer slot: 3 layers x 128B, overlap at 1..2
        self_bytes_per_layer=128,
        peer_bytes_per_layer=128,
    )

    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=256)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=384)),
    )

    assert pair.src.memory.ptrs.tolist() == [1000]
    assert pair.dst.memory.ptrs.tolist() == [2128]
    assert pair.src.memory.bytes_per_region == 256
    assert pair.dst.memory.bytes_per_region == 256


def test_intact_mapper_splits_non_contiguous_runs():
    """Interleaved slots (another role class between layers) split runs.

    Source layers sit at non-uniform strides (something interleaves after
    layer 0); destination is densely packed. Runs must break where either
    side is discontiguous, and each fragment must carry the run's bytes.
    """
    mapper = IntactMapper(
        src_layer_offsets=[0, 192, 320],  # gap after layer 0 (64B interleaved)
        dst_layer_offsets=[0, 128, 256],  # dense
        self_bytes_per_layer=128,
        peer_bytes_per_layer=128,
    )

    pairs = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=448)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=384)),
    )

    assert isinstance(pairs, list) and len(pairs) == 2
    # Run 1: layer 0 alone (src gap breaks the run).
    assert pairs[0].src.memory.ptrs.tolist() == [1000]
    assert pairs[0].dst.memory.ptrs.tolist() == [2000]
    assert pairs[0].src.memory.bytes_per_region == 128
    # Run 2: layers 1-2 contiguous on both sides -> merged.
    assert pairs[1].src.memory.ptrs.tolist() == [1192]
    assert pairs[1].dst.memory.ptrs.tolist() == [2128]
    assert pairs[1].src.memory.bytes_per_region == 256


def test_nhd_mapper_rejects_non_divisible_region_geometry():
    self_ri = make_rankinfo(kv_heads_per_rank=2, tokens_per_block=2)
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=1,
        kv_heads_per_rank=4,
        tokens_per_block=2,
    )

    with pytest.raises(ValueError, match="not evenly divisible"):
        NHDHeadMismatchMapper(
            src_layer_offsets=[0],
            dst_layer_offsets=[0],
            self_ri=self_ri,
            peer_ri=peer_ri,
            self_kv_heads=self_ri.attention.kv_heads_per_rank,
            peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
            self_bytes_per_layer=17,
            peer_bytes_per_layer=32,
            self_buffers_per_layer=2,
            peer_buffers_per_layer=2,
        )


def test_nhd_mapper_rejects_tokens_per_block_mismatch():
    self_ri = make_rankinfo(tokens_per_block=2)
    peer_ri = make_rankinfo(instance_name="peer", tokens_per_block=4)

    with pytest.raises(ValueError, match="requires equal tokens_per_block"):
        NHDHeadMismatchMapper(
            src_layer_offsets=[0],
            dst_layer_offsets=[0],
            self_ri=self_ri,
            peer_ri=peer_ri,
            self_kv_heads=self_ri.attention.kv_heads_per_rank,
            peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
            self_bytes_per_layer=32,
            peer_bytes_per_layer=64,
            self_buffers_per_layer=2,
            peer_buffers_per_layer=2,
        )


def test_get_buffers_per_layer_rejects_non_uniform_nhd_entries():
    pool_view = PoolView(
        pool_idx=0,
        buffer_entries=np.array(
            [(0, 0, 16), (0, 16, 16), (1, 32, 16)],
            dtype=BUFFER_ENTRY_DTYPE,
        ),
        mapper_kind=MapperKind.NHD,
    )

    with pytest.raises(ValueError, match="layer_group=3, pool=4"):
        PeerRegistrar._get_buffers_per_layer(
            pool_view,
            layer_group_id=3,
            pool_idx=4,
        )


def test_non_uniform_view_geometry_rejected_for_all_kinds():
    """Entries-driven views require uniform per-layer regions for every kind.

    Under the unified contract INDEXED views are no longer exempt: a view
    whose layers have different region sizes cannot be addressed per layer
    and must fail loudly instead of transferring garbage.
    """
    entries = np.array(
        [(0, 0, 16), (0, 16, 16), (1, 32, 16)],
        dtype=BUFFER_ENTRY_DTYPE,
    )
    self_pt = make_page_table()
    peer_pt = make_page_table()
    self_pt.layer_groups[0].pool_views[0].buffer_entries = entries
    peer_pt.layer_groups[0].pool_views[0].buffer_entries = entries.copy()
    self_ri = make_rankinfo(page_table=self_pt)
    peer_ri = make_rankinfo(instance_name="peer", page_table=peer_pt)
    reg = _make_peer_registrar(self_ri)
    with pytest.raises(ValueError, match="not evenly distributed"):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_peer_registrar_allows_byte_aligned_subbyte_head_mismatch():
    """Byte-aligned sub-byte head slicing is allowed on the HND path.

    Per-head bytes are integral here: tpb=16 x dims=8 x 0.5B = 64B.
    """
    self_ri = make_rankinfo(
        element_bytes=0.5,
        kv_heads_per_rank=2,
        tp_size=2,
        page_table=make_page_table(),
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        element_bytes=0.5,
        kv_heads_per_rank=4,
        tp_size=1,
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1, kv_heads=4),
    )
    reg = _make_peer_registrar(self_ri)
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))

    assert isinstance(mapper, HNDHeadMismatchMapper)


def test_peer_registrar_rejects_misaligned_subbyte_head_mismatch():
    """Head slicing that lands mid-byte must fail at registration.

    tpb=1 x dims=1 x 0.5B = 0.5B per head is not byte-aligned.
    """
    self_ri = make_rankinfo(
        element_bytes=0.5,
        kv_heads_per_rank=2,
        tokens_per_block=1,
        dims_per_head=1,
        tp_size=2,
        page_table=make_page_table(),
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        element_bytes=0.5,
        kv_heads_per_rank=4,
        tokens_per_block=1,
        dims_per_head=1,
        tp_size=1,
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1, kv_heads=4),
    )
    reg = _make_peer_registrar(self_ri)

    with pytest.raises(ValueError):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_peer_registrar_dispatches_nhd_mapper():
    self_pt = make_page_table()
    peer_pt = make_page_table(block_bytes=[2048], mamba_tp=1, kv_heads=4)
    self_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    peer_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    self_ri = make_rankinfo(
        kv_heads_per_rank=2,
        tp_size=2,
        page_table=self_pt,
    )
    peer_ri = make_rankinfo(
        instance_name="peer",
        kv_heads_per_rank=4,
        tp_size=1,
        page_table=peer_pt,
    )
    reg = _make_peer_registrar(self_ri)
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))

    assert isinstance(mapper, NHDHeadMismatchMapper)


def test_peer_registrar_warns_for_nhd_head_mismatch(monkeypatch):
    self_pt = make_page_table()
    peer_pt = make_page_table(block_bytes=[2048], mamba_tp=1, kv_heads=4)
    self_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    peer_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    self_ri = make_rankinfo(kv_heads_per_rank=2, tp_size=2, page_table=self_pt)
    peer_ri = make_rankinfo(
        instance_name="peer",
        kv_heads_per_rank=4,
        tp_size=1,
        page_table=peer_pt,
    )
    warnings = []
    monkeypatch.setattr(
        peer_module.logger,
        "warning_once",
        lambda *message, key: warnings.append((" ".join(map(str, message)), key)),
    )

    _make_peer_registrar(self_ri).register(
        peer_ri.instance_name,
        peer_ri.instance_rank,
        peer_ri,
    )

    assert len(warnings) == 1
    message, key = warnings[0]
    assert "4 NIXL descriptors per transferred token per peer" in message
    assert "local_kv_heads=2, peer_kv_heads=4" in message
    assert key == "native-nhd-head-mismatch-2-4-4"


def test_peer_registrar_nhd_head_match_uses_intact_mapper():
    """NHD + equal heads takes the merged-run fast path, not per-token slicing.

    With a dedicated (non-interleaved) K/V pool the run merge collapses the
    whole class region into a single fragment per block — the fragment-count
    budget for separate layouts.
    """
    self_pt = make_page_table()
    peer_pt = make_page_table()
    self_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    peer_pt.layer_groups[0].pool_views[0].mapper_kind = MapperKind.NHD
    self_ri = make_rankinfo(page_table=self_pt)
    peer_ri = make_rankinfo(instance_name="peer", instance_rank=9, page_table=peer_pt)
    reg = _make_peer_registrar(self_ri)
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    mapper = reg.get_kv_map(peer_ri, (0, 0), (0, 0))
    assert isinstance(mapper, IntactMapper)
    assert not isinstance(mapper, NHDHeadMismatchMapper)

    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000, 5000]), bytes_per_region=1024)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000, 6000]), bytes_per_region=1024)),
    )
    # Fully contiguous on both sides -> exactly one fragment per block.
    assert not isinstance(pair, list)
    assert pair.src.memory.ptrs.tolist() == [1000, 5000]
    assert pair.dst.memory.ptrs.tolist() == [2000, 6000]
    assert pair.src.memory.bytes_per_region == 1024


def test_indexed_head_mismatch_subbyte_geometry_is_entries_derived():
    """HND head-mismatch byte math comes from slot bytes, never element_bytes.

    Emulates an NVFP4-like cache: element_bytes is fractional (0.5), but the
    slot size registered by storage is whole bytes, so every derived offset
    and fragment size must be an exact integer.
    """
    # self: 2 kv heads/rank, per-head bytes = 16 tokens x 8 dims x 0.5B = 64.
    self_ri = make_rankinfo(
        tp_size=1,
        tp_rank=0,
        kv_heads_per_rank=2,
        tokens_per_block=16,
        dims_per_head=8,
        element_bytes=0.5,
    )
    # peer: twice the TP -> 1 kv head/rank, half the slot bytes.
    peer_ri = make_rankinfo(
        instance_name="peer",
        tp_size=2,
        tp_rank=1,
        kv_heads_per_rank=1,
        tokens_per_block=16,
        dims_per_head=8,
        element_bytes=0.5,
    )
    mapper = HNDHeadMismatchMapper(
        src_layer_offsets=[0, 256],  # 2 layers x 256B/layer (kv_factor 2 x 128B)
        dst_layer_offsets=[0, 128],  # 2 layers x 128B/layer (kv_factor 2 x 64B)
        self_ri=self_ri,
        peer_ri=peer_ri,
        self_kv_heads=self_ri.attention.kv_heads_per_rank,
        peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
        self_bytes_per_layer=256,
        peer_bytes_per_layer=128,
        self_buffers_per_layer=2,
        peer_buffers_per_layer=2,
    )

    pair = mapper.map(
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=512)),
        SpecRegion(memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=256)),
    )
    # peer tp_rank=1 selects head 1 inside self's per-rank pair of heads:
    # src_head_off = 1 x 64B; fragments = (layer, k/v) x 2 layers.
    assert pair.src.memory.ptrs.tolist() == [1064, 1192, 1320, 1448]
    assert pair.dst.memory.ptrs.tolist() == [2000, 2064, 2128, 2192]
    assert pair.src.memory.bytes_per_region == 64
    assert pair.src.memory.ptrs.dtype == np.int64
    assert pair.dst.memory.ptrs.dtype == np.int64


def test_indexed_head_mismatch_inconsistent_slot_geometry_raises():
    self_ri = make_rankinfo(tp_size=1, kv_heads_per_rank=2)
    peer_ri = make_rankinfo(instance_name="peer", tp_size=2, kv_heads_per_rank=1)
    with pytest.raises(ValueError, match="HND bytes per head mismatch"):
        HNDHeadMismatchMapper(
            src_layer_offsets=[0, 256],
            dst_layer_offsets=[0, 256],
            self_ri=self_ri,
            peer_ri=peer_ri,
            self_kv_heads=self_ri.attention.kv_heads_per_rank,
            peer_kv_heads=peer_ri.attention.kv_heads_per_rank,
            self_bytes_per_layer=256,
            peer_bytes_per_layer=256,  # should be 128 for half the heads
            self_buffers_per_layer=2,
            peer_buffers_per_layer=2,
        )


# ---------------------------------------------------------------------------
# Policy dispatch: the policy is chosen by CacheKind; each policy picks the
# mapper for a view from its MapperKind, including REPLICATED.
# ---------------------------------------------------------------------------


def _add_replicated_side_view(page_table, *, bytes_per_layer=8):
    """Graft a replicated recurrent side view (e.g. PLE) onto the mamba group."""
    mamba_lg = page_table.layer_groups[1]
    pool_group = page_table.pool_groups[mamba_lg.pool_group_idx]
    pool_group.pools.append(
        PhysicalPool(base_address=0xC000, slot_bytes=bytes_per_layer, num_slots=128)
    )
    mamba_lg.pool_views.append(
        PoolView(
            pool_idx=len(pool_group.pools) - 1,
            buffer_entries=np.array(
                [(0, 0, bytes_per_layer), (1, bytes_per_layer, bytes_per_layer)],
                dtype=BUFFER_ENTRY_DTYPE,
            ),
            pool_role=frozenset({"ple_ngram_context"}),
            mapper_kind=MapperKind.REPLICATED,
            bytes_per_layer=bytes_per_layer,
        )
    )
    return len(mamba_lg.pool_views) - 1


def test_policy_dispatch_keys_on_cache_kind_only():
    reg = _make_peer_registrar(make_rankinfo(instance_name="local"))
    assert isinstance(reg._get_policy(CacheKind.PAGED), AttentionPolicy)
    assert isinstance(reg._get_policy(CacheKind.STATE), MambaPolicy)


def test_mamba_replicated_side_view_elects_one_sender():
    """Replicated side state elects one sender per fan-in group.

    Sharded conv state on the same layer group is sent by every mamba TP rank.
    """
    peer_pt = make_page_table(mamba_tp=1)
    _add_replicated_side_view(peer_pt)
    peer_ri = make_rankinfo(instance_name="peer", tp_size=1, page_table=peer_pt)
    overlap = PeerOverlap()

    conv_ownership = []
    side_ownership = []
    for tp_rank in range(2):
        self_pt = make_page_table(mamba_tp=2)
        side_idx = _add_replicated_side_view(self_pt)
        self_ri = make_rankinfo(
            instance_name="local", tp_size=2, tp_rank=tp_rank, page_table=self_pt
        )
        reg = _make_peer_registrar(self_ri)
        conv_ownership.append(reg.should_send_pool(overlap, peer_ri, 1, 0))
        side_ownership.append(reg.should_send_pool(overlap, peer_ri, 1, side_idx))

    assert conv_ownership == [True, True]
    assert side_ownership == [True, False]


def test_mamba_replicated_side_view_copies_whole_layers_under_tp_mismatch():
    """REPLICATED state ignores mamba TP.

    The head-match mapper is used even when conv/SSM on the same group need a
    resharding mapper.
    """
    self_pt = make_page_table(mamba_tp=2)
    self_side = _add_replicated_side_view(self_pt)
    peer_pt = make_page_table(mamba_tp=1)
    peer_side = _add_replicated_side_view(peer_pt)
    self_ri = make_rankinfo(instance_name="local", tp_size=2, page_table=self_pt)
    peer_ri = make_rankinfo(instance_name="peer", tp_size=1, page_table=peer_pt)
    reg = _make_peer_registrar(self_ri)

    mapper = reg.get_kv_map(peer_ri, (1, self_side), (1, peer_side))
    assert isinstance(mapper, MambaHeadMatchMapper)
    conv_mapper = reg.get_kv_map(peer_ri, (1, 0), (1, 0))
    assert isinstance(conv_mapper, ConvStateMismatchMapper)


def test_attention_replicated_validation_ignores_state_groups():
    """A STATE-only replicated-role mismatch is MambaPolicy's to reject."""
    self_pt = make_page_table()
    _add_replicated_side_view(self_pt)
    peer_pt = make_page_table()
    AttentionPolicy.validate_peer_compatible(self_pt, peer_pt)
    ri = make_rankinfo(instance_name="local", page_table=self_pt)
    with pytest.raises(ValueError, match="MambaPolicy.*differ on overlapping layers"):
        MambaPolicy.validate_peer_compatible(ri, ri, self_pt, peer_pt)


def test_attention_replicated_validation_rejects_missing_index_key_view():
    self_pt = make_page_table(global_layer_ids=[0])
    view = self_pt.layer_groups[0].pool_views[0]
    view.pool_role = frozenset({"index_key"})
    view.mapper_kind = MapperKind.REPLICATED
    peer_pt = make_page_table(global_layer_ids=[0])
    with pytest.raises(ValueError, match="AttentionPolicy.*differ on overlapping layers"):
        AttentionPolicy.validate_peer_compatible(self_pt, peer_pt)


@pytest.mark.parametrize(
    "local_draft,peer_draft,embedded_dspark",
    [(0, 0, False), (1, 1, False), (1, 0, False), (0, 1, False), (3, 0, True), (0, 3, True)],
    ids=["0-0", "1-1", "1-0", "0-1", "dspark-3-0", "dspark-0-3"],
)
def test_peer_registrar_requires_matching_unified_draft_layers(
    local_draft: int, peer_draft: int, embedded_dspark: bool
) -> None:
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.num_draft_layers = local_draft
    reg = _make_peer_registrar(self_rankinfo, requires_embedded_dspark_kv_match=embedded_dspark)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    peer_ri.num_draft_layers = peer_draft
    if local_draft != peer_draft:
        with pytest.raises(
            ValueError,
            match=f"draft KV layer count differs.*local={local_draft}, peer={peer_draft}",
        ) as error:
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
        if embedded_dspark:
            assert "same DSpark configuration on both workers" in str(error.value)
            assert "TRTLLM_DISAGG_SHARED_DRAFT_KV" not in str(error.value)
        return

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info("peer", 1) == peer_ri


@pytest.mark.parametrize(("local_dtype", "peer_dtype"), [("FP8", "FP8"), ("FP8", "BF16")])
def test_peer_registrar_requires_matching_unified_draft_kv_dtype(
    local_dtype: str, peer_dtype: str
) -> None:
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.num_draft_layers = 1
    self_rankinfo.draft_kv_dtype = local_dtype
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
    peer_ri.num_draft_layers = 1
    peer_ri.draft_kv_dtype = peer_dtype
    if local_dtype != peer_dtype:
        with pytest.raises(
            ValueError, match=f"draft KV dtype differs.*local={local_dtype}, peer={peer_dtype}"
        ):
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
        return

    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info("peer", 1) == peer_ri


@pytest.mark.parametrize(
    ("self_kwargs", "peer_kwargs", "compatible"),
    [
        # GQA draft layers carry the target's per-rank heads, which differ here.
        ({"tp_size": 1, "kv_heads_per_rank": 2}, {"tp_size": 2, "kv_heads_per_rank": 1}, False),
        # Attention DP keeps every head on each rank at any TP size.
        (
            {"tp_size": 1, "kv_heads_per_rank": 2, "enable_attention_dp": True},
            {"tp_size": 4, "dp_size": 4, "kv_heads_per_rank": 2, "enable_attention_dp": True},
            True,
        ),
        # A K-only (MLA) cache holds the whole latent on every rank.
        (
            {"tp_size": 1, "kv_heads_per_rank": 1, "is_mla": True},
            {"tp_size": 4, "kv_heads_per_rank": 1, "is_mla": True},
            True,
        ),
    ],
    ids=["gqa_different_attention_tp", "attention_dp", "mla"],
)
def test_peer_registrar_shares_draft_layers_when_heads_per_rank_agree(
    self_kwargs: dict, peer_kwargs: dict, compatible: bool
) -> None:
    def mamba_tp(kwargs: dict) -> int:
        # The synthetic recurrent state is sharded by TP unless attention DP.
        return 1 if kwargs.get("enable_attention_dp") else kwargs["tp_size"]

    self_rankinfo = make_rankinfo(
        instance_name="local",
        page_table=make_page_table(mamba_tp=mamba_tp(self_kwargs)),
        **self_kwargs,
    )
    self_rankinfo.num_draft_layers = 5
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(mamba_tp=mamba_tp(peer_kwargs)),
        **peer_kwargs,
    )
    peer_ri.num_draft_layers = 5
    if not compatible:
        with pytest.raises(ValueError, match="same attention TP size"):
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
        return
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info("peer", 1) == peer_ri


@pytest.mark.parametrize("peer_hosts_draft_layers", [True, False], ids=["both_host", "local_hosts"])
@pytest.mark.parametrize(
    ("peer_tp_size", "peer_dp_size", "peer_kv_heads", "peer_attention_dp"),
    [(4, 1, 1, False), (2, 2, 2, True)],
    ids=["tp_mismatch", "attention_dp_mismatch"],
)
def test_peer_registrar_accepts_hosted_draft_layers_across_tp_and_attention_dp(
    peer_tp_size: int,
    peer_dp_size: int,
    peer_kv_heads: int,
    peer_attention_dp: bool,
    peer_hosts_draft_layers: bool,
) -> None:
    """Managers hosting draft layers share them across attention TP; the views reshard.

    A peer with appended draft layers still needs the same attention TP.
    """
    self_rankinfo = make_rankinfo(instance_name="local")
    self_rankinfo.num_draft_layers = 1
    self_rankinfo.draft_layers_reshard_across_tp = True
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        tp_size=peer_tp_size,
        dp_size=peer_dp_size,
        kv_heads_per_rank=peer_kv_heads,
        enable_attention_dp=peer_attention_dp,
        layer_num_per_pp=[2],
        # Same bytes per KV head as the local side's 2 heads in 1024-byte blocks.
        page_table=make_page_table(
            block_bytes=[512 * peer_kv_heads],
            mamba_tp=1 if peer_attention_dp else peer_tp_size,
            kv_heads=peer_kv_heads,
        ),
    )
    peer_ri.num_draft_layers = 1
    peer_ri.draft_layers_reshard_across_tp = peer_hosts_draft_layers
    if not peer_hosts_draft_layers:
        with pytest.raises(ValueError, match="same attention TP size"):
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
        return
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    assert reg.get_peer_rank_info("peer", 1) == peer_ri
