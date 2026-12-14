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

from dataclasses import asdict

import numpy as np
import pytest

import tensorrt_llm._torch.disaggregation.native.peer as peer_module
from tensorrt_llm._torch.disaggregation.base.region import (
    IndexRange,
    KVRegionSpec,
    MemRegionGroup,
    SpecRegion,
)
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
)
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerOverlap, PeerRegistrar
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    BUFFER_ENTRY_DTYPE,
    AttentionLayerGroup,
    KVCachePageTable,
    LocalLayer,
    MambaLayerGroup,
    MapperKind,
    PhysicalPool,
    PhysicalPoolGroup,
    PoolView,
)

pytestmark = pytest.mark.cpu_only


def make_page_table(pool_ptrs=None, block_bytes=None, global_layer_ids=None, mamba_tp=2):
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
            PoolView(pool_idx=pi, buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE))
        )
    physical_pools = [
        PhysicalPool(base_address=ptr, slot_bytes=bs, num_slots=128)
        for ptr, bs in zip(pool_ptrs, block_bytes)
    ]

    attn_lg = AttentionLayerGroup(
        pool_group_idx=0,
        kv_head_num_per_rank=2,
        sliding_window_size=None,
        local_layers=local_layers,
        pool_views=pool_views,
    )
    mamba_lg = MambaLayerGroup(
        pool_group_idx=1,
        mamba_layer_offsets={100: 0, 101: 1},
        conv_states=PhysicalPool(base_address=0xA000, slot_bytes=4096 // mamba_tp, num_slots=128),
        ssm_states=PhysicalPool(base_address=0xB000, slot_bytes=8192 // mamba_tp, num_slots=128),
        conv_section_bytes=[1024 // mamba_tp, 512 // mamba_tp, 512 // mamba_tp],
        ssm_bytes_per_head=64,
    )
    pool_groups = [PhysicalPoolGroup(pools=physical_pools)]

    return KVCachePageTable(
        tokens_per_block=16,
        layer_groups=[attn_lg, mamba_lg],
        pool_groups=pool_groups,
    )


def make_draft_page_table(
    bytes_per_token,
    tokens_per_block,
    global_layer_ids=(61, 62),
    kv_heads_per_rank=1,
    total_kv_heads=None,
):
    """A KVCachePageTable of standalone drafter layers.

    The drafter's context is full-sequence KV on every rank (``cp_as_tp``): one
    plane per layer whose page holds ``kv_heads_per_rank`` heads of
    ``bytes_per_token`` bytes per token each (a single latent for an MLA drafter).
    """
    bytes_per_layer = bytes_per_token * kv_heads_per_rank * tokens_per_block
    local_layers = [
        LocalLayer(local_layer_id=i, global_layer_id=gid) for i, gid in enumerate(global_layer_ids)
    ]
    entries = [(i, i * bytes_per_layer, bytes_per_layer) for i in range(len(global_layer_ids))]
    view = PoolView(
        pool_idx=0,
        buffer_entries=np.array(entries, dtype=BUFFER_ENTRY_DTYPE),
        pool_role=frozenset({"key"}),
        mapper_kind=MapperKind.INDEXED,
        bytes_per_layer=bytes_per_layer,
    )
    group = AttentionLayerGroup(
        pool_group_idx=0,
        kv_head_num_per_rank=kv_heads_per_rank,
        local_layers=local_layers,
        pool_views=[view],
        cp_as_tp=True,
        total_kv_head_num=total_kv_heads or kv_heads_per_rank,
    )
    pool = PhysicalPool(
        base_address=0x1000, slot_bytes=bytes_per_layer * len(global_layer_ids), num_slots=8
    )
    return KVCachePageTable(
        tokens_per_block=tokens_per_block,
        layer_groups=[group],
        pool_groups=[PhysicalPoolGroup(pools=[pool])],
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
    pt = make_page_table()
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
            page_table=make_page_table(),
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


def _make_peer_registrar(self_rankinfo):
    pt = self_rankinfo.page_table if self_rankinfo.page_table else make_page_table()
    real_kv_extractor = KVRegionExtractorV1(pt)
    reg = PeerRegistrar(self_rankinfo, real_kv_extractor)
    return reg


def test_peer_registrar_register_and_get():
    self_rankinfo = make_rankinfo(instance_name="local")
    reg = _make_peer_registrar(self_rankinfo)
    peer_ri = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        layer_num_per_pp=[2],
        page_table=make_page_table(),
    )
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


def test_standalone_draft_peers_must_store_the_same_bytes_per_token():
    """Draft pages are copied as bytes, so a peer that stores another dtype is rejected."""
    bf16 = make_draft_page_table(bytes_per_token=1152, tokens_per_block=64)
    fp8 = make_draft_page_table(bytes_per_token=576, tokens_per_block=64)
    fp8_big_pages = make_draft_page_table(bytes_per_token=576, tokens_per_block=128)

    AttentionPolicy.validate_peer_compatible(bf16, bf16, 64, 64)
    AttentionPolicy.validate_peer_compatible(fp8, fp8, 64, 64)
    # The pages differ in size, the bytes per token do not.
    AttentionPolicy.validate_peer_compatible(fp8, fp8_big_pages, 64, 128)
    with pytest.raises(ValueError, match="context_kv_dtype"):
        AttentionPolicy.validate_peer_compatible(fp8, bf16, 64, 64)
    with pytest.raises(ValueError, match="context_kv_dtype"):
        AttentionPolicy.validate_peer_compatible(bf16, fp8, 64, 64)
    with pytest.raises(ValueError, match="context_kv_dtype"):
        AttentionPolicy.validate_peer_compatible(fp8_big_pages, bf16, 128, 64)
    # Without the pages' token counts only the layouts are compared, as before.
    AttentionPolicy.validate_peer_compatible(fp8, bf16)


def test_standalone_draft_peers_may_hold_different_numbers_of_heads_per_rank():
    """A GQA drafter's pages hold the rank's heads: TP and attention-DP ranks differ in size, not format."""
    tp4 = make_draft_page_table(256, 64, kv_heads_per_rank=1, total_kv_heads=4)
    tp2 = make_draft_page_table(256, 64, kv_heads_per_rank=2, total_kv_heads=4)
    dp = make_draft_page_table(256, 64, kv_heads_per_rank=4, total_kv_heads=4)

    for local, peer in ((tp2, dp), (dp, tp2), (tp4, tp2), (tp4, dp)):
        AttentionPolicy.validate_peer_compatible(local, peer, 64, 64)
    # Another tokens-per-block changes the page size as well, not the format.
    AttentionPolicy.validate_peer_compatible(
        tp2, make_draft_page_table(256, 128, kv_heads_per_rank=4, total_kv_heads=4), 64, 128
    )
    # A different storage format is still rejected, whatever the heads per rank.
    fp8_dp = make_draft_page_table(128, 64, kv_heads_per_rank=4, total_kv_heads=4)
    with pytest.raises(ValueError, match="context_kv_dtype"):
        AttentionPolicy.validate_peer_compatible(tp2, fp8_dp, 64, 64)
    with pytest.raises(ValueError, match="context_kv_dtype"):
        AttentionPolicy.validate_peer_compatible(fp8_dp, tp2, 64, 64)
    # So is a different number of heads in total.
    eight_heads = make_draft_page_table(256, 64, kv_heads_per_rank=2, total_kv_heads=8)
    with pytest.raises(ValueError, match="global KV head counts"):
        AttentionPolicy.validate_peer_compatible(tp2, eight_heads, 64, 64)


def test_standalone_draft_bytes_per_token_ignores_ordinary_attention_layers():
    """Target layers pair by page layout; only the drafter's full-sequence groups are compared."""
    AttentionPolicy.validate_peer_compatible(
        make_page_table(block_bytes=[1024]), make_page_table(block_bytes=[2048]), 16, 16
    )


def test_peer_registrar_rejects_draft_peers_that_store_different_dtypes():
    """The registrar hands both sides' page sizes to the draft storage check."""
    local = make_rankinfo(
        instance_name="local",
        tp_size=1,
        kv_heads_per_rank=1,
        tokens_per_block=64,
        is_mla=True,
        layer_num_per_pp=[2],
        page_table=make_draft_page_table(bytes_per_token=1152, tokens_per_block=64),
    )
    reg = _make_peer_registrar(local)
    peer = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        tp_size=1,
        kv_heads_per_rank=1,
        tokens_per_block=64,
        is_mla=True,
        layer_num_per_pp=[2],
        page_table=make_draft_page_table(bytes_per_token=576, tokens_per_block=64),
    )
    with pytest.raises(ValueError, match="context_kv_dtype"):
        reg.register(peer.instance_name, peer.instance_rank, peer)


def test_peer_registrar_accepts_draft_peers_with_different_heads_per_rank():
    """Context TP ranks hold part of the drafter's heads, attention-DP generation ranks all of them."""
    local = make_rankinfo(
        instance_name="local",
        tp_size=2,
        kv_heads_per_rank=1,
        tokens_per_block=64,
        is_mla=True,
        layer_num_per_pp=[2],
        page_table=make_draft_page_table(256, 64, kv_heads_per_rank=2, total_kv_heads=4),
    )
    reg = _make_peer_registrar(local)
    peer = make_rankinfo(
        instance_name="peer",
        instance_rank=1,
        tp_size=1,
        kv_heads_per_rank=1,
        tokens_per_block=64,
        is_mla=True,
        enable_attention_dp=True,
        layer_num_per_pp=[2],
        page_table=make_draft_page_table(256, 64, kv_heads_per_rank=4, total_kv_heads=4),
    )

    reg.register(peer.instance_name, peer.instance_rank, peer)

    assert reg.get_peer_rank_info("peer", 1) is peer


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
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1),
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


def test_peer_registrar_builds_mapper_for_different_replicated_ring_sizes():
    self_pt = make_page_table(block_bytes=[32], global_layer_ids=[0])
    peer_pt = make_page_table(block_bytes=[46], global_layer_ids=[0])
    for page_table, window_size in ((self_pt, 16), (peer_pt, 23)):
        layer_group = page_table.layer_groups[0]
        layer_group.sliding_window_size = window_size
        layer_group.pool_views[0].mapper_kind = MapperKind.REPLICATED

    self_ri = make_rankinfo(instance_name="local", page_table=self_pt)
    peer_ri = make_rankinfo(instance_name="peer", page_table=peer_pt)
    mapper = _make_peer_registrar(self_ri).get_kv_map(peer_ri, (0, 0), (0, 0))
    token_spec = KVRegionSpec(tokens=IndexRange(0, 6))

    pair = mapper.map(
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=32),
            spec=token_spec,
        ),
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=46),
            spec=token_spec,
        ),
    )

    assert isinstance(mapper, ReplicatedMapper)
    assert not isinstance(pair, list)
    assert pair.src.memory.ptrs.tolist() == [1000]
    assert pair.dst.memory.ptrs.tolist() == [2000]
    assert pair.src.memory.bytes_per_region == 14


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


def test_replicated_mapper_remaps_different_ring_sizes_by_token_position():
    mapper = ReplicatedMapper(
        src_layer_offsets=[0, 32],
        dst_layer_offsets=[0, 46],
        self_bytes_per_layer=32,
        peer_bytes_per_layer=46,
        self_window_size=16,
        peer_window_size=23,
    )
    token_spec = KVRegionSpec(tokens=IndexRange(0, 2032))

    pairs = mapper.map(
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=64),
            spec=token_spec,
        ),
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=92),
            spec=token_spec,
        ),
    )

    assert isinstance(pairs, list)
    assert [pair.src.memory.ptrs.tolist() for pair in pairs] == [
        [1002],
        [1016],
        [1000],
        [1034],
        [1048],
        [1032],
    ]
    assert [pair.dst.memory.ptrs.tolist() for pair in pairs] == [
        [2032],
        [2000],
        [2016],
        [2078],
        [2046],
        [2062],
    ]
    assert [pair.src.memory.bytes_per_region for pair in pairs] == [14, 16, 2] * 2


def test_replicated_mapper_remaps_only_tokens_in_short_slice():
    mapper = ReplicatedMapper(
        src_layer_offsets=[0],
        dst_layer_offsets=[0],
        self_bytes_per_layer=32,
        peer_bytes_per_layer=46,
        self_window_size=16,
        peer_window_size=23,
    )
    token_spec = KVRegionSpec(tokens=IndexRange(0, 6))

    pair = mapper.map(
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([1000]), bytes_per_region=32),
            spec=token_spec,
        ),
        SpecRegion(
            memory=MemRegionGroup(ptrs=np.array([2000]), bytes_per_region=46),
            spec=token_spec,
        ),
    )

    assert not isinstance(pair, list)
    assert pair.src.memory.ptrs.tolist() == [1000]
    assert pair.dst.memory.ptrs.tolist() == [2000]
    assert pair.src.memory.bytes_per_region == 14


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
    reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)

    with pytest.raises(ValueError, match="not uniform"):
        reg.get_kv_map(peer_ri, (0, 0), (0, 0))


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
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1),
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
        page_table=make_page_table(block_bytes=[2048], mamba_tp=1),
    )
    reg = _make_peer_registrar(self_ri)

    with pytest.raises(ValueError):
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)


def test_peer_registrar_dispatches_nhd_mapper():
    self_pt = make_page_table()
    peer_pt = make_page_table(block_bytes=[2048], mamba_tp=1)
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
    peer_pt = make_page_table(block_bytes=[2048], mamba_tp=1)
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
            self_bytes_per_layer=256,
            peer_bytes_per_layer=256,  # should be 128 for half the heads
            self_buffers_per_layer=2,
            peer_buffers_per_layer=2,
        )


def test_fp4_mla_scale_mode_is_not_exchanged_when_unset():
    """With the default static FP4 MLA scales the peers exchange exactly the record they did."""
    rank_info = make_rankinfo(is_mla=True, kv_heads_per_rank=1)
    assert rank_info.attention.fp4_mla_scale_mode is None
    assert rank_info.attention.to_dict() == asdict(rank_info.attention)
    received = RankInfo.from_bytes(rank_info.to_bytes())
    assert received.attention.fp4_mla_scale_mode is None
    assert received == rank_info


def test_fp4_mla_scale_mode_round_trips_through_the_rank_info_record():
    rank_info = make_rankinfo(is_mla=True, kv_heads_per_rank=1)
    rank_info.attention.fp4_mla_scale_mode = "data_free"
    record = rank_info.attention.to_dict()
    assert record == {**asdict(rank_info.attention), "fp4_mla_scale_mode": "data_free"}
    received = RankInfo.from_bytes(rank_info.to_bytes())
    assert received.attention.fp4_mla_scale_mode == "data_free"
    assert received.attention == rank_info.attention


@pytest.mark.parametrize(
    "local_mode, peer_mode",
    [(None, None), ("data_free", "data_free"), ("data_free", None), (None, "data_free")],
)
def test_peers_must_use_the_same_fp4_mla_scale_mode(local_mode, peer_mode):
    """FP4 MLA pages store no global scale, so a peer with another scale mode is rejected."""
    self_rankinfo = make_rankinfo(instance_name="local")
    peer_ri = make_rankinfo(
        instance_name="peer", instance_rank=1, layer_num_per_pp=[2], page_table=make_page_table()
    )
    if local_mode is not None:
        self_rankinfo.attention.fp4_mla_scale_mode = local_mode
    if peer_mode is not None:
        peer_ri.attention.fp4_mla_scale_mode = peer_mode
    peer_ri = RankInfo.from_bytes(peer_ri.to_bytes())  # as received
    reg = _make_peer_registrar(self_rankinfo)
    if local_mode == peer_mode:
        assert AttentionPolicy(self_rankinfo).check_peer_compatible(peer_ri)
        reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
    else:
        assert not AttentionPolicy(self_rankinfo).check_peer_compatible(peer_ri)
        with pytest.raises(ValueError, match="incompatible"):
            reg.register(peer_ri.instance_name, peer_ri.instance_rank, peer_ri)
