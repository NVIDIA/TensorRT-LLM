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

"""Golden tests for ``PeerRegistrar.get_pool_mapping``.

Locks the current (pre-refactor) behavior of disagg pool matching across the
representative scenarios that the refactor must keep working:

  * single KV pool, full layer overlap (basic MHA)
  * MLA (kv_factor=1, KEY-only pool)
  * KV + block-scale pools coexisting in one LG
  * KV + REPLICATED indexer pools coexisting in one LG
  * PP partial layer overlap (Step-1 LG match by global_layer_id)
  * Two pools with same role but different layer sets within a peer LG
    (DSv4 virtual-layer scenario, exercises ``best_overlap``)

The refactor (PoolRole -> PoolMatchKey + TransferLayout) must keep these
results stable. If a test needs updating, the change should be deliberate and
called out in the refactor commit message.
"""

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar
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
from tensorrt_llm._torch.disaggregation.resource.utils import get_layer_to_layer_group

pytestmark = pytest.mark.cpu_only

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _entries(layer_role_pairs, per_buf_size=128):
    """Build a structured numpy array of buffer entries.

    ``layer_role_pairs`` is a list of (local_layer_id, role_label_str). The
    role label only feeds ``pool_role`` — buffer_entries itself only carries
    (lid, offset, size).
    """
    rows = [
        (lid, i * per_buf_size, per_buf_size) for i, (lid, _role) in enumerate(layer_role_pairs)
    ]
    if not rows:
        return np.array([], dtype=BUFFER_ENTRY_DTYPE)
    return np.array(rows, dtype=BUFFER_ENTRY_DTYPE)


def _pool_view(pool_idx, layer_role_pairs, *, pool_role=None, mapper_kind=MapperKind.INDEXED):
    """A PoolView with buffer entries.

    ``pool_role`` defaults to the set of distinct role labels appearing in
    ``layer_role_pairs`` (matching the V1 builder convention).
    """
    if pool_role is None:
        pool_role = frozenset(role for _, role in layer_role_pairs)
    return PoolView(
        pool_idx=pool_idx,
        buffer_entries=_entries(layer_role_pairs),
        pool_role=pool_role,
        mapper_kind=mapper_kind,
    )


def _indexer_pool_view(pool_idx, local_layer_ids, *, pool_role=frozenset({"indexer_k"})):
    """Replicated indexer pool view: one synthesized entry per local layer."""
    return _pool_view(
        pool_idx,
        [(lid, "indexer_k") for lid in local_layer_ids],
        pool_role=pool_role,
        mapper_kind=MapperKind.REPLICATED,
    )


def _attn_lg(pool_group_idx, local_global_pairs, pool_views, sliding_window=None):
    return AttentionLayerGroup(
        pool_group_idx=pool_group_idx,
        kv_head_num_per_rank=2,
        sliding_window_size=sliding_window,
        local_layers=[
            LocalLayer(local_layer_id=lid, global_layer_id=gid) for lid, gid in local_global_pairs
        ],
        pool_views=pool_views,
    )


def _page_table(layer_groups, pool_specs=None):
    """Build a KVCachePageTable.

    pool_specs: ``{pool_group_idx: [(slot_bytes, num_slots, base_addr), ...]}``.
    Defaults to one 1024-byte/64-slot pool per group.
    """
    num_pgs = max((lg.pool_group_idx for lg in layer_groups), default=-1) + 1
    if pool_specs is None:
        pool_specs = {pg: [(1024, 64, 0x1000 * (pg + 1))] for pg in range(num_pgs)}

    pool_groups = [
        PhysicalPoolGroup(
            pools=[
                PhysicalPool(base_address=base, slot_bytes=sb, num_slots=ns)
                for sb, ns, base in pool_specs.get(pg, [(1024, 64, 0x1000 * (pg + 1))])
            ]
        )
        for pg in range(num_pgs)
    ]

    return KVCachePageTable(
        tokens_per_block=16,
        layer_groups=layer_groups,
        pool_groups=pool_groups,
    )


def _rank_info(
    name="self",
    rank=0,
    layer_num_per_pp=None,
    page_table=None,
    is_mla=False,
    kv_heads=2,
):
    if layer_num_per_pp is None:
        layer_num_per_pp = [2]
    return RankInfo(
        instance_name=name,
        instance_rank=rank,
        tp_size=1,
        tp_rank=0,
        pp_size=len(layer_num_per_pp),
        pp_rank=0,
        dp_size=1,
        dp_rank=0,
        cp_size=1,
        cp_rank=0,
        device_id=0,
        layer_num_per_pp=layer_num_per_pp,
        self_endpoint="",
        transfer_engine_info=b"",
        attention=AttentionInfo(
            kv_heads_per_rank=kv_heads,
            tokens_per_block=16,
            dims_per_head=8,
            element_bytes=2,
            enable_attention_dp=False,
            is_mla=is_mla,
        ),
        aux_meta=None,
        page_table=page_table,
        sender_endpoints=[],
    )


def _registrar(self_pt, pool_role_mismatch_hint=None, **kwargs):
    self_ri = _rank_info(name="self", page_table=self_pt, **kwargs)
    return PeerRegistrar(
        self_ri, KVRegionExtractorV1(self_pt), pool_role_mismatch_hint=pool_role_mismatch_hint
    )


def _kv_pool_view(pool_idx, local_layer_ids):
    """Convenience: KV pool view (key+value for each given local layer)."""
    return _pool_view(
        pool_idx,
        [(lid, role) for lid in local_layer_ids for role in ("key", "value")],
    )


def _key_only_pool_view(pool_idx, local_layer_ids):
    """Convenience: KEY-only pool view (MLA)."""
    return _pool_view(pool_idx, [(lid, "key") for lid in local_layer_ids])


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


def test_kv_only_full_overlap():
    """Single LG, single KV pool on each side. Identity mapping."""
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])
    peer_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])

    reg = _registrar(_page_table([self_lg]))
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg]))

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0)}


def test_mla_kv_only_full_overlap():
    """MLA: KEY-only pool, kv_factor=1."""
    self_lg = _attn_lg(0, [(0, 0), (1, 1)], [_key_only_pool_view(0, [0, 1])])
    peer_lg = _attn_lg(0, [(0, 0), (1, 1)], [_key_only_pool_view(0, [0, 1])])

    reg = _registrar(_page_table([self_lg]), is_mla=True)
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg]), is_mla=True)

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0)}


def test_kv_and_block_scale_in_same_lg():
    """KV pool (idx=0) + block-scale pool (idx=1) match by role within the LG."""

    def _bq_pool(pool_idx, lids):
        return _pool_view(
            pool_idx,
            [(lid, role) for lid in lids for role in ("key_block_scale", "value_block_scale")],
        )

    self_lg = _attn_lg(0, [(0, 100), (1, 101)], [_kv_pool_view(0, [0, 1]), _bq_pool(1, [0, 1])])
    peer_lg = _attn_lg(0, [(0, 100), (1, 101)], [_kv_pool_view(0, [0, 1]), _bq_pool(1, [0, 1])])

    self_pt = _page_table([self_lg], pool_specs={0: [(1024, 64, 0x1000), (256, 64, 0x2000)]})
    peer_pt = _page_table([peer_lg], pool_specs={0: [(1024, 64, 0x3000), (256, 64, 0x4000)]})

    reg = _registrar(self_pt)
    peer_ri = _rank_info(name="peer", rank=1, page_table=peer_pt)

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0), (0, 1): (0, 1)}


def test_kv_and_indexer_in_same_lg():
    """KV pool + replicated indexer pool match independently by role."""
    self_lg = _attn_lg(
        0,
        [(0, 0), (1, 1)],
        [_kv_pool_view(0, [0, 1]), _indexer_pool_view(1, [0, 1])],
    )
    peer_lg = _attn_lg(
        0,
        [(0, 0), (1, 1)],
        [_kv_pool_view(0, [0, 1]), _indexer_pool_view(1, [0, 1])],
    )

    self_pt = _page_table([self_lg], pool_specs={0: [(1024, 64, 0x1000), (512, 64, 0x2000)]})
    peer_pt = _page_table([peer_lg], pool_specs={0: [(1024, 64, 0x3000), (512, 64, 0x4000)]})

    reg = _registrar(self_pt)
    peer_ri = _rank_info(name="peer", rank=1, page_table=peer_pt)

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0), (0, 1): (0, 1)}


def test_minimax_split_kv_and_replicated_index_pools_match():
    """MiniMax M3 Triton shape: NHD KV pool + REPLICATED index-key pool.

    coalescing_group derivation keeps INDEX_KEY in its own pool on every
    topology, so both sides always present the same two role sets and
    role-set matching pairs them 1:1 with kinds intact.
    """

    def _lg():
        return _attn_lg(
            0,
            [(0, 0), (1, 1)],
            [
                _pool_view(
                    0,
                    [(lid, role) for lid in (0, 1) for role in ("key", "value")],
                    mapper_kind=MapperKind.NHD,
                ),
                _pool_view(
                    1, [(0, "index_key"), (1, "index_key")], mapper_kind=MapperKind.REPLICATED
                ),
            ],
        )

    self_pt = _page_table([_lg()], pool_specs={0: [(512, 64, 0x1000), (256, 64, 0x2000)]})
    peer_pt = _page_table([_lg()], pool_specs={0: [(512, 64, 0x3000), (256, 64, 0x4000)]})

    reg = _registrar(self_pt)
    peer_ri = _rank_info(name="peer", rank=1, page_table=peer_pt)

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0), (0, 1): (0, 1)}


def test_mismatched_view_kinds_raise():
    """Kind disagreement on one role set must fail loudly.

    Same role set but different kinds on the two sides is a version or
    configuration inconsistency.
    """
    self_lg = _attn_lg(
        0, [(0, 0)], [_pool_view(0, [(0, "index_key")], mapper_kind=MapperKind.REPLICATED)]
    )
    peer_lg = _attn_lg(0, [(0, 0)], [_pool_view(0, [(0, "index_key")], mapper_kind=MapperKind.NHD)])

    reg = _registrar(_page_table([self_lg]))
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg]))

    with pytest.raises(ValueError, match="incompatible mapper"):
        reg.get_pool_mapping(peer_ri)


def test_role_mismatch_refusal_ends_with_the_cache_managers_hint():
    """A role-mismatch refusal ends with the KV cache manager's hint for those layers.

    Self holds the layers as key-only rows, the peer as key + value planes. Without a hint
    (no callable, or one that returns None) the message is unchanged.
    """
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_key_only_pool_view(0, [0, 1])])
    peer_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg]))
    refusal = (
        r"pool view \(lg=0, pool=0, role=\['key'\]\) has no peer view with the same roles; "
        r"the peer holds those layers as \[\['key', 'value'\]\]"
    )
    asked = []

    def hint(global_layer_ids):
        asked.append(sorted(global_layer_ids))
        return "Set DRAFT_ROWS=1 on the context server"

    reg = _registrar(_page_table([self_lg]), pool_role_mismatch_hint=hint)
    with pytest.raises(ValueError, match=refusal + r"\. Set DRAFT_ROWS=1 on the context server$"):
        reg.get_pool_mapping(peer_ri)
    assert asked == [[10, 11]]

    for silent in (None, lambda global_layer_ids: None):
        reg = _registrar(_page_table([self_lg]), pool_role_mismatch_hint=silent)
        with pytest.raises(ValueError, match=refusal + "$"):
            reg.get_pool_mapping(peer_ri)


def _draft_lg(roles):
    """A standalone draft layer group (global layer 10) with one view per entry of ``roles``."""
    views = [
        PoolView(
            pool_idx=0,
            buffer_entries=_entries([(0, "key")], per_buf_size=4096),
            pool_role=frozenset(role),
            bytes_per_layer=4096,
            num_kv_heads=1,
        )
        for role in roles
    ]
    return AttentionLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(local_layer_id=0, global_layer_id=10)],
        pool_views=views,
        kv_head_num_per_rank=1,
        cp_as_tp=True,
        total_kv_head_num=1,
        draft_window_size=2048,
    )


def test_draft_role_mismatch_at_registration_ends_with_the_cache_managers_hint():
    """Registration refuses a draft layer whose pool roles differ between the peers, with the hint.

    Registration checks the cache layout before it matches pools. Here one peer holds the draft
    layer as rows (role key) and the other as K / V planes.
    """
    rows = _page_table([_draft_lg([{"key"}])])
    planes = _page_table([_draft_lg([{"key"}, {"value"}])])
    refusal = (
        r"Standalone draft peers hold layer 10 under different pool roles "
        r"\(local \['key'\], peer \['key', 'value'\]\)"
    )
    asked = []

    def hint(global_layer_ids):
        asked.append(sorted(global_layer_ids))
        return "Set DRAFT_ROWS=1 on the context server"

    peer_ri = _rank_info(name="peer", rank=1, page_table=planes)
    reg = _registrar(rows, pool_role_mismatch_hint=hint)
    with pytest.raises(ValueError, match=refusal + r"\. Set DRAFT_ROWS=1 on the context server$"):
        reg.validate_cache_layout(peer_ri)
    assert asked == [[10]]

    for silent in (None, lambda global_layer_ids: None):
        reg = _registrar(rows, pool_role_mismatch_hint=silent)
        with pytest.raises(ValueError, match=refusal + "$"):
            reg.validate_cache_layout(peer_ri)

    # Peers with the same roles pass the role check, and the hint is not asked.
    for layout in (rows, planes):
        AttentionPolicy.validate_peer_compatible(layout, layout, 16, 16, role_mismatch_hint=hint)
    assert asked == [[10]]


def test_pp_partial_layer_overlap():
    """Self covers global layers {10,11}, peer covers {11,12}. Match via overlap on layer 11."""
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])
    peer_lg = _attn_lg(0, [(0, 11), (1, 12)], [_kv_pool_view(0, [0, 1])])

    reg = _registrar(_page_table([self_lg]), layer_num_per_pp=[1, 1])
    peer_ri = _rank_info(
        name="peer", rank=1, page_table=_page_table([peer_lg]), layer_num_per_pp=[1, 1]
    )

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0)}


def test_pool_view_spanning_multiple_peer_lgs_raises():
    """A self pool view spanning two peer LGs must fail loudly.

    Mismatched layer grouping between peers is an unsupported topology;
    silently transferring only the first LG's overlap would drop layers.
    """
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])
    # Peer holds the same global layers but split across two layer groups.
    peer_lg0 = _attn_lg(0, [(0, 10)], [_kv_pool_view(0, [0])])
    peer_lg1 = _attn_lg(1, [(0, 11)], [_kv_pool_view(0, [0])])

    reg = _registrar(_page_table([self_lg]))
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg0, peer_lg1]))

    with pytest.raises(ValueError, match="multiple peer layer groups"):
        reg.get_pool_mapping(peer_ri)


def test_skewed_buffer_entries_per_layer_raises():
    """A skewed per-layer entry distribution must raise.

    1 + 3 entries over two layers passes ``total % layers == 0`` (4 % 2)
    but is not a uniform per-layer layout — must raise, not return 2.
    """
    view = _pool_view(0, [(0, "key"), (1, "key"), (1, "key"), (1, "key")])
    with pytest.raises(ValueError, match="not evenly distributed"):
        PeerRegistrar._get_buffers_per_layer(view, layer_group_id=0, pool_idx=0)


def test_duplicate_global_layer_id_across_lgs_raises():
    """Layer groups must partition a rank's attention layers.

    The same global_layer_id in two LGs would silently corrupt peer matching.
    """
    lg0 = _attn_lg(0, [(0, 10)], [_kv_pool_view(0, [0])])
    lg1 = _attn_lg(1, [(0, 10)], [_kv_pool_view(0, [0])])

    with pytest.raises(ValueError, match="layer groups must partition"):
        get_layer_to_layer_group(_page_table([lg0, lg1]))


def test_two_pools_distinct_roles_in_same_lg():
    """Two pools with distinct pool_role in one LG match by role, not by layer overlap.

    Within one LG, pool_role normally identifies a pool uniquely (builder
    invariant). Even when the pools' layer sets are different sizes / not
    equal, the matching is purely role-based: each self pool finds the peer
    pool with the same pool_role.
    """
    self_kv = _kv_pool_view(0, [0, 1])
    self_indexer = _indexer_pool_view(1, [0, 1])
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [self_kv, self_indexer])

    peer_kv = _kv_pool_view(0, [0, 1])
    peer_indexer = _indexer_pool_view(1, [0, 1])
    peer_lg = _attn_lg(0, [(0, 10), (1, 11)], [peer_kv, peer_indexer])

    self_pt = _page_table([self_lg], pool_specs={0: [(1024, 64, 0x1000), (512, 64, 0x2000)]})
    peer_pt = _page_table([peer_lg], pool_specs={0: [(1024, 64, 0x3000), (512, 64, 0x4000)]})

    reg = _registrar(self_pt)
    peer_ri = _rank_info(name="peer", rank=1, page_table=peer_pt)

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 0), (0, 1): (0, 1)}


def test_same_role_pools_disambiguated_by_layer_overlap():
    """Defensive: same pool_role + different layer sets is resolved by overlap.

    If a peer LG holds two pools with the same pool_role but different layer
    sets, matching picks the one whose layer set actually overlaps self. A
    peer pool with zero overlap is never matched even if the role matches.
    """
    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_kv_pool_view(0, [0, 1])])
    peer_lg = _attn_lg(
        0,
        [(0, 10), (1, 11), (2, 12)],
        [
            # First peer pool covers layers {12} only — same role, zero overlap with self.
            _kv_pool_view(0, [2]),
            # Second peer pool covers layers {10, 11} — same role, full overlap.
            _kv_pool_view(1, [0, 1]),
        ],
    )

    self_pt = _page_table([self_lg])
    peer_pt = _page_table([peer_lg], pool_specs={0: [(1024, 64, 0x3000), (1024, 64, 0x4000)]})

    reg = _registrar(self_pt)
    peer_ri = _rank_info(name="peer", rank=1, page_table=peer_pt, layer_num_per_pp=[3])

    mapping = reg.get_pool_mapping(peer_ri)
    assert mapping == {(0, 0): (0, 1)}


@pytest.mark.parametrize(
    ("self_mapper_kind", "peer_mapper_kind"),
    [
        (MapperKind.REPLICATED, MapperKind.INDEXED),
        (MapperKind.INDEXED, MapperKind.REPLICATED),
    ],
)
def test_mixed_mapper_kinds_are_rejected(self_mapper_kind, peer_mapper_kind):
    """Pool layouts must use the same mapper kind on both peers."""

    def _indexer_view(mapper_kind):
        return _pool_view(
            0,
            [(0, "indexer_k"), (1, "indexer_k")],
            pool_role=frozenset({"indexer_k"}),
            mapper_kind=mapper_kind,
        )

    self_lg = _attn_lg(0, [(0, 10), (1, 11)], [_indexer_view(self_mapper_kind)])
    peer_lg = _attn_lg(0, [(0, 10), (1, 11)], [_indexer_view(peer_mapper_kind)])
    reg = _registrar(_page_table([self_lg]))
    peer_ri = _rank_info(name="peer", rank=1, page_table=_page_table([peer_lg]))

    with pytest.raises(ValueError, match="incompatible mapper kinds"):
        reg.get_pool_mapping(peer_ri)
    with pytest.raises(ValueError, match="incompatible mapper kinds"):
        reg.get_kv_map(peer_ri, (0, 0), (0, 0))


def test_state_group_unmatched_role_on_shared_layer_raises() -> None:
    """Unmatched transferable STATE views raise on shared layers and skip disjoint PP stages."""
    conv = _pool_view(
        0,
        [(0, "conv_state")],
        pool_role=frozenset({"conv_state"}),
        mapper_kind=MapperKind.SECTIONED,
    )
    ssm = _pool_view(
        1,
        [(0, "ssm_state")],
        pool_role=frozenset({"ssm_state"}),
        mapper_kind=MapperKind.INDEXED,
    )
    self_lg = MambaLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(local_layer_id=0, global_layer_id=10)],
        pool_views=[conv, ssm],
    )
    peer_lg_shared = MambaLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(local_layer_id=0, global_layer_id=10)],
        pool_views=[ssm],
    )
    peer_lg_disjoint = MambaLayerGroup(
        pool_group_idx=0,
        local_layers=[LocalLayer(local_layer_id=0, global_layer_id=20)],
        pool_views=[ssm],
    )
    pools = {0: [(128, 4, 0x1000), (128, 4, 0x2000)]}
    reg = _registrar(_page_table([self_lg], pool_specs=pools))

    shared_peer = _rank_info(
        name="peer", rank=1, page_table=_page_table([peer_lg_shared], pool_specs=pools)
    )
    with pytest.raises(ValueError, match="has no peer view with the same roles"):
        reg.get_pool_mapping(shared_peer)

    disjoint_peer = _rank_info(
        name="peer", rank=2, page_table=_page_table([peer_lg_disjoint], pool_specs=pools)
    )
    assert reg.get_pool_mapping(disjoint_peer) == {}
