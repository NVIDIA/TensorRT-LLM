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

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.base.region import RegionMapperBase
from tensorrt_llm._torch.disaggregation.base.role_layout import GRID_DIMENSIONS
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxTransferLayout
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo, validate_protocol_version
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import CacheKind, MapperKind, PoolView
from tensorrt_llm._torch.disaggregation.resource.placement import (
    EntryLayout,
    Placement,
    connected,
    connected_senders,
    heads_overlap,
    owns_replica,
    pages_overlap,
    require_divides,
    shard_of,
    uncovered_part,
)
from tensorrt_llm._torch.disaggregation.resource.utils import (
    get_layer_byte_ranges,
    get_layer_to_layer_group,
    get_pool_view_global_layer_ids,
)

# Type alias for (lg_idx, pool_idx) pair
LGPoolKey = Tuple[int, int]


@dataclass
class PeerOverlap:
    """The peer ranks that this rank exchanges KV with, by pipeline, tensor and context rank."""

    overlap_pp_size: int = 0
    overlap_tp_size: int = 0
    overlap_cp_size: int = 0
    ranks: List[int] = field(default_factory=list)


class PeerRegistrar:
    # Registry: CacheKind -> PolicyClass. Add new layer types here. The
    # policy owns every mapper kind of its life cycle and picks the mapper
    # per view in build_mapper.
    _POLICY_CLASSES = {
        CacheKind.PAGED: AttentionPolicy,
        CacheKind.STATE: MambaPolicy,
    }

    def __init__(
        self,
        self_rank_info: RankInfo,
        self_extractor: KVRegionExtractorV1,
        *,
        requires_embedded_dspark_kv_match: bool = False,
        draft_layer_ids: frozenset[int] = frozenset(),
    ) -> None:
        """Hold this rank's cache layout and the layouts of registered peer ranks.

        Args:
            draft_layer_ids: Local IDs of the draft layers that transfer with this rank's KV.
                As a receiver, this rank checks that a single-stage sender holds them.
        """
        self._ri = self_rank_info
        self._requires_embedded_dspark_kv_match = requires_embedded_dspark_kv_match
        self._draft_global_layer_ids = frozenset(
            layer.global_layer_id
            for group in self_extractor.page_table.layer_groups
            if group.kind == CacheKind.PAGED
            for layer in group.local_layers
            if layer.local_layer_id in draft_layer_ids
        )
        self._policies: Dict[CacheKind, Union[AttentionPolicy, MambaPolicy]] = {}
        self._peer_ri_cache: Dict[str, RankInfo] = {}
        self._kv_map_cache: Dict[
            tuple, RegionMapperBase
        ] = {}  # key: (peer_key, self_lg_pool_key, peer_lg_pool_key)
        self._self_ext_cache = self_extractor
        self._peer_ext_cache: Dict[str, KVRegionExtractorV1] = {}
        self._overlap_cache: dict[tuple[str, int, int], PeerOverlap] = {}
        self._aux_transfer_layout_cache: Dict[str, AuxTransferLayout] = {}
        self._lg_pool_mapping_cache: Dict[
            str, Dict[LGPoolKey, LGPoolKey]
        ] = {}  # peer_key -> {(self_lg, self_pi) -> (peer_lg, peer_pi)}
        # (peer_key, self_lg, self_pi) -> whether this rank writes the view to that peer rank.
        self._send_view_cache: Dict[Tuple[str, int, int], bool] = {}
        # (peer_key, self_lg, peer_lg) -> entry layouts of the pair, local first.
        self._entry_layout_cache: Dict[Tuple[str, int, int], Tuple[EntryLayout, EntryLayout]] = {}

    def register(self, peer_name: str, peer_rank: int, peer_ri: RankInfo):
        """Register a receiver rank that this rank sends KV to."""
        assert self._self_ext_cache is not None
        self.validate_peer(peer_ri, as_sender=True)
        key = self._unique_key(peer_name, peer_rank)
        self._peer_ri_cache[key] = peer_ri
        self._aux_transfer_layout_cache.pop(key, None)
        peer_ri = self.get_peer_rank_info(peer_name, peer_rank)
        extractor = KVRegionExtractorV1(peer_ri.page_table)
        self._peer_ext_cache[key] = extractor

        policy = self._get_policy(CacheKind.PAGED)
        self_page_table = self._self_ext_cache.page_table
        nhd_fragments_per_token = 0
        nhd_heads: set[tuple[int, int]] = set()
        for (layer_group_id, pool_idx), (peer_lg, peer_pi) in self.get_pool_mapping(
            peer_ri
        ).items():
            self_pv = self_page_table.layer_groups[layer_group_id].pool_views[pool_idx]
            if self_pv.mapper_kind != MapperKind.NHD:
                continue
            peer_pv = peer_ri.page_table.layer_groups[peer_lg].pool_views[peer_pi]
            if policy.heads_match(self_pv, peer_pv):
                continue
            nhd_fragments_per_token += len(self_pv.buffer_entries)
            nhd_heads.add((policy.view_kv_heads(self_pv), policy.view_kv_heads(peer_pv)))
        if nhd_fragments_per_token:
            heads_text = ", ".join(
                f"local_kv_heads={local}, peer_kv_heads={peer}" for local, peer in sorted(nhd_heads)
            )
            heads_key = "_".join(f"{local}-{peer}" for local, peer in sorted(nhd_heads))
            logger.warning_once(
                "NHD head-mismatched disaggregated KV transfer has no "
                "contiguous staging path and will emit approximately "
                f"{nhd_fragments_per_token} NIXL descriptors per transferred "
                "token per peer, excluding block-level replicated pools "
                f"({heads_text}). "
                "Long-context TEP/DEP transfers may have high latency.",
                key=f"native-nhd-head-mismatch-{heads_key}-{nhd_fragments_per_token}",
            )

    def peer_extractor(self, peer_name: str, peer_rank: int) -> KVRegionExtractorV1:
        return self._peer_ext_cache[self._unique_key(peer_name, peer_rank)]

    @property
    def self_extractor(self) -> KVRegionExtractorV1:
        assert self._self_ext_cache is not None
        return self._self_ext_cache

    def unregister(self, peer_name: str, peer_rank: int):
        key = self._unique_key(peer_name, peer_rank)
        if key in self._peer_ri_cache:
            del self._peer_ri_cache[key]
        if key in self._peer_ext_cache:
            del self._peer_ext_cache[key]
        self._aux_transfer_layout_cache.pop(key, None)
        # Clean up kv_map_cache entries for this peer
        keys_to_remove = [k for k in self._kv_map_cache if k[0] == key]
        for k in keys_to_remove:
            del self._kv_map_cache[k]
        if key in self._lg_pool_mapping_cache:
            del self._lg_pool_mapping_cache[key]
        for cache in (self._send_view_cache, self._entry_layout_cache):
            for cache_key in [k for k in cache if k[0] == key]:
                del cache[cache_key]

    def get_peer_rank_info(self, peer_name: str, peer_rank: int):
        return self._peer_ri_cache[self._unique_key(peer_name, peer_rank)]

    def get_aux_transfer_layout(
        self, peer_name: str, peer_rank: int
    ) -> Optional[AuxTransferLayout]:
        return self._aux_transfer_layout_cache.get(self._unique_key(peer_name, peer_rank))

    def cache_aux_transfer_layout(
        self, peer_name: str, peer_rank: int, layout: AuxTransferLayout
    ) -> None:
        self._aux_transfer_layout_cache[self._unique_key(peer_name, peer_rank)] = layout

    @property
    def self_rank_info(self) -> RankInfo:
        return self._ri

    def _unique_key(self, name: str, rank: int) -> str:
        return name + str(rank)

    def validate_bounded_replay_compatible(self, peer_ri: RankInfo) -> None:
        """Require the same generation replay mode on both peers."""
        if self._ri.bounded_replay_on_generation != peer_ri.bounded_replay_on_generation:
            raise ValueError(
                "PeerRegistrar: bounded_replay_on_generation must match between peers "
                f"(local={self._ri.bounded_replay_on_generation}, "
                f"peer={peer_ri.bounded_replay_on_generation})."
            )

    def validate_swa_scale_compatible(self, peer_ri: RankInfo) -> None:
        """Require the same storage scale for CSA2 swa_fp8 SWA rows on both peers.

        Those rows hold E4M3(x / 2**e) at one process-wide exponent (``TRTLLM_CSA2_SWA_FP8_AMAX``)
        and carry no scale, so rows sent at another exponent have the right size but decode to
        wrong values. A peer with scaled SWA records instead (another ``kv_cache_config.dtype``)
        has rows of another size, which ``validate_replicated_region_sizes`` rejects.
        """
        local, peer = self._ri.swa_fp8_scale_exponent, peer_ri.swa_fp8_scale_exponent
        if local is None or peer is None or local == peer:
            return
        raise ValueError(
            "PeerRegistrar: CSA2 swa_fp8 SWA rows use storage-scale exponent "
            f"local={local}, peer={peer}; set TRTLLM_CSA2_SWA_FP8_AMAX identically on every worker"
        )

    def validate_draft_layers_compatible(self, peer_ri: RankInfo) -> None:
        """Raise ValueError when the peers' shared draft KV layouts disagree.

        Both sides run it: the sender when it registers a receiver, and the
        receiver before it registers with a sender, so a mismatch fails the
        receiver's requests instead of leaving them waiting for KV.
        """
        if self._ri.num_draft_layers != peer_ri.num_draft_layers:
            # The layer-count tolerance in validate_peer would transfer
            # only the target layers and leave the drafter's prompt KV unset on
            # the receiver.
            mismatch = (
                "PeerRegistrar: unified draft KV layer count differs "
                f"(local={self._ri.num_draft_layers}, peer={peer_ri.num_draft_layers}). "
            )
            if self._requires_embedded_dspark_kv_match:
                raise ValueError(
                    mismatch
                    + "DeepSeek-V4.1 keeps embedded DSpark KV in the target's KV cache manager. "
                    "Enable the same DSpark configuration on both workers or disable it on both. "
                    "Run the same TensorRT-LLM release on every worker."
                )
            raise ValueError(
                mismatch + "Both peers must use the same speculative decoding KV cache layout: "
                "give both workers the same speculative_config and set "
                "TRTLLM_DISAGG_SHARED_DRAFT_KV identically on both "
                "(TRTLLM_DISAGG_SHARED_DRAFT_KV=0 on every worker keeps a separate draft "
                "KV cache); if the 'auto' setting resolved differently on the two "
                "workers, check the shared-draft-KV decision logged at startup."
            )
        if self._ri.num_draft_layers and self._ri.draft_kv_dtype != peer_ri.draft_kv_dtype:
            # The drafter declares its pool dtype (draft_kv_dtype); bytes of
            # one dtype read as another are garbage, not a transfer error.
            raise ValueError(
                "PeerRegistrar: unified draft KV dtype differs "
                f"(local={self._ri.draft_kv_dtype}, peer={peer_ri.draft_kv_dtype}); "
                "both peers must load the same drafter."
            )
        # Appended draft layers carry the target's KV heads per rank, so they
        # move with the target's head mapping only when both sides shard heads
        # alike. A K-only (MLA) cache keeps the whole latent on every rank, and
        # a manager hosting draft layers reshards them by their own views.
        if (
            self._ri.num_draft_layers
            and not (self._ri.attention.is_mla and peer_ri.attention.is_mla)
            and not (
                self._ri.draft_layers_reshard_across_tp and peer_ri.draft_layers_reshard_across_tp
            )
            and self._ri.tp_size_per_dp_group != peer_ri.tp_size_per_dp_group
        ):
            raise ValueError(
                "PeerRegistrar: a shared draft KV cache needs the same attention TP size "
                f"(local={self._ri.tp_size_per_dp_group}, peer={peer_ri.tp_size_per_dp_group}); "
                "unset TRTLLM_DISAGG_SHARED_DRAFT_KV or shard attention alike on both workers."
            )

    def validate_draft_layer_ids(self, sender_ri: RankInfo) -> None:
        """Require that a single-stage sender holds every draft layer of this receiver.

        The receiver runs this check. A draft layer that the sender lacks never receives KV,
        and the layer count check cannot see it. A sender with more stages holds the draft
        layers on one of them, so the receiver cannot check it. A draft layer that only the
        sender holds receives nothing, as the reservation layers of a compact stage do.
        """
        if sender_ri.pp_size != 1 or sender_ri.page_table is None:
            return
        sender_layer_ids = {
            layer.global_layer_id
            for group in sender_ri.page_table.layer_groups
            if group.kind == CacheKind.PAGED
            for layer in group.local_layers
        }
        missing = sorted(self._draft_global_layer_ids - sender_layer_ids)
        if missing:
            raise ValueError(
                f"PeerRegistrar: the sender lacks the draft layers {missing}; "
                "both workers must load the same drafter."
            )

    def validate_peer(self, peer_ri: RankInfo, *, as_sender: bool) -> None:
        """Raise ``ValueError`` when this rank and the peer rank cannot exchange KV.

        Both sides run this check. The sender runs it when a receiver registers. The receiver
        runs it on the RankInfo of the first context rank before it registers. Against a
        single-stage context, the receiver thus fails its own requests with the reason that
        the sender would give. ``as_sender`` tells which side this rank is.
        """
        # Wire-format gate first: a peer on another protocol version cannot be
        # trusted on any other field. Raises ValueError naming both versions.
        validate_protocol_version(peer_ri)
        self.validate_bounded_replay_compatible(peer_ri)
        self.validate_swa_scale_compatible(peer_ri)
        self._get_policy(CacheKind.PAGED).validate_topology(peer_ri)
        # Each rank connects to a whole number of peer ranks along each dimension (connected).
        require_divides(
            "TP group sizes", self._ri.tp_size_per_dp_group, peer_ri.tp_size_per_dp_group
        )
        self_page_table = self._self_ext_cache.page_table
        MambaPolicy.validate_peer_compatible(
            self._ri,
            peer_ri,
            self_page_table,
            peer_ri.page_table,
        )
        AttentionPolicy.validate_peer_compatible(self_page_table, peer_ri.page_table)
        self.validate_draft_layers_compatible(peer_ri)
        if not as_sender:
            self.validate_draft_layer_ids(peer_ri)
        self.validate_view_placements(peer_ri, as_sender=as_sender)
        self.validate_view_head_geometry(peer_ri)
        self.validate_replicated_region_sizes(peer_ri)

        self_layers = sum(self._ri.layer_num_per_pp)
        peer_layers = sum(peer_ri.layer_num_per_pp)
        if self_layers != peer_layers:
            # Allow mismatch when one side has speculative (e.g. MTP) layers
            # that the other side doesn't. The pool_mapping logic will only
            # transfer layers that exist on both sides.
            logger.warning(
                "PeerRegistrar: layer count differs "
                f"(local={self_layers}, peer={peer_layers}), "
                "allowing partial layer transfer."
            )

    def validate_view_placements(self, peer_ri: RankInfo, *, as_sender: bool) -> None:
        """Check that the connected senders of each view pair hold all that the receiver needs.

        A mapper moves whole head shards, so the head shard counts of a view pair must divide
        one another. Paged views pair pages of the same width. Only head-sharded K/V views
        support entries that hold several pages.
        """
        self_pt = self._self_ext_cache.page_table
        checked = set()
        for (self_lg_idx, self_pi), (peer_lg_idx, peer_pi) in self.get_pool_mapping(
            peer_ri
        ).items():
            self_lg = self_pt.layer_groups[self_lg_idx]
            self_pv = self_lg.pool_views[self_pi]
            local, peer = self._view_placements(peer_ri, (self_lg_idx, self_pi), peer_lg_idx)
            pair_desc = f"view {sorted(self_pv.pool_role)} of layer group {self_lg_idx}"
            if self_lg.kind == CacheKind.PAGED:
                self._validate_paged_pair(peer_ri, self_pv, self_lg_idx, peer_lg_idx, pair_desc)
            if (self_lg_idx, peer_lg_idx, local, peer) in checked:
                continue
            checked.add((self_lg_idx, peer_lg_idx, local, peer))
            local_topology, peer_topology = self._ri.topology, peer_ri.topology
            require_divides(
                f"head shard counts of {pair_desc}",
                local.heads(local_topology).count,
                peer.heads(peer_topology).count,
            )
            sender, receiver = (
                (local_topology, peer_topology) if as_sender else (peer_topology, local_topology)
            )
            sender_placement, receiver_placement = (local, peer) if as_sender else (peer, local)
            uncovered = uncovered_part(
                connected_senders(receiver, sender), sender_placement, receiver, receiver_placement
            )
            if uncovered is not None:
                receiver_rank = (peer_ri if as_sender else self._ri).instance_rank
                raise ValueError(
                    f"PeerRegistrar: the senders connected to receiver rank {receiver_rank} hold "
                    f"no copy of {uncovered} of {pair_desc}. Sender placement: "
                    f"{sender_placement}; receiver placement: {receiver_placement}."
                )

    def _validate_paged_pair(
        self,
        peer_ri: RankInfo,
        self_pv: PoolView,
        self_lg_idx: int,
        peer_lg_idx: int,
        pair_desc: str,
    ) -> None:
        local_tpb, peer_tpb = self._ri.tokens_per_page, peer_ri.tokens_per_page
        if local_tpb != peer_tpb:
            raise ValueError(
                f"PeerRegistrar: {pair_desc} pairs pages of {local_tpb} tokens with pages of "
                f"{peer_tpb} tokens; set the same tokens_per_block on both workers"
            )
        self_layout, peer_layout = self.entry_layouts(peer_ri, self_lg_idx, peer_lg_idx)
        multi_page = self_layout.pages_per_entry > 1 or peer_layout.pages_per_entry > 1
        if multi_page and self_pv.mapper_kind not in (MapperKind.HND, MapperKind.NHD):
            raise ValueError(
                f"PeerRegistrar: {pair_desc} holds several pages per entry, which only "
                f"head-sharded K/V views support; the view is {self_pv.mapper_kind.name}"
            )

    def validate_replicated_region_sizes(self, peer_ri: RankInfo) -> None:
        """Require each replicated paged view to hold the same layer regions on both sides.

        A ring view may size its ring differently but not its slots; any other replicated
        view is copied region for region (``ReplicatedMapper``), so a peer whose regions
        differ, such as one with another KV cache dtype, could never transfer them and is
        rejected here instead of on its first transfer.
        """
        self_page_table = self._self_ext_cache.page_table
        peer_page_table = peer_ri.page_table
        for (self_lg, self_pi), (peer_lg, peer_pi) in self.get_pool_mapping(peer_ri).items():
            layer_group = self_page_table.layer_groups[self_lg]
            self_pv = layer_group.pool_views[self_pi]
            if layer_group.kind != CacheKind.PAGED or self_pv.mapper_kind != MapperKind.REPLICATED:
                continue
            peer_pv = peer_page_table.layer_groups[peer_lg].pool_views[peer_pi]
            self_ring = getattr(self_pv, "ring_slot_bytes", None)
            peer_ring = getattr(peer_pv, "ring_slot_bytes", None)
            if self_ring or peer_ring:
                what, local, peer = "ring slot bytes", self_ring, peer_ring
            else:
                what = "bytes per layer"
                local = get_layer_byte_ranges(self_pv)[1]
                peer = get_layer_byte_ranges(peer_pv)[1]
            if local != peer:
                raise ValueError(
                    f"PeerRegistrar: replicated view {sorted(self_pv.pool_role)} holds {local} "
                    f"{what} locally and {peer} on the peer; both workers need the same cache "
                    "layout (for example the same kv_cache_config.dtype)"
                )

    def validate_view_head_geometry(self, peer_ri: RankInfo) -> None:
        """Require that each matched head-sharded view pair agrees on its KV heads.

        Both sides need the same bytes per KV head and page. A stated placement describes
        storage that differs from the implied placement, such as DKV pages or standalone draft
        heads. Its head split must fit the heads that the views publish: each side holds
        ``ceil(H / shards)`` heads of one global head count ``H``. The check cannot see a wrong
        head order with the same head counts.
        """
        self_page_table = self._self_ext_cache.page_table
        peer_page_table = peer_ri.page_table
        policy = self._get_policy(CacheKind.PAGED)
        for (self_lg, self_pi), (peer_lg, peer_pi) in self.get_pool_mapping(peer_ri).items():
            layer_group = self_page_table.layer_groups[self_lg]
            self_pv = layer_group.pool_views[self_pi]
            if layer_group.kind != CacheKind.PAGED or self_pv.mapper_kind == MapperKind.REPLICATED:
                continue
            peer_pv = peer_page_table.layer_groups[peer_lg].pool_views[peer_pi]
            local, peer = self._view_placements(peer_ri, (self_lg, self_pi), peer_lg)
            heads_and_shards = (
                (policy.view_kv_heads(self_pv), local.heads(self._ri.topology).count),
                (policy.view_kv_heads(peer_pv), peer.heads(peer_ri.topology).count),
            )
            # Global head counts H with ceil(H / shards) == heads form the range
            # ((heads - 1) * shards, heads * shards].
            states_placement = not (
                self._ri.holds_implied_placement(layer_group)
                and peer_ri.holds_implied_placement(peer_page_table.layer_groups[peer_lg])
            )
            if states_placement and max((h - 1) * n for h, n in heads_and_shards) >= min(
                h * n for h, n in heads_and_shards
            ):
                (local_h, local_n), (peer_h, peer_n) = heads_and_shards
                raise ValueError(
                    f"PeerRegistrar: view {sorted(self_pv.pool_role)} holds {local_h} KV heads "
                    f"on each of {local_n} head shards locally and {peer_h} on each of "
                    f"{peer_n} on the peer, which fit no common global head count"
                )
            layouts = self.entry_layouts(peer_ri, self_lg, peer_lg)
            bytes_per_head_page = []
            for side, lg_idx, pi, pool_view, layout in (
                ("local", self_lg, self_pi, self_pv, layouts[0]),
                ("peer", peer_lg, peer_pi, peer_pv, layouts[1]),
            ):
                heads = policy.view_kv_heads(pool_view)
                buffers = self._get_buffers_per_layer(pool_view, layer_group_id=lg_idx, pool_idx=pi)
                layer_bytes = get_layer_byte_ranges(pool_view)[1]
                units = buffers * heads * layout.pages_per_entry
                if layer_bytes % units != 0:
                    raise ValueError(
                        f"PeerRegistrar: the {side} view {sorted(pool_view.pool_role)} holds "
                        f"{layer_bytes} bytes per layer, not a multiple of {buffers} buffers x "
                        f"{heads} KV heads x {layout.pages_per_entry} pages"
                    )
                bytes_per_head_page.append(layer_bytes // units)
            if bytes_per_head_page[0] != bytes_per_head_page[1]:
                raise ValueError(
                    "PeerRegistrar: bytes per KV head and page differ for view "
                    f"{sorted(self_pv.pool_role)} (local={bytes_per_head_page[0]}, "
                    f"peer={bytes_per_head_page[1]})"
                )

    def get_pool_mapping(self, peer_ri: RankInfo) -> Dict[LGPoolKey, LGPoolKey]:
        """Get mapping from (self_lg_idx, self_pool_idx) -> (peer_lg_idx, peer_pool_idx).

        Two-step matching:
        1. Find peer layer_group via layer_to_layer_group (global_layer_id -> lg_idx).
        2. Within the matched peer layer_group, find the unique peer pool whose
           ``PoolView.pool_role`` equals self's and whose global_layer_ids
           overlap.

        Layer-overlap is required: a peer pool with the same pool_role but
        zero layer overlap with self is *not* a match — the two pools cover
        disjoint layers and have nothing to transfer.

        A self layer group never matches multiple peer layer groups, so the
        result is one peer pool per self pool. Layer groups partition each
        rank's layers by attention/life-cycle class, which both sides derive
        from the same model config; PP only changes which layers overlap (the
        fan-out across peer PP ranks is handled by calling this method once
        per peer rank). Step 1 raises if this invariant is ever violated.
        """
        key = self._unique_key(peer_ri.instance_name, peer_ri.instance_rank)
        if key in self._lg_pool_mapping_cache:
            return self._lg_pool_mapping_cache[key]

        mapping: Dict[LGPoolKey, LGPoolKey] = {}
        self_pt = self._self_ext_cache.page_table
        peer_pt = peer_ri.page_table

        if self_pt is None or peer_pt is None:
            self._lg_pool_mapping_cache[key] = mapping
            return mapping
        if not self_pt.layer_groups or not peer_pt.layer_groups:
            self._lg_pool_mapping_cache[key] = mapping
            return mapping

        # Build kind-specific peer layer-to-group mappings lazily. In hybrid
        # models (e.g. Qwen3Next) a global_layer_id may appear in both a
        # PAGED and a STATE layer group, so the lookup must be scoped to
        # the same CacheKind as self's layer group.
        _peer_l2g_cache: Dict[CacheKind, Dict[int, int]] = {}

        def _peer_l2g(kind: CacheKind) -> Dict[int, int]:
            if kind not in _peer_l2g_cache:
                _peer_l2g_cache[kind] = get_layer_to_layer_group(peer_pt, kind)
            return _peer_l2g_cache[kind]

        for self_lg_idx, self_lg in enumerate(self_pt.layer_groups):
            if self_lg.kind not in (CacheKind.PAGED, CacheKind.STATE):
                continue
            for self_pi, self_pv in enumerate(self_lg.pool_views):
                # Every view carries buffer_entries, so a view's exact layer
                # set always comes from its entries (a view may cover a
                # subset of the LG when V2 splits an LG into multiple pools
                # by buffer-size class, or when a role class exists only on
                # some layers, e.g. sparse-layer index-K).
                pv_global_ids = get_pool_view_global_layer_ids(self_pv, self_lg)
                if not pv_global_ids:
                    continue

                # Step 1: find the peer layer_group via overlapping global_layer_ids.
                # A self layer group (hence each of its pool views) never matches
                # multiple peer layer groups: layer groups partition a rank's
                # layers by attention/life-cycle class, both sides derive that
                # class from the same model config, and global ids are
                # PP-invariant. So PP only changes WHICH layers overlap — layers
                # the peer doesn't hold are a legal skip (PP slices, one-sided
                # MTP layers) — never how many peer LGs they land in; the PP
                # fan-out is handled by per-peer-rank calls of this method. A
                # multi-LG hit therefore means the two peers group layers
                # differently (unsupported topology), and we fail loudly instead
                # of silently transferring only the first LG's overlap.
                peer_layer_to_group = _peer_l2g(self_lg.kind)
                peer_lg_indices = {
                    peer_layer_to_group[g] for g in pv_global_ids if g in peer_layer_to_group
                }
                if not peer_lg_indices:
                    continue
                if len(peer_lg_indices) > 1:
                    raise ValueError(
                        "PeerRegistrar.get_pool_mapping: pool view "
                        f"(lg={self_lg_idx}, pool={self_pi}) spans multiple peer "
                        f"layer groups {sorted(peer_lg_indices)}; mismatched layer "
                        "grouping between peers is not supported"
                    )
                peer_lg_idx = next(iter(peer_lg_indices))
                peer_lg = peer_pt.layer_groups[peer_lg_idx]

                # Step 2: pick the first peer pool with the same pool_role
                # whose layers overlap self's (zero-overlap pools cover
                # disjoint layers — nothing to transfer).
                #
                # Uniqueness assumption: at most one peer pool can match on
                # both ``pool_role`` (frozenset equality) and layer overlap.
                # We do *not* assume ``pool_role`` is unique within a peer LG
                # — V2 may split an LG into multiple same-role pools by
                # buffer-size class (e.g. VSWA). What we rely on is that both
                # peers run the same pool-grouping logic, so for every self_pv
                # there is exactly one peer pool with the same role *and* an
                # overlapping layer set; other same-role peer pools cover
                # disjoint layers and fall out via the overlap filter.
                self_layer_set = set(pv_global_ids)
                candidates = []
                for peer_pi, peer_pv in enumerate(peer_lg.pool_views):
                    if peer_pv.pool_role != self_pv.pool_role:
                        continue
                    peer_global_ids = get_pool_view_global_layer_ids(peer_pv, peer_lg)
                    if not set(peer_global_ids) & self_layer_set:
                        continue
                    if peer_pv.mapper_kind != self_pv.mapper_kind:
                        raise ValueError(
                            "PeerRegistrar.get_pool_mapping: incompatible mapper "
                            f"kinds for pool role {sorted(self_pv.pool_role)} "
                            f"(local={self_pv.mapper_kind.name}, "
                            f"peer={peer_pv.mapper_kind.name}, peer_pool={peer_pi})"
                        )
                    candidates.append((peer_pi, set(peer_global_ids)))

                if not candidates:
                    unmatched = [
                        sorted(peer_pv.pool_role)
                        for peer_pv in peer_lg.pool_views
                        if self_layer_set & set(get_pool_view_global_layer_ids(peer_pv, peer_lg))
                    ]
                    if unmatched:
                        raise ValueError(
                            "PeerRegistrar.get_pool_mapping: pool view "
                            f"(lg={self_lg_idx}, pool={self_pi}, role={sorted(self_pv.pool_role)}) "
                            f"has no peer view with the same roles; the peer holds those layers "
                            f"as {unmatched}"
                        )
                    continue
                # The pairing must be exact: one view per side carrying the
                # same layers of the role. A self view split over several peer
                # views (or the reverse) means the peers partition their
                # layers differently, e.g. target and draft layers pooled
                # together on one side only; matching the first candidate would
                # silently drop the rest of the layers.
                if len(candidates) > 1:
                    raise ValueError(
                        "PeerRegistrar.get_pool_mapping: pool view "
                        f"(lg={self_lg_idx}, pool={self_pi}, role={sorted(self_pv.pool_role)}) "
                        f"overlaps several peer views {[pi for pi, _ in candidates]}; "
                        "the peers split their layers into views differently"
                    )
                matched_peer_pi, peer_layer_set = candidates[0]
                self_other_layers = {
                    gid
                    for other_pi, other_pv in enumerate(self_lg.pool_views)
                    if other_pi != self_pi and other_pv.pool_role == self_pv.pool_role
                    for gid in get_pool_view_global_layer_ids(other_pv, self_lg)
                }
                misplaced = (peer_layer_set & self_other_layers) - self_layer_set
                if misplaced:
                    raise ValueError(
                        "PeerRegistrar.get_pool_mapping: peer view "
                        f"(lg={peer_lg_idx}, pool={matched_peer_pi}) also holds layers "
                        f"{sorted(misplaced)} that this rank keeps in another view of role "
                        f"{sorted(self_pv.pool_role)}; the peers split their layers into "
                        "views differently"
                    )
                mapping[(self_lg_idx, self_pi)] = (peer_lg_idx, matched_peer_pi)

        self._lg_pool_mapping_cache[key] = mapping
        return mapping

    def _get_policy(self, kind: CacheKind) -> Union[AttentionPolicy, MambaPolicy]:
        """Return the policy for a CacheKind (lazily instantiated)."""
        if kind not in self._policies:
            self._policies[kind] = self._POLICY_CLASSES[kind](self._ri)
        return self._policies[kind]

    def get_kv_map(
        self,
        peer_ri: RankInfo,
        self_pool_key: LGPoolKey,
        peer_pool_key: LGPoolKey,
    ) -> RegionMapperBase:
        """Get mapper for a specific pool pair.

        Args:
            peer_ri: Peer rank info.
            self_pool_key: (self_lg_idx, self_pool_idx).
            peer_pool_key: (peer_lg_idx, peer_pool_idx).
        """
        peer_key = self._unique_key(peer_ri.instance_name, peer_ri.instance_rank)
        cache_key = (peer_key, self_pool_key, peer_pool_key)
        if cache_key in self._kv_map_cache:
            return self._kv_map_cache[cache_key]

        self_pt = self._self_ext_cache.page_table
        peer_pt = peer_ri.page_table
        assert self_pt is not None
        assert peer_pt is not None
        self_lg_idx, self_pi = self_pool_key
        peer_lg_idx, peer_pi = peer_pool_key
        self_lg = self_pt.layer_groups[self_lg_idx]
        peer_lg = peer_pt.layer_groups[peer_lg_idx]
        self_pv = self_lg.pool_views[self_pi]
        peer_pv = peer_lg.pool_views[peer_pi]

        if self_pv.mapper_kind != peer_pv.mapper_kind:
            raise ValueError(
                "PeerRegistrar.get_kv_map: incompatible mapper kinds "
                f"(local={self_pv.mapper_kind.name}, peer={peer_pv.mapper_kind.name})"
            )

        # Every view is entries-driven: resolve the overlap layers to
        # slot-relative byte offsets on each side from the views' buffer
        # entries. Layer selection is explicit, so mappers never assume a
        # uniform layer stride (other role classes may interleave), and no
        # convention about global-id/byte-offset ordering is needed.
        self_global_ids = get_pool_view_global_layer_ids(self_pv, self_lg)
        peer_global_ids = get_pool_view_global_layer_ids(peer_pv, peer_lg)
        # Iterate the overlap in self's physical slot order (not sorted by
        # global id) so that layers whose regions are contiguous on both
        # sides stay adjacent in the offset arrays and the mappers can merge
        # them into one fragment even when global-id order diverges from the
        # physical layout. Order only affects run merging (a perf property):
        # each layer's byte offset is looked up explicitly below, so any
        # iteration order transfers correct bytes.
        overlap = set(self_global_ids) & set(peer_global_ids)
        overlapping_layers = [gid for gid in self_global_ids if gid in overlap]

        self_starts, self_bytes_per_layer = get_layer_byte_ranges(self_pv)
        peer_starts, peer_bytes_per_layer = get_layer_byte_ranges(peer_pv)
        self_g2l = {ll.global_layer_id: ll.local_layer_id for ll in self_lg.local_layers}
        peer_g2l = {ll.global_layer_id: ll.local_layer_id for ll in peer_lg.local_layers}
        self_layer_offsets = np.array(
            [self_starts[self_g2l[gid]] for gid in overlapping_layers], dtype=np.int64
        )
        peer_layer_offsets = np.array(
            [peer_starts[peer_g2l[gid]] for gid in overlapping_layers], dtype=np.int64
        )
        # Per-layer buffer count (K and V are separate buffers within a
        # layer's region); head-mismatch mappers slice heads inside each.
        self_buffers_per_layer = self._get_buffers_per_layer(
            self_pv,
            layer_group_id=self_lg_idx,
            pool_idx=self_pi,
        )
        peer_buffers_per_layer = self._get_buffers_per_layer(
            peer_pv,
            layer_group_id=peer_lg_idx,
            pool_idx=peer_pi,
        )

        # Polymorphic dispatch: attention vs mamba policy
        policy = self._get_policy(self_lg.kind)

        local, peer = self._view_placements(peer_ri, self_pool_key, peer_lg_idx)
        extra_kwargs = {}
        if self_lg.kind == CacheKind.PAGED:
            self_layout, peer_layout = self.entry_layouts(peer_ri, self_lg_idx, peer_lg_idx)
            extra_kwargs["self_pages_per_entry"] = self_layout.pages_per_entry
            extra_kwargs["peer_pages_per_entry"] = peer_layout.pages_per_entry
        else:
            # For mamba, compute ptr-array layer offsets for partial PP overlap.
            # extract_slot returns ptrs for ALL local_layer_ids in sorted order;
            # the mapper must slice only the overlapping subset.
            # Positions index the ptr array ``extract_slot`` builds, which is
            # ordered by view offset.
            self_gid_to_pos = {gid: i for i, gid in enumerate(self_global_ids)}
            peer_gid_to_pos = {gid: i for i, gid in enumerate(peer_global_ids)}
            self_overlap_positions = [self_gid_to_pos[gid] for gid in overlapping_layers]
            peer_overlap_positions = [peer_gid_to_pos[gid] for gid in overlapping_layers]
            # Under contiguous PP partitioning, overlapping layers form a
            # contiguous block in the ptrs array.
            extra_kwargs["src_layer_off"] = (
                self_overlap_positions[0] if self_overlap_positions else 0
            )
            extra_kwargs["dst_layer_off"] = (
                peer_overlap_positions[0] if peer_overlap_positions else 0
            )

        mapper = policy.build_mapper(
            peer_ri=peer_ri,
            mapper_kind=self_pv.mapper_kind,
            self_layer_offsets=self_layer_offsets,
            peer_layer_offsets=peer_layer_offsets,
            self_bytes_per_layer=self_bytes_per_layer,
            peer_bytes_per_layer=peer_bytes_per_layer,
            self_buffers_per_layer=self_buffers_per_layer,
            peer_buffers_per_layer=peer_buffers_per_layer,
            self_lg=self_lg,
            peer_lg=peer_lg,
            self_pv=self_pv,
            peer_pv=peer_pv,
            self_head_shard=local.heads(self._ri.topology),
            peer_head_shard=peer.heads(peer_ri.topology),
            **extra_kwargs,
        )

        self._kv_map_cache[cache_key] = mapper
        return mapper

    @staticmethod
    def _get_buffers_per_layer(
        pool_view: PoolView,
        *,
        layer_group_id: int,
        pool_idx: int,
    ) -> int:
        """Per-layer buffer count of a view (e.g. K+V -> 2, key-only -> 1).

        Views are bucketed per (layer group, pool, mapper kind) at page-table
        build time, so every layer in a view carries the same role set and
        hence the same entry count — a skewed distribution should never occur.
        Still verify it per layer rather than via total-count divisibility:
        e.g. 1 + 3 entries over two layers passes ``total % layers == 0`` yet
        would make head-slicing mappers split every layer at wrong offsets.
        """
        entries = pool_view.buffer_entries
        if len(entries) == 0:
            return 1
        counts = Counter(int(e["local_layer_id"]) for e in entries)
        distinct = set(counts.values())
        if len(distinct) != 1:
            raise ValueError(
                "PoolView buffer entries are not evenly distributed across layers: "
                f"layer_group={layer_group_id}, pool={pool_idx}, "
                f"per-layer entry counts={sorted(counts.items())}"
            )
        return distinct.pop()

    def get_peer_overlap(self, peer_rank_info: RankInfo, peer_dp_rank: int) -> PeerOverlap:
        peer_ri = peer_rank_info
        # The connected ranks depend on the peer instance and the DP group that serves the request.
        key = (peer_ri.instance_name, peer_ri.instance_rank, peer_dp_rank)
        if key in self._overlap_cache:
            return self._overlap_cache[key]

        # compute pp overlap and target layers
        self_start_layer = sum(self._ri.layer_num_per_pp[: self._ri.pp_rank])
        self_end_layer = self_start_layer + self._ri.layer_num_per_pp[self._ri.pp_rank]

        pre = 0
        tgt_pp_ranks: List[int] = []
        for p in range(peer_ri.pp_size):
            peer_start_layer = pre
            peer_end_layer = peer_start_layer + peer_ri.layer_num_per_pp[p]
            if self_start_layer < peer_end_layer and self_end_layer > peer_start_layer:
                tgt_pp_ranks.append(p)
            pre += peer_ri.layer_num_per_pp[p]

        if tgt_pp_ranks == []:
            targets = PeerOverlap()
            self._overlap_cache[key] = targets
            return targets

        peer_start_pp = tgt_pp_ranks[0]
        overlap_pp_size = len(tgt_pp_ranks)
        peer_end_pp = peer_start_pp + overlap_pp_size

        topology = self._ri.topology
        peer_tp_per_dp = peer_ri.tp_size_per_dp_group
        # The peer's TP ranks of the DP group that serves the request.
        peer_tps = [
            peer_dp_rank * peer_tp_per_dp + tp
            for tp in connected(shard_of(topology, ("tp",)), peer_tp_per_dp)
        ]
        peer_cps = connected(shard_of(topology, ("cp",)), peer_ri.cp_size)

        ranks: List[int] = []
        for pp in range(peer_start_pp, peer_end_pp):
            for tp in peer_tps:
                for cp in peer_cps:
                    # CP-minor flat rank (ppRank*(TP*CP) + tpRank*CP +
                    # cpRank), matching Mapping and the C++ transceiver; a
                    # TP-minor formula mis-routes when tp > 1 and cp > 1.
                    # Loop nesting mirrors the layout so ranks come out in
                    # ascending order.
                    ranks.append(pp * peer_ri.tp_size * peer_ri.cp_size + tp * peer_ri.cp_size + cp)

        targets = PeerOverlap(
            overlap_pp_size=overlap_pp_size,
            overlap_tp_size=len(peer_tps),
            overlap_cp_size=len(peer_cps),
            ranks=ranks,
        )
        self._overlap_cache[key] = targets
        return targets

    def entry_layouts(
        self, peer_ri: RankInfo, self_lg_idx: int, peer_lg_idx: int
    ) -> Tuple[EntryLayout, EntryLayout]:
        """Entry layouts of a matched pair of paged layer groups, local first."""
        key = (
            self._unique_key(peer_ri.instance_name, peer_ri.instance_rank),
            self_lg_idx,
            peer_lg_idx,
        )
        layouts = self._entry_layout_cache.get(key)
        if layouts is None:
            layouts = (
                self._ri.entry_layout(self._self_ext_cache.page_table, self_lg_idx),
                peer_ri.entry_layout(peer_ri.page_table, peer_lg_idx),
            )
            self._entry_layout_cache[key] = layouts
        return layouts

    def _view_placements(
        self, peer_ri: RankInfo, self_key: LGPoolKey, peer_lg_idx: int
    ) -> Tuple[Placement, Placement]:
        """Placements of a matched view pair, local first.

        Every rank holds all heads of a view that the mappers copy whole (REPLICATED), so its
        placement splits no heads.
        """
        self_lg = self._self_ext_cache.page_table.layer_groups[self_key[0]]
        local = self._ri.placement(self_lg)
        peer = peer_ri.placement(peer_ri.page_table.layer_groups[peer_lg_idx])
        if self_lg.pool_views[self_key[1]].mapper_kind == MapperKind.REPLICATED:
            return local.whole_heads(), peer.whole_heads()
        return local, peer

    def should_send_pool(
        self,
        peer_overlap: PeerOverlap,
        peer_rank_info: RankInfo,
        layer_group_id: int,
        pool_idx: int,
    ) -> bool:
        """Return whether this rank writes one view to one connected peer rank.

        The decision depends only on the matched view pair, so the registrar caches it per peer
        rank and view. Model hooks that filter sends wrap this method; ``peer_overlap`` is part
        of the signature that they keep.
        """
        peer_key = self._unique_key(peer_rank_info.instance_name, peer_rank_info.instance_rank)
        cache_key = (peer_key, layer_group_id, pool_idx)
        sends = self._send_view_cache.get(cache_key)
        if sends is None:
            sends = self._writes_view(peer_rank_info, (layer_group_id, pool_idx))
            self._send_view_cache[cache_key] = sends
        return sends

    def _writes_view(self, peer_ri: RankInfo, self_key: LGPoolKey) -> bool:
        """Return whether this rank writes the view to the peer rank.

        Both sides must share a page and a head range, and both elections must pick this rank.
        Connected senders that hold the same KV head (more ranks than heads, or an MLA latent)
        elect by head duplication. Connected senders along the replica dimensions hold
        identical bytes and elect by their place.
        """
        peer_lg_idx, peer_pi = self.get_pool_mapping(peer_ri)[self_key]
        self_lg = self._self_ext_cache.page_table.layer_groups[self_key[0]]
        self_pv = self_lg.pool_views[self_key[1]]
        peer_pv = peer_ri.page_table.layer_groups[peer_lg_idx].pool_views[peer_pi]
        local, peer = self._view_placements(peer_ri, self_key, peer_lg_idx)
        local_topology, peer_topology = self._ri.topology, peer_ri.topology
        if not pages_overlap(local.pages(local_topology), peer.pages(peer_topology)):
            return False
        local_heads, peer_heads = local.heads(local_topology), peer.heads(peer_topology)
        if not heads_overlap(local_heads, peer_heads):
            return False
        receiver_dp_rank = peer_ri.dp_rank
        # A REPLICATED view splits no heads on either side, so no head-duplication election.
        if local.head_dims or peer.head_dims:
            duplicates = self._get_policy(self_lg.kind).duplicate_head_factor(
                self_pv, peer_pv, local_heads.count, peer_heads.count
            )
            if local_heads.index % duplicates != receiver_dp_rank % duplicates:
                return False
        return owns_replica(local_topology, peer_topology, local.replica_dims(), receiver_dp_rank)

    def should_send_aux(self, peer_rank_info: RankInfo) -> bool:
        """Return whether this rank writes the auxiliary buffer to the peer rank.

        Every rank of a request group holds the same buffer, so the replica election of KV views
        picks one of the connected TP and CP ranks. Of the pipeline stages, the first stage that
        shares layers with the peer stage writes.
        """
        elected = owns_replica(
            self._ri.topology, peer_rank_info.topology, GRID_DIMENSIONS, peer_rank_info.dp_rank
        )

        # PP: the stages hold the same buffer, unlike KV views, which hold the layers of their stage.
        peer_start_layer = sum(peer_rank_info.layer_num_per_pp[: peer_rank_info.pp_rank])
        peer_end_layer = peer_start_layer + peer_rank_info.layer_num_per_pp[peer_rank_info.pp_rank]
        offset = 0
        for p, n in enumerate(self._ri.layer_num_per_pp):
            if offset < peer_end_layer and offset + n > peer_start_layer:
                return elected and p == self._ri.pp_rank
            offset += n
        return False
