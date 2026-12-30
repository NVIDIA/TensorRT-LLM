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
from typing import Dict, List, Literal, Optional, Tuple, Union, overload

import numpy as np

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.base.region import RegionMapperBase
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxTransferLayout
from tensorrt_llm._torch.disaggregation.native.mixers.attention.peer import AttentionPolicy
from tensorrt_llm._torch.disaggregation.native.mixers.ssm.peer import MambaPolicy
from tensorrt_llm._torch.disaggregation.native.rank_info import (
    RankInfo,
    validate_protocol_version,
    validate_rank_info_layout,
)
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import KVRegionExtractorV1
from tensorrt_llm._torch.disaggregation.resource.page import (
    CacheKind,
    KVCachePageTable,
    MapperKind,
    PoolView,
)
from tensorrt_llm._torch.disaggregation.resource.utils import (
    find_rank_overlap,
    get_global_layer_ids,
    get_layer_byte_ranges,
    get_layer_to_layer_group,
    get_pool_view_global_layer_ids,
    is_standalone_draft_group,
)

# Type alias for (lg_idx, pool_idx) pair
LGPoolKey = Tuple[int, int]


def _standalone_draft_layer_ids(table: KVCachePageTable | None) -> set[int]:
    if table is None:
        return set()
    return {
        layer_id
        for group in table.layer_groups
        if is_standalone_draft_group(group)
        for layer_id in get_global_layer_ids(group)
    }


@dataclass
class PeerOverlap:
    overlap_pp_size: int = 0
    overlap_tp_size: int = 0
    overlap_cp_size: int = 0
    duplicate_head_factor: int = 1
    peer_duplicate_head_factor: int = 1
    ranks: List[int] = field(default_factory=list)
    # Duplication factors of the matched head-sharded view pairs whose factors
    # differ from the rank-wide ones above, keyed by (self layer group, self
    # pool view). Views without an entry use the rank-wide factors.
    view_duplicate_head_factors: Dict["LGPoolKey", Tuple[int, int]] = field(default_factory=dict)

    def duplicate_head_factors_for(self, pool_key: "LGPoolKey") -> Tuple[int, int]:
        """(self, peer) duplication factors of one view pair."""
        return self.view_duplicate_head_factors.get(
            pool_key, (self.duplicate_head_factor, self.peer_duplicate_head_factor)
        )


@dataclass
class _RegisteredPeer:
    """All cached state owned by one registered peer rank."""

    rank_info: RankInfo
    extractor: KVRegionExtractorV1
    pool_mapping: dict[LGPoolKey, LGPoolKey]
    kv_maps: dict[tuple[LGPoolKey, LGPoolKey], RegionMapperBase] = field(default_factory=dict)
    overlaps: dict[int, PeerOverlap] = field(default_factory=dict)
    aux_layout: AuxTransferLayout | None = None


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
    ) -> None:
        self._ri = self_rank_info
        self._requires_embedded_dspark_kv_match = requires_embedded_dspark_kv_match
        self._policies: Dict[CacheKind, Union[AttentionPolicy, MambaPolicy]] = {}
        self._self_ext_cache = self_extractor
        self._peers: dict[str, _RegisteredPeer] = {}
        self._receiver_overlaps: dict[tuple[str, int, int], tuple[RankInfo, PeerOverlap]] = {}

    def _registered_for(self, peer_ri: RankInfo) -> _RegisteredPeer | None:
        entry = self._peers.get(self._unique_key(peer_ri.instance_name, peer_ri.instance_rank))
        return entry if entry is not None and entry.rank_info is peer_ri else None

    def register(self, peer_name: str, peer_rank: int, peer_ri: RankInfo):
        assert self._self_ext_cache is not None
        validate_rank_info_layout(peer_ri)
        mapping = self._validate_peer_compatible(peer_ri)
        if mapping is None:
            raise ValueError(
                f"PeerRegistrar.register: peer {peer_name} (rank={peer_rank}) is incompatible with local rank."
            )
        extractor = KVRegionExtractorV1(peer_ri.page_table)

        policy = self._get_policy(CacheKind.PAGED)
        self_page_table = self._self_ext_cache.page_table
        nhd_fragments_per_token = 0
        nhd_heads: set[tuple[int, int]] = set()
        for (layer_group_id, pool_idx), (peer_lg, peer_pi) in mapping.items():
            self_pv = self_page_table.layer_groups[layer_group_id].pool_views[pool_idx]
            if self_pv.mapper_kind != MapperKind.NHD:
                continue
            peer_pv = peer_ri.page_table.layer_groups[peer_lg].pool_views[peer_pi]
            if policy.head_match(peer_ri, self_pv, peer_pv)[0]:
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

        overlap = self.compute_peer_overlap(peer_ri, peer_ri.dp_rank, mapping)
        # Swap the entire peer record in one assignment after every check succeeds.
        self._peers[self._unique_key(peer_name, peer_rank)] = _RegisteredPeer(
            rank_info=peer_ri,
            extractor=extractor,
            pool_mapping=mapping,
            overlaps={peer_ri.dp_rank: overlap},
        )

    def peer_extractor(self, peer_name: str, peer_rank: int) -> KVRegionExtractorV1:
        return self._peers[self._unique_key(peer_name, peer_rank)].extractor

    @property
    def self_extractor(self) -> KVRegionExtractorV1:
        assert self._self_ext_cache is not None
        return self._self_ext_cache

    def unregister(self, peer_name: str, peer_rank: int) -> None:
        self._peers.pop(self._unique_key(peer_name, peer_rank), None)

    def get_peer_rank_info(self, peer_name: str, peer_rank: int) -> RankInfo:
        return self._peers[self._unique_key(peer_name, peer_rank)].rank_info

    def get_aux_transfer_layout(
        self, peer_name: str, peer_rank: int
    ) -> Optional[AuxTransferLayout]:
        entry = self._peers.get(self._unique_key(peer_name, peer_rank))
        return None if entry is None else entry.aux_layout

    def cache_aux_transfer_layout(
        self, peer_name: str, peer_rank: int, layout: AuxTransferLayout
    ) -> None:
        entry = self._peers.get(self._unique_key(peer_name, peer_rank))
        if entry is not None:
            entry.aux_layout = layout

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
            # The layer-count tolerance in _check_peer_compatible would transfer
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

    def _validate_peer_compatible(self, peer_ri: RankInfo) -> dict[LGPoolKey, LGPoolKey] | None:
        # Wire-format gate first: a peer on another protocol version cannot be
        # trusted on any other field. Raises ValueError naming both versions.
        validate_protocol_version(peer_ri)
        self.validate_dkv_topology(peer_ri)
        self.validate_bounded_replay_compatible(peer_ri)
        self.validate_swa_scale_compatible(peer_ri)
        if not self._get_policy(CacheKind.PAGED).check_peer_compatible(peer_ri):
            return None

        mapping = self.validate_cache_layout(peer_ri)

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

        return mapping

    def _check_peer_compatible(self, peer_ri: RankInfo) -> bool:
        return self._validate_peer_compatible(peer_ri) is not None

    def validate_cache_layout(self, peer_ri: RankInfo) -> dict[LGPoolKey, LGPoolKey]:
        """Check the cache layout at both ends of the registration handshake."""
        # The head mappers split each larger shard into a whole number of smaller shards.
        local_tp = self._ri.tp_size_per_dp_group
        peer_tp = peer_ri.tp_size_per_dp_group
        if max(local_tp, peer_tp) % min(local_tp, peer_tp):
            raise ValueError(
                f"Transfer TP group sizes must divide one another (local={local_tp}, peer={peer_tp})"
            )
        self_page_table = (
            self._self_ext_cache.page_table if self._self_ext_cache is not None else None
        )
        MambaPolicy.validate_peer_compatible(
            self._ri,
            peer_ri,
            self_page_table,
            peer_ri.page_table,
        )
        # Draft views describe physical pages; a Helix ledger block spans several of them.
        AttentionPolicy.validate_peer_compatible(
            self_page_table,
            peer_ri.page_table,
            getattr(self._ri.attention, "tokens_per_block", None),
            getattr(peer_ri.attention, "tokens_per_block", None),
        )
        self.validate_draft_layers_compatible(peer_ri)
        # Only single-stage peers expose the complete set of draft layers on each rank.
        if self._ri.pp_size == peer_ri.pp_size == 1:
            local_ids = _standalone_draft_layer_ids(self_page_table)
            peer_ids = _standalone_draft_layer_ids(peer_ri.page_table)
            if local_ids != peer_ids:
                raise ValueError(
                    "Standalone draft layer IDs differ "
                    f"(local={sorted(local_ids)}, peer={sorted(peer_ids)})"
                )
        mapping = self.validate_view_head_geometry(peer_ri)
        self.validate_replicated_region_sizes(peer_ri, mapping)
        return mapping

    def validate_replicated_region_sizes(
        self,
        peer_ri: RankInfo,
        pool_mapping: dict[LGPoolKey, LGPoolKey] | None = None,
    ) -> None:
        """Require each replicated paged view to hold the same layer regions on both sides.

        A ring view may size its ring differently but not its slots; any other replicated
        view is copied region for region (``ReplicatedMapper``), so a peer whose regions
        differ, such as one with another KV cache dtype, could never transfer them and is
        rejected here instead of on its first transfer.
        """
        if pool_mapping is None:
            pool_mapping = self.get_pool_mapping(peer_ri)
        self_page_table = self._self_ext_cache.page_table
        peer_page_table = peer_ri.page_table
        for (self_lg, self_pi), (peer_lg, peer_pi) in pool_mapping.items():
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

    def validate_view_head_geometry(self, peer_ri: RankInfo) -> dict[LGPoolKey, LGPoolKey]:
        """Return the pool mapping after validating the matched views' head geometry."""
        self_page_table = self._self_ext_cache.page_table
        peer_page_table = peer_ri.page_table
        policy = self._get_policy(CacheKind.PAGED)
        assert isinstance(policy, AttentionPolicy)
        mapping = self.get_pool_mapping(peer_ri)
        for (self_lg, self_pi), (peer_lg, peer_pi) in mapping.items():
            layer_group = self_page_table.layer_groups[self_lg]
            self_pv = layer_group.pool_views[self_pi]
            if layer_group.kind != CacheKind.PAGED or self_pv.mapper_kind == MapperKind.REPLICATED:
                continue
            peer_group = peer_page_table.layer_groups[peer_lg]
            peer_pv = peer_group.pool_views[peer_pi]
            policy.validate_view_head_range(peer_ri, layer_group, peer_group, self_pv, peer_pv)
            if is_standalone_draft_group(layer_group):
                # Draft compatibility compares bytes per physical token across ledger sizes.
                continue
            bytes_per_head = []
            for side, lg_idx, pi, pool_view in (
                ("local", self_lg, self_pi, self_pv),
                ("peer", peer_lg, peer_pi, peer_pv),
            ):
                heads = policy.view_kv_heads(pool_view)
                buffers = self._get_buffers_per_layer(pool_view, layer_group_id=lg_idx, pool_idx=pi)
                layer_bytes = get_layer_byte_ranges(pool_view)[1]
                if heads <= 0 or layer_bytes % (buffers * heads) != 0:
                    raise ValueError(
                        f"PeerRegistrar: the {side} view {sorted(pool_view.pool_role)} holds "
                        f"{layer_bytes} bytes per layer, not a multiple of {buffers} buffers x "
                        f"{heads} KV heads"
                    )
                bytes_per_head.append(layer_bytes // (buffers * heads))
            if bytes_per_head[0] != bytes_per_head[1]:
                raise ValueError(
                    "PeerRegistrar: bytes per KV head differ for view "
                    f"{sorted(self_pv.pool_role)} (local={bytes_per_head[0]}, "
                    f"peer={bytes_per_head[1]})"
                )
        return mapping

    def get_pool_mapping(self, peer_ri: RankInfo) -> dict[LGPoolKey, LGPoolKey]:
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
        entry = self._registered_for(peer_ri)
        if entry is not None:
            return entry.pool_mapping

        mapping: Dict[LGPoolKey, LGPoolKey] = {}
        self_pt = self._self_ext_cache.page_table
        peer_pt = peer_ri.page_table

        if self_pt is None or peer_pt is None:
            return mapping
        if not self_pt.layer_groups or not peer_pt.layer_groups:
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

        return mapping

    @overload
    def _get_policy(self, kind: Literal[CacheKind.PAGED]) -> AttentionPolicy: ...

    @overload
    def _get_policy(self, kind: Literal[CacheKind.STATE]) -> MambaPolicy: ...

    @overload
    def _get_policy(self, kind: CacheKind) -> Union[AttentionPolicy, MambaPolicy]: ...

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
        entry = self._registered_for(peer_ri)
        pair = (self_pool_key, peer_pool_key)
        if entry is not None and pair in entry.kv_maps:
            return entry.kv_maps[pair]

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

        # For mamba, compute ptr-array layer offsets for partial PP overlap.
        # extract_slot returns ptrs for ALL local_layer_ids in sorted order;
        # the mapper must slice only the overlapping subset.
        extra_kwargs = {}
        if self_lg.kind == CacheKind.STATE:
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
            **extra_kwargs,
        )

        if entry is not None:
            entry.kv_maps[pair] = mapper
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
        entry = self._registered_for(peer_ri)
        if entry is not None:
            if peer_dp_rank not in entry.overlaps:
                entry.overlaps[peer_dp_rank] = self.compute_peer_overlap(
                    peer_ri, peer_dp_rank, entry.pool_mapping
                )
            return entry.overlaps[peer_dp_rank]
        # Receiver-held context RankInfo is not registered via register(); cache
        # per instance identity so mixed-role servers keep both sides' overlaps.
        key = (peer_ri.instance_name, peer_ri.instance_rank, peer_dp_rank)
        cached = self._receiver_overlaps.get(key)
        if cached is not None and cached[0] is peer_ri:
            return cached[1]
        targets = self.compute_peer_overlap(peer_ri, peer_dp_rank)
        self._receiver_overlaps[key] = (peer_ri, targets)
        return targets

    def compute_peer_overlap(
        self,
        peer_ri: RankInfo,
        peer_dp_rank: int,
        pool_mapping: dict[LGPoolKey, LGPoolKey] | None = None,
    ) -> PeerOverlap:
        """Compute the peer ranks that overlap this rank, without caching them.

        Args:
            peer_ri: The peer rank's RankInfo.
            peer_dp_rank: The peer DP rank to compute the overlap for.
            pool_mapping: Precomputed pool mapping; ``None`` falls back to
                ``get_pool_mapping(peer_ri)``.
        """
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
            return PeerOverlap()

        peer_start_pp = tgt_pp_ranks[0]
        overlap_pp_size = len(tgt_pp_ranks)
        peer_end_pp = peer_start_pp + overlap_pp_size

        self_tp_per_dp = self._ri.tp_size_per_dp_group
        peer_tp_per_dp = peer_ri.tp_size_per_dp_group
        self_tp_rank_in_dp = self._ri.tp_rank % self_tp_per_dp

        overlap_tp_size, peer_start_tp, peer_end_tp = find_rank_overlap(
            self_tp_per_dp, peer_tp_per_dp, self_tp_rank_in_dp, peer_dp_rank
        )
        overlap_cp_size, peer_start_cp, peer_end_cp = find_rank_overlap(
            self._ri.cp_size, peer_ri.cp_size, self._ri.cp_rank
        )

        ranks: List[int] = []
        for pp in range(peer_start_pp, peer_end_pp):
            for tp in range(peer_start_tp, peer_end_tp):
                for cp in range(peer_start_cp, peer_end_cp):
                    # CP-minor flat rank (ppRank*(TP*CP) + tpRank*CP +
                    # cpRank), matching Mapping and the C++ transceiver; a
                    # TP-minor formula mis-routes when tp > 1 and cp > 1.
                    # Loop nesting mirrors the layout so ranks come out in
                    # ascending order.
                    ranks.append(pp * peer_ri.tp_size * peer_ri.cp_size + tp * peer_ri.cp_size + cp)

        dup_head, peer_dup_head = self._get_policy(CacheKind.PAGED).duplicate_head_factors(peer_ri)
        view_dup_factors = self._view_duplicate_head_factors(
            peer_ri, (dup_head, peer_dup_head), pool_mapping
        )

        return PeerOverlap(
            overlap_pp_size=overlap_pp_size,
            overlap_tp_size=overlap_tp_size,
            overlap_cp_size=overlap_cp_size,
            duplicate_head_factor=dup_head,
            peer_duplicate_head_factor=peer_dup_head,
            ranks=ranks,
            view_duplicate_head_factors=view_dup_factors,
        )

    def _view_duplicate_head_factors(
        self,
        peer_ri: RankInfo,
        rank_wide: Tuple[int, int],
        pool_mapping: dict[LGPoolKey, LGPoolKey] | None = None,
    ) -> dict[LGPoolKey, Tuple[int, int]]:
        """Head duplication factors of the matched view pairs that differ from ``rank_wide``.

        Each pair uses the head counts of its own two views, so views of one
        rank that shard or replicate heads differently (target and draft
        layers) get their own factor.
        """
        policy = self._get_policy(CacheKind.PAGED)
        self_page_table = self._self_ext_cache.page_table
        peer_page_table = peer_ri.page_table
        if pool_mapping is None:
            pool_mapping = self.get_pool_mapping(peer_ri)
        factors: Dict[LGPoolKey, Tuple[int, int]] = {}
        for (self_lg, self_pi), (peer_lg, peer_pi) in pool_mapping.items():
            layer_group = self_page_table.layer_groups[self_lg]
            self_pv = layer_group.pool_views[self_pi]
            if layer_group.kind != CacheKind.PAGED or self_pv.mapper_kind == MapperKind.REPLICATED:
                continue
            peer_pv = peer_page_table.layer_groups[peer_lg].pool_views[peer_pi]
            pair = policy.duplicate_head_factors(peer_ri, self_pv, peer_pv)
            if pair != rank_wide:
                factors[(self_lg, self_pi)] = pair
        return factors

    def validate_dkv_topology(self, peer_rank_info: RankInfo) -> None:
        """Check the DKV sender and its attention-DP or Helix receiver on registration."""
        local = self._ri
        if local.dkv_size <= 1 and peer_rank_info.dkv_size <= 1:
            return
        dkv, other = (local, peer_rank_info) if local.dkv_size > 1 else (peer_rank_info, local)
        size, cp = dkv.dkv_size, other.cp_size
        if (
            other.dkv_size <= 1
            and dkv.tp_size == size
            and dkv.cp_size == 1
            and dkv.pp_size == other.pp_size == 1
            and dkv.attention is not None
            and dkv.attention.is_mla
            and not dkv.attention.enable_attention_dp
            and other.attention is not None
            and other.attention.is_mla
            and dkv.attention.tokens_per_block == other.attention.tokens_per_block
            and cp >= 1
            and max(size, cp) % min(size, cp) == 0
        ):
            if other.attention.enable_attention_dp:
                # Each selected DP group owns a whole request across its CP ranks.
                if other.tp_size_per_dp_group == 1:
                    return
            elif cp > 1 and other.tp_size == 1:
                return
        raise ValueError(
            f"DKV group of {dkv.dkv_size} ranks requires an MLA receiver with matching page size "
            f"and attention DP or Helix CP. Helix CP must be a multiple or a divisor of "
            f"{dkv.dkv_size} (receiver TP={other.tp_size}, CP={other.cp_size}, PP={other.pp_size})."
        )

    def _owns_tp_fan_in(self, peer_rank_info: RankInfo) -> bool:
        """Elect one owner when replicated bytes fan in across TP ranks.

        A peer with fewer TP shards receives identical replicated data from
        several local ranks. Rotate the elected owner by the destination's
        DP rank (mirroring ``should_send_kv``'s head-duplication pairing) so
        that with a multi-DP-group generation side the extra replicated
        traffic spreads across local ranks instead of always landing on the
        first rank of each fan-in group.
        """
        local_tp = self._ri.tp_size_per_dp_group
        peer_tp = peer_rank_info.tp_size_per_dp_group
        count, start, _ = find_rank_overlap(peer_tp, local_tp, peer_rank_info.tp_rank % peer_tp)
        return self._ri.tp_rank % local_tp == start + peer_rank_info.dp_rank % count

    def should_send_pool(
        self,
        peer_overlap: PeerOverlap,
        peer_rank_info: RankInfo,
        layer_group_id: int,
        pool_idx: int,
    ) -> bool:
        """Return whether this rank owns the transfer of one view pair.

        Each DKV sender owns its target pages. The destination CP rank must also own them.
        A standalone drafter sends the full window for each overlapping head.
        Recurrent state follows its own shard group. Other views use the policy for their cache kind.
        Replicated views elect one sender for each destination.
        """
        layer_group = self._self_ext_cache.page_table.layer_groups[layer_group_id]
        pool_view = layer_group.pool_views[pool_idx]
        # Delegate to the policy's should_send. None means fan-in election.
        policy = self._get_policy(layer_group.kind)
        kwargs = {}
        if layer_group.kind == CacheKind.PAGED:
            kwargs["layer_group"] = layer_group
            # The sending-side duplication factor of this view pair, not one
            # factor for the whole rank.
            kwargs["duplicate_head_factor"] = peer_overlap.duplicate_head_factors_for(
                (layer_group_id, pool_idx)
            )[0]
        result = policy.should_send(
            peer_overlap, peer_rank_info, mapper_kind=pool_view.mapper_kind, **kwargs
        )
        return self._owns_tp_fan_in(peer_rank_info) if result is None else result

    def should_send_aux(self, peer_rank_info: RankInfo) -> bool:
        # TP: only the first rank in each peer-TP-sized group sends aux
        ratio = max(1, self._ri.tp_size_per_dp_group // peer_rank_info.tp_size_per_dp_group)
        self_tp_rank_in_dp_group = self._ri.tp_rank % self._ri.tp_size_per_dp_group
        should_send_in_tp = self_tp_rank_in_dp_group % ratio == 0

        # PP: only the first self-PP rank whose layers overlap with the peer's PP rank sends aux.
        # All tp/pp ranks have the same aux data, so pick the first overlapping one to avoid duplication.
        peer_start_layer = sum(peer_rank_info.layer_num_per_pp[: peer_rank_info.pp_rank])
        peer_end_layer = peer_start_layer + peer_rank_info.layer_num_per_pp[peer_rank_info.pp_rank]
        offset = 0
        for p, n in enumerate(self._ri.layer_num_per_pp):
            if offset < peer_end_layer and offset + n > peer_start_layer:
                return should_send_in_tp and p == self._ri.pp_rank
            offset += n
        return False
