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

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from tensorrt_llm import logger
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxTransferLayout
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo, validate_protocol_version
from tensorrt_llm._torch.disaggregation.native.universal_mapper import (
    UniversalSlotMapper,
    match_unified_pools,
    validate_unified_peer,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout import KVLayout, PoolLayout

# Type alias for (lg_idx, pool_idx) pair
LGPoolKey = Tuple[int, int]


@dataclass
class PeerOverlap:
    overlap_pp_size: int = 0
    overlap_tp_size: int = 0
    overlap_cp_size: int = 0
    duplicate_head_factor: int = 1
    peer_duplicate_head_factor: int = 1
    ranks: List[int] = field(default_factory=list)


class PeerRegistrar:
    """Registers peers and owns everything the transfer path asks about them.

    A peer is registered once its protocol version, replay mode, draft-layer
    agreement and ``KVLayout`` compatibility check out; registration caches
    ``match_unified_pools``'s per-peer view pairs and their
    ``UniversalSlotMapper``s. Sender election is no longer a view decision:
    every mapped buffer carries a ``dup_factor`` and
    ``intersect_pool_pair`` elects one source rank per fan-in group when the
    segments are computed.
    """

    def __init__(
        self,
        self_rank_info: RankInfo,
        *,
        requires_embedded_dspark_kv_match: bool = False,
    ) -> None:
        self._ri = self_rank_info
        self._requires_embedded_dspark_kv_match = requires_embedded_dspark_kv_match
        self._peer_ri_cache: Dict[str, RankInfo] = {}
        self._overlap_cache: dict[tuple[str, int, int], PeerOverlap] = {}
        self._aux_transfer_layout_cache: Dict[str, AuxTransferLayout] = {}
        self._pool_mappers_cache: Dict[
            str, List[Tuple[PoolLayout, PoolLayout, UniversalSlotMapper]]
        ] = {}

    def register(self, peer_name: str, peer_rank: int, peer_ri: RankInfo):
        self._check_peer_compatible(peer_ri)
        key = self._unique_key(peer_name, peer_rank)
        self._peer_ri_cache[key] = peer_ri
        self._aux_transfer_layout_cache.pop(key, None)
        self._pool_mappers_cache[key] = match_unified_pools(self._ri.kv_layout, peer_ri.kv_layout)

    def unregister(self, peer_name: str, peer_rank: int):
        key = self._unique_key(peer_name, peer_rank)
        if key in self._peer_ri_cache:
            del self._peer_ri_cache[key]
        self._aux_transfer_layout_cache.pop(key, None)
        self._pool_mappers_cache.pop(key, None)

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

    @property
    def self_kv_layout(self) -> Optional[KVLayout]:
        return self._ri.kv_layout

    def get_unified_pool_mappers(
        self, peer_ri: RankInfo
    ) -> List[Tuple[PoolLayout, PoolLayout, UniversalSlotMapper]]:
        """The cached ``(self_pool, peer_pool, mapper)`` triples of a
        registered peer, as ``match_unified_pools`` paired them at
        registration."""
        key = self._unique_key(peer_ri.instance_name, peer_ri.instance_rank)
        if key not in self._pool_mappers_cache:
            self._pool_mappers_cache[key] = match_unified_pools(
                self._ri.kv_layout, peer_ri.kv_layout
            )
        return self._pool_mappers_cache[key]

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

    def validate_attention_topology(self, peer_ri: RankInfo) -> None:
        """The attention-side gates the retired ``AttentionPolicy.check_peer_compatible``
        ran: the peers must describe the same model's cache (is_mla, element
        width, head dims), helix context parallelism pairs a cp=1 side with a
        cp=N side of equal tokens-per-block, and an MLA latent is one head on
        every rank."""
        a = self._ri.attention
        b = peer_ri.attention
        if a is None or b is None:
            return
        if a.is_mla != b.is_mla:
            raise ValueError(f"PeerRegistrar: is_mla mismatch (local={a.is_mla}, peer={b.is_mla})")
        if self._ri.cp_size != 1 and peer_ri.cp_size != 1:
            raise ValueError(
                "PeerRegistrar: cp_size must be 1 on at least one side (helix "
                "pairs a cp=1 context instance with a cp=N generation "
                f"instance, local={self._ri.cp_size}, peer={peer_ri.cp_size})"
            )
        if (self._ri.cp_size != 1 or peer_ri.cp_size != 1) and (
            a.tokens_per_block != b.tokens_per_block
        ):
            raise ValueError(
                "PeerRegistrar: helix block-interleaved transfer requires equal "
                "tokens_per_block on both sides (block boundaries must coincide "
                f"for [cp_rank::cp_size] ownership, local={a.tokens_per_block}, "
                f"peer={b.tokens_per_block})"
            )
        if a.element_bytes != b.element_bytes:
            raise ValueError(
                "PeerRegistrar: element_bytes mismatch "
                f"(local={a.element_bytes}, peer={b.element_bytes})"
            )
        if a.dims_per_head != b.dims_per_head:
            raise ValueError(
                "PeerRegistrar: dims_per_head mismatch "
                f"(local={a.dims_per_head}, peer={b.dims_per_head})"
            )
        if a.is_mla and (a.kv_heads_per_rank != 1 or b.kv_heads_per_rank != 1):
            raise ValueError(
                "PeerRegistrar: MLA requires kv_heads_per_rank == 1 for both "
                f"ranks (local={a.kv_heads_per_rank}, peer={b.kv_heads_per_rank})"
            )
        # A head-mismatched pair slices heads across sub-byte boundaries when
        # the head's bytes per token are not a whole number.
        self_heads = a.kv_heads_per_rank or 1
        peer_heads = b.kv_heads_per_rank or 1
        if (
            self_heads * self._ri.tp_size_per_dp_group
            != (peer_heads * peer_ri.tp_size_per_dp_group)
            and not float(a.tokens_per_block * a.dims_per_head * a.element_bytes).is_integer()
        ):
            raise ValueError(
                "PeerRegistrar: sub-byte head slicing is not byte-aligned "
                f"(tokens_per_block={a.tokens_per_block}, "
                f"dims_per_head={a.dims_per_head}, element_bytes={a.element_bytes})"
            )

    def _check_peer_compatible(self, peer_ri: RankInfo) -> None:
        # Wire-format gate first: a peer on another protocol version cannot be
        # trusted on any other field. Raises ValueError naming both versions.
        validate_protocol_version(peer_ri)
        self.validate_bounded_replay_compatible(peer_ri)
        # The layout-level gates (pool validation, replicated-role mismatch,
        # state TP invariants) raise a field-level diagnostic where a mismatch
        # reaches the caller of register().
        validate_unified_peer(self._ri.kv_layout, peer_ri.kv_layout)
        self.validate_attention_topology(peer_ri)
        self.validate_draft_layers_compatible(peer_ri)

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

        return True

    @staticmethod
    def _find_overlap(self_val, peer_val, self_rank, peer_rank=None):
        if self_val <= peer_val:
            overlap = peer_val // self_val
            start = self_rank * overlap + (peer_rank * peer_val if peer_rank is not None else 0)
            end = start + overlap
        else:
            ratio = self_val // peer_val
            start = (self_rank // ratio) + (peer_rank * peer_val if peer_rank is not None else 0)
            overlap = 1
            end = start + overlap

        return overlap, start, end

    def get_peer_overlap(self, peer_rank_info: RankInfo, peer_dp_rank: int) -> PeerOverlap:
        peer_ri = peer_rank_info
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

        self_tp_per_dp = self._ri.tp_size_per_dp_group
        peer_tp_per_dp = peer_ri.tp_size_per_dp_group
        self_tp_rank_in_dp = self._ri.tp_rank % self_tp_per_dp

        overlap_tp_size, peer_start_tp, peer_end_tp = self._find_overlap(
            self_tp_per_dp, peer_tp_per_dp, self_tp_rank_in_dp, peer_dp_rank
        )
        overlap_cp_size, peer_start_cp, peer_end_cp = self._find_overlap(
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

        # Rank-wide head-duplication factors, as the retired policy computed
        # them from the attention topology.
        self_heads = (self._ri.attention.kv_heads_per_rank or 1) if self._ri.attention else 1
        peer_heads = (peer_ri.attention.kv_heads_per_rank or 1) if peer_ri.attention else 1
        dup_head = max(1, self_heads * self_tp_per_dp // max(1, peer_heads * peer_tp_per_dp))
        peer_dup_head = max(1, peer_heads * peer_tp_per_dp // max(1, self_heads * self_tp_per_dp))

        targets = PeerOverlap(
            overlap_pp_size=overlap_pp_size,
            overlap_tp_size=overlap_tp_size,
            overlap_cp_size=overlap_cp_size,
            duplicate_head_factor=dup_head,
            peer_duplicate_head_factor=peer_dup_head,
            ranks=ranks,
        )
        self._overlap_cache[key] = targets
        return targets

    def should_send_aux(self, peer_rank_info: RankInfo) -> bool:
        # to ensure the transfer aux is not duplicated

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
