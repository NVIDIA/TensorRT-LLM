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

from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional

import msgpack

from tensorrt_llm._torch.disaggregation.base import CacheKind
from tensorrt_llm._torch.disaggregation.base.role_layout import RankTopology
from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBufferMeta
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import KVCachePageTable, LayerGroup
from tensorrt_llm._torch.disaggregation.resource.placement import (
    EntryLayout,
    Placement,
    entry_layout,
    implied_placement,
)
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_size_in_bytes
from tensorrt_llm.math_utils import ceil_div

# Native transfer wire-protocol version. Bumped whenever the control-plane
# frames change so a mismatched peer is rejected at registration instead of
# failing or hanging per request. Version 5 requires every sender rank to reply
# to REGISTER_RANK_INFO with a single status frame: ACK, ERROR, or RETRYABLE_ERROR.
# Version 6 adds the optional prompt_embeds_digest key to REQUEST_DATA, the
# report-token frame to every AUX_AGENT_RESULT, and the optional first-token
# logprobs frame to an auxiliary SUCCESS.
NATIVE_TRANSFER_PROTOCOL_VERSION = 6
# RankInfo key of the layer-group placements that differ from the implied ones. A release
# without placements rejects the key as an unknown field, so it does not misroute the groups.
_PLACEMENTS_KEY = "layer_group_placements"
# A peer whose RankInfo carries no version field predates the versioned frames.
_LEGACY_PROTOCOL_VERSION = 1


def validate_protocol_version(peer_ri: "RankInfo") -> None:
    """Reject a peer whose native transfer protocol version differs from ours.

    A version mismatch means the request and result frames are not laid out the
    same way, so no other RankInfo field can be trusted; raise before any of
    them is used.
    """
    _check_protocol_version(peer_ri.protocol_version)


def _check_protocol_version(peer_version) -> None:
    if peer_version != NATIVE_TRANSFER_PROTOCOL_VERSION:
        raise ValueError(
            "PeerRegistrar: native transfer protocol version mismatch "
            f"(local={NATIVE_TRANSFER_PROTOCOL_VERSION}, peer={peer_version}). "
            "Context and generation servers must run the same TensorRT-LLM release."
        )


def transferred_draft_layer_ids(kvm: KVCacheManager) -> tuple[int, ...]:
    """Draft layers that ride this manager's pages and requests and transfer with them.

    Explicit draft layers (layer specs) ride the target's pages; folded MTP/Eagle layers
    travel as ordinary layers. Layers whose roles never move are left out.
    """
    get_draft_view = getattr(kvm, "get_draft_kv_cache_view", None)
    shares_draft_layers = get_draft_view is not None and get_draft_view() is kvm
    draft_layer_ids = tuple(kvm.draft_layer_ids) if shares_draft_layers else ()
    ignored_roles = frozenset(getattr(kvm, "get_disagg_ignored_roles", lambda: ())())
    if ignored_roles:
        draft_layer_ids = tuple(
            layer
            for layer in draft_layer_ids
            if not ignored_roles.issuperset(kvm.get_layer_buffer_roles(layer))
        )
    return draft_layer_ids


@dataclass
class RankInfo:
    instance_name: str
    instance_rank: int
    tp_size: int
    tp_rank: int
    pp_size: int
    pp_rank: int
    layer_num_per_pp: List[int]
    sender_endpoints: List[str]
    self_endpoint: str
    transfer_engine_info: bytes

    dp_size: int = 1
    dp_rank: int = 0
    cp_size: int = 1
    cp_rank: int = 0
    device_id: int = 0

    attention: Optional[AttentionInfo] = None
    aux_meta: Optional[AuxBufferMeta] = None
    page_table: Optional[KVCachePageTable] = None
    bounded_replay_on_generation: bool = False
    protocol_version: int = NATIVE_TRANSFER_PROTOCOL_VERSION
    context_first_ownership: bool = False
    # Layers a unified KV cache manager owns for the drafter (layer specs with
    # a DRAFT owner). They ride the target's pages, so both peers must agree.
    num_draft_layers: int = 0
    # KV dtype of those draft layers (a DataType name); None without them.
    draft_kv_dtype: Optional[str] = None
    # The draft layers come from a manager hosting them, whose share decision
    # compares global KV heads; their views reshard like the target's at any
    # attention TP.
    draft_layers_reshard_across_tp: bool = False
    # Storage-scale exponent of a CSA2 cache's swa_fp8 SWA rows (TRTLLM_CSA2_SWA_FP8_AMAX), which
    # both peers must share; None for caches without them.
    swa_fp8_scale_exponent: Optional[int] = None
    # FABRIC handles of the physical chunks backing this rank's KV pools, for peers that write
    # them with copy engines (native/fabric_writer.py). Serialized only when set.
    fabric_export: Optional[bytes] = None

    @property
    def tp_size_per_dp_group(self) -> int:
        if self.attention is None:
            return self.tp_size
        return self.tp_size // self.dp_size if self.attention.enable_attention_dp else self.tp_size

    def _implied_placement(self, kind: CacheKind) -> Placement:
        return implied_placement(
            kind,
            attention_dp=bool(self.attention is not None and self.attention.enable_attention_dp),
            tp_size=self.tp_size,
        )

    @property
    def topology(self) -> RankTopology:
        """This rank's place in the grid of the ranks that serve one request (``grid_place``)."""
        return RankTopology.unchecked(
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            pp_size=self.pp_size,
            pp_rank=self.pp_rank,
            cp_size=self.cp_size,
            cp_rank=self.cp_rank,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            attention_dp=bool(self.attention is not None and self.attention.enable_attention_dp),
        )

    @property
    def tokens_per_page(self) -> int:
        """Tokens of one physical page of a paged layer group."""
        return self.attention.tokens_per_block

    def num_pages(self, num_tokens: int) -> int:
        """Count the global pages that hold ``num_tokens`` tokens."""
        return ceil_div(num_tokens, self.tokens_per_page)

    def placement(self, layer_group: LayerGroup) -> Placement:
        """The part of a layer group of this rank's page table that this rank holds.

        A group that states no placement holds the placement that its kind implies.
        """
        if layer_group.placement is not None:
            return layer_group.placement
        return self._implied_placement(layer_group.kind)

    def holds_implied_placement(self, layer_group: LayerGroup) -> bool:
        """Whether ``layer_group`` holds the placement that its kind implies on this rank."""
        return layer_group.placement is None or layer_group.placement.matches(
            self._implied_placement(layer_group.kind), self.topology
        )

    def entry_layout(self, page_table: KVCachePageTable, layer_group_id: int) -> EntryLayout:
        """How the block table entries of a paged layer group cover global pages.

        ``page_table`` is this rank's page table or a copy of it.
        """
        return entry_layout(
            self.placement(page_table.layer_groups[layer_group_id]),
            self.topology,
            ledger_tokens_per_block=page_table.tokens_per_block,
            tokens_per_page=self.tokens_per_page,
        )

    def _stated_placements(self) -> Dict[int, dict]:
        """The placements that differ from the implied ones, by layer group."""
        groups = self.page_table.layer_groups if self.page_table is not None else []
        return {
            index: group.placement.to_dict()
            for index, group in enumerate(groups)
            if not self.holds_implied_placement(group)
        }

    def to_bytes(self) -> bytes:
        data = asdict(self)
        if not self.context_first_ownership:
            # Preserve the legacy wire shape for endpoints outside this profile.
            data.pop("context_first_ownership")
        if self.draft_kv_dtype is None:
            # Preserve the wire shape for peers without shared draft layers.
            data.pop("draft_kv_dtype")
        if not self.draft_layers_reshard_across_tp:
            # Only a hosting manager's peers need the field.
            data.pop("draft_layers_reshard_across_tp")
        if self.swa_fp8_scale_exponent is None:
            # Preserve the wire shape for peers without CSA2 swa_fp8 rows.
            data.pop("swa_fp8_scale_exponent")
        data["attention"] = self.attention.to_dict() if self.attention is not None else None
        data["aux_meta"] = self.aux_meta.to_dict() if self.aux_meta is not None else None
        data["page_table"] = self.page_table.to_dict() if self.page_table is not None else None
        placements = self._stated_placements()
        if placements:
            data[_PLACEMENTS_KEY] = placements
        if self.fabric_export is None:
            data.pop("fabric_export", None)
        return msgpack.packb(data)

    @classmethod
    def from_kv_cache_manager(
        cls,
        instance_name: str,
        kv_cache_manager: KVCacheManager,
        device_id: int,
        aux_buffer_meta: Optional[AuxBufferMeta] = None,
    ) -> "RankInfo":
        m = kv_cache_manager.mapping
        kvm = kv_cache_manager
        enable_attention_dp = m.enable_attention_dp
        # Keep AttentionInfo on attention-free PP stages so it can still carry
        # the attention-DP topology used by Mamba transfers.  A zero head count
        # means that this rank has no local attention cache; AttentionPolicy
        # must not perform head-ratio arithmetic for such ranks.
        kv_heads_per_rank = next((h for h in kvm.num_kv_heads_per_layer if h > 0), 0)
        # Eight is the smallest element count guaranteed to occupy whole bytes
        # for every supported sub-byte cache dtype (including NVFP4).
        bytes_for_eight_elements = get_size_in_bytes(8, kvm.dtype)
        element_bytes = (
            bytes_for_eight_elements // 8
            if bytes_for_eight_elements % 8 == 0
            else bytes_for_eight_elements / 8
        )
        draft_layer_ids = transferred_draft_layer_ids(kvm)
        draft_kv_dtype = None
        if draft_layer_ids:
            dtype = kvm.get_layer_dtype(draft_layer_ids[0])
            draft_kv_dtype = getattr(dtype, "name", str(dtype))
        return cls(
            instance_name=instance_name,
            instance_rank=m.rank,
            # Ulysses CP folds into attention TP.
            tp_size=m.attn_tp_size,
            tp_rank=m.attn_tp_rank,
            pp_size=m.pp_size,
            pp_rank=m.pp_rank,
            dp_size=m.tp_size if enable_attention_dp else m.dp_size,
            dp_rank=m.tp_rank if enable_attention_dp else 0,
            cp_size=m.attn_cp_size,
            cp_rank=m.attn_cp_rank,
            device_id=device_id,
            layer_num_per_pp=[len(kvm.pp_layers)],
            sender_endpoints=[],
            self_endpoint="",
            transfer_engine_info=bytes(),
            attention=AttentionInfo(
                kv_heads_per_rank=kv_heads_per_rank,
                tokens_per_block=kvm.tokens_per_block,
                dims_per_head=kvm.head_dim,
                element_bytes=element_bytes,
                enable_attention_dp=enable_attention_dp,
                is_mla=kvm.kv_factor == 1,
            ),
            aux_meta=aux_buffer_meta,
            page_table=build_page_table_from_manager(kvm),
            bounded_replay_on_generation=getattr(kvm, "bounded_replay_on_generation", False),
            num_draft_layers=len(draft_layer_ids),
            draft_kv_dtype=draft_kv_dtype,
            draft_layers_reshard_across_tp=bool(draft_layer_ids)
            and getattr(kvm, "hosts_unified_draft_layers", False),
            swa_fp8_scale_exponent=getattr(kvm, "swa_fp8_scale_exponent", None),
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "RankInfo":
        unpacked = msgpack.unpackb(data, strict_map_key=False)
        # A peer that predates the versioned frames sends no version field.
        # Check the version before building the dataclass: a peer on another
        # version may send fields this release does not define.
        _check_protocol_version(unpacked.get("protocol_version", _LEGACY_PROTOCOL_VERSION))
        if unpacked.get("attention") is not None:
            unpacked["attention"] = AttentionInfo.from_dict(unpacked["attention"])
        placements = unpacked.pop(_PLACEMENTS_KEY, {})
        if unpacked.get("page_table") is not None:
            page_table = KVCachePageTable.from_dict(unpacked["page_table"])
            for index, placement in placements.items():
                if not 0 <= index < len(page_table.layer_groups):
                    raise ValueError(
                        f"RankInfo from peer places layer group {index}, which its page table "
                        "does not have"
                    )
                page_table.layer_groups[index].placement = Placement.from_dict(placement)
            unpacked["page_table"] = page_table
        if unpacked.get("aux_meta") is not None:
            unpacked["aux_meta"] = AuxBufferMeta.from_dict(unpacked["aux_meta"])
        # A peer built with a newer RankInfo on the same protocol version can
        # send fields this build does not define; reject it as incompatible.
        unknown = sorted(set(unpacked) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(
                f"RankInfo from peer has fields this build does not define: {unknown}; "
                "run the same TensorRT-LLM build on every worker."
            )
        return cls(**unpacked)
