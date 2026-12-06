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

from dataclasses import asdict, dataclass, fields, replace
from typing import List, Optional

import msgpack

from tensorrt_llm._torch.disaggregation.native.auxiliary import AuxBufferMeta
from tensorrt_llm._torch.disaggregation.native.mixers.attention.spec import AttentionInfo
from tensorrt_llm._torch.disaggregation.resource.kv_extractor import build_page_table_from_manager
from tensorrt_llm._torch.disaggregation.resource.page import KVCachePageTable
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm._utils import get_size_in_bytes

# Native transfer wire-protocol version. Bumped whenever the control-plane
# frames change so a mismatched peer is rejected at registration instead of
# failing or hanging per request. Version 4 recognizes failure-driven
# cancellation and retains the destination until its writers settle.
NATIVE_TRANSFER_PROTOCOL_VERSION = 4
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
    # A standalone drafter's separate KV pool (DFlash / DSpark context window), shipped as a second
    # block set when the disagg draft-window transfer is engaged; None everywhere else. Serialized
    # only when set, so a rank without it emits exactly the bytes it always did.
    draft_attention: Optional[AttentionInfo] = None
    draft_page_table: Optional[KVCachePageTable] = None
    # KV dtype of that standalone draft pool (a DataType name). Element size alone cannot tell
    # BF16 from FP16. Serialized only when set; a peer without it compares element sizes only.
    draft_pool_kv_dtype: Optional[str] = None
    # Set on a rank that takes part in the draft-window exchange but will not RECEIVE a window
    # (the reason, e.g. "sync_path_tp"); senders then ship it the target set only.
    draft_receive_disabled: Optional[str] = None
    # FABRIC handles of the physical chunks backing this rank's KV pools, for peers that write
    # them with copy engines (native/fabric_writer.py). Serialized only when set.
    fabric_export: Optional[bytes] = None

    @property
    def tp_size_per_dp_group(self) -> int:
        if self.attention is None:
            return self.tp_size
        return self.tp_size // self.dp_size if self.attention.enable_attention_dp else self.tp_size

    @property
    def has_draft_kv(self) -> bool:
        return self.draft_attention is not None and self.draft_page_table is not None

    def draft_view(self) -> Optional["RankInfo"]:
        """This rank with the draft pool's geometry in place of the target's, or None without one.

        Topology (TP/PP/DP/CP, layer split, endpoints) is unchanged, so every overlap, routing,
        policy and mapper path built for the target serves the draft set as is.
        """
        if not self.has_draft_kv:
            return None
        return replace(
            self,
            attention=self.draft_attention,
            page_table=self.draft_page_table,
            draft_attention=None,
            draft_page_table=None,
            draft_receive_disabled=None,
        )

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
        data["attention"] = self.attention.to_dict() if self.attention is not None else None
        data["aux_meta"] = self.aux_meta.to_dict() if self.aux_meta is not None else None
        data["page_table"] = self.page_table.to_dict() if self.page_table is not None else None
        if self.has_draft_kv:
            data["draft_attention"] = self.draft_attention.to_dict()
            data["draft_page_table"] = self.draft_page_table.to_dict()
        else:
            # Absent rather than null: a peer built before these fields parses the message.
            data.pop("draft_attention", None)
            data.pop("draft_page_table", None)
        if self.draft_pool_kv_dtype is None:
            data.pop("draft_pool_kv_dtype", None)
        if self.draft_receive_disabled is None:
            data.pop("draft_receive_disabled", None)
        if self.fabric_export is None:
            data.pop("fabric_export", None)
        return msgpack.packb(data)

    @staticmethod
    def _attention_info(kvm: KVCacheManager, enable_attention_dp: bool) -> AttentionInfo:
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
        return AttentionInfo(
            kv_heads_per_rank=kv_heads_per_rank,
            tokens_per_block=kvm.tokens_per_block,
            dims_per_head=kvm.head_dim,
            element_bytes=element_bytes,
            enable_attention_dp=enable_attention_dp,
            is_mla=kvm.kv_factor == 1,
        )

    @classmethod
    def from_kv_cache_manager(
        cls,
        instance_name: str,
        kv_cache_manager: KVCacheManager,
        device_id: int,
        aux_buffer_meta: Optional[AuxBufferMeta] = None,
        draft_kv_cache_manager: Optional[KVCacheManager] = None,
    ) -> "RankInfo":
        m = kv_cache_manager.mapping
        kvm = kv_cache_manager
        enable_attention_dp = m.enable_attention_dp
        # Explicit draft layers (layer specs) ride the target's pages and
        # requests; folded MTP/Eagle layers travel as ordinary layers.
        get_draft_view = getattr(kvm, "get_draft_kv_cache_view", None)
        shares_draft_layers = get_draft_view is not None and get_draft_view() is kvm
        draft_layer_ids = kvm.draft_layer_ids if shares_draft_layers else ()
        ignored_roles = frozenset(getattr(kvm, "get_disagg_ignored_roles", lambda: ())())
        if ignored_roles:
            draft_layer_ids = tuple(
                layer
                for layer in draft_layer_ids
                if not ignored_roles.issuperset(kvm.get_layer_buffer_roles(layer))
            )
        draft_kv_dtype = None
        if draft_layer_ids:
            dtype = kvm.get_layer_dtype(draft_layer_ids[0])
            draft_kv_dtype = getattr(dtype, "name", str(dtype))
        draft_attention = None
        draft_page_table = None
        draft_pool_kv_dtype = None
        if draft_kv_cache_manager is not None:
            draft_attention = cls._attention_info(draft_kv_cache_manager, enable_attention_dp)
            draft_page_table = build_page_table_from_manager(draft_kv_cache_manager)
            draft_dtype = draft_kv_cache_manager.dtype
            draft_pool_kv_dtype = getattr(draft_dtype, "name", str(draft_dtype))
        return cls(
            instance_name=instance_name,
            instance_rank=m.rank,
            tp_size=m.tp_size,
            tp_rank=m.tp_rank,
            pp_size=m.pp_size,
            pp_rank=m.pp_rank,
            dp_size=m.tp_size if enable_attention_dp else m.dp_size,
            dp_rank=m.tp_rank if enable_attention_dp else 0,
            cp_size=m.cp_size,
            cp_rank=m.cp_rank,
            device_id=device_id,
            layer_num_per_pp=[len(kvm.pp_layers)],
            sender_endpoints=[],
            self_endpoint="",
            transfer_engine_info=bytes(),
            attention=cls._attention_info(kvm, enable_attention_dp),
            aux_meta=aux_buffer_meta,
            page_table=build_page_table_from_manager(kvm),
            bounded_replay_on_generation=getattr(kvm, "bounded_replay_on_generation", False),
            num_draft_layers=len(draft_layer_ids),
            draft_kv_dtype=draft_kv_dtype,
            draft_layers_reshard_across_tp=bool(draft_layer_ids)
            and getattr(kvm, "hosts_unified_draft_layers", False),
            draft_attention=draft_attention,
            draft_page_table=draft_page_table,
            draft_pool_kv_dtype=draft_pool_kv_dtype,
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
        if unpacked.get("page_table") is not None:
            unpacked["page_table"] = KVCachePageTable.from_dict(unpacked["page_table"])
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
        if unpacked.get("draft_attention") is not None:
            unpacked["draft_attention"] = AttentionInfo.from_dict(unpacked["draft_attention"])
        if unpacked.get("draft_page_table") is not None:
            unpacked["draft_page_table"] = KVCachePageTable.from_dict(unpacked["draft_page_table"])
        return cls(**unpacked)
