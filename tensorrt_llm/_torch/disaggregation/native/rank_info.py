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
# failing or hanging per request. Version 5 requires every sender rank to reply
# to REGISTER_RANK_INFO with a single status frame: ACK, ERROR, or RETRYABLE_ERROR.
# Version 6 adds the optional prompt_embeds_digest key to REQUEST_DATA, the
# report-token frame to every AUX_AGENT_RESULT, and the optional first-token
# logprobs frame to an auxiliary SUCCESS.
NATIVE_TRANSFER_PROTOCOL_VERSION = 6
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
    if type(peer_version) is not int:
        raise ValueError("RankInfo field protocol_version must be an integer")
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
        try:
            unpacked = msgpack.unpackb(data, strict_map_key=False)
            if not isinstance(unpacked, dict):
                raise ValueError("RankInfo must contain a mapping")
            # A peer that predates the versioned frames sends no version field.
            # Check the version before building the dataclass: a peer on another
            # version may send fields this release does not define.
            _check_protocol_version(unpacked.get("protocol_version", _LEGACY_PROTOCOL_VERSION))
            for name in _INTEGER_FIELDS:
                if name in unpacked and type(unpacked[name]) is not int:
                    raise ValueError(f"RankInfo field {name} must be an integer")
            for name in ("tp_size", "pp_size", "dp_size", "cp_size"):
                if unpacked.get(name, 1) < 1:
                    raise ValueError(f"RankInfo field {name} must be at least 1")
            if (
                unpacked.get("swa_fp8_scale_exponent") is not None
                and type(unpacked["swa_fp8_scale_exponent"]) is not int
            ):
                raise ValueError("RankInfo field swa_fp8_scale_exponent must be an integer")
            if (
                unpacked.get("fabric_export") is not None
                and type(unpacked["fabric_export"]) is not bytes
            ):
                raise ValueError("RankInfo field fabric_export must be bytes")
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
            return cls(**unpacked)
        except (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            OverflowError,
            RecursionError,
            msgpack.exceptions.UnpackException,
        ) as error:
            raise ValueError(
                f"Invalid RankInfo metadata ({type(error).__name__}: {error})"
            ) from error


# The dataclass fields a peer must encode as msgpack integers; bool is not int.
_INTEGER_FIELDS = tuple(field.name for field in fields(RankInfo) if field.type is int)
# The rank count of one instance (TP x PP x CP) bounds the overlap lists and
# the sender endpoints a peer connects; deployments stay far below it.
MAX_INSTANCE_RANKS = 4096


def validate_rank_info_layout(rank_info: RankInfo) -> None:
    """Raise ValueError when a peer's parallel layout fields contradict each other.

    The peer overlap indexes ``layer_num_per_pp`` by PP rank, divides the TP
    size by the DP size and builds lists as long as the peer's rank count, so a
    peer whose fields disagree, or that claims more ranks than an instance can
    have, is rejected before any of that runs.

    Args:
        rank_info: The peer's decoded RankInfo. Both the parallel layout
            fields and the identity/descriptor types (``instance_name``,
            ``instance_rank``, ``transfer_engine_info``) are validated.

    Raises:
        ValueError: If any field's type or value contradicts the layout the
            rest of the metadata describes.
    """
    for rank_name, size_name in (
        ("tp_rank", "tp_size"),
        ("pp_rank", "pp_size"),
        ("cp_rank", "cp_size"),
        ("dp_rank", "dp_size"),
    ):
        rank = getattr(rank_info, rank_name)
        size = getattr(rank_info, size_name)
        if type(size) is not int or size < 1:
            raise ValueError(f"RankInfo field {size_name} must be a positive integer")
        if type(rank) is not int or not 0 <= rank < size:
            raise ValueError(f"RankInfo {rank_name}={rank} is outside {size_name}={size}")
    num_ranks = rank_info.tp_size * rank_info.pp_size * rank_info.cp_size
    if num_ranks > MAX_INSTANCE_RANKS:
        raise ValueError(
            f"RankInfo describes an instance of {num_ranks} ranks; at most "
            f"{MAX_INSTANCE_RANKS} are supported (bounds per-peer overlap and "
            "endpoint lists)"
        )
    if rank_info.tp_size % rank_info.dp_size:
        raise ValueError(
            f"RankInfo dp_size={rank_info.dp_size} does not divide tp_size={rank_info.tp_size}"
        )
    layers = rank_info.layer_num_per_pp
    if (
        not isinstance(layers, (list, tuple))
        or len(layers) != rank_info.pp_size
        or any(type(count) is not int or count < 0 for count in layers)
    ):
        raise ValueError(
            "RankInfo layer_num_per_pp must give one non-negative layer count for each of "
            f"pp_size={rank_info.pp_size} PP ranks"
        )
    if type(rank_info.instance_name) is not str:
        raise ValueError("RankInfo field instance_name must be a string")
    if type(rank_info.instance_rank) is not int:
        raise ValueError("RankInfo field instance_rank must be an integer")
    if type(rank_info.transfer_engine_info) is not bytes:
        raise ValueError("RankInfo field transfer_engine_info must be bytes")
    if (
        rank_info.swa_fp8_scale_exponent is not None
        and type(rank_info.swa_fp8_scale_exponent) is not int
    ):
        raise ValueError("RankInfo field swa_fp8_scale_exponent must be an integer")
    if rank_info.fabric_export is not None and type(rank_info.fabric_export) is not bytes:
        raise ValueError("RankInfo field fabric_export must be bytes")
