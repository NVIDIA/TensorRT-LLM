# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Eligibility checks for direct, no-retry BF16 context-first retirement.

Matching images, effective cache dtypes and configuration on every participant
remain deployment invariants. Rank metadata checks ownership activation, topology
and byte layout; it is not a version or dtype negotiation protocol.
"""

from __future__ import annotations

import os

from tensorrt_llm._torch.disaggregation.base.agent import use_pure_python_transfer_agent
from tensorrt_llm._torch.disaggregation.native.rank_info import RankInfo
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_layout import KVLayout, expand_buffer
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
from tensorrt_llm.bindings import DataType
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.mapping import Mapping

_KV_ROLES = frozenset({str(Role.KEY), str(Role.VALUE)})


def _ordinary_kv_layout(kv_layout: KVLayout) -> dict[int, tuple[int, int | None, int]]:
    """Describe complete head-sharded K/V layers, rejecting unqualified storage roles.

    Args:
        kv_layout: The rank's self-declared pool layout.

    Returns:
        Global layer IDs mapped to head count, window size and bytes per K/V buffer.

    Raises:
        ValueError: A layer lacks an ordinary, complete, nonempty K/V view.
    """
    if kv_layout is None or kv_layout.tokens_per_block <= 0 or not kv_layout.layer_groups:
        raise ValueError("context-first retirement requires nonempty paged K/V storage")
    layout: dict[int, tuple[int, int | None, int]] = {}
    for group in kv_layout.layer_groups:
        if group.is_state or not group.pool_indices:
            raise ValueError("context-first retirement requires ordinary attention K/V")
        group_layers = set(group.global_layer_ids)
        if len(group_layers) != len(group.global_layer_ids):
            raise ValueError("context-first retirement requires unique global layers")
        covered: set[int] = set()
        for pool in kv_layout.pools_of(group.layer_group_id):
            shared = [b for b in pool.buffers if b.shared]
            # The ordinary profile is a full, sharded K/V pair per layer: no
            # replicated, ring, opaque or per-layer-extra roles.
            if (
                {b.role for b in shared} != _KV_ROLES
                or len({b.layer_id for b in shared} - group_layers)
                or any(b.opaque or b.ring_slots is not None or b.dup_factor != 1 for b in shared)
            ):
                raise ValueError("context-first retirement requires full sharded KEY+VALUE views")
            for layer_id in {b.layer_id for b in shared}:
                if layer_id in covered:
                    raise ValueError("context-first retirement requires unique global layers")
                bufs = [b for b in shared if b.layer_id == layer_id]
                sizes = sorted(sum(s.count * s.elem_bytes for s in b.spans) for b in bufs)
                units = {len({unit for unit, _, _, _ in expand_buffer(b) or ()}) for b in bufs}
                if len(bufs) != 2 or len(units) != 1 or sizes[0] <= 0 or sizes[0] != sizes[1]:
                    raise ValueError(
                        "context-first retirement requires one complete K/V pair per layer"
                    )
                layout[layer_id] = (
                    next(iter(units)),
                    group.sliding_window_size,
                    sizes[0],
                )
                covered.add(layer_id)
        if covered != group_layers:
            raise ValueError("context-first retirement requires all local layers to be transferred")
    if not layout:
        raise ValueError("context-first retirement requires nonempty K/V layers")
    return layout


def supports_context_first_bf16(
    mapping: Mapping, manager: KVCacheManagerV2, config: CacheTransceiverConfig
) -> bool:
    """Check local eligibility without widening the existing FP4 activation gate.

    Args:
        mapping: Local executor topology.
        manager: Initialized manager whose effective layout is checked.
        config: Resolved Python/NIXL transfer configuration.

    Returns:
        Whether this endpoint supports direct BF16 K/V, TP1/TP2, no-retry retirement.
        Request scheduling style and peer compatibility must be checked separately.
    """
    if not (
        isinstance(manager, KVCacheManagerV2)
        and manager.is_disagg
        and manager.dtype == DataType.BF16
        and manager.kv_cache_type == CacheTypeCpp.SELF
        and manager.mixed_precision_low_dtype is None
        and not any(
            getattr(m, "local_only", False) or getattr(m, "derived", False)
            for m in (getattr(manager, "_buffer_mappings", None) or {}).values()
        )
        and not mapping.enable_attention_dp
        and mapping.tp_size in (1, 2)
        and mapping.pp_size == mapping.cp_size == mapping.dp_size == 1
        and mapping.world_size == mapping.tp_size
        and config.backend == "NIXL"
        and config.transceiver_runtime == "PYTHON"
        and config.kv_transfer_timeout_ms is not None
        and config.kv_transfer_timeout_ms > 0
        and config.kv_cache_bounce_size_mb == 0
        and not config.enable_pipelined_transfer
        and not use_pure_python_transfer_agent()
        and os.getenv("TRTLLM_NIXL_KVCACHE_BACKEND", "UCX") == "UCX"
        and os.getenv("TRTLLM_DISAGG_NO_RETRY", "0") == "1"
        and os.getenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "0") != "1"
        and os.getenv("TRTLLM_DISAGG_LAYERWISE", "0") != "1"
    ):
        return False
    if manager.layer_specs is not None and any(
        layer.dtype != DataType.BF16 or frozenset(map(str, layer.buffer_roles)) != _KV_ROLES
        for layer in manager.layer_specs
    ):
        return False
    try:
        layout = _ordinary_kv_layout(manager.kv_layout())
    except ValueError:
        return False
    return all(window is None or window >= manager.max_seq_len for _, window, _ in layout.values())


def validate_context_first_peer(local: RankInfo, peer: RankInfo) -> None:
    """Reject unqualified peers before destination publication or source submission.

    Args:
        local: Local endpoint metadata after local profile eligibility checks.
        peer: Metadata obtained through the existing rank-discovery protocol.

    Raises:
        ValueError: Ownership is inactive or topology/K/V layout is outside the profile.
    """
    if local.context_first_ownership is not True or peer.context_first_ownership is not True:
        raise ValueError("context-first retirement requires ownership-enabled peers")
    for info in (local, peer):
        attention = info.attention
        if (
            info.tp_size not in (1, 2)
            or info.pp_size != 1
            or info.cp_size != 1
            or info.dp_size != 1
            or info.bounded_replay_on_generation
            or attention is None
            or attention.enable_attention_dp
            or attention.is_mla
            or attention.element_bytes != 2
            or attention.kv_heads_per_rank <= 0
            or info.kv_layout is None
        ):
            raise ValueError("context-first retirement requires non-ADP TP1/TP2 ordinary K/V peers")
    if local.tp_size != peer.tp_size or local.attention != peer.attention:
        raise ValueError("context-first retirement requires symmetric TP and K/V geometry")
    assert local.kv_layout is not None and peer.kv_layout is not None
    local_layout = _ordinary_kv_layout(local.kv_layout)
    peer_layout = _ordinary_kv_layout(peer.kv_layout)
    if (
        local.kv_layout.tokens_per_block != peer.kv_layout.tokens_per_block
        or local_layout != peer_layout
    ):
        raise ValueError("context-first retirement requires matching complete K/V layers")
