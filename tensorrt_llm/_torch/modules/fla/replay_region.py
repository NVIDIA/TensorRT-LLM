# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GDN replay storage declarations and request-slot ownership."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modules.mamba.replay_region import ReplayRegion
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_index_mapper_capacity,
    _read_guard_page_setting,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaStateLayout,
    _get_num_cuda_graph_padding_dummy_slots,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.regions import (
    AllocationUnit,
    HandOff,
    Plane,
    Region,
    RegionLayer,
    RegionLifeCycle,
)
from tensorrt_llm.mapping import Mapping as ParallelMapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole

if TYPE_CHECKING:
    from .cache_manager import GDNReplayState

# Per-slot dtype and shape of one layer's replay buffers: {role: (dtype, slot shape)}.
ReplayLayout = dict[DataRole, tuple[torch.dtype, list[int]]]
REPLAY_STATE_REGION = "replay_state"


def replay_slot_count(max_living_caches: int, max_util_for_resume: float) -> int:
    """GPU replay slots for every living KV cache, with the headroom ``KvCache.resume`` needs.

    Every living KV cache keeps its replay slot while it is suspended. ``KvCache.resume``
    fails when a pool group is above ``max_util_for_resume``, so all owners fit only in
    ``ceil(owners / max_util_for_resume)`` slots. Hybrid models run at beam width 1.
    """
    if not 0.0 < max_util_for_resume <= 1.0:
        raise ValueError(f"max_util_for_resume must be in (0, 1], got {max_util_for_resume}")
    return math.ceil(max_living_caches / max_util_for_resume)


class GDNReplayRegion(ReplayRegion["GDNReplayState"]):
    """Declare GDN's replay planes and bind their request-local views.

    The Triton / CuTe / fused-verify history has replay slots of its own. The
    FlashInfer ring buffers are addressed by the recurrent-state slot
    (``replay_shares_state_slot``): they are buffers of the recurrent layers
    (``shared_buffers``), and no region is declared.

    Args:
        state: The GDN replay state.
        context: Rank-local recurrent geometry, before pool allocation.
        layer_offsets: Global model layer to local manager layer mapping.
        max_living_caches: Bound on active, suspended and reserved caches.
        max_util_for_resume: Utilization ceiling at which a cache may resume.
    """

    def __init__(
        self,
        state: GDNReplayState,
        context: MambaStateLayout,
        layer_offsets: Mapping[int, int],
        max_living_caches: int,
        max_util_for_resume: float,
    ) -> None:
        super().__init__(state, "GDN")
        self.layouts: dict[int, ReplayLayout] = {
            layer: layout
            for layer in context.mamba_pp_layers
            if (layout := state.replay_layout(context, layer))
        }
        self.roles = frozenset(role for layout in self.layouts.values() for role in layout)
        self.region: Region | None = None
        if self.layouts and not state.replay_shares_state_slot:
            self.region = Region(
                name=REPLAY_STATE_REGION,
                life_cycle=RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER),
                layers=tuple(
                    RegionLayer(
                        model_layer=layer_offsets[layer],
                        planes=tuple(
                            Plane(role, dtype.itemsize * math.prod(shape))
                            for role, (dtype, shape) in layout.items()
                        ),
                    )
                    for layer, layout in self.layouts.items()
                ),
                fixed_slot_count=replay_slot_count(max_living_caches, max_util_for_resume),
            )

    def shared_buffers(self, global_layer: int) -> list[BufferConfig]:
        """Buffers addressed by the recurrent-state slot (the FlashInfer ring)."""
        if not self.state.replay_shares_state_slot:
            return []
        return [
            BufferConfig(role=role, size=dtype.itemsize * math.prod(shape))
            for role, (dtype, shape) in self.layouts.get(global_layer, {}).items()
        ]

    def reset_context(
        self, num_contexts: int, state_indices: torch.Tensor, host_state_indices: torch.Tensor
    ) -> None:
        if num_contexts:
            self.state.reset_slots(
                state_indices[:num_contexts].long(),
                host_state_indices[:num_contexts].tolist(),
                replay_slots=self.cuda_indices(state_indices)[:num_contexts].long(),
            )

    def update(self, batch: MambaAcceptanceBatch, state_indices: torch.Tensor) -> None:
        """Record acceptance at the generation rows' replay slots."""
        if self.group_id is None:
            self.state.update(batch)
            return
        indices = getattr(
            getattr(batch.attention_metadata, "mamba_metadata", None), "replay_state_indices", None
        )
        if indices is None:
            indices = self.cuda_indices(state_indices)
        start = batch.num_contexts
        self.state.update(batch, indices[start : start + batch.num_generations].to(torch.int32))

    @staticmethod
    def estimate_fixed_bytes(
        bytes_per_slot: int,
        mapping: ParallelMapping,
        max_batch_size: int,
        max_util_for_resume: float,
        **kwargs,
    ) -> int:
        """Bytes of the fixed replay pool, as the manager will allocate it."""
        if not bytes_per_slot:
            return 0
        reserved = _get_num_cuda_graph_padding_dummy_slots(
            kwargs.get("spec_config"), max_batch_size
        ) + int(mapping.enable_attention_dp)
        _, capacity = _compute_index_mapper_capacity(
            max_batch_size,
            mapping,
            is_disagg=kwargs.get("is_disagg", False),
            disable_overlap_scheduler=kwargs.get("disable_overlap_scheduler", False),
            num_reserved_index_slots=reserved,
            has_guard_page=_read_guard_page_setting()[1] is not None,
            gen_preemption_headroom=kwargs.get("gen_preemption_headroom", 0),
        )
        return replay_slot_count(capacity, max_util_for_resume) * bytes_per_slot


__all__ = ["GDNReplayRegion", "REPLAY_STATE_REGION", "ReplayLayout", "replay_slot_count"]
