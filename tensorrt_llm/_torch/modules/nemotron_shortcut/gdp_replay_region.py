# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-request slots for the GDP replay planes when the state slots are prefix snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from tensorrt_llm._torch.modules.mamba.replay_region import replay_slot_count
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.disagg_gen_prefetch import disagg_gen_prefetch_leases
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_index_mapper_capacity,
    _read_guard_page_setting,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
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
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger
from tensorrt_llm.mapping import Mapping as ParallelMapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

from .gdp_replay_state import TRACKER_BYTES, TRACKER_ROLE, GdpReplayCopySite, GdpReplaySpec

GDP_REPLAY_REGION = "gdp_replay_state"


def replay_bytes_per_slot(spec: GdpReplaySpec, layers: int) -> int:
    """Bytes of one replay slot: the planes of every local GDP layer and the trackers."""
    return layers * sum(spec.plane_bytes().values()) + TRACKER_BYTES


class GdpReplayRegion:
    """Declare the replay planes as a per-request region and map requests to its slots."""

    def __init__(
        self,
        spec: GdpReplaySpec,
        local_layers: Sequence[int],
        max_living_caches: int,
        max_util_for_resume: float,
    ) -> None:
        sizes = spec.plane_bytes()
        layers = []
        for position, local_layer in enumerate(local_layers):
            planes = [Plane(role, size) for role, size in sizes.items()]
            if position == 0:
                planes.append(Plane(TRACKER_ROLE, TRACKER_BYTES))
            layers.append(RegionLayer(model_layer=local_layer, planes=tuple(planes)))
        self.region = Region(
            name=GDP_REPLAY_REGION,
            life_cycle=RegionLifeCycle(AllocationUnit.REQUEST, HandOff.NEVER),
            layers=tuple(layers),
            # Every living cache keeps its replay slot while it is suspended.
            fixed_slot_count=replay_slot_count(max_living_caches, max_util_for_resume),
        )
        logger.info(
            f"Nemotron Shortcut GDP replay region: {self.region.fixed_slot_count} slots, "
            f"{self.region.fixed_bytes() / 2**20:.1f} MiB"
        )
        self.group_id: int | None = None
        self._indices: device_copy.DeviceCopyBuffer | None = None
        self._host_indices: torch.Tensor | None = None
        self._request_slots: dict[int, int] = {}

    def declare_regions(self) -> Sequence[Region]:
        return (self.region,)

    def bind(self, group_ids: Sequence[int], batch_capacity: int, device: torch.device) -> None:
        """Take the region's layer group and allocate the per-row replay-slot vector."""
        if len(group_ids) != 1:
            raise RuntimeError("GDP replay requires exactly one lifecycle for its region")
        self.group_id = int(group_ids[0])
        self._indices = device_copy.DeviceCopyBuffer(
            torch.full((batch_capacity,), -1, dtype=torch.int32, device=device),
            site=GdpReplayCopySite.REPLAY_INDICES,
            pin_memory=prefer_pinned(),
        )
        self._host_indices = torch.full(
            (batch_capacity,), -1, dtype=torch.int32, pin_memory=prefer_pinned()
        )

    @property
    def cuda_indices(self) -> torch.Tensor:
        """Replay slot of each scheduled row, in the order of the state indices."""
        return self._indices.tensor

    def slots(self, request_ids: Sequence[int]) -> list[int]:
        return [self._request_slots[request_id] for request_id in request_ids]

    def prepare(self, requests: Sequence[LlmRequest], caches: Mapping[int, _KVCache]) -> None:
        """Look up the replay slots of the scheduled rows; slots can move between steps."""
        slots = [
            int(caches[request.py_request_id].get_ssm_block_base_index(self.group_id))
            for request in requests
        ]
        if min(slots, default=0) < 0:
            raise RuntimeError("A GDP replay request has no resident replay slot")
        self._host_indices.fill_(-1)
        self._host_indices[: len(slots)] = torch.tensor(slots, dtype=torch.int32)
        self._indices.update(self._host_indices)
        for request, slot in zip(requests, slots):
            self._request_slots[request.py_request_id] = slot

    def release(self, request_id: int) -> None:
        self._request_slots.pop(request_id, None)

    def shutdown(self) -> None:
        self._indices = self._host_indices = None
        self._request_slots.clear()

    @staticmethod
    def estimate_fixed_bytes(
        spec: GdpReplaySpec,
        layers: int,
        mapping: ParallelMapping,
        max_batch_size: int,
        max_util_for_resume: float,
        **kwargs,
    ) -> int:
        """Bytes of the fixed replay pool, as the manager will allocate it."""
        reserved = _get_num_cuda_graph_padding_dummy_slots(
            kwargs.get("spec_config"), max_batch_size
        ) + int(mapping.enable_attention_dp)
        is_disagg = kwargs.get("is_disagg", False)
        _, capacity = _compute_index_mapper_capacity(
            max_batch_size,
            mapping,
            is_disagg=is_disagg,
            disable_overlap_scheduler=kwargs.get("disable_overlap_scheduler", False),
            num_reserved_index_slots=reserved,
            has_guard_page=_read_guard_page_setting()[1] is not None,
            gen_preemption_headroom=kwargs.get("gen_preemption_headroom", 0),
            prefetch_headroom=disagg_gen_prefetch_leases(is_disagg=is_disagg, mapping=mapping),
        )
        slots = replay_slot_count(capacity, max_util_for_resume)
        estimate = slots * replay_bytes_per_slot(spec, layers)
        logger.info(
            f"Nemotron Shortcut GDP replay region estimate: {slots} slots, "
            f"{estimate / 2**20:.1f} MiB"
        )
        return estimate
