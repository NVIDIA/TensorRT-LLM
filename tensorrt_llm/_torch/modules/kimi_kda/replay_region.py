# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""KDA replay storage declarations and request-slot ownership."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._torch.modules.mamba.replay_region import ReplayRegion
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    _compute_index_mapper_capacity,
    _read_guard_page_setting,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager.common import (
    MambaAcceptanceBatch,
    MambaStateLayout,
    _get_num_cuda_graph_padding_dummy_slots,
    _host_slots_to_device,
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
from tensorrt_llm.mapping import Mapping as ParallelMapping
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig, DataRole, _KVCache

if TYPE_CHECKING:
    from .cache_manager import KDA2Fp4ReplayState, KDAReplayState

ReplayLayout = dict[DataRole, tuple[torch.dtype, list[int]]]
REPLAY_STATE_REGION = "replay_state"


class KDAReplayRegion(ReplayRegion["KDAReplayState"]):
    """Declare KDA's replay planes and bind their request-local views.

    Args:
        state: The selected KDA replay algorithm.
        context: Rank-local recurrent geometry, before pool allocation.
        layer_offsets: Global model layer to local manager layer mapping.
        max_living_caches: Bound on active, suspended and reserved caches.
        max_util_for_resume: Utilization ceiling at which a cache may resume.
    """

    def __init__(
        self,
        state: KDAReplayState,
        context: MambaStateLayout,
        layer_offsets: Mapping[int, int],
        max_living_caches: int,
        max_util_for_resume: float,
    ) -> None:
        super().__init__(state, "KDA")
        self.layouts = {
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
                # One replay slot per living cache: KDA runs at beam width 1. Beam search
                # would multiply the owners by the beam width in ``replay_slot_count``.
                fixed_slot_count=state.replay_slot_count(max_living_caches, max_util_for_resume),
            )

    @property
    def has_own_slots(self) -> bool:
        """Whether the replay buffers have slots of their own instead of the recurrent ones."""
        return self.group_id is not None

    def suspend(self, request_id: int, state_slot: int, stream: torch.cuda.Stream) -> None:
        """Nothing to do: the region keeps a suspended request's replay slot."""

    def shared_buffers(self, global_layer: int) -> list[BufferConfig]:
        """Buffers addressed by the recurrent slot in draft-records mode."""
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
        """Record acceptance using graph metadata's replay slots when supplied."""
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
        model_config: object,
        mapping: ParallelMapping,
        max_batch_size: int,
        max_util_for_resume: float,
        **kwargs,
    ) -> int:
        """Fixed replay pool and per-request scratch for the target/draft budget split.

        The pool holds ``replay_slot_count`` slots, the same count the region declares,
        times the bytes of one slot. Beam width is 1 for KDA; beam search would scale the
        count, and so this estimate, by the beam width.
        """
        from .cache_manager import KDAReplayState, _resolve_kda_draft_records

        draft_records = _resolve_kda_draft_records(kwargs)
        if draft_records:
            return 0
        cost = KDAReplayState._estimate_selected_replay(
            model_config, mapping, **{**kwargs, "kda_draft_records": draft_records}
        )
        if cost is None:
            return 0
        slots = KDAReplayRegion.estimate_slot_count(
            mapping, max_batch_size, max_util_for_resume, **kwargs
        )
        return cost.slot_bytes * slots + cost.external_bytes_per_request * max_batch_size

    @staticmethod
    def estimate_slot_count(
        mapping: ParallelMapping, max_batch_size: int, max_util_for_resume: float, **kwargs
    ) -> int:
        """Fixed request slots including graph padding, admission and resume headroom."""
        from .cache_manager import KDAReplayState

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
        return KDAReplayState.replay_slot_count(capacity, max_util_for_resume)


class KDACopySite(device_copy.CopySiteEnum):
    """Copy sites of the KDA cache state."""

    # KDA2Fp4LiveHistory.prepare: the batch's history rows.
    TWO_FP4_HISTORY_ROWS = ("kda.2fp4_history_rows", device_copy.Direction.H2D)


class KDA2Fp4LiveHistory:
    """The 2FP4 histories of the resident requests, beside the KV cache pools.

    A request returns its history row on suspension or release.
    Suspension commits pending entries into the checkpoint before it frees the row.
    With disaggregated pipeline parallelism and block reuse, finished requests
    hold their rows until the pipeline stages agree to release them. The table declares no region: the
    table and the per-batch buffers are reserved from the device budget before
    the pools are sized.

    Context-only requests and pending generation receives share a scratch row.
    A cancelled receive can retain its KV pages after it leaves the active batch.
    KV transfers carry no history, so a receiver gets its private row at first decode.

    Args:
        state: The selected 2FP4 replay state.
        context: Rank-local recurrent geometry, before pool allocation.
        capacity: Rows for active, paused and retiring requests and reserved dummies.
        scratch_row: Add the shared row for disaggregated transfers.
    """

    group_id: int | None = None
    has_own_slots = True
    roles: frozenset[DataRole] = frozenset()

    def __init__(
        self,
        state: KDA2Fp4ReplayState,
        context: MambaStateLayout,
        capacity: int,
        scratch_row: bool = False,
    ) -> None:
        self.state = state
        self.context = context
        self.capacity = capacity
        self._scratch_row = capacity if scratch_row else None
        self._receive_only = False
        state.live_capacity = capacity + int(scratch_row)
        self._indices: device_copy.DeviceCopyBuffer | None = None
        self._host_indices: torch.Tensor | None = None
        self._rows: dict[int, int] = {}
        self._free_rows = list(range(capacity - 1, -1, -1))
        self._last_index_key: tuple[tuple[int, ...], tuple[int, ...]] | None = None

    def reserved_gpu_bytes(self) -> int:
        return self.state.reserved_gpu_bytes(self.context)

    def declare_regions(self) -> Sequence[Region]:
        return ()

    def shared_buffers(self, global_layer: int) -> list[BufferConfig]:
        return []

    def bind(
        self,
        get_buffer: Callable[[int, DataRole, torch.dtype, list[int]], torch.Tensor],
        layer_offsets: Mapping[int, int],
        group_ids: Sequence[int],
        batch_capacity: int,
        device: torch.device,
    ) -> None:
        """Allocate the stable int32 batch indices; the state allocates the table when bound."""
        if group_ids:
            raise RuntimeError("KDA 2FP4 live histories declare no region")
        self._indices = device_copy.DeviceCopyBuffer(
            torch.zeros(batch_capacity, dtype=torch.int32, device=device),
            site=KDACopySite.TWO_FP4_HISTORY_ROWS,
            pin_memory=prefer_pinned(),
        )
        self._host_indices = torch.zeros(
            batch_capacity, dtype=torch.int32, pin_memory=prefer_pinned()
        )

    def cuda_indices(self, state_indices: torch.Tensor) -> torch.Tensor:
        return self._indices.tensor

    def request_indices(self, request_ids: Sequence[int]) -> list[int]:
        return [self._rows[rid] for rid in request_ids]

    def seed_transferred_rows(self, request_ids: Sequence[int]) -> None:
        """Clear only private rows. Pending receives get empty rows at first decode."""
        rows = [
            row
            for rid in request_ids
            if (row := self._rows.get(rid)) is not None and row != self._scratch_row
        ]
        if rows:
            self.state.reset_replay_slots(_host_slots_to_device(rows, self._indices.tensor.device))

    def prepare(
        self,
        requests: Sequence[LlmRequest],
        caches: Mapping[int, _KVCache],
        state_indices: torch.Tensor,
        host_state_indices: torch.Tensor,
        num_contexts: int,
        skip_unchanged: bool,
    ) -> None:
        """Hand rows to newly prepared requests and upload the batch's rows."""
        request_ids = tuple(req.py_request_id for req in requests)
        # GEN admission prepares a context batch without a forward pass.
        # Keep the indices on the host until the first generation batch.
        self._receive_only = False
        if (
            self._scratch_row is not None
            and num_contexts == len(requests)
            and num_contexts > 0
            and all(request.is_disagg_generation_init_state for request in requests)
        ):
            self._receive_only = True
            for request_id in request_ids:
                self._rows.setdefault(request_id, self._scratch_row)
            return

        rows = []
        fresh = []
        for position, request_id in enumerate(request_ids):
            row = self._rows.get(request_id)
            if row is None or row == self._scratch_row:
                if (
                    self._scratch_row is not None
                    and position < num_contexts
                    and (
                        requests[position].is_context_only_request
                        or requests[position].is_disagg_generation_init_state
                    )
                ):
                    self._rows[request_id] = self._scratch_row
                    rows.append(self._scratch_row)
                    continue
                if not self._free_rows:
                    raise RuntimeError(
                        f"KDA 2FP4 history rows exhausted: all {self.capacity} are held by "
                        "resident requests"
                    )
                row = self._free_rows.pop()
                self._rows[request_id] = row
                if position >= num_contexts:
                    fresh.append(row)
            rows.append(row)
        key = (request_ids, tuple(rows))
        if not (
            skip_unchanged
            and key == self._last_index_key
            and self._indices.holds_last_upload(self._host_indices)
        ):
            self._last_index_key = None
            host = self._host_indices.numpy()
            host[: len(rows)] = rows
            host[len(rows) :] = 0
            self._indices.update(self._host_indices)
            self._last_index_key = key
        # Context rows are reset separately, after both index vectors are ready.
        if fresh:
            slots = (
                self._indices.tensor[: len(rows)].long()
                if self._scratch_row is not None and len(fresh) == len(rows)
                else _host_slots_to_device(fresh, state_indices.device)
            )
            self.state.reset_replay_slots(slots)

    def reset_context(
        self, num_contexts: int, state_indices: torch.Tensor, host_state_indices: torch.Tensor
    ) -> None:
        if num_contexts and not self._receive_only:
            self.state.reset_slots(
                state_indices[:num_contexts].long(),
                host_state_indices[:num_contexts].tolist(),
                replay_slots=self._indices.tensor[:num_contexts].long(),
            )

    def update(self, batch: MambaAcceptanceBatch, state_indices: torch.Tensor) -> None:
        """Record acceptance using graph metadata's history rows when supplied."""
        indices = getattr(
            getattr(batch.attention_metadata, "mamba_metadata", None), "replay_state_indices", None
        )
        if indices is None:
            indices = self._indices.tensor
        start = batch.num_contexts
        self.state.update(batch, indices[start : start + batch.num_generations].to(torch.int32))

    def suspend(self, request_id: int, state_slot: int, stream: torch.cuda.Stream) -> None:
        """Commit the request's pending history into its checkpoint and free its row."""
        row = self._rows.get(request_id)
        if row is None:
            return
        if state_slot >= 0 and row != self._scratch_row:
            with self.state.on_cache_stream(stream):
                self.state.flush([state_slot], [row])
        self.release(request_id)

    def release(self, request_id: int) -> None:
        row = self._rows.pop(request_id, None)
        if row is not None and row != self._scratch_row:
            self._free_rows.append(row)
        self._last_index_key = None

    def shutdown(self) -> None:
        self._indices = None
        self._host_indices = None
        self._rows.clear()
        self._free_rows = list(range(self.capacity - 1, -1, -1))
        self._last_index_key = None


__all__ = [
    "KDA2Fp4LiveHistory",
    "KDACopySite",
    "KDAReplayRegion",
    "REPLAY_STATE_REGION",
    "ReplayLayout",
]
