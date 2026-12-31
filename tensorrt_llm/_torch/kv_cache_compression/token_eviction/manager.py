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

"""Validate cache layouts and collect confirmed tokens for an eviction policy."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

from ...pyexecutor.llm_request import LlmRequestState
from ...pyexecutor.resource_manager import KVCacheCompressionManager

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ...pyexecutor.llm_request import LlmRequest
    from ...speculative.interface import SpeculativeDecodingMode


class EvictionRequest(NamedTuple):
    """Cache state after the previous step committed and before any token moves."""

    request: LlmRequest
    target_cache: _KVCache
    draft_cache: _KVCache | None
    source_length: int
    target_tail_length: int
    draft_tail_length: int = 0

    @property
    def logical_length(self) -> int:
        return self.source_length + int(self.request.py_num_compressed_tokens)


EvictionStage = Literal["input", "scoring"]
Parallelism = Literal["tp", "attention_dp", "pp", "cp"]
KVLayoutKind = Literal["dense_kv", "mla", "sparse_mla"]


@dataclass(frozen=True)
class EvictionCapabilities:
    """Declare supported deployments before the policy or its caches exist."""

    kv_layouts: tuple[KVLayoutKind, ...] = ()
    parallelism: tuple[Parallelism, ...] = ()
    supports_disaggregated_serving: bool = False
    supports_independent_draft_kv_cache: bool = False

    def __post_init__(self) -> None:
        unknown = set(self.parallelism).difference(get_args(Parallelism))
        unknown.update(set(self.kv_layouts).difference(get_args(KVLayoutKind)))
        if unknown:
            raise ValueError(f"Unknown token eviction declarations: {sorted(unknown)}")

    def validate(
        self,
        mapping: Mapping,
        *,
        is_disagg: bool,
        has_independent_draft_kv_cache: bool,
        cross_rank_stages: tuple[EvictionStage, ...] = (),
    ) -> None:
        """Check the deployment selected by the executor before allocating caches."""
        active = {
            "tp": mapping.tp_size > 1 and mapping.tp_group_shares_requests,
            "attention_dp": mapping.enable_attention_dp,
            "pp": mapping.pp_size > 1,
            "cp": mapping.cp_size > 1 or mapping.helix_repurposed_cp_size > 1,
        }
        for mode, enabled in active.items():
            if enabled and mode not in self.parallelism:
                raise ValueError(f"Token eviction does not support {mode}")
        if cross_rank_stages:
            unknown = set(cross_rank_stages).difference(get_args(EvictionStage))
            if unknown:
                raise ValueError(f"Unknown token eviction stages: {sorted(unknown)}")
            if not (active["tp"] or active["pp"] or active["cp"]):
                raise ValueError("Cross-rank eviction requires ranks that share requests")
        if is_disagg and not self.supports_disaggregated_serving:
            raise ValueError("Token eviction does not support disaggregated serving")
        if has_independent_draft_kv_cache and not self.supports_independent_draft_kv_cache:
            raise ValueError("Token eviction does not support an independent draft KV cache")


def kv_layout_kind(manager: KVCacheManagerV2) -> KVLayoutKind:
    """Identify the primary cache format. The copy implementation checks each local layer."""
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import Role

    if manager.kv_factor == 2:
        return "dense_kv"
    if manager.kv_factor != 1:
        raise ValueError(f"Unknown KV cache factor {manager.kv_factor}")
    indexed = any(
        manager.has_buffer(manager.layer_offsets[i], Role.INDEX_KEY) for i in manager.pp_layers
    )
    return "sparse_mla" if indexed else "mla"


class TokenEvictionManager(KVCacheCompressionManager):
    """Collect confirmed KV ranges and commit the positions that the policy retains."""

    capabilities = EvictionCapabilities()
    cross_rank_stages: tuple[EvictionStage, ...] = ()
    supported_speculative_modes: tuple[SpeculativeDecodingMode, ...] = ()
    # Target and draft slots that KVCM could not reclaim while a request was suspended.
    _unreclaimed_slots: dict[int, tuple[int, int]] | None = None

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManagerV2 | None = None,
    ) -> None:
        """Check the actual caches before changing their history ownership."""
        mapping = kv_cache_manager.mapping
        self.capabilities.validate(
            mapping,
            is_disagg=kv_cache_manager.is_disagg,
            has_independent_draft_kv_cache=draft_kv_cache_manager is not None,
            cross_rank_stages=self.cross_rank_stages,
        )
        for role, cache in (("target", kv_cache_manager), ("draft", draft_kv_cache_manager)):
            if cache is None:
                continue
            layout = kv_layout_kind(cache)
            if layout not in self.capabilities.kv_layouts:
                raise NotImplementedError(f"Unsupported {role} KV layout: {layout}")
            # The request page snapshot gathers only beam zero.
            if layout == "dense_kv" and cache.max_beam_width > 1:
                raise ValueError(f"Dense {role} KV compaction requires max_beam_width=1")
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._unreclaimed_slots = {} if kv_cache_manager.max_total_draft_tokens else None

    def unbind_kv_cache_managers(self) -> None:
        self._unreclaimed_slots = None
        super().unbind_kv_cache_managers()

    def on_request_init(self, request: LlmRequest, **kwargs) -> None:
        self._clear_eviction_state(request.py_request_id)

    def on_request_finish(self, request: LlmRequest, **kwargs) -> None:
        self._clear_eviction_state(request.py_request_id)

    def _clear_eviction_state(self, rid: int) -> None:
        if self._unreclaimed_slots:
            self._unreclaimed_slots.pop(rid, None)

    @abstractmethod
    def should_evict(self, request: LlmRequest, source_length: int) -> bool:
        """Decide using the confirmed cache length, excluding in-flight reservations."""
        raise NotImplementedError

    def collect_eviction_requests(
        self,
        requests: Iterable[LlmRequest],
        *,
        reserved_ids: Collection[int] = (),
    ) -> list[EvictionRequest]:
        """Resolve eligible requests and exclude reservations that do not contain written KV."""
        manager, draft = self.kv_cache_manager, self.draft_kv_cache_manager
        unreclaimed = self._unreclaimed_slots
        retained = manager._retained_generation_allocations
        draft_retained = draft._retained_generation_allocations if draft is not None else ()
        candidates = []
        for request in requests:
            # Decode must own the pages before eviction.
            if request.is_dummy or getattr(request, "is_context_only_request", False):
                continue
            if getattr(request, "is_generation_only_request", False) and request.state not in (
                LlmRequestState.GENERATION_IN_PROGRESS,
                LlmRequestState.GENERATION_TO_COMPLETE,
            ):
                continue
            rid = request.py_request_id
            # A veto leaves an unwritten slot even with zero draft tokens.
            if rid in retained or rid in draft_retained:
                continue
            target_cache = manager.kv_cache_map.get(rid)
            if target_cache is None:
                continue
            draft_cache = draft.kv_cache_map[rid] if draft is not None else None
            reserved = manager.num_extra_kv_tokens
            if not target_cache.is_active or (
                draft_cache is not None and not draft_cache.is_active
            ):
                if unreclaimed is not None and rid not in reserved_ids:
                    # No next forward owns these slots. Measure the total on each suspension
                    # so a second skipped rewind cannot count the first one twice.
                    confirmed = request.max_beam_num_tokens - 1 - request.py_num_compressed_tokens
                    target_extra = target_cache.capacity - confirmed - reserved
                    draft_extra = (
                        draft_cache.capacity - confirmed - draft.num_extra_kv_tokens
                        if draft_cache is not None
                        else 0
                    )
                    if target_extra < 0 or draft_extra < 0:
                        raise RuntimeError(f"Suspended KV cache too short for request {rid}")
                    unreclaimed[rid] = (target_extra, draft_extra)
                continue
            if rid in reserved_ids:
                # KVCM has retired the completed step. The next allocation can be narrower
                # than the configured maximum, even when speculation is enabled.
                pending = manager._inflight_draft_lens.get(rid)
                reserved = (
                    reserved + 1 + pending[0]
                    if pending
                    else manager._generation_kv_capacity_headroom
                )
            target_extra, draft_extra = unreclaimed.get(rid, (0, 0)) if unreclaimed else (0, 0)
            length = int(target_cache.capacity) - reserved - target_extra
            if length < target_cache.history_length:
                raise RuntimeError(
                    f"Request {rid} KV length {length} is below finalized history {target_cache.history_length}"
                )
            if not self.should_evict(request, length):
                continue
            draft_tail = 0
            if draft_cache is not None:
                # Both caches retain the same confirmed positions, but reserve independently.
                draft_tail = int(draft_cache.capacity) - draft_extra - length
                if not 0 <= draft_tail <= draft._generation_kv_capacity_headroom:
                    raise RuntimeError(
                        f"Invalid draft KV reservation {draft_tail} for request {rid}"
                    )
            candidates.append(
                EvictionRequest(request, target_cache, draft_cache, length, reserved, draft_tail)
            )
        return candidates

    def commit_eviction(
        self,
        batch: Sequence[EvictionRequest],
        destinations: Sequence[range],
    ) -> None:
        """Account for every successful move before a resize can fail."""
        if len(destinations) != len(batch):
            raise ValueError("Each compacted request needs one retained length")
        targets, target_sizes = [], []
        drafts, draft_sizes = [], []
        for item, destination in zip(batch, destinations, strict=True):
            kept = destination.stop
            request = item.request
            request.py_num_compressed_tokens += item.source_length - kept
            self._clear_eviction_state(request.py_request_id)
            targets.append(item.target_cache)
            target_sizes.append(kept + item.target_tail_length)
            if item.draft_cache is not None:
                drafts.append(item.draft_cache)
                draft_sizes.append(kept + item.draft_tail_length)

        # One native call per manager. Never replay a partially failed resize.
        for name, caches, sizes in (
            ("target", targets, target_sizes),
            ("draft", drafts, draft_sizes),
        ):
            if not caches:
                continue
            if len(caches) == 1:
                if caches[0].resize(sizes[0], None):
                    continue
                row = 0
            else:
                resize_many = getattr(getattr(caches[0], "manager", None), "resize_many", None)
                results = (
                    resize_many(caches, sizes, [None] * len(caches))
                    if resize_many is not None
                    else [cache.resize(size, None) for cache, size in zip(caches, sizes)]
                )
                if all(results):
                    continue
                row = results.index(False)
            rid = batch[row].request.py_request_id
            raise RuntimeError(
                f"Failed to resize {name} KV for request {rid} to {sizes[row]} tokens"
            )
