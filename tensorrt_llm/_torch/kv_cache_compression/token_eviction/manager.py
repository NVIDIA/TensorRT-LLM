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

"""Coordinate eviction across requests and participating tensor-parallel ranks."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

import numpy as np

from ...distributed.communicator import Distributed
from ...pyexecutor.llm_request import LlmRequestState
from ...pyexecutor.resource_manager import CompressionStage, KVCacheCompressionManager

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ...pyexecutor.llm_request import LlmRequest
    from ...speculative.interface import SpeculativeDecodingMode
    from .compaction.dense_kv import KVWriterLayouts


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
        self, mapping: Mapping, *, is_disagg: bool, has_independent_draft_kv_cache: bool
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
    """Coordinate requests and rank participation for token eviction."""

    capabilities = EvictionCapabilities()
    _kv_writer_layouts: KVWriterLayouts | None = None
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
        )
        if (
            self._missing_context_ids is not None
            and not self.cross_rank_stages
            and mapping.tp_size > 1
            and mapping.tp_group_shares_requests
        ):
            # Even a local scorer must agree on which observations are complete.
            self.cross_rank_stages = ("input",)
        if self.cross_rank_stages:
            unknown = set(self.cross_rank_stages).difference(get_args(CompressionStage))
            if unknown:
                raise ValueError(f"Unknown token eviction stages: {sorted(unknown)}")
            if mapping.tp_size <= 1 or not mapping.tp_group_shares_requests:
                raise ValueError("Cross-rank stages require multiple TP ranks with shared requests")
        for role, cache in (("target", kv_cache_manager), ("draft", draft_kv_cache_manager)):
            if cache is None:
                continue
            layout = kv_layout_kind(cache)
            if layout not in self.capabilities.kv_layouts:
                raise NotImplementedError(f"Unsupported {role} KV layout: {layout}")
            if layout == "dense_kv":
                # The request page snapshot gathers only beam zero.
                if cache.max_beam_width > 1:
                    raise ValueError(f"Dense {role} KV compaction requires max_beam_width=1")
                if self._kv_writer_layouts is not None:
                    self._kv_writer_layouts.validate(cache, role)
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._unreclaimed_slots = {} if kv_cache_manager.max_total_draft_tokens else None

    def on_request_finish(self, request: LlmRequest, **kwargs) -> None:
        if self._unreclaimed_slots:
            self._unreclaimed_slots.pop(request.py_request_id, None)

    def stage_group(self, stage: CompressionStage) -> Distributed | None:
        """Only ranks serving the same requests can share token data."""
        if stage not in self.cross_rank_stages:
            return None
        mapping = self.kv_cache_manager.mapping
        if not mapping.tp_group_shares_requests:
            raise ValueError(f"Cross-rank {stage} requires shared requests")
        return Distributed.get(mapping) if mapping.tp_size > 1 else None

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
        """Resolve live requests and align peer scoring, including empty ranks."""
        manager, draft = self.kv_cache_manager, self.draft_kv_cache_manager
        unreclaimed = self._unreclaimed_slots
        missing = self._missing_context_ids
        group = self.stage_group("scoring")
        if group is None and missing is not None:
            group = self.stage_group("input")
        candidates = []
        try:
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
                if group is None and missing and rid in missing:
                    continue
                # A skipped forward keeps its pages for retry, even with zero draft tokens.
                if rid in manager._retained_generation_allocations or (
                    draft is not None and rid in draft._retained_generation_allocations
                ):
                    continue
                target_cache = manager.kv_cache_map.get(rid)
                if target_cache is None:
                    continue
                draft_cache = draft.kv_cache_map[rid] if draft is not None else None
                if not target_cache.is_active or (
                    draft_cache is not None and not draft_cache.is_active
                ):
                    if unreclaimed is not None and rid not in reserved_ids:
                        # No next forward owns these slots. Measure the total on each suspension
                        # so a second skipped rewind cannot count the first one twice.
                        confirmed = (
                            request.max_beam_num_tokens - 1 - request.py_num_compressed_tokens
                        )
                        target_extra = (
                            target_cache.capacity - confirmed - manager.num_extra_kv_tokens
                        )
                        draft_extra = (
                            draft_cache.capacity - confirmed - draft.num_extra_kv_tokens
                            if draft_cache is not None
                            else 0
                        )
                        if target_extra < 0 or draft_extra < 0:
                            raise RuntimeError(f"Suspended KV cache too short for request {rid}")
                        unreclaimed[rid] = (target_extra, draft_extra)
                    continue
                reserved = manager.num_extra_kv_tokens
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
                    EvictionRequest(
                        request, target_cache, draft_cache, length, reserved, draft_tail
                    )
                )
            if group is None:
                return candidates
            # Finish local packing before advertising a count. Preserve unsigned request IDs.
            rows = [
                (r.py_request_id, r.py_prompt_len, r.py_num_compressed_tokens, length)
                for r, _, _, length, _, _ in candidates
            ]
            if missing is not None:
                rows = [(*row, row[0] in missing) for row in rows]
            plan = np.asarray(rows, dtype=np.uint64).view(np.int64) if rows else None
        except Exception:
            if group is not None:
                group.tp_allgather_int64([-1], prefer_cpu=True)
            raise

        count = len(candidates)
        if (group.tp_allgather_int64([count], prefer_cpu=True) != count).any():
            raise RuntimeError("TP ranks disagree on eviction request count")
        if plan is None:
            return candidates
        peers = group.tp_allgather_int64(plan.ravel(), prefer_cpu=True).reshape(-1, *plan.shape)
        identity = slice(None, -1 if missing is not None else None)
        if (peers[:, :, identity] != plan[:, identity]).any():
            raise RuntimeError("TP ranks disagree on eviction requests or lengths")
        if missing is not None:
            # Every rank skips the same rows. One missing chunk invalidates the whole input.
            missing.update(
                item.request.py_request_id
                for item, absent in zip(candidates, peers[:, :, -1].any(axis=0), strict=True)
                if absent
            )
            return [item for item in candidates if item.request.py_request_id not in missing]
        return candidates
