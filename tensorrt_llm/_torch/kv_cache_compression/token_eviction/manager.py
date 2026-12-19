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

"""Run a token selection policy at any safe KV cache lifecycle hook."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from ...distributed import allgather
from ...distributed.communicator import Distributed
from ...pyexecutor.llm_request import LlmRequestState
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from ..buffers import use_buffers
from .compaction import TokenCompaction, compact

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ...pyexecutor.llm_request import LlmRequest


class EvictionRequest(NamedTuple):
    """Cache state after the previous step committed and before any token moves."""

    request: LlmRequest
    target_cache: _KVCache
    draft_cache: _KVCache | None
    source_length: int
    target_tail_length: int


class TokenEvictionManager(KVCacheCompressionManager):
    """A policy chooses when to evict and which positions to keep. The runtime moves KV."""

    compaction: TokenCompaction
    _shared_score_mapping: Mapping | None = None

    def evict(self, requests: Iterable[LlmRequest], *, reserved_ids: Collection[int] = ()) -> None:
        """Call after KV writes. Protect any next-step reservations in reserved_ids."""
        candidates = self._collect_candidates(requests, reserved_ids)
        if not candidates:
            return

        compaction = self.compaction
        for batch, buffer in self._batches(candidates):
            with use_buffers(compaction.last_use, consumer=self.kv_cache_manager._stream) as stream:
                compaction.prepare_inputs(batch, stream)
                self.select_tokens(batch, buffer)
                positions = None
                if compaction.position_mapping is not None:
                    # Rank zero owns the decision. The pack kernel reads the first rank's rows.
                    positions = allgather(
                        compaction.kept_positions[: len(batch)], compaction.position_mapping, dim=0
                    )
                compact(compaction.params, len(batch), positions=positions)
            self._update_cache_lengths(batch)

    def should_evict(self, request: LlmRequest, num_decode_tokens: int) -> bool:
        return num_decode_tokens > self.compaction.keep_count

    def select_tokens(self, batch: Sequence[EvictionRequest], buffer: torch.Tensor | None) -> None:
        """Write increasing absolute positions to compaction.kept_positions for each request."""
        raise NotImplementedError

    def _batches(
        self, requests: list[EvictionRequest]
    ) -> Iterator[tuple[list[EvictionRequest], torch.Tensor | None]]:
        """Policies without extra storage can select the whole batch at once."""
        yield requests, None

    def _collect_candidates(
        self, requests: Iterable[LlmRequest], reserved_ids: Collection[int]
    ) -> list[EvictionRequest]:
        manager, draft = self.kv_cache_manager, self.draft_kv_cache_manager
        mapping = self._shared_score_mapping or self.compaction.position_mapping
        group = Distributed.get(mapping) if mapping is not None else None
        candidates = []
        try:
            for request in requests:
                if request.is_dummy:
                    continue
                # Context workers can already be sending these pages. Decode must finish import first.
                if getattr(request, "is_context_only_request", False):
                    continue
                if getattr(request, "is_generation_only_request", False) and request.state not in (
                    LlmRequestState.GENERATION_IN_PROGRESS,
                    LlmRequestState.GENERATION_TO_COMPLETE,
                ):
                    continue
                rid = request.py_request_id
                target_cache = manager.kv_cache_map.get(rid)
                if target_cache is None or not target_cache.is_active:
                    continue
                # A suspended pair can resume. A missing draft cache is a wiring error.
                draft_cache = draft.kv_cache_map[rid] if draft is not None else None
                if draft_cache is not None and not draft_cache.is_active:
                    continue
                reserved = (
                    manager._generation_kv_capacity_headroom
                    if rid in reserved_ids
                    else manager.num_extra_kv_tokens
                )
                length = int(target_cache.capacity) - reserved
                if length < target_cache.history_length:
                    raise RuntimeError(
                        f"Request {rid} KV length {length} is below finalized history {target_cache.history_length}"
                    )
                if self.should_evict(request, length - int(request.py_prompt_len)):
                    candidates.append(
                        EvictionRequest(request, target_cache, draft_cache, length, reserved)
                    )
        except (KeyError, RuntimeError, ValueError):
            # Peers still need a matching count collective when local validation fails.
            if group is not None:
                group.tp_allgather_int64([-1], prefer_cpu=True)
            raise
        if group is not None:
            self._check_shared_requests(group, candidates)
        return candidates

    def _check_shared_requests(self, group: Distributed, candidates: list[EvictionRequest]) -> None:
        """Agree on the request order before any rank enters a score collective."""
        count = len(candidates)
        if (group.tp_allgather_int64([count], prefer_cpu=True) != count).any():
            raise RuntimeError("TP ranks disagree on eviction request count")
        if not count:
            return
        # Keep all 64 bits of unsigned request IDs on the signed transport.
        rows = [
            (
                r.py_request_id,
                r.py_prompt_len,
                r.py_num_compressed_tokens,
                n,
                tail,
                self.compaction.keep_count,
            )
            for r, _, _, n, tail in candidates
        ]
        plan = np.asarray(rows, dtype=np.uint64).view(np.int64).ravel()
        if (group.tp_allgather_int64(plan, prefer_cpu=True) != plan).any():
            raise RuntimeError("TP ranks disagree on eviction requests or lengths")

    def _update_cache_lengths(self, batch: Sequence[EvictionRequest]) -> None:
        """Account for every successful move before a resize can fail."""
        keep = self.compaction.keep_count
        for item in batch:
            request = item.request
            request.py_num_compressed_tokens += (
                item.source_length - int(request.py_prompt_len) - keep
            )

        for item in batch:
            size = int(item.request.py_prompt_len) + keep + item.target_tail_length
            if not item.target_cache.resize(size, None):
                raise RuntimeError(
                    f"Failed to resize compacted target KV cache for request {item.request.py_request_id} "
                    f"to {size} tokens"
                )
        if self.draft_kv_cache_manager is not None:
            draft_tail = self.compaction.draft_tail
            for item in batch:
                size = int(item.request.py_prompt_len) + keep + draft_tail
                if not item.draft_cache.resize(size, None):
                    raise RuntimeError(
                        f"Failed to resize compacted draft KV cache for request {item.request.py_request_id} "
                        f"to {size} tokens"
                    )

    def shutdown(self) -> None:
        # CUDA copies use raw host pointers. Drain them before releasing their owners.
        if hasattr(self, "compaction"):
            self.compaction.last_use.synchronize()
        super().shutdown()
