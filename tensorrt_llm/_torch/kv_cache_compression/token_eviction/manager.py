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

"""Select and compact confirmed KV tokens on request from a compression policy."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.logger import logger

from ...distributed.communicator import Distributed
from ...memory_buffer_utils import get_memory_buffers
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from .compaction import build_compaction_params, build_kv_layout, compact

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ...pyexecutor.llm_request import LlmRequest


class _EvictionRequest(NamedTuple):
    """One due request and the cache state needed by its eviction round."""

    request: LlmRequest
    target_cache: _KVCache
    draft_cache: _KVCache | None
    source_length: int
    target_tail_length: int


class TokenEvictionManager(KVCacheCompressionManager):
    """Compact confirmed decode tokens. Preserve the prompt and in-flight tail."""

    budget: int
    _score_scratch: torch.Tensor | None = None
    _compaction_done_event: torch.cuda.Event | None = None
    _shared_score_mapping: Mapping | None = None

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManagerV2 | None = None,
    ) -> None:
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._request_capacity = int(kv_cache_manager.max_batch_size)
        self._protected_tail_capacity = kv_cache_manager.generation_capacity_headroom
        self._draft_protected_tail_capacity = (
            draft_kv_cache_manager.generation_capacity_headroom
            if draft_kv_cache_manager is not None
            else 0
        )
        tail = max(self._protected_tail_capacity, self._draft_protected_tail_capacity)
        if self._request_capacity * (self.budget + tail) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")

    def _allocate_round_metadata(self, device: torch.device, swa_window: int | None = None) -> None:
        """Stage three lengths and three cumulative move offsets in one upload."""
        self._swa_window = swa_window
        n = self._request_capacity
        shape = (6, n + 1)
        self._request_metadata_host = torch.empty(
            shape, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        self._request_metadata_host_np = self._request_metadata_host.numpy()
        self._request_metadata_device = rows = torch.zeros(shape, dtype=torch.int32, device=device)
        self._logical_source_lengths_device = rows[0, :n]
        self._source_lengths_device = rows[1, :n]
        self._prompt_lengths_device = rows[2, :n]
        self._swa_destination_bases = rows.new_empty((n,)) if swa_window is not None else None
        self._swa_rebase_delta = 0 if swa_window is None else self.budget - swa_window
        self._staging_reuse_event = torch.cuda.current_stream(device).record_event()
        self._compaction_done_event = torch.cuda.Event()

    def shutdown(self) -> None:
        # The allocator cannot see CUDA copies that use raw host addresses.
        if self._compaction_done_event is not None:
            self._compaction_done_event.synchronize()
        super().shutdown()

    def _bind_compaction(self, target_layout, kept_ordinals: torch.Tensor) -> None:
        """Bind both caches to the policy's decision rows. Only the target has sliding layers."""
        self._allocate_round_metadata(kept_ordinals.device, target_layout["swa_window"])
        params = []
        moves = self._request_metadata_device

        def bind(manager, layout, *, draft=False):
            host, device = manager.allocate_block_offsets_snapshot(self._request_capacity)
            params.append(
                build_compaction_params(
                    layout,
                    block_offsets=device,
                    kept_ordinals=kept_ordinals,
                    source_lengths=self._source_lengths_device,
                    dense_destination_bases=self._prompt_lengths_device,
                    dense_move_offsets=moves[5 if draft else 3],
                    protected_tail_capacity=manager.generation_capacity_headroom,
                    swa_move_offsets=None if draft else moves[4],
                    swa_destination_bases=None if draft else self._swa_destination_bases,
                )
            )
            return host, device

        self._block_offsets_host, self._block_offsets_device = bind(
            self.kv_cache_manager, target_layout
        )
        self._draft_offsets = None
        draft = self.draft_kv_cache_manager
        if draft is not None:
            self._draft_offsets = bind(draft, build_kv_layout(draft), draft=True)
        self._compaction_params = tuple(params)

    def _eviction_due(self, request: LlmRequest, decode_width: int) -> bool:
        return decode_width > self.budget

    def evict(self, requests: Iterable[LlmRequest], *, reserved_ids: Collection[int] = ()) -> None:
        """Call after writers have finished. Include next-step reservations in reserved_ids.

        Ranks sharing scores must call together, including ranks with no candidates.
        """
        mapping = self._shared_score_mapping
        group = Distributed.get(mapping) if mapping is not None else None
        try:
            due = self._collect_eviction_requests(requests, reserved_ids)
        except (KeyError, RuntimeError, ValueError):
            if group is not None:
                group.tp_allgather_int64([-1], prefer_cpu=True)
            raise
        if group is not None:
            self._check_shared_requests(group, due)
        if due:
            self._run_eviction(due)

    def _collect_eviction_requests(
        self, requests: Iterable[LlmRequest], reserved_ids: Collection[int]
    ) -> list[_EvictionRequest]:
        due = []
        caches = self.kv_cache_manager.kv_cache_map
        draft = self.draft_kv_cache_manager
        for req in requests:
            if req.is_dummy:
                continue
            rid = req.py_request_id
            target = caches.get(rid)
            if target is None or not target.is_active:
                continue
            # Suspended caches can resume. A missing paired draft cache is a wiring error.
            paired = draft.kv_cache_map[rid] if draft is not None else None
            if paired is not None and not paired.is_active:
                continue
            tail = (
                self._protected_tail_capacity
                if rid in reserved_ids
                else self.kv_cache_manager.num_extra_kv_tokens
            )
            length = int(target.capacity) - tail
            if length < target.history_length:
                raise RuntimeError(
                    f"Request {rid} KV length {length} is below finalized history {target.history_length}"
                )
            if self._eviction_due(req, length - int(req.py_prompt_len)):
                due.append(_EvictionRequest(req, target, paired, length, tail))
        return due

    def _check_shared_requests(self, group: Distributed, due: list[_EvictionRequest]) -> None:
        """Agree on the request order before any rank enters a score collective."""
        count = len(due)
        if (group.tp_allgather_int64([count], prefer_cpu=True) != count).any():
            raise RuntimeError("TP ranks disagree on eviction request count")
        if not count:
            return
        # Keep all 64 bits of unsigned request IDs on the signed transport.
        rows = [
            (r.py_request_id, r.py_prompt_len, r.py_num_compressed_tokens, n, tail, self.budget)
            for r, _, _, n, tail in due
        ]
        plan = np.asarray(rows, dtype=np.uint64).view(np.int64).ravel()
        if (group.tp_allgather_int64(plan, prefer_cpu=True) != plan).any():
            raise RuntimeError("TP ranks disagree on eviction requests or lengths")

    def _try_score_workspace(self, request_count: int) -> torch.Tensor | None:
        # All TP peers must run the same number of score collectives.
        if (
            request_count <= 1
            or self._shared_score_mapping is not None
            or self._score_scratch is None
        ):
            return None
        if request_count > self._request_capacity:
            raise ValueError("Score workspace exceeds batch capacity")
        resident = self._score_scratch
        # Keep the compiled single-request fallback separate. Only the same stream can reuse scratch.
        try:
            with torch.cuda.device_of(resident):
                stream = torch.cuda.current_stream()
                return get_memory_buffers().get_buffer(
                    [resident.numel() * request_count],
                    resident.dtype,
                    buffer_name=f"kvcc_batch_scores_{stream.cuda_stream}",
                    reserve_buffer=False,
                )
        except torch.OutOfMemoryError:
            logger.warning_once(
                f"Use serial eviction for {request_count} requests after allocation failure "
                f"(required bytes: {resident.nbytes * request_count})",
                key="token_eviction_batch_workspace_oom",
            )
            return None

    def _run_eviction(self, requests: list[_EvictionRequest]) -> None:
        if len(requests) == 1:
            self._execute_eviction_round(requests)
        elif (workspace := self._try_score_workspace(len(requests))) is not None:
            self._execute_eviction_round(requests, score_workspace=workspace)
        else:
            # Publish each successful move before starting the next request.
            for item in requests:
                single = [item]
                self._execute_eviction_round(single)
                self._publish_eviction(single)
            return
        self._publish_eviction(requests)

    def _execute_eviction_round(
        self, requests: Sequence[_EvictionRequest], *, score_workspace: torch.Tensor | None = None
    ) -> None:
        """Stage, select and compact on the caller stream. Hand off before resize."""
        target, draft = self.kv_cache_manager, self.draft_kv_cache_manager
        stream = torch.cuda.current_stream(self._block_offsets_device.device)
        try:
            self._staging_reuse_event.synchronize()
            ids = self._stage_request_metadata(requests)
            try:
                target.materialize_block_offsets_snapshot(
                    self._block_offsets_device,
                    ids,
                    host_staging=self._block_offsets_host,
                    stream=stream,
                )
                if draft is not None:
                    draft_host, draft_device = self._draft_offsets
                    draft.materialize_block_offsets_snapshot(
                        draft_device, ids, host_staging=draft_host, stream=stream
                    )
                host = self._request_metadata_host
                CUASSERT(
                    cudart.cudaMemcpyAsync(
                        self._request_metadata_device.data_ptr(),
                        host.data_ptr(),
                        host.nbytes,
                        cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                        stream.cuda_stream,
                    )
                )
            finally:
                self._staging_reuse_event.record(stream)

            count = len(requests)
            self._select_tokens(count, score_workspace)
            compact(self._compaction_params, count)
        finally:
            self._compaction_done_event.record(stream)
            if target._stream != stream:
                target._stream.wait_event(self._compaction_done_event)

    def _stage_request_metadata(self, requests: Sequence[_EvictionRequest]) -> list[int]:
        """Write lengths and cumulative move offsets into the reusable pinned rows."""
        host = self._request_metadata_host_np
        logical, sources, prompts, dense, swa, draft = host
        ids = []
        tails = 0
        host[3:, 0] = 0
        for row, (req, _, _, source, tail) in enumerate(requests):
            ids.append(req.py_request_id)
            logical[row] = source + int(req.py_num_compressed_tokens)
            sources[row], prompts[row] = source, req.py_prompt_len
            # Both target layouts protect the same tail. The draft reserves a fixed tail.
            tails += tail
            end = row + 1
            dense[end] = end * self.budget + tails
            if self._swa_window is not None:
                swa[end] = end * self._swa_window + tails
            if self.has_independent_draft_kv_cache:
                draft[end] = end * (self.budget + self._draft_protected_tail_capacity)
        n = len(ids)
        host[:3, n:] = 0
        host[3:, n + 1 :] = host[3:, n : n + 1]  # Repeated offsets give padded requests no moves.
        return ids

    def _publish_eviction(self, requests: Sequence[_EvictionRequest]) -> None:
        """Publish all moves before a resize or the next round can fail."""
        for req, _, _, source, _ in requests:
            req.py_num_compressed_tokens += source - int(req.py_prompt_len) - self.budget

        for req, target, _, _, tail in requests:
            size = int(req.py_prompt_len) + self.budget + tail
            if not target.resize(size, None):
                raise RuntimeError(
                    f"Failed to resize compacted target KV cache for request {req.py_request_id} to {size} tokens"
                )
        if self.draft_kv_cache_manager is None:
            return
        for req, _, draft, _, _ in requests:
            size = int(req.py_prompt_len) + self.budget + self._draft_protected_tail_capacity
            if not draft.resize(size, None):
                raise RuntimeError(
                    f"Failed to resize compacted draft KV cache for request {req.py_request_id} to {size} tokens"
                )

    def _select_tokens(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        """Write increasing absolute positions to the device rows bound to compaction."""
        raise NotImplementedError
