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
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger

from ...distributed.communicator import Distributed
from ...memory_buffer_utils import get_memory_buffers
from ...pyexecutor.kv_cache.kv_cache_manager_v2 import _check_page_table_is_gpu_addressable
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from .compaction import build_compaction_params, build_kv_layout, compact

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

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

    def _allocate_compaction(self, layout, kept_ordinals: torch.Tensor) -> None:
        """Allocate lengths, move offsets and a stable page table for each cache once."""
        self._device = device = kept_ordinals.device
        n = self.kv_cache_manager.max_batch_size
        self._swa_window = window = layout["swa_window"]
        pinned = dict(dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        self._request_metadata_host = torch.empty((6, n + 1), **pinned)
        self._request_metadata_host_np = self._request_metadata_host.numpy()
        self._request_metadata_device = rows = torch.zeros_like(
            self._request_metadata_host, device=device
        )
        self._logical_source_lengths_device = rows[0, :n]
        self._source_lengths_device = rows[1, :n]
        self._prompt_lengths_device = rows[2, :n]
        self._swa_destination_bases = rows.new_empty(n) if window is not None else None
        self._swa_rebase_delta = 0 if window is None else self.budget - window
        self._staging_reuse_event = torch.cuda.current_stream(device).record_event()
        self._compaction_done_event = torch.cuda.Event()

        self._snapshots = []
        self._compaction_params = []
        self._copy_indices = torch.arange(n, **pinned)
        for manager in (self.kv_cache_manager, self.draft_kv_cache_manager):
            if manager is None:
                continue
            target = manager is self.kv_cache_manager
            tail = manager._generation_kv_capacity_headroom
            if n * (self.budget + tail) >= 2**31:
                raise ValueError("KV compaction offsets exceed the int32 range")
            host = torch.empty((manager.num_pools, n, 2, manager.max_blocks_per_seq), **pinned)
            if not manager.uses_device_page_table:
                _check_page_table_is_gpu_addressable(host_rows=host, copy_idx=self._copy_indices)
            offsets = torch.empty_like(host, device=device)
            self._snapshots.append((manager, host, offsets))
            self._compaction_params.append(
                build_compaction_params(
                    layout if target else build_kv_layout(manager),
                    block_offsets=offsets,
                    kept_ordinals=kept_ordinals,
                    source_lengths=self._source_lengths_device,
                    dense_destination_bases=self._prompt_lengths_device,
                    dense_move_offsets=rows[3] if target else rows[5],
                    protected_tail_capacity=tail,
                    swa_move_offsets=rows[4] if target else None,
                    swa_destination_bases=self._swa_destination_bases if target else None,
                )
            )
        self._block_offsets_device = self._snapshots[0][2]

    def shutdown(self) -> None:
        # The allocator cannot see CUDA copies that use raw host addresses.
        if self._compaction_done_event is not None:
            self._compaction_done_event.synchronize()
        super().shutdown()

    def evict(self, requests: Iterable[LlmRequest], *, reserved_ids: Collection[int] = ()) -> None:
        """Evict confirmed tokens after KV writes. Pass any next-step reservations in reserved_ids."""
        due = self._collect_eviction_requests(requests, reserved_ids)
        if not due:
            return

        workspace = self._batch_workspace(len(due))
        batches = (due,) if len(due) == 1 or workspace is not None else ([item] for item in due)
        stream = torch.cuda.current_stream(self._device)
        for batch in batches:
            count = len(batch)
            try:
                self._stage_metadata(batch, stream)
                self._score_requests(count, workspace)
                self._select_tokens(count)
                compact(self._compaction_params, count)
            finally:
                self._compaction_done_event.record(stream)
                if self.kv_cache_manager._stream != stream:
                    self.kv_cache_manager._stream.wait_event(self._compaction_done_event)
            self._publish_eviction(batch)

    def _eviction_due(self, request: LlmRequest, decode_width: int) -> bool:
        return decode_width > self.budget

    def _score_requests(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        """Score candidates if the policy selects by score."""

    def _select_tokens(self, request_count: int) -> None:
        """Write increasing absolute token positions into the rows used by compaction."""
        raise NotImplementedError

    def _collect_eviction_requests(
        self, requests: Iterable[LlmRequest], reserved_ids: Collection[int]
    ) -> list[_EvictionRequest]:
        # Shared-score ranks must agree even when a rank has no work or an invalid cache.
        mapping = self._shared_score_mapping
        group = Distributed.get(mapping) if mapping is not None else None
        try:
            due = []
            manager = self.kv_cache_manager
            draft = self.draft_kv_cache_manager
            for req in requests:
                if req.is_dummy:
                    continue
                rid = req.py_request_id
                target = manager.kv_cache_map.get(rid)
                if target is None or not target.is_active:
                    continue
                # Suspended caches can resume. A missing paired draft cache is a wiring error.
                paired = draft.kv_cache_map[rid] if draft is not None else None
                if paired is not None and not paired.is_active:
                    continue
                tail = (
                    manager._generation_kv_capacity_headroom
                    if rid in reserved_ids
                    else manager.num_extra_kv_tokens
                )
                length = int(target.capacity) - tail
                if length < target.history_length:
                    raise RuntimeError(
                        f"Request {rid} KV length {length} is below finalized history {target.history_length}"
                    )
                if self._eviction_due(req, length - int(req.py_prompt_len)):
                    due.append(_EvictionRequest(req, target, paired, length, tail))
        except (KeyError, RuntimeError, ValueError):
            if group is not None:
                group.tp_allgather_int64([-1], prefer_cpu=True)
            raise
        if group is not None:
            self._check_shared_requests(group, due)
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

    def _batch_workspace(self, request_count: int) -> torch.Tensor | None:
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

    def _stage_metadata(
        self, requests: Sequence[_EvictionRequest], stream: torch.cuda.Stream
    ) -> None:
        """Snapshot page tables and upload all lengths and move offsets together."""
        self._staging_reuse_event.synchronize()
        draft_manager = self.draft_kv_cache_manager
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
            if draft_manager is not None:
                draft[end] = end * (self.budget + draft_manager._generation_kv_capacity_headroom)
        n = len(ids)
        host[:3, n:] = 0
        host[3:, n + 1 :] = host[3:, n : n + 1]  # Repeated offsets give padded requests no moves.

        try:
            for manager, staging, offsets in self._snapshots:
                if manager.uses_device_page_table:
                    manager.materialize_block_offsets_snapshot(
                        offsets, ids, host_staging=staging, stream=stream
                    )
                else:
                    # The overlap scheduler can mutate the live table before the GPU reads it.
                    manager.index_mapper.gather_k_block_offsets(
                        manager.host_kv_cache_block_offsets, staging, ids, offsets.shape[-1]
                    )
                    copy_batch_block_offsets_to_device(
                        staging,
                        offsets,
                        self._copy_indices[:n],
                        manager.index_scales,
                        manager.kv_offset,
                        stream.cuda_stream,
                    )
            CUASSERT(
                cudart.cudaMemcpyAsync(
                    self._request_metadata_device.data_ptr(),
                    self._request_metadata_host.data_ptr(),
                    self._request_metadata_host.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream.cuda_stream,
                )
            )
        finally:
            self._staging_reuse_event.record(stream)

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
        draft_manager = self.draft_kv_cache_manager
        if draft_manager is None:
            return
        for req, _, draft, _, _ in requests:
            size = (
                int(req.py_prompt_len)
                + self.budget
                + draft_manager._generation_kv_capacity_headroom
            )
            if not draft.resize(size, None):
                raise RuntimeError(
                    f"Failed to resize compacted draft KV cache for request {req.py_request_id} to {size} tokens"
                )
