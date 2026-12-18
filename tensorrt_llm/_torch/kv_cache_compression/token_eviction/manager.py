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
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import triton

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _check_page_table_is_gpu_addressable,
)
from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger

from ...distributed import allgather
from ...distributed.communicator import Distributed
from ...memory_buffer_utils import get_memory_buffers
from ...modules.top_k import TopK, TopKImplementation
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from .compaction import build_compaction_params, compact
from .selection import fold_union_ranks, settle_ties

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


def _allocate_block_offset_snapshot(
    manager: KVCacheManagerV2, capacity: int, device: torch.device, tail: int
):
    """The native copy uses four-block alignment up to the manager's limit."""
    blocks = triton.cdiv(int(manager.max_seq_len) + tail, int(manager.tokens_per_block))
    width = min(triton.cdiv(blocks, 4) * 4, int(manager.max_blocks_per_seq))
    shape = (int(manager.num_pools), capacity, 2, width)
    host = torch.empty(shape, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
    if not manager.uses_device_page_table:
        _check_page_table_is_gpu_addressable(host_rows=host)
    return host, torch.empty(shape, dtype=torch.int32, device=device)


class TokenEvictionManager(KVCacheCompressionManager):
    """Compact confirmed decode tokens. Preserve the prompt and in-flight tail."""

    budget: int
    _selection_width_capacity: int
    _score_scratch: torch.Tensor | None = None
    _host_indices: np.ndarray | None = None
    _compaction_done_event: torch.cuda.Event | None = None
    _union_tp_mapping: Mapping | None = None

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManagerV2 | None = None,
    ) -> None:
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        target, draft = kv_cache_manager, draft_kv_cache_manager
        self._num_extra_kv_tokens = int(target.num_extra_kv_tokens)
        self._overlap_tail_length = 1 + int(target._kv_reserve_draft_tokens)
        self._protected_tail_capacity = self._num_extra_kv_tokens + self._overlap_tail_length
        self._draft_protected_tail_capacity = (
            1 + int(draft.num_extra_kv_tokens) + int(draft._kv_reserve_draft_tokens)
            if draft is not None
            else 0
        )
        tail = max(self._protected_tail_capacity, self._draft_protected_tail_capacity)
        if int(target.max_batch_size) * (self.budget + tail) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        self._global_layers = list(map(int, target.pp_layers))
        self._initialize_eviction_state()

    def _resolve_attention_layers(self) -> tuple[list[int], list[int], int | None]:
        return list(range(len(self._global_layers))), [], None

    def _initialize_eviction_state(self) -> None:
        self._target_layout = layout = self._create_kv_layout()
        self._swa_window = layout["swa_window"]
        pool = layout["layer_pools"][layout["dense_layers"][0]]
        self._request_capacity = int(self.kv_cache_manager.max_batch_size)
        self._device = pool.device
        self._bind_selector(pool)

    def _bind_selector(self, anchor_pool: torch.Tensor) -> None:
        self._allocate_round_metadata(host_indices=True)
        self._bind_compaction()

    def _allocate_round_metadata(self, *, host_indices: bool = False) -> None:
        """Stage three lengths and three cumulative move offsets in one upload."""
        n, device = self._request_capacity, self._device
        extra = self.budget + int(self._swa_window is not None) if host_indices else 0
        shape = (6 + extra, n + 1)
        host = dict(dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        self._request_metadata_host = torch.empty(shape, **host)
        self._request_metadata_host_np = self._request_metadata_host.numpy()
        self._identity_copy_indices_host = torch.arange(n, **host)
        self._request_metadata_device = rows = torch.zeros(shape, dtype=torch.int32, device=device)
        self._logical_source_lengths_device = rows[0, :n]
        self._source_lengths_device = rows[1, :n]
        self._prompt_lengths_device = rows[2, :n]
        if host_indices:
            # Each offset row has an extra column. Exclude the spare decision row.
            indices = slice(6, 6 + self.budget)
            self._host_indices = self._request_metadata_host_np[indices].reshape(n + 1, -1)[:n]
            self._kept_ordinal_rows = rows[indices].view(n + 1, -1)[:n]
        self._swa_destination_bases = None
        self._swa_rebase_delta = 0
        if self._swa_window is not None:
            self._swa_destination_bases = rows[-1, :n] if host_indices else rows.new_empty((n,))
            self._swa_rebase_delta = self.budget - self._swa_window
        self._staging_reuse_event = torch.cuda.current_stream(device).record_event()
        self._compaction_done_event = torch.cuda.Event()

    def shutdown(self) -> None:
        # The allocator cannot see CUDA copies that use raw host addresses.
        if self._compaction_done_event is not None:
            self._compaction_done_event.synchronize()
        super().shutdown()

    def _bind_compaction(self) -> None:
        """Both caches use the same decisions. Only the target has sliding layers."""
        params = []
        moves = self._request_metadata_device

        def bind(manager, layout, tail, *, draft=False):
            host, device = _allocate_block_offset_snapshot(
                manager, self._request_capacity, self._device, tail
            )
            params.append(
                build_compaction_params(
                    layout,
                    block_offsets=device,
                    kept_ordinals=self._kept_ordinal_rows,
                    source_lengths=self._source_lengths_device,
                    dense_destination_bases=self._prompt_lengths_device,
                    dense_move_offsets=moves[5 if draft else 3],
                    protected_tail_capacity=tail,
                    swa_move_offsets=None if draft else moves[4],
                    swa_destination_bases=None if draft else self._swa_destination_bases,
                )
            )
            return host, device

        self._block_offsets_host, self._block_offsets_device = bind(
            self.kv_cache_manager, self._target_layout, self._protected_tail_capacity
        )
        self._draft_layout = self._draft_offsets = None
        draft = self.draft_kv_cache_manager
        if draft is not None:
            self._draft_layout = layout = self._create_kv_layout(draft=True)
            self._draft_offsets = bind(
                draft, layout, self._draft_protected_tail_capacity, draft=True
            )
        self._compaction_params = tuple(params)

    def _create_kv_layout(self, *, draft: bool = False) -> dict[str, object]:
        if draft:
            manager = self.draft_kv_cache_manager
            layers = list(map(int, manager.pp_layers))
            dense, sliding, window = list(range(len(layers))), [], None
        else:
            manager, layers = self.kv_cache_manager, self._global_layers
            dense, sliding, window = self._resolve_attention_layers()
        pool = manager.layer_to_pool_mapping_dict
        offsets = manager.layer_offsets
        return dict(
            layer_pools=[manager.get_buffers(i, kv_layout="HND") for i in layers],
            dense_layers=dense,
            swa_layers=sliding,
            swa_window=window,
            layer_pool_ids=tuple(int(pool[offsets[i]]) for i in layers),
        )

    def _eviction_due(self, request: LlmRequest, decode_width: int) -> bool:
        return decode_width > self.budget

    def select_tokens(self, prompt_length: int, source_length: int) -> Sequence[int]:
        """Return increasing absolute positions in [prompt_length, source_length)."""
        raise NotImplementedError

    def _stage_positions(self, prompt: int, source: int, row: int) -> None:
        positions = self.select_tokens(prompt, source)
        if (
            len(positions) != self.budget
            or not all(isinstance(position, (int, np.integer)) for position in positions)
            or positions[0] < prompt
            or positions[-1] >= source
            or any(left >= right for left, right in pairwise(positions))
        ):
            raise ValueError("Kept ordinals must increase within the confirmed decode interval")
        self._host_indices[row] = positions
        if self._swa_window is not None:
            self._request_metadata_host_np[-1, row] = prompt + self._swa_rebase_delta

    def evict(self, requests: Iterable[LlmRequest], *, reserved_ids: Collection[int] = ()) -> None:
        """Call after writers have finished. Include next-step reservations in reserved_ids.

        Ranks sharing scores must call together, including ranks with no candidates.
        """
        mapping = self._union_tp_mapping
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
            tail = self._num_extra_kv_tokens
            if rid in reserved_ids:
                tail += self._overlap_tail_length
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
        if request_count <= 1 or self._union_tp_mapping is not None or self._score_scratch is None:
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
        if self._host_indices is not None or len(requests) == 1:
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
                self._stage_block_offset_snapshot(
                    target, ids, self._block_offsets_host, self._block_offsets_device
                )
                if draft is not None:
                    self._stage_block_offset_snapshot(draft, ids, *self._draft_offsets)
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
            if self._host_indices is None:
                self._score_requests(count, score_workspace)
                if self._union_tp_mapping is not None:
                    scores = self._selection_scores_rows
                    gathered = allgather(scores[:count], self._union_tp_mapping, dim=0)
                    fold_union_ranks(gathered, scores, request_count=count)
                self._select_kept_ordinals(count)
            compact(self._compaction_params, count)
        finally:
            self._compaction_done_event.record(stream)
            if target._stream != stream:
                target._stream.wait_event(self._compaction_done_event)

    def _stage_request_metadata(self, requests: Sequence[_EvictionRequest]) -> list[int]:
        """Write lengths and cumulative move offsets into the reusable pinned rows."""
        host = self._request_metadata_host_np
        logical, sources, prompts, dense, swa, draft = host[:6]
        ids = []
        tails = 0
        host[3:6, 0] = 0
        for row, (req, _, _, source, tail) in enumerate(requests):
            ids.append(req.py_request_id)
            logical[row] = source + int(req.py_num_compressed_tokens)
            sources[row], prompts[row] = source, req.py_prompt_len
            if self._host_indices is not None:
                self._stage_positions(int(req.py_prompt_len), source, row)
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
        host[3:6, n + 1 :] = host[3:6, n : n + 1]  # Repeated offsets give padded requests no moves.
        return ids

    def _stage_block_offset_snapshot(
        self, manager: KVCacheManagerV2, request_ids: list[int], host, dst
    ) -> None:
        stream = torch.cuda.current_stream(dst.device)
        if manager.uses_device_page_table:
            manager.materialize_block_offsets_snapshot(
                dst, request_ids, host_staging=host, stream=stream
            )
            return
        manager.index_mapper.gather_k_block_offsets(
            manager.host_kv_cache_block_offsets, host, request_ids, host.shape[-1]
        )
        indices = self._identity_copy_indices_host[: len(request_ids)]
        copy_batch_block_offsets_to_device(
            host, dst, indices, manager.index_scales, manager.kv_offset, stream.cuda_stream
        )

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

    def _bind_top_k(self, rows_per_request: int, tp_size: int) -> None:
        width = self._selection_width_capacity
        if max(rows_per_request, tp_size) * self._request_capacity * width >= 2**31:
            raise ValueError("Selection rectangle overflows 32-bit indexing")
        self._selection_rows_per_request = rows_per_request
        self._selection_top_k = TopK(
            self.budget, decode_implementation=TopKImplementation.CUTE_DSL_RADIX
        )
        rows = self._request_capacity * rows_per_request
        self._selection_scores_rows = torch.empty(
            (rows, width), dtype=torch.float32, device=self._device
        )
        self._selection_row_lengths = torch.full(
            (rows,), width, dtype=torch.int32, device=self._device
        )
        self._provisional_rows = torch.zeros(
            (rows, self.budget), dtype=torch.int32, device=self._device
        )
        self._kept_ordinal_rows = torch.empty_like(self._provisional_rows)

    def _score_requests(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        """Write local scores, row lengths and any SWA destination bases."""
        raise NotImplementedError

    def _select_kept_ordinals(self, request_count: int) -> None:
        """Select top-k and settle ties by lowest token index."""
        n = request_count * self._selection_rows_per_request
        scores, lengths = self._selection_scores_rows[:n], self._selection_row_lengths[:n]
        indices = self._provisional_rows[:n]
        if request_count == 1:
            # REREAD uses the warmed resident path without spill storage.
            from ...custom_ops.cute_dsl_custom_ops import CuteDSLTopKDecodeSingleCTARunner

            CuteDSLTopKDecodeSingleCTARunner.forward(
                scores, lengths, self.budget, 1, output_indices=indices, overflow_policy="REREAD"
            )
        else:
            self._selection_top_k(
                scores, indices, is_prefill=False, sequence_lengths=lengths, scan_lengths=lengths
            )
        settle_ties(
            scores,
            lengths,
            self._prompt_lengths_device,
            indices,
            self._kept_ordinal_rows,
            request_count=request_count,
        )
