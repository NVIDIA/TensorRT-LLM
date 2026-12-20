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

"""Common token compaction for the target and its optional draft cache.

The policy writes sorted cache positions. Compaction preserves the prompt and protected tail,
orders all copies before resizing, and keeps logical token positions unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum, auto
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
    copy_batch_block_offsets_to_device,
)

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable
from .dense_kv import build_dense_kv_copy
from .mla import build_mla_layout

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


class KVLayout(NamedTuple):
    """Local cache pools and layer indices shared by scoring and compaction."""

    layer_pools: tuple[torch.Tensor, ...]
    layer_pool_ids: tuple[int, ...]
    dense_layers: tuple[int, ...]
    swa_layers: tuple[int, ...] = ()
    swa_window: int | None = None


def build_kv_layout(manager: KVCacheManagerV2, *, model_config: dict | None = None) -> KVLayout:
    """Map the global model configuration to local cache pools and attention layers."""
    layers = tuple(map(int, manager.pp_layers))
    # TODO: Map global positions to local rows before moving context-sharded caches.
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Token compaction requires a complete, unsharded token sequence")
    # TODO: Include host-resident tokens and both precision tiers in a single move.
    if manager._sparse_kv_offload is not None:
        raise ValueError("Token compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Token compaction requires a single active cache representation")
    if manager.kv_factor == 1:
        return build_mla_layout(manager)
    if any(manager.has_buffer(manager.layer_offsets[i], Role.INDEX_KEY) for i in layers):
        raise ValueError("Dense KV compaction cannot leave a separate index behind")

    pools = tuple(manager.get_buffers(i, kv_layout="HND") for i in layers)
    if (
        manager.kv_factor != 2
        or not pools
        or any(pool is None or pool.ndim != 5 or pool.shape[1] != 2 for pool in pools)
    ):
        raise ValueError("Dense KV compaction requires paired K/V pages in HND layout")
    pool_ids = tuple(
        int(manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]]) for i in layers
    )

    config = model_config or {}
    layer_types = config.get("layer_types")
    if not layer_types:
        enabled = config.get("use_sliding_window")
        hints = (
            "sliding_window",
            "sliding_window_size",
            "sliding_window_pattern",
            "max_window_layers",
        )
        if enabled is True or (not isinstance(enabled, bool) and any(config.get(k) for k in hints)):
            raise ValueError("Cannot identify sliding attention layers without layer_types")
        return KVLayout(pools, pool_ids, tuple(range(len(layers))))

    if max(layers) >= len(layer_types):
        raise ValueError(f"Missing layer_types for global layer {max(layers)} on this PP rank")
    dense, sliding = [], []
    for local, layer in enumerate(layers):
        if "sliding" in str(layer_types[layer]).lower():
            sliding.append(local)
        else:
            dense.append(local)
    if not dense:
        raise ValueError("Token compaction needs at least one full-attention layer")
    window = config.get("sliding_window") if sliding else None
    if sliding and (not isinstance(window, int) or window <= 0):
        raise ValueError("Sliding attention requires a positive integer sliding_window")
    return KVLayout(pools, pool_ids, tuple(dense), tuple(sliding), window)


class _PageTable(NamedTuple):
    """One cache's private snapshot. Only the device path needs a second copy of the base rows."""

    manager: KVCacheManagerV2
    host_rows: torch.Tensor
    base_rows: torch.Tensor
    block_offsets: torch.Tensor
    copy_indices: list[torch.Tensor]
    index_scales: torch.Tensor
    kv_offset: torch.Tensor


class _MetadataRow(IntEnum):
    """Shared row order for the host and device compaction metadata."""

    LOGICAL_LENGTH = 0
    SOURCE_LENGTH = auto()
    PROMPT_LENGTH = auto()
    DENSE_OFFSETS = auto()
    SWA_OFFSETS = auto()
    DRAFT_OFFSETS = auto()
    SWA_DESTINATION = auto()  # Optional, keep last.


_LENGTHS = slice(_MetadataRow.LOGICAL_LENGTH, _MetadataRow.DENSE_OFFSETS)
_MOVE_OFFSETS = slice(_MetadataRow.DENSE_OFFSETS, _MetadataRow.SWA_DESTINATION)


class TokenCompaction:
    """Share one set of retained positions between the target and optional draft cache."""

    def __init__(
        self,
        target: KVCacheManagerV2,
        draft: KVCacheManagerV2 | None,
        layout: KVLayout,
        *,
        keep_count: int,
        rows_per_request: int = 1,
    ) -> None:
        self.layout = layout
        self.keep_count = keep_count
        if keep_count <= 0 or rows_per_request <= 0:
            raise ValueError(
                "Compaction needs a positive keep count and at least one row per request"
            )
        self.swa_window = layout.swa_window
        if self.swa_window is not None and keep_count < self.swa_window:
            raise ValueError(
                f"Token budget={keep_count} must cover the sliding window {self.swa_window}"
            )
        self.draft_tail_length = (
            draft._generation_kv_capacity_headroom if draft is not None else None
        )
        capacity = target.max_batch_size
        max_tail = max(target._generation_kv_capacity_headroom, self.draft_tail_length or 0)
        if capacity * (keep_count + max_tail) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        device = layout.layer_pools[0].device
        self.kept_positions = torch.empty(
            capacity * rows_per_request, keep_count, dtype=torch.int32, device=device
        )

        # One upload. Cumulative offsets need a final boundary after the last request.
        row_count = len(_MetadataRow) - int(self.swa_window is None)
        shape = (row_count, capacity + 1)
        host = dict(dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        self.metadata_host = torch.zeros(shape, **host)
        self.metadata_host_np = self.metadata_host.numpy()
        self.metadata_device = rows = torch.zeros(shape, dtype=torch.int32, device=device)
        self.logical_lengths = rows[_MetadataRow.LOGICAL_LENGTH, :capacity]
        self.source_lengths = rows[_MetadataRow.SOURCE_LENGTH, :capacity]
        self.prompt_lengths = rows[_MetadataRow.PROMPT_LENGTH, :capacity]
        self.swa_destination_starts = (
            rows[_MetadataRow.SWA_DESTINATION, :capacity] if self.swa_window is not None else None
        )

        self.page_tables = []
        self._copies = []
        for cache in (target, draft):
            if cache is None:
                continue
            cache_layout = layout if cache is target else build_kv_layout(cache)
            shape = (cache.num_pools, capacity, 2, cache.max_blocks_per_seq)
            host_rows = torch.empty(shape, **host)
            offsets = torch.empty(shape, dtype=torch.int32, device=device)
            # Both paths expand the same K indices. On systems without mapped host memory,
            # stage only the active base rows on the device before expansion.
            if cache.uses_device_page_table:
                base_rows = torch.empty_like(offsets)
                indices = torch.arange(capacity, dtype=torch.int32, device=device)
            else:
                base_rows = host_rows
                indices = torch.arange(capacity, **host)
                _check_page_table_is_gpu_addressable(host_rows=host_rows, copy_idx=indices)
            self.page_tables.append(
                _PageTable(
                    cache,
                    host_rows,
                    base_rows,
                    offsets,
                    [indices[:n] for n in range(capacity + 1)],
                    cache.index_scales.to(base_rows.device),
                    cache.kv_offset.to(base_rows.device),
                )
            )
            if cache is target:
                self.block_offsets = offsets
            dense_offset_row = (
                _MetadataRow.DENSE_OFFSETS if cache is target else _MetadataRow.DRAFT_OFFSETS
            )
            self._copies.append(
                build_dense_kv_copy(
                    cache_layout,
                    block_offsets=offsets,
                    kept_positions=self.kept_positions,
                    source_lengths=self.source_lengths,
                    dense_destination_starts=self.prompt_lengths,
                    dense_move_offsets=rows[dense_offset_row],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=rows[_MetadataRow.SWA_OFFSETS] if cache is target else None,
                    swa_destination_starts=self.swa_destination_starts if cache is target else None,
                )
            )
        self.last_use = torch.cuda.current_stream(device).record_event()
        self.host_copy_done = torch.cuda.Event()

    def prepare_inputs(self, batch: Sequence[EvictionRequest], stream: torch.cuda.Stream) -> None:
        """Upload lengths, move offsets and stable page tables on the caller stream."""
        if len(batch) > len(self.source_lengths):
            raise ValueError("Request count exceeds compaction capacity")
        # CUDA stream waits cannot stop the CPU from overwriting a pinned row.
        self.host_copy_done.synchronize()
        # NumPy writes directly into the reusable CPU tensor. No device indexing here.
        host = self.metadata_host_np
        logical = host[_MetadataRow.LOGICAL_LENGTH]
        sources = host[_MetadataRow.SOURCE_LENGTH]
        prompts = host[_MetadataRow.PROMPT_LENGTH]
        dense_offsets = host[_MetadataRow.DENSE_OFFSETS]
        swa_offsets = host[_MetadataRow.SWA_OFFSETS]
        draft_offsets = host[_MetadataRow.DRAFT_OFFSETS]
        ids = []
        tail_tokens = 0
        for i, item in enumerate(batch):
            request = item.request
            ids.append(request.py_request_id)
            logical[i] = item.source_length + int(request.py_num_compressed_tokens)
            sources[i] = item.source_length
            prompt = request.py_prompt_len
            prompts[i] = prompt
            tail_tokens += item.target_tail_length
            dense_offsets[i + 1] = (i + 1) * self.keep_count + tail_tokens
            if self.swa_window is not None:
                swa_offsets[i + 1] = (i + 1) * self.swa_window + tail_tokens
                host[_MetadataRow.SWA_DESTINATION, i] = (
                    int(prompt) + self.keep_count - self.swa_window
                )
            if self.draft_tail_length is not None:
                draft_offsets[i + 1] = (i + 1) * (self.keep_count + self.draft_tail_length)
        n = len(batch)
        # Native copy launches cover the full capacity. Padded requests have zero moves.
        if n < len(self.source_lengths):
            host[_LENGTHS, n:] = 0
            host[_MOVE_OFFSETS, n + 1 :] = host[_MOVE_OFFSETS, n : n + 1]
            if self.swa_window is not None:
                host[_MetadataRow.SWA_DESTINATION, n:] = 0

        try:
            for table in self.page_tables:
                cache = table.manager
                # Overlap can update the live table before the GPU consumes it.
                cache.index_mapper.gather_k_block_offsets(
                    cache.host_kv_cache_block_offsets,
                    table.host_rows,
                    ids,
                    table.block_offsets.shape[-1],
                )
                if table.base_rows is not table.host_rows:
                    copy_base_page_rows_to_device(
                        table.host_rows, table.base_rows, n, stream.cuda_stream
                    )
                copy_batch_block_offsets_to_device(
                    table.base_rows,
                    table.block_offsets,
                    table.copy_indices[n],
                    table.index_scales,
                    table.kv_offset,
                    stream.cuda_stream,
                )
            CUASSERT(
                cudart.cudaMemcpyAsync(
                    self.metadata_device.data_ptr(),
                    self.metadata_host.data_ptr(),
                    self.metadata_host.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream.cuda_stream,
                )
            )
        finally:
            self.host_copy_done.record(stream)

    def compact(self, request_count: int) -> None:
        """Apply the same retained positions to the target and any independent draft cache."""
        for copy_tokens in self._copies:
            copy_tokens(request_count)

    def update_cache_lengths(self, batch: Sequence[EvictionRequest]) -> None:
        """Account for every successful move before a resize can fail."""
        targets, target_sizes = [], []
        drafts, draft_sizes = [], []
        for item in batch:
            request = item.request
            kept = int(request.py_prompt_len) + self.keep_count
            request.py_num_compressed_tokens += item.source_length - kept
            targets.append(item.target_cache)
            target_sizes.append(kept + item.target_tail_length)
            if self.draft_tail_length is not None:
                drafts.append(item.draft_cache)
                draft_sizes.append(kept + self.draft_tail_length)

        # One native call per manager. Never replay a partially failed resize.
        for name, caches, sizes in (
            ("target", targets, target_sizes),
            ("draft", drafts, draft_sizes),
        ):
            if not caches:
                continue
            owner = getattr(caches[0], "manager", None)
            resize_many = getattr(owner, "resize_many", None)
            if len(caches) > 1 and resize_many is not None:
                results = resize_many(caches, sizes, [None] * len(caches))
            else:
                results = [cache.resize(size, None) for cache, size in zip(caches, sizes)]
            if not all(results):
                row = results.index(False)
                rid = batch[row].request.py_request_id
                raise RuntimeError(
                    f"Failed to resize {name} KV for request {rid} to {sizes[row]} tokens"
                )
