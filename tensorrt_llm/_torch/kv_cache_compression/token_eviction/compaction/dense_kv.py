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

"""Pack selected positions and protected tokens for the native paired K/V copy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum, auto
from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
    copy_batch_block_offsets_to_device,
)

from ....pyexecutor.config_utils import get_layer_attention_window
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable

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


def build_dense_kv_layout(
    manager: KVCacheManagerV2, *, model_config: object | None = None
) -> KVLayout:
    """Map the global model configuration to local cache pools and attention layers."""
    layers = tuple(map(int, manager.pp_layers))
    # TODO: Map global positions to local rows before moving context-sharded caches.
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Dense KV compaction requires a complete, unsharded token sequence")
    # TODO: Include host-resident tokens and both precision tiers in a single move.
    if manager._sparse_kv_offload is not None:
        raise ValueError("Dense KV compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Dense KV compaction requires a single active cache representation")
    for i in layers:
        if manager.get_layer_kv_factor(i) != 2:
            raise ValueError(f"Dense KV compaction requires paired K/V pages at layer {i}")
        if manager.has_buffer(manager.layer_offsets[i], Role.INDEX_KEY):
            raise ValueError("Dense KV compaction cannot leave a separate index behind")

    pools = tuple(manager.get_buffers(i, kv_layout="HND") for i in layers)
    if not pools or any(pool is None or pool.ndim != 5 or pool.shape[1] != 2 for pool in pools):
        raise ValueError("Dense KV compaction requires paired K/V pages in HND layout")
    pool_ids = tuple(
        int(manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]]) for i in layers
    )

    # The model defines which tokens attention uses. The cache may retain extra history.
    windows = manager.max_attention_window_vec
    if windows and len(windows) != len(layers):
        raise ValueError("KV retention windows must match the local layers")
    dense, sliding = [], []
    window = None
    for local, layer in enumerate(layers):
        retained = windows[local] if windows else None
        logical = (
            get_layer_attention_window(model_config, layer)
            if model_config is not None
            else retained
        )
        if retained is not None and (logical is None or retained < logical):
            raise ValueError(f"KV retention does not cover the attention window of layer {layer}")
        if logical is None:
            dense.append(local)
        else:
            if window is not None and window != logical:
                raise ValueError("Dense KV compaction requires a single sliding window size")
            window = logical
            sliding.append(local)
    if not dense:
        raise ValueError("Dense KV compaction needs at least one full-attention layer")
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
    PREFIX_LENGTH = auto()
    SELECTED_COUNT = auto()
    DENSE_OFFSETS = auto()
    SWA_OFFSETS = auto()
    DRAFT_OFFSETS = auto()
    SWA_DESTINATION = auto()  # Optional, keep last.


_LENGTHS = slice(_MetadataRow.LOGICAL_LENGTH, _MetadataRow.DENSE_OFFSETS)
_MOVE_OFFSETS = slice(_MetadataRow.DENSE_OFFSETS, _MetadataRow.SWA_DESTINATION)


class DenseKVCompaction:
    """Move selected positions in paired K/V pages. The caller owns the position rows."""

    def __init__(
        self,
        target: KVCacheManagerV2,
        draft: KVCacheManagerV2 | None,
        layout: KVLayout,
        *,
        kept_positions: torch.Tensor,
    ) -> None:
        self.layout = layout
        self.swa_window = layout.swa_window
        device = layout.layer_pools[0].device
        if (
            kept_positions.ndim != 2
            or not kept_positions.numel()
            or kept_positions.device != device
            or kept_positions.dtype != torch.int32
            or not kept_positions.is_contiguous()
        ):
            raise ValueError("Expected contiguous int32 position rows on the KV device")
        if kept_positions.numel() >= 2**31:
            raise ValueError("Selected position rows exceed the int32 range")
        self.position_capacity = kept_positions.shape[1]
        self.draft_tail_length = (
            draft._generation_kv_capacity_headroom if draft is not None else None
        )
        capacity = target.max_batch_size
        max_tail = max(target._generation_kv_capacity_headroom, self.draft_tail_length or 0)
        if capacity * (max(self.position_capacity, self.swa_window or 0) + max_tail) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        # One upload. Cumulative offsets need a final boundary after the last request.
        row_count = len(_MetadataRow) - int(self.swa_window is None)
        shape = (row_count, capacity + 1)
        host = dict(dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        self.metadata_host = torch.zeros(shape, **host)
        self.metadata_host_np = self.metadata_host.numpy()
        self.metadata_device = rows = torch.zeros(shape, dtype=torch.int32, device=device)
        self.logical_lengths = rows[_MetadataRow.LOGICAL_LENGTH, :capacity]
        self.source_lengths = rows[_MetadataRow.SOURCE_LENGTH, :capacity]
        self.prefix_lengths = rows[_MetadataRow.PREFIX_LENGTH, :capacity]
        self.swa_destination_starts = (
            rows[_MetadataRow.SWA_DESTINATION, :capacity] if self.swa_window is not None else None
        )

        self.page_tables = []
        self._copies = []
        for cache in (target, draft):
            if cache is None:
                continue
            cache_layout = layout if cache is target else build_dense_kv_layout(cache)
            if cache is draft and cache_layout.swa_layers:
                raise ValueError("Dense draft compaction requires full-attention layers")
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
                    kept_positions=kept_positions,
                    selected_counts=rows[_MetadataRow.SELECTED_COUNT, :capacity],
                    source_lengths=self.source_lengths,
                    dense_destination_starts=self.prefix_lengths,
                    dense_move_offsets=rows[dense_offset_row],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=rows[_MetadataRow.SWA_OFFSETS] if cache is target else None,
                    swa_destination_starts=self.swa_destination_starts if cache is target else None,
                )
            )
        self.last_use = torch.cuda.current_stream(device).record_event()
        self.host_copy_done = torch.cuda.Event()

    def prepare_inputs(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: Sequence[range],
    ) -> None:
        """Stage one [prefix, retained length) interval per request, excluding reservations."""
        if len(batch) != len(destinations):
            raise ValueError("Each request needs one destination range")
        if len(batch) > len(self.source_lengths):
            raise ValueError("Request count exceeds compaction capacity")
        # CUDA stream waits cannot stop the CPU from overwriting a pinned row.
        self.host_copy_done.synchronize()
        # NumPy writes directly into the reusable CPU tensor. No device indexing here.
        host = self.metadata_host_np
        logical = host[_MetadataRow.LOGICAL_LENGTH]
        sources = host[_MetadataRow.SOURCE_LENGTH]
        prefixes = host[_MetadataRow.PREFIX_LENGTH]
        counts = host[_MetadataRow.SELECTED_COUNT]
        dense_offsets = host[_MetadataRow.DENSE_OFFSETS]
        swa_offsets = host[_MetadataRow.SWA_OFFSETS]
        draft_offsets = host[_MetadataRow.DRAFT_OFFSETS]
        ids = []
        selected_total = tail_total = 0
        for i, (item, destination) in enumerate(zip(batch, destinations, strict=True)):
            start, end = destination.start, destination.stop
            count = end - start
            if (
                destination.step != 1
                or not 0 <= start <= end <= item.source_length
                or count > self.position_capacity
            ):
                raise ValueError(
                    f"Invalid KV destination {destination} for request {item.request.py_request_id} "
                    f"with source length {item.source_length} and capacity {self.position_capacity}"
                )
            ids.append(item.request.py_request_id)
            logical[i] = item.logical_length
            sources[i], prefixes[i], counts[i] = item.source_length, start, count
            selected_total += count
            tail_total += item.target_tail_length
            dense_offsets[i + 1] = selected_total + tail_total
            if self.swa_window is not None:
                if end < self.swa_window:
                    raise ValueError("Retained length must cover the sliding window")
                swa_offsets[i + 1] = (i + 1) * self.swa_window + tail_total
                host[_MetadataRow.SWA_DESTINATION, i] = end - self.swa_window
            if self.draft_tail_length is not None:
                draft_offsets[i + 1] = selected_total + (i + 1) * self.draft_tail_length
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


@triton.jit
def _pack_move_sources_kernel(
    kept_positions,
    source_lengths,
    dense_move_offsets,
    dense_move_indices,
    swa_move_offsets,
    swa_move_indices,
    selected_counts,
    POSITION_CAPACITY: tl.constexpr,
    DECISION_ROWS: tl.constexpr,
    MOVE_CAPACITY: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    PER_LAYER: tl.constexpr,
    DENSE_TOTAL: tl.constexpr,
    SWA_TOTAL: tl.constexpr,
    SWA_WINDOW: tl.constexpr,
    BLOCK: tl.constexpr = 256,
):
    """Pack retained positions or the latest window, then append the protected tail in order."""
    BROADCAST: tl.constexpr = DECISION_ROWS == 1
    HAS_SWA: tl.constexpr = SWA_TOTAL > 0
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_positions + row * POSITION_CAPACITY
    selected = tl.load(selected_counts + request)
    dense_begin = tl.load(dense_move_offsets + request)
    dense_end = tl.load(dense_move_offsets + request + 1)
    dense_count = dense_end - dense_begin
    valid_len = tl.load(source_lengths + request)
    if HAS_SWA:
        swa_begin = tl.load(swa_move_offsets + request)
        swa_end = tl.load(swa_move_offsets + request + 1)
        swa_count = swa_end - swa_begin
    for move_start in tl.static_range(0, MOVE_CAPACITY, BLOCK):
        move = move_start + tl.arange(0, BLOCK)
        kept = tl.load(
            kept_row + move,
            mask=move < selected,
            other=0,
        )
        dense_source = tl.where(move < selected, kept, valid_len + move - selected)
        if BROADCAST:
            # The one decision row per request feeds every KV head's packed row.
            for head in tl.static_range(0, NUM_KV_HEADS):
                tl.store(
                    dense_move_indices + head * DENSE_TOTAL + dense_begin.to(tl.int64) + move,
                    dense_source,
                    mask=move < dense_count,
                )
        else:
            dense_output = decision_row.to(tl.int64) * DENSE_TOTAL + dense_begin.to(tl.int64) + move
            tl.store(dense_move_indices + dense_output, dense_source, mask=move < dense_count)
        if HAS_SWA:
            swa_source = valid_len - SWA_WINDOW + move
            if BROADCAST:
                for head in tl.static_range(0, NUM_KV_HEADS):
                    tl.store(
                        swa_move_indices + head * SWA_TOTAL + swa_begin.to(tl.int64) + move,
                        swa_source,
                        mask=move < swa_count,
                    )
            else:
                swa_mask = move < swa_count
                if PER_LAYER:
                    # SWA has one shared row per head; the first layer's decision rows write it.
                    swa_mask = swa_mask & (decision_row < NUM_KV_HEADS)
                head = decision_row % NUM_KV_HEADS
                swa_output = head.to(tl.int64) * SWA_TOTAL + swa_begin.to(tl.int64) + move
                tl.store(
                    swa_move_indices + swa_output,
                    swa_source,
                    mask=swa_mask,
                )


def build_dense_kv_copy(
    layout: KVLayout,
    *,
    block_offsets: torch.Tensor,
    kept_positions: torch.Tensor,
    source_lengths: torch.Tensor,
    dense_destination_starts: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    protected_tail_capacity: int,
    selected_counts: torch.Tensor,
    swa_move_offsets: torch.Tensor | None = None,
    swa_destination_starts: torch.Tensor | None = None,
) -> Callable[[int], None]:
    """Bind the page tables and position rows once for all local layers of one cache."""
    layer_pools = layout.layer_pools
    dense_layers = layout.dense_layers
    first_pool = layer_pools[dense_layers[0]]
    device = first_pool.device
    max_requests = int(source_lengths.shape[0])
    position_capacity = int(kept_positions.shape[1])
    decision_rows = int(kept_positions.shape[0]) // max_requests
    # Pool shape [pages, K/V, heads, tokens, dim].
    num_kv_heads = int(first_pool.shape[2])
    if (
        selected_counts.shape != (max_requests,)
        or selected_counts.dtype != torch.int32
        or selected_counts.device != device
        or not selected_counts.is_contiguous()
    ):
        raise ValueError(
            "Expected one contiguous int32 selection count per request on the KV device"
        )
    if decision_rows * max_requests != int(kept_positions.shape[0]):
        raise ValueError("kept_positions rows must be a multiple of max_requests")
    if decision_rows not in (1, num_kv_heads, len(dense_layers) * num_kv_heads):
        raise ValueError(
            f"unsupported decision layout: {decision_rows} rows for "
            f"{num_kv_heads} heads x {len(dense_layers)} dense layers"
        )
    per_layer_sources = len(dense_layers) > 1 and decision_rows == len(dense_layers) * num_kv_heads
    dense_index_prefix = (len(dense_layers), num_kv_heads) if per_layer_sources else (num_kv_heads,)
    dense_move_indices = torch.empty(
        (*dense_index_prefix, (position_capacity + protected_tail_capacity) * max_requests),
        dtype=torch.int32,
        device=device,
    )
    move_groups = [(dense_layers, dense_move_indices, dense_move_offsets, dense_destination_starts)]
    swa_move_indices = None
    swa_window = 0
    if layout.swa_layers:
        if layout.swa_window is None or swa_destination_starts is None or swa_move_offsets is None:
            raise ValueError("Sliding layers need a window, destination starts and move offsets")
        swa_window = layout.swa_window
        swa_move_indices = torch.empty(
            (num_kv_heads, (swa_window + protected_tail_capacity) * max_requests),
            dtype=torch.int32,
            device=device,
        )
        move_groups.append(
            (layout.swa_layers, swa_move_indices, swa_move_offsets, swa_destination_starts)
        )

    # Widest per-request move count any staged offsets may express.
    move_capacity = position_capacity + protected_tail_capacity
    if layout.swa_layers:
        move_capacity = max(move_capacity, swa_window + protected_tail_capacity)
    pack_args = (
        kept_positions,
        source_lengths,
        dense_move_offsets,
        dense_move_indices,
        swa_move_offsets,
        swa_move_indices,
        selected_counts,
    )
    pack_constants = dict(
        POSITION_CAPACITY=position_capacity,
        DECISION_ROWS=decision_rows,
        MOVE_CAPACITY=move_capacity,
        NUM_KV_HEADS=num_kv_heads,
        PER_LAYER=per_layer_sources,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        SWA_TOTAL=int(swa_move_indices.shape[-1]) if swa_move_indices is not None else 0,
        SWA_WINDOW=swa_window,
    )
    launches = []
    for layers, move_indices, move_offsets, destination_starts in move_groups:
        # Each pool uses the original layer indices within the selection rows.
        grouped = {}
        for slot, layer in enumerate(layers):
            pool = layer_pools[layer]
            key = (layout.layer_pool_ids[layer], pool.dtype, pool.device, pool.shape[1:])
            grouped.setdefault(key, []).append((slot, pool))
        for (pool_id, *_), entries in grouped.items():
            pools = [pool for _, pool in entries]
            source_layer_indices = None
            if move_indices.ndim == 3:
                source_layer_indices = torch.tensor(
                    [slot for slot, _ in entries],
                    dtype=torch.int32,
                    device=device,
                )
            launches.append(
                (
                    pools,
                    torch.tensor(
                        [pool.data_ptr() for pool in pools],
                        dtype=torch.int64,
                        device=device,
                    ),
                    block_offsets[pool_id, :max_requests, 0],
                    move_indices,
                    move_offsets,
                    destination_starts,
                    source_layer_indices,
                )
            )

    def copy_tokens(request_count: int) -> None:
        _pack_move_sources_kernel[(request_count, decision_rows)](*pack_args, **pack_constants)
        for args in launches:
            torch.ops.trtllm.sparse_kv_cache_compact_layers(*args)

    return copy_tokens
