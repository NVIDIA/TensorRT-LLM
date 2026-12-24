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

"""Bind dense KV storage and prepare per-request page tables and move ranges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
    copy_batch_block_offsets_to_device,
)

from ....host_completion import host_completion_event
from ....pyexecutor.config_utils import get_layer_attention_window
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable
from .dense_kv_kernels import build_compaction_params, compact

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


@dataclass(frozen=True)
class KVLayout:
    """Local cache pools and layer indices shared by scoring and compaction."""

    layer_pools: tuple[torch.Tensor, ...]
    layer_pool_ids: tuple[int, ...]
    dense_layers: tuple[int, ...]
    sliding_layers: dict[int, tuple[int, ...]] = field(default_factory=dict)
    global_layer_ids: tuple[int, ...] = ()


def build_dense_kv_layout(
    manager: KVCacheManagerV2,
    *,
    model_config: object | None = None,
    attention_windows: Mapping[int, int | None] | None = None,
    writers: Mapping[int, str | None] | None = None,
) -> KVLayout:
    """Map the global model configuration to local cache pools and attention layers."""
    if manager.kv_factor != 2:
        from ..manager import kv_layout_kind

        raise NotImplementedError(f"Unsupported KV layout: {kv_layout_kind(manager)}")
    # TODO: Map global positions to local rows before moving context-sharded caches.
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Dense KV compaction requires a complete, unsharded token sequence")
    # TODO: Include host-resident tokens and both precision tiers in a single move.
    if manager._sparse_kv_offload is not None:
        raise ValueError("Dense KV compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Dense KV compaction requires a single active cache representation")
    role = "draft" if manager.is_draft else "target"
    windows = manager.max_attention_window_vec
    if windows and len(windows) != len(manager.pp_layers):
        raise ValueError("KV retention windows must match the local layers")
    pools, pool_ids, layers, dense = [], [], [], []
    sliding: dict[int, list[int]] = {}
    for local, layer in enumerate(manager.pp_layers):
        if manager.is_local_recurrent_layer(local):
            continue
        if manager.get_layer_kv_factor(layer) != 2:
            raise ValueError(f"Dense KV compaction requires paired K/V pages at layer {layer}")
        if manager.has_buffer(local, Role.INDEX_KEY):
            raise ValueError("Dense KV compaction cannot leave a separate index behind")

        # Validate and reuse the writer's actual view. NHD can be head-major with one KV head.
        order = writers[layer] if writers is not None else "HND"
        pool = manager.get_buffers(layer, kv_layout=order or "HND")
        if pool is None or pool.ndim != 5 or pool.shape[1] != 2:
            raise ValueError(f"Expected paired K/V pages for {role} layer {layer}")
        if order == "NHD":
            pool = pool.transpose(2, 3)
        if not pool.is_contiguous() or (order is None and pool.shape[2] > 1):
            raise ValueError(
                f"Dense {role} KV needs HND storage at layer {layer}, got {order or 'unknown'}"
            )
        if pools and pool.shape[2] != pools[0].shape[2]:
            raise ValueError(f"Dense {role} KV layers require the same number of KV heads")

        pool_id = int(manager.layer_to_pool_mapping_dict[local])
        if (
            manager._use_per_layer_page_tables
            and manager.get_layer_page_index_scale(layer) != manager._index_scale_ints[pool_id]
        ):
            raise ValueError(f"Dense KV compaction needs a per-layer page table for layer {layer}")

        retained = windows[local] if windows else None
        if attention_windows is not None and layer in attention_windows:
            logical = attention_windows[layer]
        elif model_config is not None:
            logical = get_layer_attention_window(model_config, layer)
        else:
            logical = retained
        if retained is not None and (logical is None or retained < logical):
            raise ValueError(f"KV retention does not cover the attention window of layer {layer}")
        if logical is None:
            dense.append(len(pools))
        elif logical > 0:
            sliding.setdefault(logical, []).append(len(pools))
        else:
            raise ValueError(f"Invalid attention window {logical} for layer {layer}")
        pools.append(pool)
        pool_ids.append(pool_id)
        layers.append(int(layer))
    if not dense:
        raise ValueError("Dense KV compaction needs at least one full-attention layer")
    return KVLayout(
        tuple(pools),
        tuple(pool_ids),
        tuple(dense),
        {w: tuple(ids) for w, ids in sliding.items()},
        tuple(layers),
    )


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
    DRAFT_OFFSETS = auto()


_LENGTHS = slice(_MetadataRow.LOGICAL_LENGTH, _MetadataRow.DENSE_OFFSETS)
# Each distinct sliding window adds one cumulative offset row and one destination row.
_SLIDING_ROWS = slice(len(_MetadataRow), None)


class DenseKVCompaction:
    """Move selected positions in paired K/V pages. The caller owns the position rows."""

    def __init__(
        self,
        target: KVCacheManagerV2,
        draft: KVCacheManagerV2 | None,
        layout: KVLayout,
        *,
        kept_positions: torch.Tensor,
        draft_layout: KVLayout | None = None,
        max_requests_per_round: int | None = None,
    ) -> None:
        self.layout = layout
        self.swa_windows = tuple(layout.sliding_layers)
        device = layout.layer_pools[0].device
        if (
            kept_positions.ndim != 2
            or not kept_positions.numel()
            or kept_positions.device != device
        ):
            raise ValueError("Expected non-empty position rows on the KV device")
        if kept_positions.dtype != torch.int32 or not kept_positions.is_contiguous():
            raise ValueError("Expected contiguous int32 position rows")
        if kept_positions.numel() >= 2**31:
            raise ValueError("Selected position rows exceed the int32 range")
        self.position_capacity = kept_positions.shape[1]
        capacity = target.max_batch_size
        if max_requests_per_round is None:
            max_requests_per_round = capacity
        if not 0 < max_requests_per_round <= capacity:
            raise ValueError("Invalid number of requests per compaction round")
        self.max_requests_per_round = max_requests_per_round
        max_tail = max(
            target._generation_kv_capacity_headroom,
            draft._generation_kv_capacity_headroom if draft is not None else 0,
        )
        if capacity * (max((self.position_capacity, *self.swa_windows)) + max_tail) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        # One upload. Cumulative offsets need a final boundary after the last request.
        row_count = len(_MetadataRow) + 2 * len(self.swa_windows)
        shape = (row_count, capacity + 1)
        host = dict(dtype=torch.int32, device="cpu", pin_memory=prefer_pinned())
        self.metadata_host = torch.zeros(shape, **host)
        self.metadata_host_np = self.metadata_host.numpy()
        self.metadata_device = rows = torch.zeros(shape, dtype=torch.int32, device=device)
        self.logical_lengths = rows[_MetadataRow.LOGICAL_LENGTH, :capacity]
        self.source_lengths = rows[_MetadataRow.SOURCE_LENGTH, :capacity]
        self.prefix_lengths = rows[_MetadataRow.PREFIX_LENGTH, :capacity]
        swa_offsets, swa_starts = rows[_SLIDING_ROWS].view(2, len(self.swa_windows), capacity + 1)

        self.page_tables = []
        params = []
        for cache in (target, draft):
            if cache is None:
                continue
            cache_layout = (
                layout if cache is target else draft_layout or build_dense_kv_layout(cache)
            )
            if cache is draft and cache_layout.sliding_layers:
                raise ValueError("Dense draft compaction requires full-attention layers")
            # Completion reservations can reduce max_seq_len after KVCM sized the live table.
            width = min(cache.max_blocks_per_seq, cache._get_max_blocks_per_seq(cache.max_seq_len))
            source_shape = (cache.num_pools, max_requests_per_round, 2, width)
            host_rows = torch.empty(source_shape, **host)
            # Compiled readers keep the full batch shape even when the policy runs serially.
            offsets = torch.empty(
                cache.num_pools, capacity, 2, width, dtype=torch.int32, device=device
            )
            # Both paths expand the same K indices. On systems without mapped host memory,
            # stage only the active base rows on the device before expansion.
            if cache.uses_device_page_table:
                base_rows = torch.empty(source_shape, dtype=torch.int32, device=device)
                indices = torch.arange(max_requests_per_round, dtype=torch.int32, device=device)
            else:
                base_rows = host_rows
                indices = torch.arange(max_requests_per_round, **host)
                _check_page_table_is_gpu_addressable(host_rows=host_rows, copy_idx=indices)
            self.page_tables.append(
                _PageTable(
                    cache,
                    host_rows,
                    base_rows,
                    offsets,
                    [indices[:n] for n in range(max_requests_per_round + 1)],
                    cache.index_scales.to(base_rows.device),
                    cache.kv_offset.to(base_rows.device),
                )
            )
            if cache is target:
                self.block_offsets = offsets
            offset_row = (
                _MetadataRow.DENSE_OFFSETS if cache is target else _MetadataRow.DRAFT_OFFSETS
            )
            params.append(
                build_compaction_params(
                    cache_layout,
                    block_offsets=offsets,
                    kept_ordinals=kept_positions,
                    selected_counts=rows[_MetadataRow.SELECTED_COUNT, :capacity],
                    source_lengths=self.source_lengths,
                    dense_destination_bases=self.prefix_lengths,
                    dense_move_offsets=rows[offset_row],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=swa_offsets if cache is target else None,
                    swa_destination_bases=swa_starts if cache is target else None,
                )
            )
        self._params = tuple(params)
        self.last_use = torch.cuda.current_stream(device).record_event()
        self.host_copy_done = host_completion_event("fence")

    def prepare_inputs(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: Sequence[range],
    ) -> None:
        """Stage one [prefix, retained length) interval per request, excluding reservations."""
        if len(batch) > self.max_requests_per_round:
            raise ValueError("Request count exceeds compaction capacity")
        # CUDA stream waits cannot stop the CPU from overwriting a pinned row.
        self.host_copy_done.synchronize()
        host = self.metadata_host_np
        logical = host[_MetadataRow.LOGICAL_LENGTH]
        sources = host[_MetadataRow.SOURCE_LENGTH]
        prefixes = host[_MetadataRow.PREFIX_LENGTH]
        counts = host[_MetadataRow.SELECTED_COUNT]
        dense_offsets = host[_MetadataRow.DENSE_OFFSETS]
        swa_offsets, swa_starts = host[_SLIDING_ROWS].reshape(
            2, len(self.swa_windows), host.shape[1]
        )
        draft_offsets = host[_MetadataRow.DRAFT_OFFSETS]
        ids = []
        selected_total = tail_total = draft_tail_total = 0
        for i, (item, destination) in enumerate(zip(batch, destinations, strict=True)):
            start, end = destination.start, destination.stop
            count = end - start
            if destination.step != 1 or not 0 <= start <= end <= item.source_length:
                raise ValueError(
                    f"Invalid KV destination {destination} for source length {item.source_length}"
                )
            if count > self.position_capacity:
                raise ValueError(f"Selection of {count} exceeds row width {self.position_capacity}")
            # The first write, including any moved tail, must follow committed history.
            history = item.target_cache.history_length
            if start < history or (
                item.draft_cache is not None and start < item.draft_cache.history_length
            ):
                raise ValueError("KV compaction would overwrite committed history")
            ids.append(item.request.py_request_id)
            logical[i] = item.logical_length
            sources[i], prefixes[i], counts[i] = item.source_length, start, count
            selected_total += count
            tail_total += item.target_tail_length
            dense_offsets[i + 1] = selected_total + tail_total
            for group, window in enumerate(self.swa_windows):
                if end - window < history:
                    raise ValueError("Sliding window would overwrite committed history")
                swa_offsets[group, i + 1] = (i + 1) * window + tail_total
                swa_starts[group, i] = end - window
            if item.draft_cache is not None:
                draft_tail_total += item.draft_tail_length
                draft_offsets[i + 1] = selected_total + draft_tail_total
        n = len(batch)
        # Native copy launches cover the full capacity. Padded requests have zero moves.
        if n < len(self.source_lengths):
            host[_LENGTHS, n:] = 0
            offsets = host[_MetadataRow.DENSE_OFFSETS : len(_MetadataRow) + len(self.swa_windows)]
            offsets[:, n + 1 :] = offsets[:, n : n + 1]
            swa_starts[:, n:] = 0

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
        compact(self._params, request_count)
