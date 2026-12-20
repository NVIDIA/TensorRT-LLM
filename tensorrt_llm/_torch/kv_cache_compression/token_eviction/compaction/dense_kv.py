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

from ....pyexecutor.config_utils import get_layer_attention_window
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable
from .dense_kv_kernels import build_dense_kv_copy

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


class KVWriterLayouts:
    """Keep the selected target and draft layouts without retaining the model."""

    def __init__(self, model: torch.nn.Module) -> None:
        from ....attention.backends import AttentionBackend, VanillaAttentionMetadata
        from ....attention.backends.utils import get_attention_backend

        def writer_layout(owner: object) -> str | None:
            writer = getattr(owner, "attn", None)
            if not isinstance(writer, AttentionBackend):
                backend = getattr(owner, "attn_backend", None)
                if not backend:
                    return None
                writer = get_attention_backend(backend)
            # Vanilla overrides the inherited HND default in metadata.__post_init__.
            if issubclass(writer.Metadata, VanillaAttentionMetadata):
                return "NHD"
            return writer.Metadata.kv_layout

        def layouts(config: object) -> tuple[str | None, dict[int, str]]:
            by_layer = {}
            for ref in getattr(config, "extra_attrs", {}).get("attn_layers", {}).values():
                layer = ref()
                layout = writer_layout(layer)
                if layout is not None:
                    by_layer[layer.layer_idx] = layout
            return writer_layout(config), by_layer

        self.target = layouts(getattr(model, "model_config", None))
        draft = getattr(model, "draft_config", None)
        self.draft = layouts(draft) if draft is not None else self.target

    def validate(self, cache: KVCacheManagerV2, role: str) -> None:
        """Compare each writer's actual head and token strides with the native HND copy."""
        draft_layers = set(cache.draft_layer_ids) if self.draft is not self.target else set()
        heads = None
        for local, layer in enumerate(cache.pp_layers):
            if cache.is_local_recurrent_layer(local):
                continue
            default, by_layer = (
                self.draft if role == "draft" or layer in draft_layers else self.target
            )
            layout = by_layer.get(layer, default)
            pool = cache.get_buffers(layer, kv_layout=layout or "HND")
            if pool is None or pool.ndim != 5 or pool.shape[1] != 2:
                raise ValueError(f"Expected paired {role} K/V pages at layer {layer}")
            # A single local head has the same address in both orders.
            if layout == "NHD":
                pool = pool.transpose(2, 3)
            if not pool.is_contiguous() or (layout is None and pool.shape[2] > 1):
                raise ValueError(
                    f"Dense {role} KV compaction requires HND storage at layer {layer}, "
                    f"got {layout or 'unknown'} writer layout"
                )
            if heads is not None and heads != pool.shape[2]:
                raise ValueError(f"Dense {role} KV layers require the same number of KV heads")
            heads = pool.shape[2]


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
) -> KVLayout:
    """Map the global model configuration to local cache pools and attention layers."""
    # Recurrent state has its own slots. It has no per-token K/V rows to score or move.
    layers = tuple(
        int(layer)
        for local, layer in enumerate(manager.pp_layers)
        if not manager.is_local_recurrent_layer(local)
    )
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

    # A pool-wide snapshot cannot encode different page scales within that pool.
    if manager._use_per_layer_page_tables:
        for layer, pool_id in zip(layers, pool_ids, strict=True):
            if manager.get_layer_page_index_scale(layer) != manager._index_scale_ints[pool_id]:
                raise ValueError(
                    f"Dense KV compaction needs a per-layer page table for layer {layer}"
                )

    # The model defines which tokens attention uses. The cache may retain extra history.
    windows = manager.max_attention_window_vec
    if windows and len(windows) != len(manager.pp_layers):
        raise ValueError("KV retention windows must match the local layers")
    dense = []
    sliding: dict[int, list[int]] = {}
    for local, layer in enumerate(layers):
        retained = windows[manager.layer_offsets[layer]] if windows else None
        if attention_windows is not None and layer in attention_windows:
            logical = attention_windows[layer]
        elif model_config is not None:
            logical = get_layer_attention_window(model_config, layer)
        else:
            logical = retained
        if retained is not None and (logical is None or retained < logical):
            raise ValueError(f"KV retention does not cover the attention window of layer {layer}")
        if logical is None:
            dense.append(local)
        elif logical > 0:
            sliding.setdefault(logical, []).append(local)
        else:
            raise ValueError(f"Invalid attention window {logical} for layer {layer}")
    if not dense:
        raise ValueError("Dense KV compaction needs at least one full-attention layer")
    return KVLayout(
        pools, pool_ids, tuple(dense), {w: tuple(ids) for w, ids in sliding.items()}, layers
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
        self._copies = []
        for cache in (target, draft):
            if cache is None:
                continue
            cache_layout = layout if cache is target else build_dense_kv_layout(cache)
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
            self._copies.append(
                build_dense_kv_copy(
                    cache_layout,
                    block_offsets=offsets,
                    kept_positions=kept_positions,
                    selected_counts=rows[_MetadataRow.SELECTED_COUNT, :capacity],
                    source_lengths=self.source_lengths,
                    dense_destination_starts=self.prefix_lengths,
                    dense_move_offsets=rows[offset_row],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=swa_offsets if cache is target else None,
                    swa_destination_starts=swa_starts if cache is target else None,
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
            # KVCM cannot shrink a cache below its committed history.
            if end + item.target_tail_length < item.target_cache.history_length or (
                item.draft_cache is not None
                and end + item.draft_tail_length < item.draft_cache.history_length
            ):
                raise ValueError("KV compaction would truncate committed history")
            ids.append(item.request.py_request_id)
            logical[i] = item.logical_length
            sources[i], prefixes[i], counts[i] = item.source_length, start, count
            selected_total += count
            tail_total += item.target_tail_length
            dense_offsets[i + 1] = selected_total + tail_total
            for group, window in enumerate(self.swa_windows):
                if end < window:
                    raise ValueError("Retained length must cover the sliding window")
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
        for copy_tokens in self._copies:
            copy_tokens(request_count)
