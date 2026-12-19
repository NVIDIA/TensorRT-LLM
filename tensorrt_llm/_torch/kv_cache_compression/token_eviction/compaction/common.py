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

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)

from ....distributed import allgather
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import _check_page_table_is_gpu_addressable
from ...buffers import reserve_rows
from .mla import build_mla_copy
from .standard_kv import build_standard_kv_copy, resolve_attention_layers

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


class KVLayout(NamedTuple):
    """Rank-local pools and layer indices shared by the scorer and the mover."""

    layer_pools: tuple[torch.Tensor, ...]
    layer_pool_ids: tuple[int, ...]
    dense_layers: tuple[int, ...]
    swa_layers: tuple[int, ...] = ()
    swa_window: int | None = None


def build_kv_layout(
    manager: "KVCacheManagerV2",
    *,
    model_config: dict | None = None,
) -> KVLayout:
    """Bind only rank-local layers. The storage layout determines the physical mover."""
    layers = tuple(map(int, manager.pp_layers))
    # TODO: Map global positions to local rows before moving context-sharded caches.
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Token compaction requires a complete, unsharded token sequence")
    # TODO: Include host-resident tokens and both precision tiers in a single move.
    if manager._sparse_kv_offload is not None:
        raise ValueError("Token compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Token compaction requires a single active cache representation")
    pools = tuple(manager.get_buffers(i, kv_layout="HND") for i in layers)
    factor = manager.kv_factor
    if (
        factor not in (1, 2)
        or not pools
        or any(pool is None or pool.ndim != 5 or pool.shape[1] != factor for pool in pools)
    ):
        raise ValueError(
            "Expected paired K/V pages or one MLA latent per token on every local layer"
        )
    pool_ids = tuple(
        int(manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]]) for i in layers
    )
    dense, sliding, window = resolve_attention_layers(layers, model_config)
    return KVLayout(pools, pool_ids, dense, sliding, window)


class TokenMoves(NamedTuple):
    """Packed source positions, request boundaries and first destination per request."""

    source_positions: torch.Tensor
    request_offsets: torch.Tensor
    destination_starts: torch.Tensor


class TokenCompaction:
    """Own stable inputs for scoring and the native fixed-width KV moves."""

    shared_position_mapping = None

    def __init__(
        self,
        target: "KVCacheManagerV2",
        draft: "KVCacheManagerV2 | None",
        layout: KVLayout,
        *,
        keep_count: int,
        rows_per_request: int = 1,
    ) -> None:
        # Replicated latents use one selection across ranks that serve the same requests.
        if (
            target.kv_factor == 1
            and target.mapping.tp_size > 1
            and target.mapping.tp_group_shares_requests
        ):
            self.shared_position_mapping = target.mapping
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
        self.kept_positions = reserve_rows(
            capacity * rows_per_request, keep_count, dtype=torch.int32, device=device
        )

        # One upload for three lengths, three cumulative offsets and optional SWA destinations.
        shape = (6 + int(self.swa_window is not None), capacity + 1)
        self.metadata_host = reserve_rows(*shape, dtype=torch.int32, device="cpu", fill=0)
        self.lengths_and_offsets = self.metadata_host.numpy()
        self.metadata_device = rows = reserve_rows(*shape, dtype=torch.int32, device=device, fill=0)
        self.logical_lengths = rows[0, :capacity]
        self.source_lengths = rows[1, :capacity]
        self.prompt_lengths = rows[2, :capacity]
        self.swa_destination_starts = rows[6, :capacity] if self.swa_window is not None else None

        self.page_tables = []
        self._compactors = []
        self.page_copy_indices = torch.arange(
            capacity, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        for cache in (target, draft):
            if cache is None:
                continue
            shape = (cache.num_pools, capacity, 2, cache.max_blocks_per_seq)
            staging = reserve_rows(*shape, dtype=torch.int32, device="cpu")
            if not cache.uses_device_page_table:
                _check_page_table_is_gpu_addressable(
                    host_rows=staging, copy_idx=self.page_copy_indices
                )
            offsets = reserve_rows(*shape, dtype=torch.int32, device=device)
            self.page_tables.append((cache, staging, offsets))
            if cache is target:
                self.block_offsets = offsets
            self._compactors.append(
                build_compactor(
                    cache,
                    layout if cache is target else build_kv_layout(cache),
                    block_offsets=offsets,
                    kept_positions=self.kept_positions,
                    source_lengths=self.source_lengths,
                    dense_destination_starts=self.prompt_lengths,
                    dense_move_offsets=rows[3] if cache is target else rows[5],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=rows[4] if cache is target else None,
                    swa_destination_starts=self.swa_destination_starts if cache is target else None,
                )
            )
        self.last_use = torch.cuda.current_stream(device).record_event()
        self.host_copy_done = torch.cuda.Event()

    def prepare_inputs(self, batch: Sequence["EvictionRequest"], stream: torch.cuda.Stream) -> None:
        """Upload lengths, move offsets and stable page tables on the caller stream."""
        if len(batch) > len(self.source_lengths):
            raise ValueError("Request count exceeds compaction capacity")
        # CUDA stream waits cannot stop the CPU from overwriting a pinned row.
        self.host_copy_done.synchronize()
        host = self.lengths_and_offsets
        logical, sources, prompts, dense_offsets, swa_offsets, draft_offsets = host[:6]
        ids = []
        tail_tokens = 0
        for i, item in enumerate(batch):
            request = item.request
            ids.append(request.py_request_id)
            logical[i] = item.source_length + int(request.py_num_compressed_tokens)
            sources[i] = item.source_length
            prompts[i] = request.py_prompt_len
            tail_tokens += item.target_tail_length
            dense_offsets[i + 1] = (i + 1) * self.keep_count + tail_tokens
            if self.swa_window is not None:
                swa_offsets[i + 1] = (i + 1) * self.swa_window + tail_tokens
                host[6, i] = int(request.py_prompt_len) + self.keep_count - self.swa_window
            if self.draft_tail_length is not None:
                draft_offsets[i + 1] = (i + 1) * (self.keep_count + self.draft_tail_length)
        n = len(batch)
        host[:3, n:] = 0
        if self.swa_window is not None:
            host[6, n:] = 0
        host[3:6, n + 1 :] = host[3:6, n : n + 1]  # Repeated offsets leave padded rows empty.

        try:
            for cache, staging, offsets in self.page_tables:
                if cache.uses_device_page_table:
                    cache.materialize_block_offsets_snapshot(
                        offsets, ids, host_staging=staging, stream=stream
                    )
                else:
                    # Overlap can change the live page table before the GPU reads it.
                    cache.index_mapper.gather_k_block_offsets(
                        cache.host_kv_cache_block_offsets, staging, ids, offsets.shape[-1]
                    )
                    copy_batch_block_offsets_to_device(
                        staging,
                        offsets,
                        self.page_copy_indices[:n],
                        cache.index_scales,
                        cache.kv_offset,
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
        positions = self.kept_positions
        if self.shared_position_mapping is not None:
            # The first rank supplies positions for every local copy of the cache.
            positions = allgather(positions[:request_count], self.shared_position_mapping, dim=0)
        for move in self._compactors:
            move(positions, request_count)

    def update_cache_lengths(self, batch: Sequence["EvictionRequest"]) -> None:
        """Account for every successful move before a resize can fail."""
        keep = self.keep_count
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
        if self.draft_tail_length is not None:
            draft_tail = self.draft_tail_length
            for item in batch:
                size = int(item.request.py_prompt_len) + keep + draft_tail
                if not item.draft_cache.resize(size, None):
                    raise RuntimeError(
                        f"Failed to resize compacted draft KV cache for request {item.request.py_request_id} "
                        f"to {size} tokens"
                    )


@triton.jit
def _pack_move_sources_kernel(
    kept_positions,
    source_lengths,
    dense_move_offsets,
    dense_move_indices,
    swa_move_offsets,
    swa_move_indices,
    KEEP_COUNT: tl.constexpr,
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
    kept_row = kept_positions + row * KEEP_COUNT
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
            mask=move < KEEP_COUNT,
            other=0,
        )
        dense_source = tl.where(move < KEEP_COUNT, kept, valid_len + move - KEEP_COUNT)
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


def build_compactor(
    cache: "KVCacheManagerV2",
    layout: KVLayout,
    *,
    block_offsets: torch.Tensor,
    kept_positions: torch.Tensor,
    source_lengths: torch.Tensor,
    dense_destination_starts: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    protected_tail_capacity: int,
    swa_move_offsets: torch.Tensor | None = None,
    swa_destination_starts: torch.Tensor | None = None,
) -> Callable[[torch.Tensor, int], None]:
    """Choose the cache copy once. Every round packs its retained positions and protected tail."""
    dense_layers = layout.dense_layers
    first_pool = layout.layer_pools[dense_layers[0]]
    device = first_pool.device
    max_requests = int(source_lengths.shape[0])
    keep_count = int(kept_positions.shape[1])
    decision_rows = int(kept_positions.shape[0]) // max_requests
    # Pool shape [pages, K/V, heads, tokens, dim].
    num_kv_heads = int(first_pool.shape[2])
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
        (*dense_index_prefix, (keep_count + protected_tail_capacity) * max_requests),
        dtype=torch.int32,
        device=device,
    )
    dense = TokenMoves(dense_move_indices, dense_move_offsets, dense_destination_starts)
    sliding = None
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
        sliding = TokenMoves(swa_move_indices, swa_move_offsets, swa_destination_starts)

    pack_args = (
        source_lengths,
        dense_move_offsets,
        dense_move_indices,
        swa_move_offsets,
        swa_move_indices,
    )
    pack_constants = dict(
        KEEP_COUNT=keep_count,
        DECISION_ROWS=decision_rows,
        MOVE_CAPACITY=max(keep_count, swa_window) + protected_tail_capacity,
        NUM_KV_HEADS=num_kv_heads,
        PER_LAYER=per_layer_sources,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        SWA_TOTAL=int(swa_move_indices.shape[-1]) if swa_move_indices is not None else 0,
        SWA_WINDOW=swa_window,
    )
    if cache.kv_factor == 1:
        copy_tokens = build_mla_copy(cache, layout, block_offsets, dense, decision_rows)
    else:
        copy_tokens = build_standard_kv_copy(cache, layout, block_offsets, dense, sliding)

    def compact(positions: torch.Tensor, request_count: int) -> None:
        _pack_move_sources_kernel[(request_count, decision_rows)](
            positions, *pack_args, **pack_constants
        )
        copy_tokens(request_count)

    return compact
