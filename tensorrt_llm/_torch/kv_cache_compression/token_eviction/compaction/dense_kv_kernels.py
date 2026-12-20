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

"""Pack dense and sliding-window indices and launch the native KV copies."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .dense_kv import KVLayout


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
    DENSE_TOTAL: tl.constexpr,
    NUM_WINDOWS: tl.constexpr,
    WINDOWS: tl.constexpr,
    WINDOW_STRIDES: tl.constexpr,
    OFFSET_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr = 256,
):
    """Pack retained positions or the latest window, then append the protected tail in order."""
    COPIES: tl.constexpr = NUM_KV_HEADS if DECISION_ROWS == 1 else 1
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_positions + row * POSITION_CAPACITY
    selected = tl.load(selected_counts + request)
    dense_begin = tl.load(dense_move_offsets + request)
    dense_end = tl.load(dense_move_offsets + request + 1)
    dense_count = dense_end - dense_begin
    valid_len = tl.load(source_lengths + request)
    for move_start in tl.static_range(0, MOVE_CAPACITY, BLOCK):
        move = move_start + tl.arange(0, BLOCK)
        kept = tl.load(kept_row + move, mask=move < selected, other=0)
        dense_source = tl.where(move < selected, kept, valid_len + move - selected)
        # A shared selection feeds all heads. Other selections already have one row per head.
        for copy in tl.static_range(COPIES):
            output_row = decision_row.to(tl.int64) + copy
            dense_dst = output_row * DENSE_TOTAL + dense_begin + move
            tl.store(dense_move_indices + dense_dst, dense_source, mask=move < dense_count)
            # One set of consecutive positions per window size, shared by all its layers.
            for group in tl.static_range(NUM_WINDOWS):
                start = swa_move_offsets + group * OFFSET_STRIDE + request
                begin = tl.load(start)
                count = tl.load(start + 1) - begin
                dst = output_row * WINDOW_STRIDES[group] + begin + move
                tl.store(
                    swa_move_indices[group] + dst,
                    valid_len - WINDOWS[group] + move,
                    mask=(move < count) & (output_row < NUM_KV_HEADS),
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
    # All full and sliding layers in this cache share the same packed head axis.
    if any(
        layer_pools[layer].shape[2] != num_kv_heads
        for layers in (dense_layers, *layout.sliding_layers.values())
        for layer in layers
    ):
        raise ValueError("Dense KV compaction requires the same number of KV heads in each layer")
    if selected_counts.shape != (max_requests,) or selected_counts.dtype != torch.int32:
        raise ValueError("Expected one int32 selection count per request")
    if selected_counts.device != device or not selected_counts.is_contiguous():
        raise ValueError("Selection counts must be contiguous on the KV device")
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
    swa_move_indices = []
    windows = tuple(layout.sliding_layers)
    for group, (window, layers) in enumerate(layout.sliding_layers.items()):
        if swa_destination_starts is None or swa_move_offsets is None:
            raise ValueError("Sliding layers need destination starts and move offsets")
        indices = torch.empty(
            (num_kv_heads, (window + protected_tail_capacity) * max_requests),
            dtype=torch.int32,
            device=device,
        )
        swa_move_indices.append(indices)
        move_groups.append(
            (layers, indices, swa_move_offsets[group], swa_destination_starts[group, :max_requests])
        )

    pack_args = (
        kept_positions,
        source_lengths,
        dense_move_offsets,
        dense_move_indices,
        swa_move_offsets,
        tuple(swa_move_indices),
        selected_counts,
    )
    pack_constants = dict(
        POSITION_CAPACITY=position_capacity,
        DECISION_ROWS=decision_rows,
        MOVE_CAPACITY=max((position_capacity, *windows)) + protected_tail_capacity,
        NUM_KV_HEADS=num_kv_heads,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        NUM_WINDOWS=len(windows),
        WINDOWS=windows,
        WINDOW_STRIDES=tuple(indices.shape[1] for indices in swa_move_indices),
        OFFSET_STRIDE=max_requests + 1,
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
