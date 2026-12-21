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

"""Batched physical KV-cache compaction: an algorithm-neutral mover.

``build_compaction_params`` pre-binds one cache's launch parameters;
each round the caller writes its keep decision into the agreed rows and
``compact`` packs every cache's move sources and fires its native launches.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from .dense_kv import KVLayout


@triton.jit
def _pack_move_sources_kernel(
    kept_ordinal_rows,
    valid_seq_lens,
    dense_move_offsets,
    dense_move_indices,
    swa_move_offsets,
    swa_move_indices,
    selected_counts,
    KEEP_COUNT: tl.constexpr,
    DECISION_ROWS: tl.constexpr,
    MOVE_CAPACITY: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    DENSE_TOTAL: tl.constexpr,
    WINDOWS: tl.constexpr,
    OFFSET_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr = 256,
):
    """Pack one decision row into one family's move sources: dense rows emit the
    kept tokens then the protected tail; SWA rows emit the latest window
    (ascending order: the native copy moves in place)."""
    BROADCAST: tl.constexpr = DECISION_ROWS == 1
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_ordinal_rows + row * KEEP_COUNT
    dense_begin = tl.load(dense_move_offsets + request)
    dense_end = tl.load(dense_move_offsets + request + 1)
    dense_count = dense_end - dense_begin
    valid_len = tl.load(valid_seq_lens + request)
    selected = tl.load(selected_counts + request)
    for move_start in tl.static_range(0, MOVE_CAPACITY, BLOCK):
        move = move_start + tl.arange(0, BLOCK)
        kept = tl.load(kept_row + move, mask=move < selected, other=0)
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
        # All heads in a sliding layer share the same trailing positions.
        for group in tl.static_range(len(WINDOWS)):
            start = swa_move_offsets + group * OFFSET_STRIDE + request
            begin = tl.load(start)
            count = tl.load(start + 1) - begin
            tl.store(
                swa_move_indices[group] + begin + move,
                valid_len - WINDOWS[group] + move,
                mask=(decision_row == 0) & (move < count),
            )


@dataclass
class CompactionParams:
    decision_rows: int = 0
    pack_args: Tuple[object, ...] = ()
    pack_constexprs: Dict[str, object] = field(default_factory=dict)
    compact_args: List[Tuple[object, ...]] = field(default_factory=list)


def build_compaction_params(
    layout: "KVLayout",
    *,
    block_offsets: torch.Tensor,
    kept_ordinals: torch.Tensor,
    selected_counts: torch.Tensor,
    source_lengths: torch.Tensor,
    dense_destination_bases: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    protected_tail_capacity: int,
    swa_move_offsets: Optional[torch.Tensor] = None,
    swa_destination_bases: Optional[torch.Tensor] = None,
) -> CompactionParams:
    """Pre-bind one compacted cache's launch parameters; only :func:`compact` reads them."""
    layer_pools = layout.layer_pools
    dense_layers = layout.dense_layers
    layer_pool_ids = layout.layer_pool_ids
    kv_block_offsets = block_offsets
    kept_ordinal_rows = kept_ordinals
    valid_seq_lens = source_lengths
    token_starts = dense_destination_bases
    protected_tail_capacity = int(protected_tail_capacity)

    params = CompactionParams()
    first_pool = layer_pools[dense_layers[0]]
    device = first_pool.device
    max_requests = int(valid_seq_lens.shape[0])
    keep_count = int(kept_ordinal_rows.shape[1])
    params.decision_rows = int(kept_ordinal_rows.shape[0]) // max_requests
    # Pool shape [pages, K/V, heads, tokens, dim].
    num_kv_heads = int(first_pool.shape[2])
    if any(pool.shape[2] != num_kv_heads for pool in layer_pools):
        raise ValueError("Dense KV compaction requires the same number of KV heads in each layer")
    if (
        selected_counts.shape != (max_requests,)
        or selected_counts.dtype != torch.int32
        or selected_counts.device != device
        or not selected_counts.is_contiguous()
    ):
        raise ValueError(
            "Expected one contiguous int32 selection count per request on the KV device"
        )
    if params.decision_rows * max_requests != int(kept_ordinal_rows.shape[0]):
        raise ValueError("kept_ordinal_rows rows must be a multiple of max_requests")
    if params.decision_rows not in (1, num_kv_heads, len(dense_layers) * num_kv_heads):
        raise ValueError(
            f"unsupported decision layout: {params.decision_rows} rows for "
            f"{num_kv_heads} heads x {len(dense_layers)} dense layers"
        )
    per_layer_sources = (
        len(dense_layers) > 1 and params.decision_rows == len(dense_layers) * num_kv_heads
    )
    dense_index_prefix = (len(dense_layers), num_kv_heads) if per_layer_sources else (num_kv_heads,)
    dense_move_indices = torch.empty(
        (*dense_index_prefix, (keep_count + protected_tail_capacity) * max_requests),
        dtype=torch.int32,
        device=device,
    )
    dense_entries = [
        (
            layer,
            layer_pools[layer],
            kv_block_offsets[layer_pool_ids[layer], :max_requests, 0],
        )
        for layer in dense_layers
    ]
    dense_slots = (
        {layer: slot for slot, layer in enumerate(dense_layers)} if per_layer_sources else None
    )

    swa_move_indices = []
    windows = tuple(layout.sliding_layers)
    move_groups = [
        (dense_entries, dense_move_indices, dense_move_offsets, token_starts, dense_slots),
    ]
    for group, (window, layers) in enumerate(layout.sliding_layers.items()):
        if swa_move_offsets is None or swa_destination_bases is None:
            raise ValueError("Sliding layers need destination starts and move offsets")
        indices = torch.empty(
            (1, (window + protected_tail_capacity) * max_requests), dtype=torch.int32, device=device
        )
        swa_move_indices.append(indices)
        entries = [
            (i, layer_pools[i], block_offsets[layer_pool_ids[i], :max_requests, 0]) for i in layers
        ]
        move_groups.append(
            (
                entries,
                indices,
                swa_move_offsets[group],
                swa_destination_bases[group, :max_requests],
                None,
            )
        )

    move_capacity = max((keep_count, *windows)) + protected_tail_capacity
    params.pack_args = (
        kept_ordinal_rows,
        valid_seq_lens,
        dense_move_offsets,
        dense_move_indices,
        swa_move_offsets,
        tuple(swa_move_indices),
        selected_counts,
    )
    params.pack_constexprs = dict(
        KEEP_COUNT=keep_count,
        DECISION_ROWS=params.decision_rows,
        MOVE_CAPACITY=move_capacity,
        NUM_KV_HEADS=num_kv_heads,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        WINDOWS=windows,
        OFFSET_STRIDE=max_requests + 1,
    )
    for entries, move_indices, move_offsets, destination_bases, slots in move_groups:
        grouped = {}
        for layer, pool, page_table in entries:
            key = (
                layer_pool_ids[layer],
                str(pool.dtype),
                str(pool.device),
                tuple(int(value) for value in pool.shape[1:]),
                tuple(int(value) for value in page_table.shape),
            )
            grouped.setdefault(key, []).append((layer, pool, page_table))
        for group_entries in grouped.values():
            layers = tuple(entry[0] for entry in group_entries)
            pools = list(entry[1] for entry in group_entries)
            source_layer_indices = None
            if slots is not None:
                source_layer_indices = torch.tensor(
                    [slots[layer] for layer in layers],
                    dtype=torch.int32,
                    device=device,
                )
            params.compact_args.append(
                (
                    pools,
                    torch.tensor(
                        [pool.data_ptr() for pool in pools],
                        dtype=torch.int64,
                        device=device,
                    ),
                    group_entries[0][2],
                    move_indices,
                    move_offsets,
                    destination_bases,
                    source_layer_indices,
                )
            )

    return params


def compact(
    params: Tuple[CompactionParams, ...],
    request_count: int,
) -> None:
    """Pack each cache's move sources and fire its native compacts, in order
    (pure mover: the caller owns the decision rows and the round's completion ordering).
    ``request_count`` only sizes the Triton pack grid; the native op takes the batch
    from the page-table view's row count and validates the companion tensors against it."""
    # One launch per (cache, pool group); each launch covers every layer in the group.
    for cache_params in params:
        _pack_move_sources_kernel[(request_count, cache_params.decision_rows)](
            *cache_params.pack_args, **cache_params.pack_constexprs
        )
        for args in cache_params.compact_args:
            torch.ops.trtllm.sparse_kv_cache_compact_layers(*args)
