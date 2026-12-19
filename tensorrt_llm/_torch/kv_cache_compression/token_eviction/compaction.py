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

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def build_kv_layout(
    manager: "KVCacheManagerV2",
    dense_layers: Sequence[int] | None = None,
    swa_layers: Sequence[int] = (),
    swa_window: int | None = None,
):
    """Bind HND K/V views and the page-table pool for each local layer."""
    layers = tuple(map(int, manager.pp_layers))
    pools = [manager.get_buffers(i, kv_layout="HND") for i in layers]
    if not pools or any(pool is None or pool.ndim != 5 or pool.shape[1] != 2 for pool in pools):
        raise ValueError("Token compaction requires paired K/V pages in HND layout")
    return dict(
        layer_pools=pools,
        dense_layers=range(len(pools)) if dense_layers is None else dense_layers,
        swa_layers=swa_layers,
        swa_window=swa_window,
        layer_pool_ids=tuple(
            manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]] for i in layers
        ),
    )


@triton.jit
def _pack_move_sources_kernel(
    kept_ordinal_rows,
    valid_seq_lens,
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
    """Pack one decision row into one family's move sources: dense rows emit the
    kept tokens then the protected tail; SWA rows emit the latest window
    (ascending order: the native copy moves in place)."""
    BROADCAST: tl.constexpr = DECISION_ROWS == 1
    HAS_SWA: tl.constexpr = SWA_TOTAL > 0
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_ordinal_rows + row * KEEP_COUNT
    dense_begin = tl.load(dense_move_offsets + request)
    dense_end = tl.load(dense_move_offsets + request + 1)
    dense_count = dense_end - dense_begin
    valid_len = tl.load(valid_seq_lens + request)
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


@dataclass
class CompactionParams:
    decision_rows: int = 0
    pack_args: Tuple[Optional[torch.Tensor], ...] = ()
    pack_constexprs: Dict[str, object] = field(default_factory=dict)
    compact_args: List[Tuple[object, ...]] = field(default_factory=list)


def build_compaction_params(
    layout: Dict[str, object],
    *,
    block_offsets: torch.Tensor,
    kept_ordinals: torch.Tensor,
    source_lengths: torch.Tensor,
    dense_destination_bases: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    protected_tail_capacity: int,
    swa_move_offsets: Optional[torch.Tensor] = None,
    swa_destination_bases: Optional[torch.Tensor] = None,
) -> CompactionParams:
    """Pre-bind one compacted cache's launch parameters; only :func:`compact` reads them."""
    layer_pools = layout["layer_pools"]
    dense_layers = tuple(int(layer) for layer in layout["dense_layers"])
    swa_layers = tuple(int(layer) for layer in layout["swa_layers"])
    layer_pool_ids = tuple(int(pool_id) for pool_id in layout["layer_pool_ids"])
    params = CompactionParams()
    first_pool = layer_pools[dense_layers[0]]
    device = first_pool.device
    max_requests = int(source_lengths.shape[0])
    keep_count = int(kept_ordinals.shape[1])
    params.decision_rows = int(kept_ordinals.shape[0]) // max_requests
    # Pool shape [pages, K/V, heads, tokens, dim].
    num_kv_heads = int(first_pool.shape[2])
    if params.decision_rows * max_requests != int(kept_ordinals.shape[0]):
        raise ValueError("kept_ordinals rows must be a multiple of max_requests")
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
    move_groups = [
        (
            dense_layers,
            dense_move_indices,
            dense_move_offsets,
            dense_destination_bases,
            per_layer_sources,
        ),
    ]
    swa_move_indices = None
    swa_window = 0
    if swa_layers:
        swa_window = int(layout["swa_window"])
        swa_move_indices = torch.empty(
            (num_kv_heads, (swa_window + protected_tail_capacity) * max_requests),
            dtype=torch.int32,
            device=device,
        )
        move_groups.append(
            (swa_layers, swa_move_indices, swa_move_offsets, swa_destination_bases, False)
        )

    params.pack_args = (
        kept_ordinals,
        source_lengths,
        dense_move_offsets,
        dense_move_indices,
        swa_move_offsets,
        swa_move_indices,
    )
    params.pack_constexprs = dict(
        KEEP_COUNT=keep_count,
        DECISION_ROWS=params.decision_rows,
        MOVE_CAPACITY=max(keep_count, swa_window) + protected_tail_capacity,
        NUM_KV_HEADS=num_kv_heads,
        PER_LAYER=per_layer_sources,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        SWA_TOTAL=int(swa_move_indices.shape[-1]) if swa_move_indices is not None else 0,
        SWA_WINDOW=swa_window,
    )
    for layers, move_indices, move_offsets, bases, per_layer in move_groups:
        # Keep each layer's original decision slot when grouping pools for a single launch.
        grouped = {}
        for slot, layer in enumerate(layers):
            pool = layer_pools[layer]
            key = (layer_pool_ids[layer], pool.dtype, pool.device, pool.shape[1:])
            grouped.setdefault(key, []).append((slot, pool))
        for (pool_id, *_), entries in grouped.items():
            pools = [pool for _, pool in entries]
            slots = None
            if per_layer:
                slots = torch.tensor(
                    [slot for slot, _ in entries], dtype=torch.int32, device=device
                )
            params.compact_args.append(
                (
                    pools,
                    torch.tensor(
                        [pool.data_ptr() for pool in pools], dtype=torch.int64, device=device
                    ),
                    block_offsets[pool_id, :max_requests, 0],
                    move_indices,
                    move_offsets,
                    bases,
                    slots,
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
