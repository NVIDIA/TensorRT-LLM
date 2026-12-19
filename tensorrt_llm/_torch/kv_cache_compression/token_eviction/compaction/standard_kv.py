# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact paired K/V pages, including full-length caches with a masked sliding window."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .common import KVLayout, TokenMoves


def resolve_attention_layers(
    global_layers: tuple[int, ...], model_config: dict | None
) -> tuple[tuple[int, ...], tuple[int, ...], int | None]:
    """Return local full-attention layers, sliding layers and the kernel's window size."""
    config = model_config or {}
    layer_types = config.get("layer_types")
    if not layer_types:
        sliding = config.get("use_sliding_window")
        if not isinstance(sliding, bool):
            sliding = any(
                config.get(key)
                for key in (
                    "sliding_window",
                    "sliding_window_size",
                    "sliding_window_pattern",
                    "max_window_layers",
                )
            )
        if sliding:
            raise ValueError("Cannot identify sliding attention layers without layer_types")
        return tuple(range(len(global_layers))), (), None

    if global_layers and max(global_layers) >= len(layer_types):
        raise ValueError(
            f"Missing layer_types for global layer {max(global_layers)} on this PP rank"
        )
    dense, sliding_layers = [], []
    for local, layer in enumerate(global_layers):
        if "sliding" in str(layer_types[layer]).lower():
            sliding_layers.append(local)
        else:
            dense.append(local)
    if not dense:
        raise ValueError("Token compaction needs at least one full-attention layer")
    window = config.get("sliding_window") if sliding_layers else None
    if sliding_layers and (not isinstance(window, int) or window <= 0):
        raise ValueError("Sliding attention requires a positive integer sliding_window")
    return tuple(dense), tuple(sliding_layers), window


def build_standard_kv_copy(
    cache: KVCacheManagerV2,
    layout: KVLayout,
    block_offsets: torch.Tensor,
    dense: TokenMoves,
    sliding: TokenMoves | None,
) -> Callable[[int], None]:
    """Group layers by physical pool and geometry once, preserving each layer's decision row."""
    if any(cache.has_buffer(cache.layer_offsets[i], Role.INDEX_KEY) for i in cache.pp_layers):
        # TODO: Move the paired cache's sparse index together with its K/V rows.
        raise ValueError("Paired K/V compaction cannot leave a separate sparse index cache behind")

    launches = []
    device = block_offsets.device
    for layers, moves in ((layout.dense_layers, dense), (layout.swa_layers, sliding)):
        if moves is None:
            continue
        grouped = {}
        for slot, layer in enumerate(layers):
            pool = layout.layer_pools[layer]
            key = (layout.layer_pool_ids[layer], pool.dtype, pool.device, pool.shape[1:])
            grouped.setdefault(key, []).append((slot, pool))
        for (pool_id, *_), entries in grouped.items():
            pools = [pool for _, pool in entries]
            slots = None
            if moves.source_positions.ndim == 3:
                slots = torch.tensor(
                    [slot for slot, _ in entries], dtype=torch.int32, device=device
                )
            launches.append(
                (
                    pools,
                    torch.tensor(
                        [pool.data_ptr() for pool in pools], dtype=torch.int64, device=device
                    ),
                    block_offsets[pool_id, : len(moves.destination_starts), 0],
                    moves.source_positions,
                    moves.request_offsets,
                    moves.destination_starts,
                    slots,
                )
            )

    def copy_kv(_request_count: int) -> None:
        # The native op reads the capacity-sized table. Padded requests have zero moves.
        for args in launches:
            torch.ops.trtllm.sparse_kv_cache_compact_layers(*args)

    return copy_kv
