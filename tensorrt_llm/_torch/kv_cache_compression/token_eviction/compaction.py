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

from tensorrt_llm._utils import CUASSERT, cudart, prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)

from ...pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable
from ..buffers import reserve_rows
from .mla import compact_mla, mla_planes

if TYPE_CHECKING:
    from ...pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .manager import EvictionRequest


def build_kv_layout(
    manager: "KVCacheManagerV2",
    dense_layers: Sequence[int] | None = None,
    swa_layers: Sequence[int] = (),
    swa_window: int | None = None,
):
    """Bind only rank-local layers. The storage layout determines the physical mover."""
    layers = tuple(map(int, manager.pp_layers))
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Token compaction requires a complete, unsharded token sequence")
    if manager._sparse_kv_offload is not None:
        raise ValueError("Token compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Token compaction requires a single active cache representation")
    pools = [manager.get_buffers(i, kv_layout="HND") for i in layers]
    factor = manager.kv_factor
    if not pools or any(
        pool is None or pool.ndim != 5 or pool.shape[1] != factor for pool in pools
    ):
        raise ValueError("Expected paired K/V or single-plane MLA pages for every local layer")
    pool_ids = tuple(manager.layer_to_pool_mapping_dict[manager.layer_offsets[i]] for i in layers)
    layout = dict(
        layer_pools=pools,
        dense_layers=range(len(pools)) if dense_layers is None else dense_layers,
        swa_layers=swa_layers,
        swa_window=swa_window,
        layer_pool_ids=pool_ids,
    )
    if factor == 1:
        if (
            swa_layers
            or swa_window is not None
            or tuple(layout["dense_layers"]) != tuple(range(len(pools)))
        ):
            raise ValueError("MLA compaction requires one decision across all local layers")
        layout["mla_planes"] = mla_planes(manager, pools, pool_ids)
    elif any(manager.has_buffer(manager.layer_offsets[i], Role.INDEX_KEY) for i in layers):
        raise ValueError("Paired K/V compaction cannot leave a separate sparse index cache behind")
    return layout


class TokenCompaction:
    """Own stable inputs for scoring and the native fixed-width KV moves."""

    position_mapping = None

    def __init__(
        self,
        target: "KVCacheManagerV2",
        draft: Optional["KVCacheManagerV2"],
        layout,
        kept_positions: torch.Tensor,
    ):
        if "mla_planes" in layout:
            # The latent is replicated across TP ranks that process the same requests.
            mapping = target.mapping
            if mapping.tp_size > 1 and mapping.tp_group_shares_requests:
                self.position_mapping = mapping
        self.kept_positions = kept_positions
        self.keep_count = kept_positions.shape[1]
        self.window = layout["swa_window"]
        self.draft_tail = draft._generation_kv_capacity_headroom if draft is not None else 0
        capacity, device = target.max_batch_size, kept_positions.device
        if (
            capacity
            * (self.keep_count + max(target._generation_kv_capacity_headroom, self.draft_tail))
            >= 2**31
        ):
            raise ValueError("KV compaction offsets exceed the int32 range")

        # One upload for three lengths, three cumulative offsets and optional SWA destinations.
        shape = (6 + int(self.window is not None), capacity + 1)
        self.host = reserve_rows(*shape, dtype=torch.int32, device="cpu", fill=0)
        self.lengths_and_offsets = self.host.numpy()
        self.device_rows = rows = reserve_rows(*shape, dtype=torch.int32, device=device, fill=0)
        self.logical_lengths = rows[0, :capacity]
        self.source_lengths = rows[1, :capacity]
        self.prompt_lengths = rows[2, :capacity]
        self.swa_bases = rows[6, :capacity] if self.window is not None else None

        self.snapshots = []
        self.params = []
        self.copy_indices = torch.arange(
            capacity, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
        )
        for cache in (target, draft):
            if cache is None:
                continue
            shape = (cache.num_pools, capacity, 2, cache.max_blocks_per_seq)
            staging = reserve_rows(*shape, dtype=torch.int32, device="cpu")
            if not cache.uses_device_page_table:
                _check_page_table_is_gpu_addressable(host_rows=staging, copy_idx=self.copy_indices)
            offsets = reserve_rows(*shape, dtype=torch.int32, device=device)
            self.snapshots.append((cache, staging, offsets))
            if cache is target:
                self.block_offsets = offsets
            self.params.append(
                build_compaction_params(
                    layout if cache is target else build_kv_layout(cache),
                    block_offsets=offsets,
                    kept_ordinals=kept_positions,
                    source_lengths=self.source_lengths,
                    dense_destination_bases=self.prompt_lengths,
                    dense_move_offsets=rows[3] if cache is target else rows[5],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    swa_move_offsets=rows[4] if cache is target else None,
                    swa_destination_bases=self.swa_bases if cache is target else None,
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
        logical, sources, prompts, dense, swa, draft = host[:6]
        ids = []
        tail_tokens = 0
        for i, item in enumerate(batch):
            request = item.request
            ids.append(request.py_request_id)
            logical[i] = item.source_length + int(request.py_num_compressed_tokens)
            sources[i] = item.source_length
            prompts[i] = request.py_prompt_len
            tail_tokens += item.target_tail_length
            dense[i + 1] = (i + 1) * self.keep_count + tail_tokens
            if self.window is not None:
                swa[i + 1] = (i + 1) * self.window + tail_tokens
                host[6, i] = int(request.py_prompt_len) + self.keep_count - self.window
            if item.draft_cache is not None:
                draft[i + 1] = (i + 1) * (self.keep_count + self.draft_tail)
        n = len(batch)
        host[:3, n:] = 0
        if self.window is not None:
            host[6, n:] = 0
        host[3:6, n + 1 :] = host[3:6, n : n + 1]  # Repeated offsets leave padded rows empty.

        try:
            for cache, staging, offsets in self.snapshots:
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
                        self.copy_indices[:n],
                        cache.index_scales,
                        cache.kv_offset,
                        stream.cuda_stream,
                    )
            CUASSERT(
                cudart.cudaMemcpyAsync(
                    self.device_rows.data_ptr(),
                    self.host.data_ptr(),
                    self.host.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream.cuda_stream,
                )
            )
        finally:
            self.host_copy_done.record(stream)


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
    mla_args: Optional[
        Tuple[torch.Tensor, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None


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
    if "mla_planes" in layout and params.decision_rows != 1:
        raise ValueError("MLA requires one row of kept positions per request")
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
    if "mla_planes" in layout:
        planes, width = layout["mla_planes"]
        params.mla_args = (
            planes,
            width,
            first_pool.shape[3],
            block_offsets,
            dense_move_indices,
            dense_move_offsets,
            dense_destination_bases,
        )
        return params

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
    params: Sequence[CompactionParams],
    request_count: int,
    *,
    positions: Optional[torch.Tensor] = None,
) -> None:
    """Pack each cache's move sources and fire its native compacts, in order
    (pure mover: the caller owns the decision rows and the round's completion ordering).
    ``request_count`` only sizes the Triton pack grid; the native op takes the batch
    from the page-table view's row count and validates the companion tensors against it."""
    # One launch per (cache, pool group); each launch covers every layer in the group.
    for cache_params in params:
        operands = cache_params.pack_args
        if positions is not None:
            operands = (positions, *operands[1:])
        _pack_move_sources_kernel[(request_count, cache_params.decision_rows)](
            *operands, **cache_params.pack_constexprs
        )
        if cache_params.mla_args is not None:
            compact_mla(*cache_params.mla_args, request_count)
        for args in cache_params.compact_args:
            torch.ops.trtllm.sparse_kv_cache_compact_layers(*args)
