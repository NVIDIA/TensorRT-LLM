# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention-CP cache publication: every rank keeps a byte-identical CSA2 cache replica.

Each rank quantizes the cache rows its own queries produce into packed send
rows, the attention-CP group all-gathers them in one collective, and every rank
scatters all of them, its own included, into its replica. A row carries its
``(request, position)`` key; receivers resolve it through their own page
tables, so no physical slot crosses ranks. Send buffers are padded to the
group's largest row count, and padding rows carry key ``-1`` and never write.

Every rank of the group must call ``publish_cache_rows`` once for each
attention layer it would publish, in the same order, including ranks without
local rows.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING, NamedTuple

import torch

from .quantization import (
    INDEX_DATA_BYTES,
    INDEX_PAGE_ROWS,
    INDEX_SCALE_BYTES,
    _fused_queries,
    _fused_rows,
    _query_outputs,
    _transform_kwargs,
    apply_row_transform,
    pack_index_queries_split,
    pack_rows,
    read_index_rows,
)

if TYPE_CHECKING:
    from .metadata import CSA2TrtllmMetadata

_SWA_ROW_BYTES = 528
_MAIN_ROW_BYTES = 288
_INDEX_ROW_BYTES = INDEX_DATA_BYTES + INDEX_SCALE_BYTES


class GlobalRows(NamedTuple):
    """A KV owner's compressed rows: BF16 ``[rows, 512]`` main and ``[rows, 128]`` index."""

    owner: int
    main: torch.Tensor
    index: torch.Tensor
    main_transform: object
    index_transform: object


def _send_rows(
    send_slots: torch.Tensor, values: torch.Tensor, cache_format: str, transform, jobs, width: int
):
    """Allocate one send row per ``send_slots`` entry and queue (or run) the quantization of
    ``values`` into the leading rows.

    Queued jobs hold raw pointers, so ``send_slots`` must stay alive until they launch.
    """
    from .kernel import row_job

    send = torch.empty((send_slots.numel(), width), dtype=torch.uint8, device=values.device)
    rows = values.shape[0]
    if rows == 0:
        return send
    slots = send_slots[:rows]
    if _fused_rows(send, slots, values):
        jobs.append(row_job(send, slots, values, cache_format, **_transform_kwargs(transform)))
    else:
        send[:rows].copy_(pack_rows(apply_row_transform(values, transform), cache_format))
    return send


_BLOCK = 1024


@functools.cache
def _kernels():
    """One launch per call instead of a chain of eager index and mask ops, per layer."""
    import triton
    import triton.language as tl

    @triton.jit
    def query_keys_kernel(
        requests_ptr, positions_ptr, publishing_ptr, keys_ptr, rows, capacity, BLOCK: tl.constexpr
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        in_rows = offs < rows
        requests = tl.load(requests_ptr + offs, mask=in_rows, other=-1)
        publishing = tl.load(publishing_ptr + requests, mask=in_rows & (requests >= 0), other=0)
        positions = tl.load(positions_ptr + offs, mask=in_rows, other=-1)
        keep = in_rows & (publishing != 0)
        mask = offs < capacity
        tl.store(keys_ptr + 2 * offs, tl.where(keep, requests, -1).to(tl.int32), mask=mask)
        tl.store(keys_ptr + 2 * offs + 1, tl.where(keep, positions, -1).to(tl.int32), mask=mask)

    @triton.jit
    def paged_slots_kernel(
        keys_ptr,
        pages_ptr,
        pages_stride,
        num_requests,
        num_columns,
        page_size,
        floors_ptr,
        slots_ptr,
        n,
        HAS_FLOORS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        requests = tl.load(keys_ptr + 2 * offs, mask=mask, other=-1).to(tl.int64)
        positions = tl.load(keys_ptr + 2 * offs + 1, mask=mask, other=-1).to(tl.int64)
        columns = tl.maximum(positions, 0) // page_size
        valid = mask & (requests >= 0) & (requests < num_requests) & (positions >= 0)
        valid &= columns < num_columns
        physical = tl.load(pages_ptr + requests * pages_stride + columns, mask=valid, other=-1).to(
            tl.int64
        )
        valid &= physical >= 0
        if HAS_FLOORS:
            valid &= positions >= tl.load(floors_ptr + requests, mask=valid, other=0)
        slots = tl.where(valid, physical * page_size + positions % page_size, -1)
        tl.store(slots_ptr + offs, slots, mask=mask)

    return query_keys_kernel, paged_slots_kernel


def query_keys(
    capacity: int, requests: torch.Tensor, positions: torch.Tensor, publishing: torch.Tensor
) -> torch.Tensor:
    """``[capacity, 2]`` int32 ``(request, position)`` keys of the leading query rows.

    Rows of entries this rank does not publish, and the padding, carry ``-1``.
    """
    keys = torch.empty((capacity, 2), dtype=torch.int32, device=requests.device)
    if capacity:
        _kernels()[0][(_grid(capacity),)](
            requests, positions, publishing, keys, requests.numel(), capacity, BLOCK=_BLOCK
        )
    return keys


def paged_slots(
    keys: torch.Tensor,
    pages: torch.Tensor,
    page_size: int,
    floors: torch.Tensor | None = None,
) -> torch.Tensor:
    """int64 cache slots of ``(request, position)`` keys through ``[requests, columns]`` pages.

    A key is ``-1`` (never written) when its request or position is negative, its
    request is outside the table, its page is beyond the table or unmapped, or its
    position lies below the request's ``floors`` entry.
    """
    if pages.stride(1) != 1:
        pages = pages.contiguous()
    keys = keys.contiguous()
    slots = torch.empty(keys.shape[0], dtype=torch.int64, device=keys.device)
    if keys.shape[0]:
        _kernels()[1][(_grid(keys.shape[0]),)](
            keys,
            pages,
            pages.stride(0),
            pages.shape[0],
            pages.shape[1],
            page_size,
            pages if floors is None else floors,
            slots,
            keys.shape[0],
            HAS_FLOORS=floors is not None,
            BLOCK=_BLOCK,
        )
    return slots


def _grid(n: int) -> int:
    return (n + _BLOCK - 1) // _BLOCK


def _consistency_check_enabled() -> bool:
    return os.environ.get("TLLM_ATTENTION_CP_CONSISTENCY_CHECK", "0") == "1"


def _check_local_slots(label: str, keys: torch.Tensor, native: torch.Tensor, ours: torch.Tensor):
    """Raise unless the published slots of this rank's rows match the native ones."""
    published = keys[:, 0] >= 0
    if not torch.equal(torch.where(published, native, -1), torch.where(published, ours, -1)):
        raise RuntimeError(f"Attention-CP {label} slots differ from the native write slots")


def _check_replicas(metadata: CSA2TrtllmMetadata, label: str, keys, slots, rows) -> None:
    """Raise unless every rank resolved the same keys and holds the same bytes for them.

    ``rows`` are read back from this rank's cache at ``slots``; the digest is
    keyed by ``(request, position)``, so physical page numbers may differ.
    """
    from tensorrt_llm._torch.distributed.ops import allgather

    valid = slots >= 0
    key_weights = keys[:, 0].long() * 1_000_003 + keys[:, 1].long() + 2
    byte_weights = torch.arange(1, rows.shape[1] + 1, device=rows.device, dtype=torch.int64)
    digest = torch.where(valid, (rows.long() * byte_weights).sum(1) * key_weights, 0).sum()
    local = torch.stack((valid.sum(), digest)).view(1, 2)
    digests = allgather(local, metadata.mapping, dim=0).tolist()
    if any(row != digests[0] for row in digests):
        raise RuntimeError(f"Attention-CP cache replicas differ at {label}: {digests}")


def publish_cache_rows(
    metadata: CSA2TrtllmMetadata,
    layer_idx: int,
    *,
    swa: tuple[torch.Tensor, object] | None,
    global_rows: GlobalRows | None,
    index_q: torch.Tensor | None = None,
):
    """Publish one layer's cache rows of the whole attention-CP group.

    Args:
        metadata: Prepared CSA2 metadata of this rank's query rows.
        layer_idx: The publishing attention layer.
        swa: ``(values, transform)``: this rank's BF16 ``[rows, 512]`` SWA rows,
            one per local query row, or ``None`` when the layer publishes no SWA.
        global_rows: The layer's compressed KV-owner rows, or ``None``.
        index_q: Optional BF16 ``[rows, heads, 128]`` index queries, packed for
            local use only.

    Returns:
        The packed ``(data, scales)`` index queries when ``index_q`` is given.
    """
    from tensorrt_llm._torch.distributed.ops import allgather

    from .kernel import (
        quantize_scatter_jobs,
        scatter_packed_index_rows,
        scatter_packed_rows,
        split_job,
    )

    manager = metadata.kv_cache_manager
    capacity = max(metadata.all_rank_num_tokens)
    device = metadata.kv_lens_cuda.device
    # Send-row slots of every quantize job below; alive until the launch reads them.
    send_slots = torch.arange(capacity, dtype=torch.int64, device=device)
    jobs = []
    tensors = []
    if swa is not None:
        values, transform = swa
        if values.shape[0] > capacity:
            raise ValueError("Attention-CP rows exceed the exchanged group row count")
        tensors.append(_send_rows(send_slots, values, "swa", transform, jobs, _SWA_ROW_BYTES))
        # The SWA layers of one phase publish the same query rows: exchange their keys once.
        reused = metadata.attention_cp_reused_swa_keys(capacity, values.shape[0])
        if reused is None:
            swa_keys = metadata.attention_cp_query_keys(values.shape[0], capacity)
            tensors.append(swa_keys)
        else:
            swa_keys = reused[0]
    state = None
    if global_rows is not None:
        owner = global_rows.owner
        if global_rows.main.shape[0] > capacity:
            raise ValueError("Attention-CP owner rows exceed the exchanged group row count")
        tensors.append(
            _send_rows(
                send_slots,
                global_rows.main,
                "main",
                global_rows.main_transform,
                jobs,
                _MAIN_ROW_BYTES,
            )
        )
        tensors.append(
            _send_rows(
                send_slots,
                global_rows.index,
                "index",
                global_rows.index_transform,
                jobs,
                _INDEX_ROW_BYTES,
            )
        )
        owner_keys = metadata.attention_cp_owner_keys(owner, global_rows.main.shape[0], capacity)
        tensors.append(owner_keys)
        state = metadata.attention_cp_tail_state(owner)
        if state is not None:
            tensors.extend(state.send)

    packed = None
    if index_q is not None:
        if _fused_queries(index_q):
            data, scales, views = _query_outputs(index_q)
            packed = (data, scales)
            if views is not None:
                jobs.append(split_job(*views))
        else:
            packed = pack_index_queries_split(index_q)
    if jobs:
        with torch.cuda.device(device):
            quantize_scatter_jobs(jobs)
    if not tensors:
        return packed

    gathered = allgather(tensors, metadata.mapping, dim=0)
    check = _consistency_check_enabled()
    cursor = 0
    if swa is not None:
        rows = gathered[cursor]
        cursor += 1
        if reused is None:
            keys = gathered[cursor]
            cursor += 1
            metadata.remember_attention_cp_swa_keys(capacity, values.shape[0], swa_keys, keys)
        else:
            keys = reused[1]
        pool = manager.get_swa_buffer(layer_idx)
        slots = metadata.attention_cp_swa_slots(layer_idx, keys)
        scatter_packed_rows(pool, slots, rows)
        if check:
            local = values.shape[0]
            metadata._ensure_swa_slots()
            _check_local_slots(
                f"layer {layer_idx} SWA",
                swa_keys[:local],
                metadata.csa2_swa_write_slots[layer_idx][:local],
                metadata.attention_cp_swa_slots(layer_idx, swa_keys[:local]),
            )
            _check_replicas(
                metadata, f"layer {layer_idx} SWA", keys, slots, pool[slots.clamp_min(0)]
            )
    if global_rows is not None:
        main, index, keys = gathered[cursor : cursor + 3]
        cursor += 3
        main_pool = manager.get_main_buffer(global_rows.owner)
        index_pages = manager.get_index_pages(global_rows.owner)
        slots = metadata.attention_cp_owner_slots(global_rows.owner, keys)
        scatter_packed_rows(main_pool, slots, main)
        scatter_packed_index_rows(
            index_pages.view(-1),
            slots,
            index,
            INDEX_PAGE_ROWS,
            INDEX_DATA_BYTES,
            INDEX_SCALE_BYTES,
        )
        if state is not None:
            state.write(gathered[cursor : cursor + len(state.send)])
        if check:
            local = global_rows.main.shape[0]
            label = f"layer {layer_idx} owner {global_rows.owner}"
            _check_local_slots(
                label,
                owner_keys[:local],
                metadata.csa2_main_write_slots[global_rows.owner][:local],
                metadata.attention_cp_owner_slots(global_rows.owner, owner_keys[:local]),
            )
            _check_replicas(metadata, label + " main", keys, slots, main_pool[slots.clamp_min(0)])
            _check_replicas(
                metadata, label + " index", keys, slots, read_index_rows(index_pages, slots)
            )
    return packed
