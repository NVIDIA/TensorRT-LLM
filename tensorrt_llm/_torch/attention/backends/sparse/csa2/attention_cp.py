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
local rows. A Decoder replay phase instead writes each layer's own rows
natively and publishes all its SWA layers at the phase end
(``publish_deferred_swa_rows``): within the phase only the rank owning a
request's tail reads its replayed rows.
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
# Output rows per owner-keys program; each one scans the batch's requests in chunks.
_OWNER_BLOCK = 128
_OWNER_CHUNK = 64

_SEND_SLOTS: dict[torch.device, torch.Tensor] = {}


def _send_slots(capacity: int, device: torch.device) -> torch.Tensor:
    """int64 ``arange(capacity)`` send-row slots, a view of one cached tensor per device.

    Attention CP runs eagerly (it rejects CUDA graphs), so a tensor replaced by a longer
    one is freed in stream order, after the launches that read it.
    """
    slots = _SEND_SLOTS.get(device)
    if slots is None or slots.numel() < capacity:
        size = max(capacity, 2 * (0 if slots is None else slots.numel()))
        slots = _SEND_SLOTS[device] = torch.arange(size, dtype=torch.int64, device=device)
    return slots[:capacity]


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

    @triton.jit
    def layer_slots_kernel(
        keys_ptr,
        tables_ptr,
        page_size,
        floors_ptr,
        slots_ptr,
        n,
        HAS_FLOORS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        layer = tl.program_id(1)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        table = tables_ptr + 4 * layer
        pages_ptr = tl.load(table).to(tl.pointer_type(tl.int32))
        pages_stride = tl.load(table + 1)
        num_requests = tl.load(table + 2)
        num_columns = tl.load(table + 3)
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
        tl.store(slots_ptr + layer.to(tl.int64) * n + offs, slots, mask=mask)

    @triton.jit
    def owner_keys_kernel(
        kv_lens_ptr,
        query_lengths_ptr,
        query_base_ptr,
        source_base_ptr,
        source_lengths_ptr,
        main_slots_ptr,
        publishing_ptr,
        keys_ptr,
        num_requests,
        rows,
        capacity,
        ratio,
        BLOCK: tl.constexpr,
        CHUNK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        found = tl.zeros([BLOCK], dtype=tl.int1)
        request = tl.zeros([BLOCK], dtype=tl.int64)
        before = tl.zeros([BLOCK], dtype=tl.int64)
        first_group = tl.zeros([BLOCK], dtype=tl.int64)
        running = tl.sum(tl.zeros([CHUNK], dtype=tl.int64), 0)
        for chunk in range(0, num_requests, CHUNK):
            r = chunk + tl.arange(0, CHUNK)
            in_r = r < num_requests
            lengths = tl.load(query_lengths_ptr + r, mask=in_r, other=0).to(tl.int64)
            starts = tl.load(kv_lens_ptr + r, mask=in_r, other=0).to(tl.int64) - lengths
            source_start = (
                tl.load(source_base_ptr + r, mask=in_r, other=0).to(tl.int64)
                + starts
                - tl.load(query_base_ptr + r, mask=in_r, other=0).to(tl.int64)
            )
            source_end = source_start + tl.load(source_lengths_ptr + r, mask=in_r, other=0)
            # Floor division: integer division here truncates toward zero.
            low = source_start // ratio
            low = tl.where((source_start % ratio != 0) & (source_start < 0), low - 1, low)
            high = source_end // ratio
            high = tl.where((source_end % ratio != 0) & (source_end < 0), high - 1, high)
            counts = tl.where(in_r, high - low, 0)
            cumulative = running + tl.cumsum(counts, 0)
            exclusive = cumulative - counts
            # Row k is request j's when exclusive[j] <= k < cumulative[j]: at most one j.
            hit = (exclusive[None, :] <= offs[:, None]) & (offs[:, None] < cumulative[None, :])
            found |= tl.sum(hit.to(tl.int32), 1) > 0
            request += tl.sum(tl.where(hit, r[None, :], 0), 1)
            before += tl.sum(tl.where(hit, exclusive[None, :], 0), 1)
            first_group += tl.sum(tl.where(hit, low[None, :], 0), 1)
            running += tl.sum(counts, 0)
        groups = first_group + offs - before
        valid = found & (offs < rows) & (groups >= 0)
        valid &= tl.load(main_slots_ptr + offs, mask=valid, other=-1) >= 0
        valid &= tl.load(publishing_ptr + request, mask=valid, other=0) != 0
        mask = offs < capacity
        tl.store(keys_ptr + 2 * offs, tl.where(valid, request, -1).to(tl.int32), mask=mask)
        tl.store(keys_ptr + 2 * offs + 1, tl.where(valid, groups, -1).to(tl.int32), mask=mask)

    @triton.jit
    def layer_rows_kernel(
        pools_ptr,
        slots_ptr,
        slots_stride,
        rows_ptr,
        valid_rows,
        layers,
        width,
        SCATTER: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        # Program (row, layer) moves packed row ``rows[row, layer]`` to or from
        # ``pools[layer][slots[layer, row]]``. Rows at or past ``valid_rows`` and
        # rows whose slot is -1 do not move; a gather zero-fills them.
        row = tl.program_id(0).to(tl.int64)
        layer = tl.program_id(1).to(tl.int64)
        slot = tl.load(slots_ptr + layer * slots_stride + row, mask=row < valid_rows, other=-1)
        valid = slot >= 0
        pool = tl.load(pools_ptr + 2 * layer).to(tl.pointer_type(tl.uint8))
        stride = tl.load(pools_ptr + 2 * layer + 1)
        cols = tl.arange(0, BLOCK_W)
        in_row = cols < width
        cache = pool + tl.maximum(slot, 0) * stride + cols
        packed = rows_ptr + (row * layers + layer) * width + cols
        if SCATTER:
            tl.store(cache, tl.load(packed, mask=in_row & valid), mask=in_row & valid)
        else:
            tl.store(packed, tl.load(cache, mask=in_row & valid, other=0), mask=in_row)

    return (
        query_keys_kernel,
        paged_slots_kernel,
        layer_slots_kernel,
        owner_keys_kernel,
        layer_rows_kernel,
    )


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


def paged_slots_by_layer(
    keys: torch.Tensor,
    tables: torch.Tensor,
    page_size: int,
    floors: torch.Tensor | None = None,
) -> torch.Tensor:
    """int64 ``[layers, keys]``: ``paged_slots`` through every layer's page table, in one launch.

    ``tables`` is the device int64 ``[layers, 4]`` table of (pointer, row stride, rows,
    columns) of each layer's int32 ``[requests, columns]`` page table with unit column
    stride; a zero row resolves every key to -1.
    """
    keys = keys.contiguous()
    slots = torch.empty((tables.shape[0], keys.shape[0]), dtype=torch.int64, device=keys.device)
    if slots.numel():
        _kernels()[2][(_grid(keys.shape[0]), tables.shape[0])](
            keys,
            tables,
            page_size,
            tables if floors is None else floors,
            slots,
            keys.shape[0],
            HAS_FLOORS=floors is not None,
            BLOCK=_BLOCK,
        )
    return slots


_POOL_TABLES: dict[tuple[tuple[int, int], ...], torch.Tensor] = {}


def _pool_table(pools: list[torch.Tensor]) -> torch.Tensor:
    """Device int64 ``[pools, 2]`` (base address, row stride) of ``[rows, width]`` byte pools.

    Cached per pool set: the cache pools keep their storage for the manager's lifetime.
    """
    key = tuple((pool.data_ptr(), pool.stride(0)) for pool in pools)
    table = _POOL_TABLES.get(key)
    if table is None:
        if any(pool.element_size() != 1 or pool.stride(1) != 1 for pool in pools):
            raise ValueError(
                "Attention-CP packed pools must hold byte rows with unit column stride"
            )
        table = _POOL_TABLES[key] = torch.tensor(key, dtype=torch.int64).to(pools[0].device)
    return table


def _layer_rows(
    pools: list[torch.Tensor], slots: torch.Tensor, rows: torch.Tensor, n: int, scatter: bool
) -> None:
    width = rows.shape[2]
    if any(pool.shape[1] != width for pool in pools):
        raise ValueError("Attention-CP packed rows must match every pool's width")
    if not (slots.is_contiguous() and rows.is_contiguous()):
        raise ValueError("Attention-CP layer rows and slots must be contiguous")
    if n and pools:
        _kernels()[4][(n, len(pools))](
            _pool_table(pools),
            slots,
            slots.shape[1],
            rows,
            slots.shape[1],
            len(pools),
            width,
            SCATTER=scatter,
            BLOCK_W=1 << (width - 1).bit_length(),
        )


def gather_layer_rows(pools: list[torch.Tensor], slots: torch.Tensor, n: int) -> torch.Tensor:
    """uint8 ``[n, layers, width]``: row ``i`` of layer ``j`` is ``pools[j][slots[j, i]]``.

    ``slots`` is contiguous int64 ``[layers, rows]`` with ``rows <= n``; rows past
    it and rows whose slot is -1 are zero.
    """
    shape = (n, len(pools), pools[0].shape[1])
    if slots.shape[1] == 0:
        return torch.zeros(shape, dtype=torch.uint8, device=slots.device)
    rows = torch.empty(shape, dtype=torch.uint8, device=slots.device)
    _layer_rows(pools, slots, rows, n, scatter=False)
    return rows


def scatter_layer_rows(pools: list[torch.Tensor], slots: torch.Tensor, rows: torch.Tensor) -> None:
    """Write ``rows[i, j]`` into ``pools[j][slots[j, i]]`` for every slot that is not -1.

    ``rows`` is contiguous uint8 ``[n, layers, width]`` and ``slots`` contiguous
    int64 ``[layers, n]``.
    """
    _layer_rows(pools, slots, rows, rows.shape[0], scatter=True)


def owner_keys(
    capacity: int,
    rows: int,
    ratio: int,
    kv_lens: torch.Tensor,
    query_lengths: torch.Tensor,
    query_base: torch.Tensor,
    source_base: torch.Tensor,
    source_lengths: torch.Tensor,
    main_slots: torch.Tensor,
    publishing: torch.Tensor,
) -> torch.Tensor:
    """``[capacity, 2]`` int32 ``(request, compressed position)`` keys of a KV owner's output rows.

    Request ``r``'s source rows start at ``s = source_base + kv_lens - query_lengths -
    query_base`` and complete the compressed groups ``floor(s / ratio)`` up to
    ``floor((s + source_lengths) / ratio)``; output row ``k < rows`` is the ``k``-th of
    these groups over the batch, in request order. Rows without a main write slot or of
    entries this rank does not publish, negative groups and the padding carry ``-1``.
    """
    keys = torch.empty((capacity, 2), dtype=torch.int32, device=main_slots.device)
    if capacity:
        _kernels()[3][((capacity + _OWNER_BLOCK - 1) // _OWNER_BLOCK,)](
            kv_lens,
            query_lengths,
            query_base,
            source_base,
            source_lengths,
            main_slots,
            publishing,
            keys,
            query_lengths.numel(),
            rows,
            capacity,
            ratio,
            BLOCK=_OWNER_BLOCK,
            CHUNK=_OWNER_CHUNK,
        )
    return keys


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
    send_slots = _send_slots(capacity, device)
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


def publish_deferred_swa_rows(metadata: CSA2TrtllmMetadata, layers: list[int], rows: int) -> None:
    """Publish the SWA rows a Decoder replay phase wrote, every layer in one collective.

    Within the phase only the rank owning a request's tail reads its replayed
    rows, so each of ``layers`` wrote this rank's ``rows`` query rows natively
    (``begin_attention_cp_swa_deferral``). Every rank of the group calls this
    once at the phase end, with the same layers, including ranks without rows:
    the rows are read back from this rank's cache, all-gathered with their keys
    and scattered into every replica.
    """
    from tensorrt_llm._torch.distributed.ops import allgather

    capacity = max(metadata.all_rank_num_tokens)
    if capacity == 0:
        return
    manager = metadata.kv_cache_manager
    pools = [manager.get_swa_buffer(layer) for layer in layers]
    if rows:
        metadata._ensure_swa_slots()
        local_slots = torch.stack([metadata.csa2_swa_write_slots[layer][:rows] for layer in layers])
    else:
        local_slots = torch.empty(
            (len(layers), 0), dtype=torch.int64, device=metadata.kv_lens_cuda.device
        )
    send = gather_layer_rows(pools, local_slots, capacity)
    keys = metadata.attention_cp_query_keys(rows, capacity)
    gathered, group_keys = allgather([send.view(capacity, -1), keys], metadata.mapping, dim=0)
    slots = metadata.attention_cp_swa_slots_by_layer(layers, group_keys).contiguous()
    scatter_layer_rows(pools, slots, gathered.contiguous().view(-1, *send.shape[1:]))
    if _consistency_check_enabled():
        for layer, pool, layer_slots in zip(layers, pools, slots):
            _check_replicas(
                metadata,
                f"layer {layer} SWA",
                group_keys,
                layer_slots,
                pool[layer_slots.clamp_min(0)],
            )
