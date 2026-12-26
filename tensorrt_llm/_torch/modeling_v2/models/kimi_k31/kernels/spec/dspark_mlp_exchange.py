# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank DSpark MLP column exchanges using the generation tray's KDA workspace."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from ..comm.kda_verify_exchange import Peers, _publish
from ..comm.lamport_ar import ld_v4, st_v4

DRAFT_COLUMN_BLOCKS = 64
_THREADS = 128


@cute.kernel
def _exchange_mlp_columns_kernel(
    source: Int64,
    destinations: Peers,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    owner_rows: Int32,
    columns: cutlass.Constexpr[int],
    replicate: cutlass.Constexpr[bool],
):
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    vectors_per_row = columns // 8
    for vector in cutlass.range(
        block * _THREADS + thread,
        4 * owner_rows * vectors_per_row,
        DRAFT_COLUMN_BLOCKS * _THREADS,
        unroll=1,
    ):
        row = vector // vectors_per_row
        column = vector % vectors_per_row
        words = ld_v4(source + Int64(vector) * 16)
        if cutlass.const_expr(replicate):
            offset = Int64((row * 4 + rank) * vectors_per_row + column) * 16
            for peer in cutlass.range_constexpr(4):
                st_v4(destinations[peer] + offset, *words)
        else:
            owner = row // owner_rows
            destination = destinations[0]
            for peer in cutlass.range_constexpr(1, 4):
                if owner == peer:
                    destination = destinations[peer]
            offset = Int64(((row % owner_rows) * 4 + rank) * vectors_per_row + column) * 16
            st_v4(destination + offset, *words)
    cute.arch.barrier()
    _publish(flags, local_flags, rank, block, thread)


@cute.jit
def _exchange_mlp_columns(
    source: Int64,
    destinations: Peers,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    owner_rows: Int32,
    columns: cutlass.Constexpr[int],
    replicate: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    _exchange_mlp_columns_kernel(
        source, destinations, flags, local_flags, rank, owner_rows, columns, replicate
    ).launch(grid=(DRAFT_COLUMN_BLOCKS, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@functools.cache
def _compiled(device: torch.device, replicate: bool):
    addr = Int64(1 << 20)
    return cute.compile(
        _exchange_mlp_columns,
        addr,
        (addr,) * 4,
        (addr,) * 4,
        addr,
        Int32(0),
        Int32(0),
        3584 if replicate else 1792,
        replicate,
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def _receive_view(output: torch.Tensor, rows: int, replicate: bool) -> torch.Tensor:
    """Keep down-projection inputs and their concurrently written outputs disjoint."""
    intermediate_size = 4 * rows * 14336
    storage = output.view(-1)
    if replicate:
        return storage[:intermediate_size].view(4 * rows, 14336)
    return storage[intermediate_size : intermediate_size + rows * 7168].view(rows, 7168)


def exchange_mlp_columns(
    group, shard: torch.Tensor, owner_rows: int, *, replicate: bool
) -> torch.Tensor:
    """Replicate activated columns for the full-K down GEMM, or return its columns to each owner."""
    result = _receive_view(group.output, owner_rows, replicate)
    byte_offset = (result.storage_offset() - group.output.storage_offset()) * result.element_size()
    destinations = tuple(Int64(p + byte_offset) for p in group.output_handle.buffer_ptrs)
    flags = tuple(Int64(p) for p in group.draft_column_flags[0 if replicate else 1])
    _compiled(shard.device, replicate)(
        Int64(shard.data_ptr()),
        destinations,
        flags,
        flags[group.rank],
        Int32(group.rank),
        Int32(owner_rows),
        cuda.CUstream(torch.cuda.current_stream(shard.device).cuda_stream),
    )
    return result
