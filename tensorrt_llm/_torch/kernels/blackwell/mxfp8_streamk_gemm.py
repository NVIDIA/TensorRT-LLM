# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream-K work distribution and ordered FP32 reduction for CSA2 O-B."""

from typing import NamedTuple

import cutlass
import cutlass.cute as cute

from .utils import griddepcontrol_wait


class StreamKLayout(NamedTuple):
    rows: int
    cluster_m: int
    cluster_n: int
    clusters: int
    max_planes: int
    swap_ab: bool


def streamk_column_masks(layout: StreamKLayout, cols: int, k_blocks: int) -> tuple[int, ...]:
    """Encode which column tiles have each extra fragment for a one-row Swap-AB grid."""
    tiles = (cols + layout.cluster_m - 1) // layout.cluster_m
    if not layout.swap_ab or layout.rows > layout.cluster_n or tiles > 64:
        return ()
    dp_tiles = max(0, tiles // layout.clusters - 1) * layout.clusters
    iters = (tiles - dp_tiles) * k_blocks
    masks = [0] * (layout.max_planes - 1)
    for tile in range(dp_tiles, tiles):
        start = (tile - dp_tiles) * k_blocks
        first = ((start + 1) * layout.clusters - 1) // iters
        last = ((start + k_blocks) * layout.clusters - 1) // iters
        for plane in range(last - first):
            masks[plane] |= 1 << tile
    return tuple(masks)


@cute.jit
def streamk_grid(
    m: cutlass.Int32,
    n: cutlass.Int32,
    k_blocks: cutlass.Int32,
    cluster_m: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
    clusters: cutlass.Int32,
):
    m_tiles = cute.ceil_div(m, cluster_m)
    tiles = m_tiles * cute.ceil_div(n, cluster_n)
    full_waves = max(0, tiles // clusters - 1)
    stream_iters = (tiles - full_waves * clusters) * k_blocks
    return m_tiles, full_waves, stream_iters


@cute.jit
def streamk_owner(iteration: cutlass.Int32, iters: cutlass.Int32, clusters: cutlass.Int32):
    """Inverse of the partition boundary `floor(cluster * iters / clusters)`."""
    return ((iteration + 1) * clusters - 1) // iters


@cute.jit
def streamk_tile(
    work: cutlass.Int32,
    k_blocks: cutlass.Int32,
    m_tiles: cutlass.Int32,
    dp_iters: cutlass.Int32,
    stream_start: cutlass.Int32,
    stream_end: cutlass.Int32,
    stream_iters: cutlass.Int32,
    cluster_m: cutlass.Constexpr,
    cluster_n: cutlass.Constexpr,
):
    """Return the CTA coordinates, scratch plane and K range of this tile visit."""
    bx, by, rank = cute.arch.block_idx()
    clusters = cute.arch.grid_dim()[2]
    plane = cutlass.Int32(0)
    first_k = cutlass.Int32(0)
    count = k_blocks
    tile = work // k_blocks * clusters + rank
    if work >= dp_iters:
        tail = work - dp_iters + stream_start
        first_k = tail % k_blocks
        count = min(k_blocks - first_k, stream_end - tail)
        tile = tail // k_blocks + dp_iters // k_blocks * clusters
        plane = rank - streamk_owner(tail - first_k, stream_iters, clusters)
    return (
        (tile % m_tiles * cluster_m + bx, tile // m_tiles * cluster_n + by, plane),
        first_k,
        count,
    )


@cute.kernel
def reduce_streamk(
    partials: cute.Tensor,
    output: cute.Tensor,
    n: cutlass.Int32,
    cluster_m: cutlass.Constexpr,
    column_masks: cutlass.Constexpr,
    pdl: cutlass.Constexpr,
):
    """Fold all fragments of each tile in increasing K order and round once."""
    block, row, _ = cute.arch.block_idx()
    thread = cute.arch.thread_idx()[0]
    col = (block * 128 + thread) * 4
    if col < n:
        vector = (row * n + col) // 4
        tile = col // cluster_m

        values = cute.make_rmem_tensor((4,), cutlass.Float32)
        src = cute.local_tile(partials[None, 0], (4,), (vector,))
        if cutlass.const_expr(pdl):
            griddepcontrol_wait()
        cute.autovec_copy(src, values)
        for plane in cutlass.range_constexpr(1, len(column_masks) + 1):
            if ((cutlass.Uint64(column_masks[plane - 1]) >> tile) & 1) != 0:
                extra = cute.make_rmem_tensor((4,), cutlass.Float32)
                fragment = cute.local_tile(partials[None, plane], (4,), (vector,))
                cute.autovec_copy(fragment, extra)
                values.store(values.load() + extra.load())
        rounded = cute.make_rmem_tensor((4,), cutlass.BFloat16)
        rounded.store(values.load().to(cutlass.BFloat16))
        dst = cute.local_tile(output, (4,), (vector,))
        cute.autovec_copy(rounded, dst)
