# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""The merge of the last wave of work tiles of the PLP attention kernels.

When the output tiles do not fill a whole number of waves of CTAs, the CTAs of the last wave
split its tiles' keys among them and write partial rows (unnormalized sums, their denominator
and softmax reference); the kernel of this module merges them into the output."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.typing import Float32, Int32, Int64

from ..constants import HEAD_DIM, PACKED_QUERY_ROWS_PER_HEAD, PARTIAL_ROW_PITCH, TILE

MERGE_WARPS = 4


@cute.jit
def _partial_row(partials, offset):
    return partials.iterator + cute.assume(offset, divby=8)


@cute.jit
def _read_partial_stats(partials, offset):
    pointer = _partial_row(partials, offset) + HEAD_DIM
    stats = cute.make_tensor(cute.recast_ptr(pointer, dtype=Float32), cute.make_layout(4))
    values = cute.make_rmem_tensor(4, Float32)
    values.store(stats.load())
    return values[0], values[1], values[2]


@cute.kernel
def _merge_tail(
    partials: cute.Tensor,
    v_scale: cute.Tensor,
    v_center,
    out: cute.Tensor,
    queries: Int32,
    query_tiles: cutlass.Constexpr[int],
    heads_q: cutlass.Constexpr[int],
    heads_k: cutlass.Constexpr[int],
    full_ctas: cutlass.Constexpr[int],
    tail_ctas: cutlass.Constexpr[int],
    splits: cutlass.Constexpr[int],
    compact: cutlass.Constexpr[bool],
    channel_scale: cutlass.Constexpr[bool],
):
    row_block, tail, _ = cute.arch.block_idx()
    local_row = row_block * MERGE_WARPS + cute.arch.warp_idx()
    work = full_ctas + tail
    row = (work % query_tiles) * (2 * TILE) + local_row
    query_head = work // query_tiles
    if cutlass.const_expr(compact):
        regular_tiles = query_tiles * heads_q
        if work >= regular_tiles:
            row = query_tiles * (2 * TILE) + local_row % PACKED_QUERY_ROWS_PER_HEAD
            query_head = (work - regular_tiles) * (
                heads_q // heads_k
            ) + local_row // PACKED_QUERY_ROWS_PER_HEAD
    if row < queries:
        # query_head counts (batch, query head) pairs: its KV head and output row likewise.
        kv_head = query_head // (heads_q // heads_k)
        batch_index = query_head // heads_q
        head_in_batch = query_head - batch_index * heads_q
        channel = 4 * cute.arch.lane_idx()
        reference = cute.make_rmem_tensor(splits, Float32)
        sums = cute.make_rmem_tensor(splits, Float32)
        scale_to_octaves = Float32(0.0)
        max_reference = -Float32.inf
        row_offset = (tail * (2 * TILE) + local_row) * PARTIAL_ROW_PITCH
        part_stride = tail_ctas * (2 * TILE) * PARTIAL_ROW_PITCH
        for split in cutlass.range_constexpr(splits):
            denominator, row_reference, reference_scale = _read_partial_stats(
                partials, row_offset + split * part_stride
            )
            sums[split] = denominator
            reference[split] = row_reference
            max_reference = cute.arch.fmax(max_reference, row_reference)
            if cutlass.const_expr(split == 0):
                scale_to_octaves = reference_scale

        numerators = cute.make_rmem_tensor(4, Float32)
        numerators.fill(0.0)
        den = Float32(0.0)
        for split in cutlass.range_constexpr(splits):
            row_ptr = _partial_row(partials, row_offset + split * part_stride)
            values = cute.make_tensor(row_ptr + cute.assume(channel, divby=4), cute.make_layout(4))
            weight = cute.math.exp2(
                (reference[split] - max_reference) * scale_to_octaves, fastmath=True
            )
            numerators.store(numerators.load() + values.load().to(Float32) * weight)
            den = den + weight * sums[split]

        if cutlass.const_expr(channel_scale or v_center is not None):
            value_offset = cute.assume(kv_head * HEAD_DIM + channel, divby=4)
        if cutlass.const_expr(channel_scale):
            scale = cute.make_tensor(v_scale.iterator + value_offset, cute.make_layout(4))
        else:
            scale = Float32(v_scale[kv_head])
        out_row = Int64(batch_index) * queries + Int64(row)
        out_offset = (out_row * heads_q + head_in_batch) * HEAD_DIM + channel
        output = cute.make_tensor(
            out.iterator + cute.assume(out_offset, divby=4), cute.make_layout(4)
        )
        if cutlass.const_expr(channel_scale):
            result = numerators.load() * (Float32(1.0) / den) * scale.load()
        else:
            result = numerators.load() * (scale / den)
        if cutlass.const_expr(v_center is not None):
            center = cute.make_tensor(v_center.iterator + value_offset, cute.make_layout(4))
            result = result + center.load()
        output.store(result.to(cutlass.BFloat16))


@cute.jit
def launch_merge_tail(
    partials: cute.Tensor,
    v_scale: cute.Tensor,
    v_center,
    out: cute.Tensor,
    queries: Int32,
    stream: cuda.CUstream,
    query_tiles: cutlass.Constexpr[int],
    heads_q: cutlass.Constexpr[int],
    heads_k: cutlass.Constexpr[int],
    full_ctas: cutlass.Constexpr[int],
    tail_ctas: cutlass.Constexpr[int],
    splits: cutlass.Constexpr[int],
    compact: cutlass.Constexpr[bool],
    channel_scale: cutlass.Constexpr[bool],
):
    """Merge the partial rows of the last wave of work tiles (`tail_config`) into `out`
    (BF16).

    `v_scale` holds one FP32 scale of the values per KV head, or one per KV head and channel
    (`[KV heads, 128]`) with `channel_scale`. `v_center` holds the FP32 centers of the values
    (`[KV heads, 128]`), which the merge adds back; None when the values are not centered.
    `compact`: the query tail is packed."""
    _merge_tail(
        partials,
        v_scale,
        v_center,
        out,
        queries,
        query_tiles,
        heads_q,
        heads_k,
        full_ctas,
        tail_ctas,
        splits,
        compact,
        channel_scale,
    ).launch(
        grid=((2 * TILE) // MERGE_WARPS, tail_ctas, 1),
        block=(32 * MERGE_WARPS, 1, 1),
        stream=stream,
    )
