# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank KDA input broadcast and projection publication over symmetric memory.

Kept separate from ``kernels/comm/kda_verify_exchange.py`` because the
NVFP4 DEP path adds wide-row MXFP8 quantized broadcast and fused-prequant staging.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.kda_verify_exchange import (
    _publish,
    exchange,  # noqa: F401
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import (
    ld_v4,
    multimem_st_v4,
    st_v4,
)
from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.gemm import mxfp8_lowm_gemm as mx

Peers = tuple[Int64, Int64, Int64, Int64]


@dsl_user_op
def _multicast_scale(address, word, *, loc=None, ip=None):
    mx._asm(
        None,
        [address.ir_value(loc=loc, ip=ip), word.ir_value(loc=loc, ip=ip)],
        "multimem.st.relaxed.sys.global.f32 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )


@cute.kernel
def _publish_projection_kernel(flags: Peers, local: Int64, rank: Int32):
    thread, _, _ = cute.arch.thread_idx()
    mx._griddepcontrol_launch_dependents()
    mx._griddepcontrol_wait()
    _publish(flags, local, rank, Int32(0), thread)


@cute.jit
def _publish_projection(flags: Peers, local: Int64, rank: Int32, stream: cuda.CUstream):
    _publish_projection_kernel(flags, local, rank).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=True
    )


@functools.cache
def _compiled_projection_publication(device: torch.device):
    address = Int64(1 << 20)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    return cute.compile(_publish_projection, (address,) * 4, address, Int32(0), stream)


def publish_projection(group) -> None:
    """Publish all four producers after their full-K GEMMs drain to the row owners."""
    stream = cuda.CUstream(torch.cuda.current_stream(group.gathered.device).cuda_stream)
    _compiled_projection_publication(group.gathered.device)(
        tuple(Int64(p) for p in group.output_flags),
        Int64(group.output_flags[group.rank]),
        Int32(group.rank),
        stream,
    )


@cute.kernel
def _quantized_broadcast_kernel(
    source: Int64,
    peers: Peers,
    multicast: Int64,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    rows: Int32,
    width: cutlass.Constexpr[int],
    blocks: cutlass.Constexpr[int],
    use_multicast: cutlass.Constexpr[bool],
):
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    mx._griddepcontrol_launch_dependents()
    mx._griddepcontrol_wait()
    groups = width // 32
    stripe = rows * width
    for i in cutlass.range(block * 256 + thread, rows * groups, blocks * 256, unroll=1):
        words = []
        for vec in cutlass.range_constexpr(4):
            words.extend(ld_v4(source + Int64(i * 64 + vec * 16)))
        exp = mx._ue8m0_of_amax(mx._abs_max_bf16x32(words))
        inv = mx._bf16x2_inv_scale(exp)
        packed = []
        for vec in cutlass.range_constexpr(4):
            packed.extend(mx._quant_bf16x8_to_e4m3(*words[4 * vec : 4 * vec + 4], inv))
        offset = Int64(rank * stripe + i * 32)
        if cutlass.const_expr(use_multicast):
            multimem_st_v4(multicast + offset, *packed[:4])
            multimem_st_v4(multicast + offset + 16, *packed[4:])
        else:
            for peer in cutlass.range_constexpr(4):
                st_v4(peers[peer] + offset, *packed[:4])
                st_v4(peers[peer] + offset + 16, *packed[4:])

        row = rank * rows + i // groups
        g = i % groups
        sf = ((row // 128) * (width // 128) + g // 4) * 512
        sf += (row % 32) * 16 + (row % 128 // 32) * 4
        pair = exp | (cute.arch.shuffle_sync_bfly(exp, offset=1) << 8)
        word = pair | (cute.arch.shuffle_sync_bfly(pair, offset=2) << 16)
        if g % 4 == 0:
            offset = Int64(4 * stripe + sf)
            if cutlass.const_expr(use_multicast):
                _multicast_scale(multicast + offset, word)
            else:
                for peer in cutlass.range_constexpr(4):
                    ptr = cute.make_ptr(
                        Int32, peers[peer] + offset, cute.AddressSpace.gmem, assumed_align=4
                    )
                    cute.arch.store(ptr, word)
    if cutlass.const_expr(use_multicast):
        # The GEMM reads the multicast stores through the local unicast mapping.
        mx._asm(None, [], "fence.proxy.alias;", "~{memory}")
    cute.arch.barrier()
    _publish(flags, local_flags, rank, block, thread)


@cute.jit
def _quantized_broadcast(
    source: Int64,
    peers: Peers,
    multicast: Int64,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    rows: Int32,
    width: cutlass.Constexpr[int],
    blocks: cutlass.Constexpr[int],
    use_multicast: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    _quantized_broadcast_kernel(
        source, peers, multicast, flags, local_flags, rank, rows, width, blocks, use_multicast
    ).launch(grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)


@functools.cache
def _compiled_quantized_broadcast(device, width, blocks, multicast):
    addr = Int64(1 << 20)
    return cute.compile(
        _quantized_broadcast,
        addr,
        (addr,) * 4,
        addr,
        (addr,) * 4,
        addr,
        Int32(0),
        Int32(1),
        width,
        blocks,
        multicast,
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def _compiled_tray_projection(total, columns, width, split_k, tile, panels, rows_per_owner):
    tiles = (total + tile - 1) // tile
    # DEP40 k5 broadcasts 72 rows into one tile. Six activation stages
    # leave space for eight weight stages with the same full-K reduction.
    narrow = panels and rows_per_owner == 18 and tile == 96
    tactic = mx._build_mid_tactic(
        total, columns, width, split_k, mma_n=tile, m_tiles=tiles, bs=6 if narrow else 4
    )
    if panels:
        tactic = mx.panel_tactic(tactic, columns, width)
    return mx._compiled_mid_kernel(columns, width, tactic, True, True, rows_per_owner)


def project_tray_rows(x, weight, scale, out, group, split_k, blocks, tile=None, owner_ptrs=None):
    """Quantize each row once and run the owner's full-K contraction for all four batches
    (``tile``: the GEMM's token tile, 96, 128 or 256; None: the tray's choice)."""
    rows, width = x.shape
    total, columns = out.shape
    multicast = group.input_handle.multicast_ptr
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    _compiled_quantized_broadcast(x.device, width, blocks, bool(multicast))(
        Int64(x.data_ptr()),
        tuple(Int64(p) for p in group.input_ptrs),
        Int64(multicast),
        tuple(Int64(p) for p in group.input_flags),
        Int64(group.input_flags[group.rank]),
        Int32(group.rank),
        Int32(rows),
        stream,
    )
    if tile is None:
        tile = 128 if (width == 12288 and rows <= 160) or (width == 7168 and rows == 96) else 256
    storage = group.gathered.view(torch.uint8)
    end = total * width
    rows_per_owner = rows if (owner_ptrs is not None and split_k == 1) else 0
    _compiled_tray_projection(
        total, columns, width, split_k, tile, mx.is_weight_panels(weight), rows_per_owner
    )(
        mx._gmem_ptr(cutlass.Float8E4M3FN, weight),
        mx._gmem_ptr(cutlass.Float8E4M3FN, storage),
        mx._gmem_ptr(cutlass.Uint8, storage[end:]),
        mx._gmem_ptr(cutlass.Uint8, scale),
        mx._gmem_ptr(
            Int64 if rows_per_owner else cutlass.BFloat16, owner_ptrs if rows_per_owner else out
        ),
        Int32(total),
        stream,
    )
