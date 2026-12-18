# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Four-rank KDA input broadcast and projection publication over symmetric memory."""

from __future__ import annotations

import functools
from collections.abc import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from tensorrt_llm._torch.modeling_v2.models.kimi_k31.kernels.comm.lamport_ar import ld_v4, st_v4

Peers = tuple[Int64, Int64, Int64, Int64]


@cute.kernel
def _exchange_kernel(
    source: Int64,
    destinations: Peers,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    vectors: Int32,
    slot_vectors: Int32,
    blocks: cutlass.Constexpr[int],
    broadcast: cutlass.Constexpr[bool],
) -> None:
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(broadcast):
        for vec in cutlass.range(block * 128 + thread, vectors, blocks * 128, unroll=1):
            words = ld_v4(source + Int64(vec) * 16)
            offset = Int64(rank * slot_vectors + vec) * 16
            for peer in cutlass.range_constexpr(4):
                st_v4(destinations[peer] + offset, *words)
        cute.arch.barrier()

    _publish(flags, local_flags, rank, block, thread)


@cute.jit
def _publish(flags: Peers, local_flags: Int64, rank: Int32, block: Int32, thread: Int32):
    # Each block publishes its stripe to the corresponding block on each peer.
    if (thread < 4) & (thread != rank):
        dest = flags[0]
        for peer in cutlass.range_constexpr(1, 4):
            if thread == peer:
                dest = flags[peer]
        send = (
            cute.make_ptr(Int32, dest, cute.AddressSpace.gmem, assumed_align=4) + block * 4 + rank
        )
        recv = (
            cute.make_ptr(Int32, local_flags, cute.AddressSpace.gmem, assumed_align=4)
            + block * 4
            + thread
        )
        cute.arch.store(send, Int32(1), sem="release", scope="sys")
        while cute.arch.load(recv, Int32, sem="acquire", scope="sys") == 0:
            pass
        cute.arch.store(recv, Int32(0), sem="relaxed", scope="sys")


@cute.jit
def _exchange(
    source: Int64,
    destinations: Peers,
    flags: Peers,
    local_flags: Int64,
    rank: Int32,
    vectors: Int32,
    slot_vectors: Int32,
    blocks: cutlass.Constexpr[int],
    broadcast: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
) -> None:
    _exchange_kernel(
        source, destinations, flags, local_flags, rank, vectors, slot_vectors, blocks, broadcast
    ).launch(grid=(blocks, 1, 1), block=(128 if broadcast else 32, 1, 1), stream=stream)


@functools.cache
def _compiled(device: torch.device, blocks: int, broadcast: bool) -> Callable[..., None]:
    addr = Int64(1 << 20)
    stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    return cute.compile(
        _exchange,
        addr,
        (addr,) * 4,
        (addr,) * 4,
        addr,
        Int32(0),
        Int32(1),
        Int32(1),
        blocks,
        broadcast,
        stream,
    )


def exchange(
    x: torch.Tensor,
    destinations: tuple[int, ...],
    flags: tuple[int, ...],
    rank: int,
    blocks: int,
    *,
    broadcast: bool,
    slot_vectors: int | None = None,
) -> None:
    """Publish raw input vectors or signal that the local BF16 projection is complete."""
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    _compiled(x.device, blocks, broadcast)(
        Int64(x.data_ptr()),
        tuple(Int64(p) for p in destinations),
        tuple(Int64(p) for p in flags),
        Int64(flags[rank]),
        Int32(rank),
        Int32(x.numel() // 8),
        Int32(x.numel() // 8 if slot_vectors is None else slot_vectors),
        stream,
    )
