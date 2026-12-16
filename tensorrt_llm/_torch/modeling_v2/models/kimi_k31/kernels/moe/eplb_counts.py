# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sum one int32 routing histogram per NVLink peer for the online expert load balancer."""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
import torch.distributed as dist
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import make_ptr

#: Batched peer loads default on for EP2/EP9 NVFP4 context. An explicit 0 or 1 overrides
#: the model's default, including through the legacy alias. Read during reducer construction.
ENV_FAST_COUNTS = "TRTLLM_K31_EPLB_FAST_COUNTS"
_ENV_FAST_COUNTS_ALIAS = "TRTLLM_K31_NV_EPLB_FAST_COUNTS"


def batched_plan(count: int, world: int, *, default: bool = False) -> tuple[int, int] | None:
    """The batched kernel's (threads, peers loaded per batch), or None for the default kernel."""
    value = None
    env_name = ENV_FAST_COUNTS
    for name in (ENV_FAST_COUNTS, _ENV_FAST_COUNTS_ALIAS):
        raw = os.environ.get(name)
        if raw is not None:
            value = raw.strip()
            env_name = name
            break
    if value is None:
        value = "1" if default else "0"
    if value in ("", "0"):
        return None
    if value != "1":
        raise ValueError(f"{env_name} must be 0 or 1, got {value!r}")
    # One thread per expert up to 1024 threads. At 1024 threads a thread has 64 registers, so
    # 16 64-bit words are in flight per batch; 32 words fit below 1024 threads.
    threads = min(1024, -(-count // 32) * 32)
    return threads, min(world, 16 if threads > 512 else 32)


@cute.kernel
def _sum_counts(
    source: cute.Pointer,
    result: cute.Pointer,
    peer_addresses: cute.Pointer,
    ids: cute.Pointer,
    enabled: cute.Pointer,
    size: Int32,
    rank: Int32,
    from_ids: cutlass.Constexpr,
    count: cutlass.Constexpr,
    world: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    peers = cute.make_tensor(peer_addresses, cute.make_layout(world))
    inbox = cute.make_ptr(Uint64, peers[rank], cute.AddressSpace.gmem)
    counter = inbox + (2 * world * count)
    scratch = utils.SmemAllocator()
    sequence = scratch.allocate_tensor(Uint32, cute.make_layout(1), 4)
    if tid == 0:
        next_epoch = Uint32(cute.arch.load(counter, Uint64)) + Uint32(1)
        cute.arch.store(counter, Uint64(next_epoch))
        sequence[0] = next_epoch
    cute.arch.barrier()
    epoch = sequence[0]
    bank = Int32(epoch & Uint32(1)) * world * count
    src = cute.make_tensor(source, cute.make_layout(count))
    dst = cute.make_tensor(result, cute.make_layout(count))
    if cutlass.const_expr(from_ids):
        histogram = scratch.allocate_tensor(Int32, cute.make_layout(count), 16)
        for i in cutlass.range(tid, count, 256, unroll=1):
            histogram[i] = Int32(0)
        cute.arch.barrier()
        if cute.arch.load(enabled, Int32) != 0:
            for i in cutlass.range(tid, size, 256, unroll=1):
                expert = cute.arch.load(ids + i, Int32)
                if (expert >= 0) & (expert < count):
                    cute.arch.atomic_add(histogram.iterator + expert, Int32(1), scope="cta")
        cute.arch.barrier()
        for i in cutlass.range(tid, count, 256, unroll=1):
            src[i] = histogram[i]

    # Each aligned word publishes its epoch and signed payload atomically. A peer
    # cannot reuse this bank until every reader has published the intervening epoch.
    for i in cutlass.range(tid, count, 256, unroll=1):
        packet = (Uint64(epoch) << Uint64(32)) | Uint64(Uint32(src[i]))
        offset = bank + rank * count + i
        for peer in cutlass.range_constexpr(world):
            remote = cute.make_ptr(Uint64, peers[peer], cute.AddressSpace.gmem)
            cute.arch.store(remote + offset, packet, sem="relaxed", scope="sys")
    cute.arch.barrier()
    for i in cutlass.range(tid, count, 256, unroll=1):
        total = Int32(0)
        for peer in cutlass.range(world, unroll=1):
            address = inbox + bank + peer * count + i
            packet = cute.arch.load(address, Uint64, sem="relaxed", scope="sys")
            while Uint32(packet >> Uint64(32)) != epoch:
                packet = cute.arch.load(address, Uint64, sem="relaxed", scope="sys")
            total += Int32(Uint32(packet))
        dst[i] = total


@cute.kernel
def _sum_counts_batched(
    source: cute.Pointer,
    result: cute.Pointer,
    peer_addresses: cute.Pointer,
    ids: cute.Pointer,
    enabled: cute.Pointer,
    size: Int32,
    rank: Int32,
    from_ids: cutlass.Constexpr,
    count: cutlass.Constexpr,
    world: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    batch: cutlass.Constexpr,
):
    """``_sum_counts`` with ``threads`` threads and ``batch`` independent peer loads in flight.

    The epoch counter, the two banks, every published word and every address are those of
    ``_sum_counts``; only the gather issues each batch of peer loads before spinning on any.
    """
    tid, _, _ = cute.arch.thread_idx()
    peers = cute.make_tensor(peer_addresses, cute.make_layout(world))
    inbox = cute.make_ptr(Uint64, peers[rank], cute.AddressSpace.gmem)
    counter = inbox + (2 * world * count)
    scratch = utils.SmemAllocator()
    sequence = scratch.allocate_tensor(Uint32, cute.make_layout(1), 4)
    if tid == 0:
        next_epoch = Uint32(cute.arch.load(counter, Uint64)) + Uint32(1)
        cute.arch.store(counter, Uint64(next_epoch))
        sequence[0] = next_epoch
    cute.arch.barrier()
    epoch = sequence[0]
    bank = Int32(epoch & Uint32(1)) * world * count
    src = cute.make_tensor(source, cute.make_layout(count))
    dst = cute.make_tensor(result, cute.make_layout(count))
    if cutlass.const_expr(from_ids):
        histogram = scratch.allocate_tensor(Int32, cute.make_layout(count), 16)
        for i in cutlass.range(tid, count, threads, unroll=1):
            histogram[i] = Int32(0)
        cute.arch.barrier()
        if cute.arch.load(enabled, Int32) != 0:
            for i in cutlass.range(tid, size, threads, unroll=1):
                expert = cute.arch.load(ids + i, Int32)
                if (expert >= 0) & (expert < count):
                    cute.arch.atomic_add(histogram.iterator + expert, Int32(1), scope="cta")
        cute.arch.barrier()
        for i in cutlass.range(tid, count, threads, unroll=1):
            src[i] = histogram[i]

    for i in cutlass.range(tid, count, threads, unroll=1):
        packet = (Uint64(epoch) << Uint64(32)) | Uint64(Uint32(src[i]))
        offset = bank + rank * count + i
        for peer in cutlass.range_constexpr(world):
            remote = cute.make_ptr(Uint64, peers[peer], cute.AddressSpace.gmem)
            cute.arch.store(remote + offset, packet, sem="relaxed", scope="sys")
    cute.arch.barrier()
    for i in cutlass.range(tid, count, threads, unroll=1):
        total = Int32(0)
        for first in cutlass.range_constexpr(0, world, batch):
            words = []
            for j in cutlass.range_constexpr(min(batch, world - first)):
                words.append(
                    cute.arch.load(
                        inbox + bank + (first + j) * count + i, Uint64, sem="relaxed", scope="sys"
                    )
                )
            for j in cutlass.range_constexpr(min(batch, world - first)):
                packet = words[j]
                while Uint32(packet >> Uint64(32)) != epoch:
                    packet = cute.arch.load(
                        inbox + bank + (first + j) * count + i, Uint64, sem="relaxed", scope="sys"
                    )
                total += Int32(Uint32(packet))
        dst[i] = total


@cute.jit
def _launch(
    source: cute.Pointer,
    result: cute.Pointer,
    peers: cute.Pointer,
    ids: cute.Pointer,
    enabled: cute.Pointer,
    size: Int32,
    rank: Int32,
    from_ids: cutlass.Constexpr,
    count: cutlass.Constexpr,
    world: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _sum_counts(source, result, peers, ids, enabled, size, rank, from_ids, count, world).launch(
        grid=(1, 1, 1), block=(256, 1, 1), smem=count * 4 + 16 if from_ids else 4, stream=stream
    )


def _ptr(dtype, address):
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=16)


@functools.cache
def _compiled(device: torch.device, count: int, world: int, from_ids: bool = False):
    dummy = 1 << 20
    return cute.compile(
        _launch,
        _ptr(Int32, dummy),
        _ptr(Int32, dummy),
        _ptr(Int64, dummy),
        _ptr(Int32, dummy),
        _ptr(Int32, dummy),
        Int32(0),
        Int32(0),
        from_ids,
        count,
        world,
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


@cute.jit
def _launch_batched(
    source: cute.Pointer,
    result: cute.Pointer,
    peers: cute.Pointer,
    ids: cute.Pointer,
    enabled: cute.Pointer,
    size: Int32,
    rank: Int32,
    from_ids: cutlass.Constexpr,
    count: cutlass.Constexpr,
    world: cutlass.Constexpr,
    threads: cutlass.Constexpr,
    batch: cutlass.Constexpr,
    stream: cuda.CUstream,
):
    _sum_counts_batched(
        source, result, peers, ids, enabled, size, rank, from_ids, count, world, threads, batch
    ).launch(
        grid=(1, 1, 1),
        block=(threads, 1, 1),
        smem=count * 4 + 16 if from_ids else 4,
        stream=stream,
    )


@functools.cache
def _compiled_batched(
    device: torch.device, count: int, world: int, from_ids: bool, threads: int, batch: int
):
    dummy = 1 << 20
    return cute.compile(
        _launch_batched,
        _ptr(Int32, dummy),
        _ptr(Int32, dummy),
        _ptr(Int64, dummy),
        _ptr(Int32, dummy),
        _ptr(Int32, dummy),
        Int32(0),
        Int32(0),
        from_ids,
        count,
        world,
        threads,
        batch,
        cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


class ExpertCountAllReduce:
    """A model's two symmetric histogram mailboxes and persistent output on the balancer stream."""

    def __init__(
        self, group, count: int, storage: torch.Tensor, handle, peers, *, prefill: bool = False
    ):
        device = storage.device
        self.rank = dist.get_rank(group)
        self.storage = storage
        self.handle = handle
        self.peers = torch.tensor(peers, dtype=torch.int64, device=device)
        self.result = torch.empty(count, dtype=torch.int32, device=device)
        world = dist.get_world_size(group)
        self.plan = batched_plan(count, world, default=prefill)
        if self.plan is None:
            self.kernel = _compiled(device, count, world)
            self.decode_kernel = _compiled(device, count, world, True)
        else:
            from tensorrt_llm.logger import logger

            self.kernel = _compiled_batched(device, count, world, False, *self.plan)
            self.decode_kernel = _compiled_batched(device, count, world, True, *self.plan)
            logger.info_once(
                f"Kimi K3.1 DEP EPLB expert counts: batched gather over {world} peers "
                f"({self.plan[0]} threads, {self.plan[1]} loads in flight; {ENV_FAST_COUNTS})",
                key="k31_dep_eplb_fast_counts",
            )

    @classmethod
    def try_create(cls, group, count: int, device: torch.device, *, prefill: bool = False):
        """Choose the same transport on every rank before capturing any layer."""
        from tensorrt_llm._torch.distributed.mnnvl_memory import ProcessGroupComm
        from tensorrt_llm._utils import mpi_comm
        from tensorrt_llm.logger import logger

        from ...ops.disagg.fabric import local_fabric

        world = dist.get_world_size(group)
        if world not in (3, 4, 8, 16, 20, 24, 32) and not (prefill and world in (2, 9)):
            return None

        control = mpi_comm()
        if control.Get_size() != world:
            control = ProcessGroupComm(group)
        # CUDA rendezvous requires distinct physical devices. A partially joined
        # rendezvous cannot fall back collectively, so check the group first.
        devices = control.allgather(
            (str(torch.cuda.get_device_properties(device).uuid), local_fabric())
        )
        if (
            len({uuid for uuid, _ in devices}) != world
            or len({d for _, d in devices if d is not None}) > 1
        ):
            logger.warning("EPLB symmetric histogram requires distinct GPUs in one NVLink domain")
            return None

        storage = None
        try:
            from torch.distributed._symmetric_memory import empty, rendezvous

            storage = empty(2 * world * count + 1, dtype=torch.int64, device=device)
            storage.zero_()
        except (ImportError, RuntimeError) as exc:
            logger.warning(f"EPLB symmetric histogram allocation unavailable: {exc}")
        if not all(control.allgather(storage is not None)):
            return None

        handle = None
        peers = ()
        try:
            handle = rendezvous(storage, group=group)
            if handle is not None:
                peers = handle.buffer_ptrs
        except (AttributeError, RuntimeError) as exc:
            logger.warning(f"EPLB symmetric histogram peer mapping unavailable: {exc}")
        if not all(control.allgather(len(peers) == world and all(peers))):
            return None

        result = cls(group, count, storage, handle, peers, prefill=prefill)
        torch.cuda.current_stream(device).synchronize()
        dist.barrier(group=group)
        return result

    def __call__(self, local_counts: torch.Tensor) -> torch.Tensor:
        return self._launch(self.kernel, local_counts, local_counts, local_counts, 0)

    def from_ids(
        self, local_counts: torch.Tensor, ids: torch.Tensor, enabled: torch.Tensor
    ) -> torch.Tensor:
        """Build and reduce a complete decode histogram, also retaining the native local counts."""
        return self._launch(self.decode_kernel, local_counts, ids, enabled, ids.numel())

    def _launch(self, kernel, local_counts, ids, enabled, size):
        kernel(
            _ptr(Int32, local_counts.data_ptr()),
            _ptr(Int32, self.result.data_ptr()),
            _ptr(Int64, self.peers.data_ptr()),
            _ptr(Int32, ids.data_ptr() or 1 << 20),
            _ptr(Int32, enabled.data_ptr()),
            Int32(size),
            Int32(self.rank),
            stream=cuda.CUstream(torch.cuda.current_stream(local_counts.device).cuda_stream),
        )
        return self.result
