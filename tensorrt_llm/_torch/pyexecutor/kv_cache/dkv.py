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
"""Distributed KV (DKV) stores each target attention page once across ranks that run the same batch.

Each rank stores one physical page per logical block, as in Helix. Rank
``g % size`` owns global page ``g``. Every rank uses global request lengths.
The allocator can recycle different slots on each rank. A model must exchange
live slot IDs on the execution stream before it reads a peer's pages.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.utils import helix_local_len
from tensorrt_llm.math_utils import pad_up

if TYPE_CHECKING:
    import torch

    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import KVCacheManager


@dataclass
class Dkv:
    """Ranks that share one set of target attention pages.

    Attributes:
        size: Number of ranks in the group.
        rank: Local index in TP-major, CP-minor order.
        tokens_per_block: Number of tokens in one physical page.
        all_gather: Exchange Python objects in group rank order.
        life_cycles: Native attention group IDs that use the shared layout.
    """

    size: int
    rank: int
    tokens_per_block: int
    all_gather: Callable[[object], list[object]]
    life_cycles: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("DKV requires at least two ranks in the TP × CP group")
        if not 0 <= self.rank < self.size:
            raise ValueError(f"DKV rank {self.rank} is outside a group of {self.size}")

    def local_len(self, global_len: int, rank: int | None = None) -> int:
        """Count tokens that one rank stores in a prefix.

        Args:
            global_len: Number of tokens in the prefix across all ranks.
            rank: Owner rank. The default is this rank.
        """
        return helix_local_len(
            global_len, self.tokens_per_block, self.size, self.rank if rank is None else rank
        )


def make_dkv(mapping: Mapping, tokens_per_block: int) -> Dkv:
    """Build a DKV group from ranks that process the same batch.

    Args:
        mapping: Tensor parallel layout with optional Ulysses context parallelism.
        tokens_per_block: Number of tokens in one physical page.
    """
    if mapping.cp_size > 1 and not mapping.has_cp_ulysses():
        raise ValueError("DKV requires Ulysses context parallelism when cp_size > 1")
    if mapping.enable_attention_dp or mapping.pp_size != 1:
        raise ValueError("DKV does not support attention DP or pipeline parallelism")
    dist = Distributed.get(mapping)
    return Dkv(
        mapping.tp_size * mapping.cp_size,
        mapping.tp_rank * mapping.cp_size + mapping.cp_rank,
        tokens_per_block,
        dist.tp_cp_allgather,
    )


@dataclass(frozen=True)
class PeerRegion:
    """One GPU pool across all ranks, with one stride per rank.

    Attributes:
        base: Start of the local virtual address range.
        stride: Byte distance between ranks, including alignment padding.
        ranks: Number of ranks in the mapping.
        slot_bytes: Size of one native slot in bytes.
        pool_bytes: Bytes in each rank's pool, excluding alignment padding.
    """

    base: int
    stride: int
    ranks: int
    slot_bytes: int
    pool_bytes: int

    @property
    def rows_per_rank(self) -> int:
        """Return the distance between ranks in native slots."""
        return self.stride // self.slot_bytes

    def tensor(self) -> torch.Tensor:
        """Return a read-only uint8 view with one row of usable pool bytes per rank."""
        import torch

        from tensorrt_llm._dlpack_utils import pack_strided_memory

        # Imported pointers name the owner's device. DLPack lets us specify the reader.
        return pack_strided_memory(
            self.base,
            self.pool_bytes,
            self.stride,
            self.ranks,
            torch.uint8,
            torch.cuda.current_device(),
        )


_T = TypeVar("_T")


def _collective(dkv: Dkv, phase: str, operation: Callable[[], _T]) -> list[_T]:
    """Exchange either the result or the failure before any rank proceeds."""
    result = error = None
    try:
        result = operation()
    except Exception as exc:
        # Every local failure must reach the same collective as a successful result.
        error = f"{type(exc).__name__}: {exc}"
    replies = cast(list[tuple[_T, str | None]], dkv.all_gather((result, error)))
    for rank, (_, failure) in enumerate(replies):
        if failure is not None:
            raise RuntimeError(f"DKV {phase} failed on rank {rank}: {failure}")
    return [value for value, _ in replies]


@dataclass(frozen=True)
class _Pool:
    base: int
    size: int
    slot_bytes: int


def _pools(dkv: Dkv, manager: KVCacheManager) -> list[_Pool]:
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheTier

    targets = set(dkv.life_cycles)
    pools = []
    for group in manager.pool_group_descs:
        groups = {int(v.layer_group_id) for v in group.slot_desc.variants}
        if targets.isdisjoint(groups):
            continue
        if not groups <= targets:
            raise ValueError("DKV cannot map a pool shared with a non-target group")
        for pool in group.pools:
            if pool.storage_medium == CacheTier.GPU_MEM:
                pools.append(
                    _Pool(
                        int(pool.base_address),
                        int(group.num_slots) * pool.slot_bytes,
                        pool.slot_bytes,
                    )
                )
    return pools


def _export(pool: _Pool) -> list[tuple[int, bytes]]:
    from tensorrt_llm._torch.modules.dwdp.vmm import check_cu_result, cuda

    fabric = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    chunks = []
    address = pool.base
    while address < pool.base + pool.size:
        # Read the actual allocation boundaries, including the rounded final chunk.
        base, length = check_cu_result(cuda.cuMemGetAddressRange(address))
        if int(base) != address or length <= 0:
            raise RuntimeError("Expected a GPU pool of contiguous CUDA allocations")
        handle = check_cu_result(cuda.cuMemRetainAllocationHandle(address))
        try:
            prop = check_cu_result(cuda.cuMemGetAllocationPropertiesFromHandle(handle))
            if not int(prop.requestedHandleTypes) & int(fabric):
                raise RuntimeError("The pool requires CUDA FABRIC handles and IMEX")
            last = check_cu_result(cuda.cuMemRetainAllocationHandle(address + length - 1))
            try:
                if int(last) != int(handle):
                    raise RuntimeError("CUDA address range spans multiple allocations")
            finally:
                check_cu_result(cuda.cuMemRelease(last))
            exported = check_cu_result(cuda.cuMemExportToShareableHandle(handle, fabric, 0))
            chunks.append((length, bytes(exported.data)))
        finally:
            check_cu_result(cuda.cuMemRelease(handle))
        address += length
    return chunks


def _map_pool(stack: ExitStack, pool: _Pool, exports: list[list[tuple[int, bytes]]]) -> PeerRegion:
    from tensorrt_llm._torch.modules.dwdp import vmm

    cuda = vmm.cuda
    fabric = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    device = int(vmm.check_cu_result(cuda.cuCtxGetDevice()))
    # Owners write through the native pool. All aliases in this range are for reads.
    access = vmm.get_access_desc(device)
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
    lengths = [length for length, _ in exports[0]]
    stride = pad_up(sum(lengths), math.lcm(pool.slot_bytes, vmm.get_allocation_granularity(device)))
    reserved = stride * len(exports)
    base = vmm.reserve_va(reserved, 0)
    stack.callback(vmm.free_va, base, reserved)
    for rank, chunks in enumerate(exports):
        if [length for length, _ in chunks] != lengths:
            raise RuntimeError("DKV ranks have different GPU pool layouts")
        address = base + rank * stride
        for length, data in chunks:
            handle = vmm.check_cu_result(cuda.cuMemImportFromShareableHandle(data, fabric))
            stack.callback(vmm.release_handle, handle)
            vmm.map_handle(address, length, handle)
            stack.callback(vmm.unmap_va, address, length)
            vmm.check_cu_result(cuda.cuMemSetAccess(address, length, [access], 1))
            address += length
    return PeerRegion(base, stride, len(exports), pool.slot_bytes, pool.size)


def _verify(dkv: Dkv, pool: _Pool, peer: PeerRegion, lengths: list[int]) -> None:
    """Check each chunk before the model uses the pool."""
    import torch

    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

    def write() -> None:
        nonlocal own, offsets
        starts = torch.tensor([0, *lengths[:-1]], device="cuda").cumsum(0)
        offsets = (starts[:, None] + torch.arange(64, device="cuda")).reshape(-1)
        offsets = offsets[offsets < pool.size]
        own = convert_to_torch_tensor(TensorWrapper(pool.base, torch.uint8, [pool.size]))
        own[offsets] = pattern(dkv.rank)
        torch.cuda.synchronize()

    def pattern(rank: int) -> torch.Tensor:
        return ((torch.arange(len(offsets), device="cuda") * 31 + rank * 7) % 251 + 1).byte()

    def read() -> None:
        everyone = peer.tensor()
        for rank in range(dkv.size):
            if not torch.equal(everyone[rank, offsets], pattern(rank)):
                raise RuntimeError(f"Incorrect data from rank {rank}")

    def clear() -> None:
        if own is not None:
            own[offsets] = 0
            torch.cuda.synchronize()

    own = offsets = None
    try:
        _collective(dkv, "verification write", write)
        _collective(dkv, "verification read", read)
    finally:
        _collective(dkv, "verification cleanup", clear)


@contextmanager
def map_peer_regions(
    dkv: Dkv, manager: KVCacheManager, *, verify: bool = False
) -> Iterator[list[PeerRegion]]:
    """Map the native attention pools on every rank until the caller leaves the context.

    Args:
        dkv: Group that owns the target attention pages.
        manager: Native cache manager with fixed GPU pools.
        verify: Write and clear test patterns. Use only before the pools hold data.
    """
    plans = _collective(dkv, "pool discovery", lambda: (_pools(dkv, manager), verify))
    if any(setting != verify for _, setting in plans):
        raise RuntimeError("DKV requires the same verify setting on all ranks")
    layouts = [pools for pools, _ in plans]
    geometry = [[(p.size, p.slot_bytes) for p in pools] for pools in layouts]
    if not geometry[0] or any(layout != geometry[0] for layout in geometry[1:]):
        raise RuntimeError("DKV requires matching, nonempty attention pools on all ranks")

    with ExitStack() as stack:
        regions = []
        for pool in layouts[dkv.rank]:
            exports = _collective(dkv, "CUDA FABRIC export (requires IMEX)", lambda: _export(pool))

            def install() -> None:
                regions.append(_map_pool(stack, pool, exports))

            _collective(dkv, "CUDA peer import, mapping and access", install)
            if verify:
                _verify(dkv, pool, regions[-1], [length for length, _ in exports[dkv.rank]])
        yield regions
