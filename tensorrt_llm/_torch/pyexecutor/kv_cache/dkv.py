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
"""Distributed KV (DKV): one copy of each KV page, shared by a group of ranks that run the same batch.

Every rank of the group holds every request and computes every token's KV, but the group stores
each physical page once. Its layout is ``page_split``, Helix's super-block layout: a DKV block is ``group size``
physical pages of ``tokens_per_block`` tokens, and global page ``g`` lives on rank ``g % size``.
Each rank's KV cache manager therefore allocates one slot per DKV block, which holds its own
page of the block (``KVCacheManagerV2(dkv=True)``).

A rank that reads another rank's page needs that rank's slot ids, which need not equal its own:
the native slot allocator prefers recycled slots whose GPU work has completed, and that differs
between ranks. The model exchanges live physical slot IDs from device metadata on the execution stream.
Receiving an owner's table also orders peer reads after that owner's cache restores and copies.
The host collective is used only to set up and verify the fabric mappings.
"""

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, List, Optional, Sequence, Tuple

from tensorrt_llm._torch.distributed.communicator import Distributed
from tensorrt_llm._torch.utils import helix_local_len

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import KvCacheConfig
    from tensorrt_llm.mapping import Mapping


@dataclass
class Dkv:
    """The group that shares DKV.

    Args:
        size: Ranks of the group; a DKV block is ``size`` physical pages.
        rank: This rank's index in the group: it holds global page ``g`` when
            ``g % size == rank``.
        tokens_per_block: Tokens of one physical page.
        all_gather: Exchanges one picklable object per rank: every rank of the group calls it at
            the same point and gets the objects of all ranks, in group-rank order.
        life_cycles: Target attention group IDs sharded across these ranks. The cache manager
            fills these in once the native layer grouping is available.
    """

    size: int
    rank: int
    tokens_per_block: int
    all_gather: Callable[[object], List[object]]
    life_cycles: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.size < 2 or not 0 <= self.rank < self.size:
            raise ValueError(f"DKV rank {self.rank} is not in a group of {self.size}")

    def local_len(self, global_len: int, rank: Optional[int] = None) -> int:
        """Tokens of the first ``global_len`` that ``rank`` (default: this rank) stores.

        For a token owned by this rank, ``divmod(local_len(position), tokens_per_block)``
        gives its local block index and row.
        """
        return helix_local_len(
            global_len, self.tokens_per_block, self.size, self.rank if rank is None else rank
        )


def make_dkv(mapping: "Mapping", tokens_per_block: int) -> Dkv:
    """Build the DKV group in TP × Ulysses CP rank order."""
    if mapping.has_cp_helix() or mapping.enable_attention_dp or mapping.pp_size != 1:
        raise ValueError(
            "dkv needs one attention TP group that runs the same batch: no Helix CP, "
            "attention DP or pipeline parallelism"
        )
    size = mapping.tp_size * mapping.cp_size
    rank = mapping.tp_rank * mapping.cp_size + mapping.cp_rank
    dist = Distributed.get(mapping)
    return Dkv(
        size,
        rank,
        tokens_per_block,
        lambda obj: dist.tp_cp_allgather(obj, small_payload=True),
    )


def check_dkv_snapshot_interval(
    kv_cache_config: "KvCacheConfig", ledger_tokens_per_block: int
) -> None:
    """Require reusable snapshots to align with the radix tree's whole DKV blocks."""
    interval = getattr(
        getattr(kv_cache_config, "mamba_state_config", None), "periodic_snapshot_interval", 0
    )
    if kv_cache_config.enable_block_reuse and interval and interval % ledger_tokens_per_block:
        raise ValueError(
            "kv_cache_config.mamba_state_config.periodic_snapshot_interval "
            f"({interval}) must be a multiple of DKV block (tokens_per_block x the "
            f"DKV group = {ledger_tokens_per_block} tokens)"
        )


def gpu_tier_chunk_bytes(quota: int) -> int:
    """The physical chunk the native GPU tier maps its pools from, for a tier of ``quota`` bytes.

    Mirrors ``tierAllocationGranularity`` (storage/core.cpp): 2 MiB, doubled per doubling of the
    quota past 1 GiB, up to 32 MiB. A pool is mapped from whole chunks, one allocation each, from
    its base address on.
    """
    page = 2 << 20
    ratio = int(quota) // (page * 512)
    exponent = 0 if ratio == 0 else min(4, ratio.bit_length() - 1)
    return page << exponent


@dataclass
class PeerRegion:
    """Every rank's copy of one GPU pool, mapped into one virtual range of this rank.

    Rank ``r``'s pool starts at ``base + r * stride``; ``stride`` is a multiple of ``row_bytes``, so
    a page of ``row_bytes`` is row ``r * stride // row_bytes + i`` of the whole range.
    """

    base: int
    stride: int
    size: int
    row_bytes: int
    reserved: int = 0  # bytes of the virtual range
    # (address, size) of every chunk this rank mapped, for unmap.
    _mapped: List[Tuple[int, int]] = field(default_factory=list)
    _handles: List[object] = field(default_factory=list)

    @property
    def rows_per_rank(self) -> int:
        return self.stride // self.row_bytes


def map_peer_regions(
    dkv: Dkv, regions: Sequence[Tuple[int, int]], chunk_bytes: int, row_bytes: int
) -> List[PeerRegion]:
    """Map every rank's copy of some GPU pools into this rank's address space (a collective).

    Args:
        DKV: The group; its ``all_gather`` exchanges the handles once.
        regions: This rank's ``(base, size)`` of each pool to share. Every rank passes the same
            sizes (the managers are built from the same config), and the pools never move or grow
            afterwards (no pool rebalancing).
        chunk_bytes: The native chunk the pools are mapped from (``gpu_tier_chunk_bytes``).
        row_bytes: The unit a reader addresses (a page of one layer).

    The pools' chunks are allocated with fabric handles where the device offers them
    (``PooledPhysMemAllocator``); each is exported, imported by every peer and mapped read-write.
    This rank's own chunks are mapped a second time too, so one index addresses any rank's page.
    """
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        from cuda import cuda

    def check(ret):
        err, *rest = ret if isinstance(ret, tuple) else (ret,)
        if err != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"DKV peer mapping: {err}")
        return rest[0] if len(rest) == 1 else rest

    fabric = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    device = int(check(cuda.cuCtxGetDevice()))
    access = cuda.CUmemAccessDesc()
    access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access.location.id = device
    access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    unit = math.lcm(chunk_bytes, row_bytes)
    out = []
    for base, size in regions:
        chunks = -(-int(size) // chunk_bytes)
        mine = []
        for c in range(chunks):
            handle = check(cuda.cuMemRetainAllocationHandle(int(base) + c * chunk_bytes))
            mine.append(bytes(check(cuda.cuMemExportToShareableHandle(handle, fabric, 0)).data))
            check(cuda.cuMemRelease(handle))
        everyone = dkv.all_gather(mine)
        if any(len(h) != chunks for h in everyone):
            raise RuntimeError("DKV peer mapping: the ranks' pools differ in size")
        stride = -(-chunks * chunk_bytes // unit) * unit
        va = int(check(cuda.cuMemAddressReserve(stride * dkv.size, chunk_bytes, 0, 0)))
        region = PeerRegion(va, stride, int(size), row_bytes, stride * dkv.size)
        for rank, handles in enumerate(everyone):
            for c, data in enumerate(handles):
                handle = check(cuda.cuMemImportFromShareableHandle(data, fabric))
                address = va + rank * stride + c * chunk_bytes
                check(cuda.cuMemMap(address, chunk_bytes, 0, handle, 0))
                check(cuda.cuMemSetAccess(address, chunk_bytes, [access], 1))
                region._mapped.append((address, chunk_bytes))
                region._handles.append(handle)
        out.append(region)
    return out


def peer_region_tensor(region: PeerRegion):
    """The whole mapped range of ``region`` as a uint8 tensor on this rank's device.

    Built through DLPack with the device named: ``torch.as_tensor`` would take the device from the
    pointer's attributes, which for imported memory name the owner's GPU.
    """
    import torch

    from tensorrt_llm._dlpack_utils import pack_strided_memory

    count = region.reserved // region.stride
    return pack_strided_memory(
        region.base, region.stride, region.stride, count, torch.uint8, torch.cuda.current_device()
    ).view(-1)


def unmap_peer_regions(regions: Sequence[PeerRegion]) -> None:
    """Unmap ``map_peer_regions``' ranges and release the imported chunks (the owners' memory is
    freed once every rank released it)."""
    try:
        from cuda.bindings import driver as cuda
    except ImportError:
        from cuda import cuda
    for region in regions:
        for address, size in region._mapped:
            cuda.cuMemUnmap(address, size)
        for handle in region._handles:
            cuda.cuMemRelease(handle)
        if region.base:
            cuda.cuMemAddressFree(region.base, region.reserved)
        region._mapped.clear()
        region._handles.clear()
        region.base = 0


def verify_peer_regions(
    dkv: Dkv,
    regions: Sequence[Tuple[int, int]],
    peers: Sequence[PeerRegion],
    chunk_bytes: int,
) -> None:
    """Check ``map_peer_regions`` end to end (a collective, before the pools hold data).

    Every rank writes a pattern of its rank and chunk at the start of each chunk of its pools, and
    then reads every rank's patterns through the mapping: a wrong chunk size or a handle mapped at
    the wrong place reads another pattern. The written bytes are zeroed again.
    """
    import torch

    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

    window = 64
    for (base, size), peer in zip(regions, peers):
        chunks = -(-int(size) // chunk_bytes)
        starts = torch.arange(chunks, dtype=torch.int64, device="cuda") * chunk_bytes
        offsets = (starts[:, None] + torch.arange(window, device="cuda")).reshape(-1)
        offsets = offsets[offsets < size]
        own = convert_to_torch_tensor(TensorWrapper(int(base), torch.uint8, [int(size)]))
        expect = lambda rank: ((offsets // chunk_bytes) * 31 + rank * 7) % 251 + 1  # noqa: E731
        own[offsets] = expect(dkv.rank).to(torch.uint8)
        torch.cuda.synchronize()
        dkv.all_gather(0)
        everyone = peer_region_tensor(peer)
        for rank in range(dkv.size):
            got = everyone[offsets + rank * peer.stride]
            if not torch.equal(got, expect(rank).to(torch.uint8)):
                raise RuntimeError(f"DKV peer mapping: rank {rank}'s pool reads wrong here")
        torch.cuda.synchronize()
        dkv.all_gather(0)
        own[offsets] = 0
        torch.cuda.synchronize()
