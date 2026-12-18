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
"""FABRIC (multi-node NVLink) export and import of KV memory: this rank's KVCM v2 GPU pools, and host segments.

GPU pools. KVCM v2 maps each pool as one VA reservation filled with physical pieces of ``2 MiB << e`` bytes
(``gpuPhysMemSize``: ``e`` grows with the quota and is capped by ``TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB``,
default 32 MiB, at most 512 MiB). The pieces are created with a FABRIC handle type when the platform supports it
(``PooledPhysMemAllocator``). Export walks a pool from its base in 2 MiB steps with ``cuMemRetainAllocationHandle``
(consecutive steps with the same handle are one piece) and exports every piece; import maps every piece of a peer into
one VA reservation per peer. Each imported piece is one live mapping on the importing node, so a rank that maps all
its peers' pools holds ``sum(pieces)`` mappings; a node accepts about 2^19.

Host segments. ``HostSegment`` is pinned host memory on a NUMA node made with ``cuMemCreate(HOST_NUMA)`` and a
FABRIC handle, so a peer on another node of the NVLink domain can map it and copy to or from it with its copy
engines; the owner maps it for its own GPU too.

Slot ids, pool sizes and piece maps stay valid only while the exporting manager does not resize or defragment its
GPU level (``KVCacheManager.adjust``, the pool-ratio rebalancer): a peer would then copy from relocated slots.
"""

import time
from typing import Dict, List, Optional, Sequence, Tuple

from ...mover.slots import SlotStore

from .kvpools import KvLayout

__all__ = ["CuDriver", "HostSegment", "PeerHost", "PeerPools", "export_pools", "walk_chunks"]

MIB = 1 << 20
#: Smallest KVCM v2 GPU piece; the step of the walk.
WALK_STEP = 2 * MIB
#: Largest KVCM v2 GPU piece (``TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB`` at most 512).
MAX_PIECE = 512 * MIB
#: CU_MEM_HANDLE_TYPE_FABRIC.
HT_FABRIC = 0x8


class CuDriver:
    """The CUDA driver calls of this module, through cuda-python."""

    def __init__(self):
        from cuda.bindings import driver as cu

        self.cu = cu

    def ck(self, ret, what: str):
        cu = self.cu
        err, values = (ret[0], ret[1:]) if isinstance(ret, tuple) else (ret, ())
        if err != cu.CUresult.CUDA_SUCCESS:
            try:
                name = cu.cuGetErrorName(err)[1]
                name = name.decode() if isinstance(name, bytes) else str(name)
            except Exception:  # noqa: BLE001 - the name is only for the message
                name = str(err)
            raise RuntimeError(f"{what} failed: {name}")
        if not values:
            return None
        return values[0] if len(values) == 1 else values

    def handle_at(self, address: int) -> int:
        cu = self.cu
        handle = self.ck(cu.cuMemRetainAllocationHandle(address), "cuMemRetainAllocationHandle")
        value = int(handle)
        self.ck(cu.cuMemRelease(handle), "cuMemRelease(retained)")
        return value

    def export_at(self, address: int) -> bytes:
        """FABRIC handle bytes of the allocation mapped at ``address``."""
        cu = self.cu
        handle = self.ck(cu.cuMemRetainAllocationHandle(address), "cuMemRetainAllocationHandle")
        try:
            return self.export(handle)
        finally:
            self.ck(cu.cuMemRelease(handle), "cuMemRelease(retained)")

    def export(self, handle) -> bytes:
        cu = self.cu
        prop = self.ck(
            cu.cuMemGetAllocationPropertiesFromHandle(handle),
            "cuMemGetAllocationPropertiesFromHandle",
        )
        types = int(getattr(prop.requestedHandleTypes, "value", prop.requestedHandleTypes))
        if not types & HT_FABRIC:
            raise RuntimeError(
                f"allocation is not FABRIC-exportable (requestedHandleTypes={types:#x})"
            )
        blob = self.ck(
            cu.cuMemExportToShareableHandle(
                handle, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
            ),
            "cuMemExportToShareableHandle(FABRIC)",
        )
        return bytes(blob.data) if hasattr(blob, "data") else bytes(blob)

    def import_fabric(self, blob: bytes) -> int:
        cu = self.cu
        return int(
            self.ck(
                cu.cuMemImportFromShareableHandle(
                    blob, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
                ),
                "cuMemImportFromShareableHandle(FABRIC)",
            )
        )

    def release(self, handle: int) -> None:
        self.ck(self.cu.cuMemRelease(handle), "cuMemRelease")

    def reserve(self, size: int, align: int) -> int:
        return int(self.ck(self.cu.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve"))

    def free_va(self, va: int, size: int) -> None:
        self.ck(self.cu.cuMemAddressFree(self.cu.CUdeviceptr(va), size), "cuMemAddressFree")

    def map(self, va: int, size: int, handle: int) -> None:
        self.ck(self.cu.cuMemMap(va, size, 0, handle, 0), "cuMemMap")

    def unmap(self, va: int, size: int) -> None:
        self.ck(self.cu.cuMemUnmap(va, size), "cuMemUnmap")

    def set_access(
        self,
        va: int,
        size: int,
        devices: Sequence[int],
        read_only: bool = False,
        host_numa: Optional[int] = None,
    ) -> None:
        cu = self.cu

        def desc(kind, ident):
            loc = cu.CUmemLocation()
            loc.type = kind
            loc.id = int(ident)
            d = cu.CUmemAccessDesc()
            d.location = loc
            d.flags = (
                cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
                if read_only
                else cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            )
            return d

        descs = [desc(cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, d) for d in devices]
        if host_numa is not None:
            descs.append(desc(cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA, host_numa))
        self.ck(cu.cuMemSetAccess(va, size, descs, len(descs)), "cuMemSetAccess")

    def host_prop(self, numa: int):
        cu = self.cu
        prop = cu.CUmemAllocationProp()
        prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        loc = cu.CUmemLocation()
        loc.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        loc.id = int(numa)
        prop.location = loc
        prop.requestedHandleTypes = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        return prop

    def granularity(self, prop) -> int:
        flag = self.cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
        return int(
            self.ck(
                self.cu.cuMemGetAllocationGranularity(prop, flag), "cuMemGetAllocationGranularity"
            )
        )

    def create(self, size: int, prop) -> int:
        return int(self.ck(self.cu.cuMemCreate(size, prop, 0), "cuMemCreate"))

    def pci_bus_id(self, device: int) -> str:
        """The PCI bus id of CUDA device ``device`` of this process ("0000:01:00.0"): the GPU whatever this process's
        CUDA_VISIBLE_DEVICES numbers it."""
        cu = self.cu
        dev = self.ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
        bus = self.ck(cu.cuDeviceGetPCIBusId(32, dev), "cuDeviceGetPCIBusId")
        raw = bus if isinstance(bus, (bytes, bytearray)) else str(bus).encode()
        return raw.split(b"\0", 1)[0].decode()

    def host_numa_of(self, device: int) -> int:
        cu = self.cu
        dev = self.ck(cu.cuDeviceGet(int(device)), "cuDeviceGet")
        return int(
            self.ck(
                cu.cuDeviceGetAttribute(
                    cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, dev
                ),
                "cuDeviceGetAttribute(HOST_NUMA_ID)",
            )
        )


def walk_chunks(cu: CuDriver, base: int, used: int) -> List[Tuple[int, int, int]]:
    """The physical pieces under ``[base, base + used)``: [(offset, size, handle)]. Follows the piece holding the
    last byte to its end; never starts a piece past ``used`` (that could belong to a neighbouring reservation)."""
    chunks: List[List[int]] = []
    off = 0
    bound = used + MAX_PIECE
    while off < bound:
        try:
            handle = cu.handle_at(base + off)
        except RuntimeError:
            break
        if chunks and chunks[-1][2] == handle and chunks[-1][0] + chunks[-1][1] == off:
            chunks[-1][1] += WALK_STEP
        elif off >= used:
            break
        else:
            chunks.append([off, WALK_STEP, handle])
        off += WALK_STEP
    mapped = sum(c[1] for c in chunks)
    if mapped < used:
        raise RuntimeError(f"pool at {base:#x}: {mapped} B mapped, {used} B of slots")
    return [tuple(c) for c in chunks]


def export_pools(layout: KvLayout, cu: Optional[CuDriver] = None) -> dict:
    """FABRIC handles of every piece of this rank's GPU pools, with the layout: what a peer needs to map them."""
    cu = cu or CuDriver()
    t0 = time.perf_counter()
    seen = {}
    for g in layout.groups:
        for p in g.pools:
            key = (p.pool_group, p.pool)
            if key in seen:
                continue
            chunks = walk_chunks(cu, p.base, p.slot_bytes * p.num_slots)
            seen[key] = {
                "key": key,
                "slot_bytes": p.slot_bytes,
                "num_slots": p.num_slots,
                "mapped": sum(c[1] for c in chunks),
                "pieces": [(off, size, cu.export_at(p.base + off)) for off, size, _ in chunks],
            }
    return {
        "fingerprint": layout.fingerprint(),
        "layout": layout.describe(),
        "pools": list(seen.values()),
        "export_s": time.perf_counter() - t0,
    }


class PeerPools:
    """A peer's GPU pools mapped into this process (read and write; copies may go either way)."""

    def __init__(
        self,
        payload: dict,
        device: int,
        layout: KvLayout,
        owner: str = "",
        cu: Optional[CuDriver] = None,
    ):
        if payload["fingerprint"] != layout.fingerprint():
            raise RuntimeError(f"peer {owner}: KV layout differs from this rank's")
        self.cu = cu or CuDriver()
        self.owner = owner
        self.device = int(device)
        self.va = 0
        self.total = 0
        #: [va, size, handle, mapped] per imported piece: one live mapping each.
        self.handles: List[list] = []
        self.pool_va: Dict[Tuple[int, int], int] = {}
        pools = {tuple(p["key"]): p for p in payload["pools"]}
        align = max([WALK_STEP] + [int(s) for p in pools.values() for _, s, _ in p["pieces"]])
        offsets, off = {}, 0
        for key, p in pools.items():
            offsets[key] = off
            off += -(-int(p["mapped"]) // align) * align
        self.total = off
        try:
            self.va = self.cu.reserve(self.total, align)
            for key, p in pools.items():
                pva = self.va + offsets[key]
                self.pool_va[key] = pva
                for poff, size, blob in p["pieces"]:
                    handle = self.cu.import_fabric(blob)
                    self.handles.append([pva + int(poff), int(size), handle, False])
                    self.cu.map(pva + int(poff), int(size), handle)
                    self.handles[-1][3] = True
                self.cu.set_access(pva, int(p["mapped"]), [self.device])
        except Exception:
            self.close()
            raise
        peer_groups, num_slots = {}, {}
        for g in payload["layout"]["groups"]:
            lg = int(g["layer_group_id"])
            peer_groups[lg] = tuple(
                (self.pool_va[(int(q["pool_group"]), int(q["pool"]))], int(q["slot_bytes"]))
                for q in g["pools"]
            )
            num_slots[lg] = int(g["num_slots"])
        self.store = SlotStore("peer", self.device, peer_groups, num_slots, owner)

    def close(self) -> None:
        for va, size, handle, mapped in reversed(self.handles):
            if mapped:
                self.cu.unmap(va, size)
            self.cu.release(handle)
        self.handles = []
        if self.va:
            self.cu.free_va(self.va, self.total)
            self.va = 0


class HostSegment:
    """Pinned host memory on one NUMA node, FABRIC-exportable, mapped for one GPU of this process."""

    def __init__(self, nbytes: int, numa: int, device: int, cu: Optional[CuDriver] = None):
        self.cu = cu or CuDriver()
        prop = self.cu.host_prop(numa)
        gran = self.cu.granularity(prop)
        self.size = -(-int(nbytes) // gran) * gran
        self.numa = int(numa)
        self.device = int(device)
        self.handle = self.cu.create(self.size, prop)
        self.base = 0
        try:
            self.base = self.cu.reserve(self.size, gran)
            self.cu.map(self.base, self.size, self.handle)
            self.cu.set_access(self.base, self.size, [self.device])
        except Exception:
            self.close()
            raise

    def export(self) -> bytes:
        return self.cu.export(self.handle)

    def close(self) -> None:
        if self.base:
            self.cu.unmap(self.base, self.size)
            self.cu.free_va(self.base, self.size)
            self.base = 0
        if self.handle:
            self.cu.release(self.handle)
            self.handle = 0


class PeerHost:
    """A peer's ``HostSegment`` mapped into this process for one GPU."""

    def __init__(self, blob: bytes, size: int, device: int, cu: Optional[CuDriver] = None):
        self.cu = cu or CuDriver()
        self.size = int(size)
        self.handle = self.cu.import_fabric(blob)
        self.base = 0
        try:
            self.base = self.cu.reserve(self.size, WALK_STEP)
            self.cu.map(self.base, self.size, self.handle)
            self.cu.set_access(self.base, self.size, [int(device)])
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.base:
            self.cu.unmap(self.base, self.size)
            self.cu.free_va(self.base, self.size)
            self.base = 0
        if self.handle:
            self.cu.release(self.handle)
            self.handle = 0
