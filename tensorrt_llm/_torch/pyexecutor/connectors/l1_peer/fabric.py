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
"""Fabric (MNNVL) access to the KV Cache Manager v2 GPU pools of the other ranks of a worker.

Export. Every GPU pool of KVCM v2 is one VMM reservation mapped chunk by chunk (2 MiB << up to 4, cudaVirtMem.cpp,
storageManager.cpp), and the chunks are FABRIC-exportable. A pool is walked from its base in 2 MiB steps with
cuMemRetainAllocationHandle -- consecutive steps returning the same handle are one physical chunk -- and each chunk
is exported with cuMemExportToShareableHandle(FABRIC). The calls and the walk were checked on GB300
(512/512 chunks FABRIC, cross-node import, byte-exact copies). The device ordinal comes from cuCtxGetDevice; never
from cuPointerGetAttribute(DEVICE_ORDINAL), which reads 0 on every device in cuda-python 13.4.1.

Import. Per peer, one VA reservation holds its pools back to back; every chunk is imported, mapped at its offset, and
each pool gets one cuMemSetAccess (read-only unless refused; per chunk if one call over a pool is refused).

Addressing. A page of a layout region on a peer is at
``peer_pool_va + (region.base - my_pool.base) + region.stride * page``: slot layouts are equal on every rank of a
worker (same model, same config), only the slot count may differ. Both are checked when a peer is imported.

Copies. A peer load is a list of D2D copies from the peer's mapping into this rank's pages, merged into runs where
both page sequences are consecutive and a region fills its slot, issued on the loader's stream as one
cudaMemcpyBatchAsync (or one cudaMemcpyAsync per copy).
"""

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm.logger import logger

from .protocol import PeerLoadError

__all__ = [
    "CopyEngine",
    "CuDriver",
    "PeerFabric",
    "PoolInfo",
    "walk_chunks",
]

MIB = 1 << 20
#: Smallest KVCM GPU chunk (kPageSize, storageManager.cpp); the walk's step.
WALK_STEP = 2 * MIB
#: Largest KVCM GPU chunk: kPageSize << 8, the largest TLLM_KV_CACHE_MANAGER_V2_GPU_PIECE_MAX_MIB allows (the default
#: cap is 32 MiB; gpuPhysMemSize, storageManager.cpp).
MAX_CHUNK = 512 * MIB
#: CU_MEM_HANDLE_TYPE_FABRIC.
HT_FABRIC = 0x8


def _round_up(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def walk_chunks(
    base: int,
    limit_bytes: int,
    step: int,
    handle_at: Callable[[int], int],
    max_chunk: Optional[int] = None,
) -> Tuple[List[List[int]], str]:
    """The physical chunks that hold [base, base + limit_bytes).

    `handle_at(addr)` returns the allocation handle mapped at `addr` (cuMemRetainAllocationHandle returns the handle
    used to map it) or raises when nothing is mapped there. Consecutive steps with the same handle are one chunk. The
    walk stops at the first unmapped step; past `limit_bytes` it only continues while the last chunk does, for at most
    `max_chunk` bytes (default MAX_CHUNK, the largest chunk the KV cache manager makes), and it never starts a new
    chunk there, so it cannot run into a neighbouring reservation. Returns ([[off, size, handle]], why).
    """
    bound = limit_bytes + (MAX_CHUNK if max_chunk is None else max_chunk)
    chunks: List[List[int]] = []
    off = 0
    while True:
        if off >= bound:
            return chunks, "limit + largest chunk (chunk still continuing)"
        try:
            handle = handle_at(base + off)
        except Exception as exc:  # noqa: BLE001 - unmapped VA ends the walk
            return chunks, f"unmapped at +{off:#x} ({type(exc).__name__})"
        if chunks and chunks[-1][2] == handle and chunks[-1][0] + chunks[-1][1] == off:
            chunks[-1][1] += step
        elif off >= limit_bytes:
            return chunks, "limit"
        else:
            chunks.append([off, step, handle])
        off += step


class CuDriver:
    """The CUDA driver calls this module makes, through cuda-python. Tests stand in for it."""

    def __init__(self):
        try:
            from cuda.bindings import driver as cu
        except ImportError:  # older cuda-python
            from cuda import cuda as cu
        self.cu = cu

    def _ck(self, ret, what: str):
        cu = self.cu
        if isinstance(ret, tuple):
            err, values = ret[0], ret[1:]
        else:
            err, values = ret, ()
        if err != cu.CUresult.CUDA_SUCCESS:
            try:
                name = cu.cuGetErrorName(err)[1]
                name = name.decode() if isinstance(name, bytes) else str(name)
            except Exception:  # noqa: BLE001
                name = str(err)
            raise RuntimeError(f"{what} failed: {name}")
        if not values:
            return None
        return values[0] if len(values) == 1 else values

    def ctx_device(self) -> int:
        """The device of the calling thread's current context."""
        return int(self._ck(self.cu.cuCtxGetDevice(), "cuCtxGetDevice"))

    def handle_at(self, address: int) -> int:
        """The allocation handle mapped at `address`, as an int (the retained reference is dropped again)."""
        handle = self._ck(
            self.cu.cuMemRetainAllocationHandle(address), "cuMemRetainAllocationHandle"
        )
        value = int(handle)
        self._ck(self.cu.cuMemRelease(handle), "cuMemRelease(retained)")
        return value

    def export_chunk(self, address: int) -> Tuple[int, bytes]:
        """(requestedHandleTypes, FABRIC handle bytes or b"") of the chunk mapped at `address`."""
        cu = self.cu
        handle = self._ck(cu.cuMemRetainAllocationHandle(address), "cuMemRetainAllocationHandle")
        try:
            prop = self._ck(
                cu.cuMemGetAllocationPropertiesFromHandle(handle),
                "cuMemGetAllocationPropertiesFromHandle",
            )
            types = int(getattr(prop.requestedHandleTypes, "value", prop.requestedHandleTypes))
            if not types & HT_FABRIC:
                return types, b""
            exported = self._ck(
                cu.cuMemExportToShareableHandle(
                    handle, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC, 0
                ),
                "cuMemExportToShareableHandle(FABRIC)",
            )
            return types, bytes(exported.data) if hasattr(exported, "data") else bytes(exported)
        finally:
            self._ck(cu.cuMemRelease(handle), "cuMemRelease(retained)")

    def import_fabric(self, blob: bytes) -> int:
        cu = self.cu
        handle = self._ck(
            cu.cuMemImportFromShareableHandle(
                blob, cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            ),
            "cuMemImportFromShareableHandle(FABRIC)",
        )
        return int(handle)

    def release(self, handle: int) -> None:
        self._ck(self.cu.cuMemRelease(handle), "cuMemRelease")

    def reserve(self, size: int, align: int) -> int:
        return int(self._ck(self.cu.cuMemAddressReserve(size, align, 0, 0), "cuMemAddressReserve"))

    def free_va(self, va: int, size: int) -> None:
        self._ck(self.cu.cuMemAddressFree(self.cu.CUdeviceptr(va), size), "cuMemAddressFree")

    def map(self, va: int, size: int, handle: int) -> None:
        self._ck(self.cu.cuMemMap(va, size, 0, handle, 0), "cuMemMap")

    def unmap(self, va: int, size: int) -> None:
        self._ck(self.cu.cuMemUnmap(va, size), "cuMemUnmap")

    def set_access(self, va: int, size: int, device: int, read_only: bool) -> None:
        cu = self.cu
        location = cu.CUmemLocation()
        location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        location.id = int(device)
        desc = cu.CUmemAccessDesc()
        desc.location = location
        desc.flags = (
            cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            if read_only
            else cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        )
        self._ck(cu.cuMemSetAccess(va, size, [desc], 1), "cuMemSetAccess")


@dataclass(frozen=True)
class PoolInfo:
    """One KVCM GPU pool: (pool group, pool) key, base address, slot bytes and slot count."""

    key: Tuple[int, int]
    base: int
    slot_bytes: int
    num_slots: int

    @property
    def used_bytes(self) -> int:
        return self.slot_bytes * self.num_slots

    def contains(self, address: int) -> bool:
        return self.base <= address < self.base + max(1, self.used_bytes)


def pools_from_kvcm(impl) -> List[PoolInfo]:
    """The GPU pools of a KVCM v2 binding (`KVCacheManager.pool_group_descs`)."""
    pools = []
    for group in impl.pool_group_descs:
        num_slots = int(group.num_slots)
        for pool in group.pools:
            pools.append(
                PoolInfo(
                    key=(int(group.pool_group_index), int(pool.pool_index)),
                    base=int(pool.base_address),
                    slot_bytes=int(pool.slot_bytes),
                    num_slots=num_slots,
                )
            )
    return pools


def place_regions(
    layout, pools: Sequence[PoolInfo]
) -> List[Tuple[int, int, Tuple[int, int], int, int, int]]:
    """Every layout region as (layer group, region index, pool key, offset in pool, size, stride).

    The rank-independent description of where a page's bytes sit in its pool; two ranks can read each other's pages
    exactly when these agree.
    """
    placed = []
    for group in layout.groups:
        for index, region in enumerate(group.regions):
            pool = next((p for p in pools if p.contains(int(region.base))), None)
            if pool is None:
                raise ValueError(
                    f"layer group {group.layer_group_id} region {index} at {int(region.base):#x} is in no GPU pool"
                )
            if int(region.stride) != pool.slot_bytes:
                raise ValueError(
                    f"layer group {group.layer_group_id} region {index}: stride {region.stride} is not its pool's "
                    f"slot size {pool.slot_bytes}"
                )
            placed.append(
                (
                    int(group.layer_group_id),
                    index,
                    pool.key,
                    int(region.base) - pool.base,
                    int(region.size),
                    int(region.stride),
                )
            )
    return placed


@dataclass
class _PeerMap:
    """One peer's pools mapped into this process."""

    rank: int
    va: int = 0
    total: int = 0
    #: [address, size, handle, mapped] per imported chunk.
    handles: List[list] = field(default_factory=list)
    pool_va: Dict[Tuple[int, int], int] = field(default_factory=dict)
    pool_slots: Dict[Tuple[int, int], int] = field(default_factory=dict)
    #: Per layer group, the peer address of each region's slot 0, and the slots every region of the group has.
    region_bases: Dict[int, List[int]] = field(default_factory=dict)
    group_slots: Dict[int, int] = field(default_factory=dict)
    access: str = ""
    import_s: float = 0.0


class PeerFabric:
    """This rank's exported pools and its mappings of the other ranks' pools.

    Built on the executor thread at layout registration; read by loader threads (addresses only, no driver calls);
    torn down at shutdown once no loader runs.
    """

    def __init__(
        self, driver, device: int, layout, pools: Sequence[PoolInfo], read_only: bool = True
    ):
        self._driver = driver
        self.device = int(device)
        self._read_only = read_only
        self.pools = list(pools)
        self.placement = place_regions(layout, self.pools)
        #: Per layer group, (base, size, stride) of this rank's regions, in layout order.
        self.local_regions: Dict[int, List[Tuple[int, int, int]]] = {}
        for group in layout.groups:
            self.local_regions[int(group.layer_group_id)] = [
                (int(r.base), int(r.size), int(r.stride)) for r in group.regions
            ]
        self.peers: Dict[int, _PeerMap] = {}
        self.export_stats: Dict[str, object] = {}

    # ---- export ----

    def export(self) -> dict:
        """Walk and export every pool chunk. Raises if a chunk is not FABRIC or cannot be exported."""
        pools = []
        n_chunks = 0
        for pool in self.pools:
            # Exactly the slots' bytes: the chunk holding the last slot is followed to its end, and no chunk is started
            # past it (rounding the limit up to the largest chunk could reach into the next reservation when the
            # pool's own chunks are smaller).
            chunks, stop = walk_chunks(
                pool.base, pool.used_bytes, WALK_STEP, self._driver.handle_at
            )
            mapped = sum(c[1] for c in chunks)
            if not chunks or mapped < pool.used_bytes:
                raise RuntimeError(
                    f"pool {pool.key}: {mapped} B mapped from {pool.base:#x} < {pool.used_bytes} B of slots ({stop})"
                )
            try:
                before = self._driver.handle_at(pool.base - WALK_STEP)
            except Exception:  # noqa: BLE001 - nothing mapped below the pool: it starts a reservation
                before = None
            if before is not None and before == chunks[0][2]:
                # The walk only sees from the base up; a chunk that started below it would map shifted on the peer.
                raise RuntimeError(f"pool {pool.key}: its base {pool.base:#x} is inside a chunk")
            sizes = {c[1] for c in chunks}
            if any(c[0] != i * chunks[0][1] for i, c in enumerate(chunks)) or len(sizes) != 1:
                raise RuntimeError(
                    f"pool {pool.key}: chunks not uniform and contiguous: sizes {sorted(sizes)}"
                )
            exported = []
            for off, size, _handle in chunks:
                types, blob = self._driver.export_chunk(pool.base + off)
                if not blob:
                    raise RuntimeError(
                        f"pool {pool.key} chunk +{off:#x} is not FABRIC-exportable (requestedHandleTypes={types:#x})"
                    )
                exported.append((off, size, blob))
            n_chunks += len(exported)
            pools.append(
                {
                    "key": pool.key,
                    "slot_bytes": pool.slot_bytes,
                    "num_slots": pool.num_slots,
                    "mapped_bytes": mapped,
                    "chunks": exported,
                }
            )
        self.export_stats = {"pools": len(pools), "chunks": n_chunks}
        return {"pools": pools, "placement": self.placement}

    # ---- import ----

    def import_peer(self, rank: int, payload: dict) -> _PeerMap:
        """Map one peer's exported pools; on any failure undo what was mapped and raise."""
        mine = {(g, i): (key, off, size, stride) for g, i, key, off, size, stride in self.placement}
        theirs = {
            (g, i): (tuple(key), off, size, stride)
            for g, i, key, off, size, stride in payload["placement"]
        }
        if mine != theirs:
            diff = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))[:4]
            raise RuntimeError(
                f"rank {rank}'s KV slot layout differs from this rank's (regions {diff})"
            )
        pools = {tuple(p["key"]): p for p in payload["pools"]}
        own = {pool.key: pool for pool in self.pools}
        for key, pool in own.items():
            peer = pools.get(key)
            if peer is None or int(peer["slot_bytes"]) != pool.slot_bytes:
                raise RuntimeError(f"rank {rank} has no pool {key} with {pool.slot_bytes} B slots")
        started = time.perf_counter()
        m = _PeerMap(rank)
        self.peers[rank] = m
        try:
            align = max([WALK_STEP] + [int(c[1]) for p in pools.values() for c in p["chunks"]])
            offset = 0
            relative = {}
            for key, peer in pools.items():
                relative[key] = offset
                offset += _round_up(int(peer["mapped_bytes"]), align)
            m.total = offset
            m.va = self._driver.reserve(m.total, align)
            modes = set()
            for key, peer in pools.items():
                pool_va = m.va + relative[key]
                m.pool_va[key] = pool_va
                m.pool_slots[key] = int(peer["num_slots"])
                for off, size, blob in peer["chunks"]:
                    handle = self._driver.import_fabric(blob)
                    m.handles.append([pool_va + int(off), int(size), handle, False])
                    self._driver.map(pool_va + int(off), int(size), handle)
                    m.handles[-1][3] = True
                modes.add(self._set_access(pool_va, int(peer["mapped_bytes"]), peer["chunks"]))
            m.access = ",".join(sorted(modes))
            for g, i, key, off, _size, _stride in self.placement:
                m.region_bases.setdefault(g, []).append(m.pool_va[key] + off)
                slots = m.pool_slots[key]
                m.group_slots[g] = min(m.group_slots.get(g, slots), slots)
        except Exception:
            self._unmap(m)
            del self.peers[rank]
            raise
        m.import_s = time.perf_counter() - started
        return m

    def _set_access(self, pool_va: int, mapped: int, chunks) -> str:
        """One call over the pool (per chunk if refused); read-only first when asked, read-write if refused."""
        modes = [True, False] if self._read_only else [False]
        last = None
        for read_only in modes:
            try:
                self._driver.set_access(pool_va, mapped, self.device, read_only)
                return "ro" if read_only else "rw"
            except Exception as exc:  # noqa: BLE001
                last = exc
            try:
                for off, size, _blob in chunks:
                    self._driver.set_access(pool_va + int(off), int(size), self.device, read_only)
                return ("ro" if read_only else "rw") + "/chunk"
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise RuntimeError(f"cuMemSetAccess refused on a peer pool: {last}")

    def _unmap(self, m: _PeerMap) -> List[str]:
        errors = []
        for address, size, handle, mapped in reversed(m.handles):
            if mapped:
                try:
                    self._driver.unmap(address, size)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"unmap {address:#x}: {exc}")
            try:
                self._driver.release(handle)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"release: {exc}")
        m.handles = []
        if m.va:
            try:
                self._driver.free_va(m.va, m.total)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"free_va: {exc}")
            m.va = 0
        return errors

    def unmap_all(self) -> List[str]:
        """Unmap and release every peer's chunks and free the VA (no copy may be in flight). Returns the errors."""
        errors = []
        for rank in sorted(self.peers):
            errors += [f"rank {rank}: {e}" for e in self._unmap(self.peers[rank])]
        self.peers.clear()
        return errors

    # ---- copies ----

    def plan(
        self,
        donor: int,
        pages: Dict[int, Sequence[Tuple[int, int]]],
        donor_pages: Sequence[Sequence[int]],
    ) -> Tuple[List[int], List[int], List[int]]:
        """(dsts, srcs, sizes) that copy, per layer group, every (block, page here) of `pages` from the donor page
        `donor_pages[group][block]`.

        PeerLoadError("donor_page_missing") when the donor holds no page for a block this rank needs (a sliding
        window the donor's pin does not cover), ("donor_page_range") for an index beyond the donor's slots.
        """
        m = self.peers.get(donor)
        if m is None:
            raise PeerLoadError("no_mapping", f"rank {donor} is not mapped")
        dsts: List[np.ndarray] = []
        srcs: List[np.ndarray] = []
        sizes: List[np.ndarray] = []
        for group, entries in pages.items():
            if not entries:
                continue
            arr = np.asarray(entries, dtype=np.int64).reshape(-1, 2)
            blocks, b_pages = arr[:, 0], arr[:, 1]
            row = np.asarray(donor_pages[group] if group < len(donor_pages) else [], dtype=np.int64)
            if blocks.min() < 0 or blocks.max() >= len(row):
                raise PeerLoadError(
                    "donor_page_missing",
                    f"group {group}: donor offers {len(row)} blocks, block {blocks.max()} needed",
                )
            a_pages = row[blocks]
            missing = np.flatnonzero(a_pages < 0)
            if missing.size:
                raise PeerLoadError(
                    "donor_page_missing",
                    f"group {group}: donor holds no page for block {int(blocks[missing[0]])} "
                    f"({missing.size} of {blocks.size} blocks)",
                )
            if a_pages.max() >= m.group_slots[group] or b_pages.min() < 0:
                raise PeerLoadError(
                    "donor_page_range", f"group {group}: page beyond the donor's slots"
                )
            if blocks.size > 1:
                runs = np.flatnonzero((np.diff(a_pages) != 1) | (np.diff(b_pages) != 1)) + 1
                starts = np.concatenate(([0], runs))
            else:
                starts = np.zeros(1, dtype=np.int64)
            lengths = np.diff(np.concatenate((starts, [blocks.size])))
            for (base, size, stride), peer_base in zip(
                self.local_regions[group], m.region_bases[group]
            ):
                if size == stride:
                    dsts.append(base + stride * b_pages[starts])
                    srcs.append(peer_base + stride * a_pages[starts])
                    sizes.append(size * lengths)
                else:
                    dsts.append(base + stride * b_pages)
                    srcs.append(peer_base + stride * a_pages)
                    sizes.append(np.full(blocks.size, size, dtype=np.int64))
        if not dsts:
            return [], [], []
        return (
            np.concatenate(dsts).tolist(),
            np.concatenate(srcs).tolist(),
            np.concatenate(sizes).tolist(),
        )

    def describe(self) -> str:
        parts = [
            f"rank {m.rank}: {len(m.handles)} chunks, {m.total / (1 << 30):.2f} GiB VA, {m.access}, "
            f"{m.import_s:.2f}s"
            for m in self.peers.values()
        ]
        return "; ".join(parts) or "no peers"


class CopyEngine:
    """D2D copies on a given stream through the CUDA runtime: batched, or one call per copy."""

    def __init__(self, batched: bool = True):
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        self._cudart = cudart
        self._lock = threading.Lock()
        self._batched = bool(batched) and getattr(cudart, "cudaMemcpyBatchAsync", None) is not None
        self._fallback_logged = False

    @property
    def batched(self) -> bool:
        return self._batched

    def copy(
        self, dsts: Sequence[int], srcs: Sequence[int], sizes: Sequence[int], stream: int
    ) -> str:
        """Enqueue every copy on `stream`; returns the path taken ("batched" or "per-copy")."""
        if not sizes:
            return "none"
        cudart = self._cudart
        if self._batched and int(stream) not in (0, 1):
            try:
                attrs = cudart.cudaMemcpyAttributes()
                attrs.srcAccessOrder = (
                    cudart.cudaMemcpySrcAccessOrder.cudaMemcpySrcAccessOrderStream
                )
                result = cudart.cudaMemcpyBatchAsync(
                    [int(d) for d in dsts],
                    [int(s) for s in srcs],
                    [int(n) for n in sizes],
                    len(sizes),
                    [attrs],
                    [0],
                    1,
                    int(stream),
                )
                status = result[0] if isinstance(result, tuple) else result
                if status == cudart.cudaError_t.cudaSuccess:
                    return "batched"
                reason = f"returned {status}"
            except Exception as exc:  # noqa: BLE001 - degrade to the per-copy path, never fail on the API shape
                reason = f"raised {type(exc).__name__}: {exc}"
            with self._lock:
                self._batched = False
                if not self._fallback_logged:
                    self._fallback_logged = True
                    logger.warning(
                        f"kv-l1-peer: cudaMemcpyBatchAsync {reason}; peer loads use one cudaMemcpyAsync per copy "
                        "from now on"
                    )
        kind = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        for dst, src, size in zip(dsts, srcs, sizes):
            status = cudart.cudaMemcpyAsync(int(dst), int(src), int(size), kind, int(stream))[0]
            if status != cudart.cudaError_t.cudaSuccess:
                raise RuntimeError(
                    f"cudaMemcpyAsync D2D {size} B {int(src):#x} -> {int(dst):#x} failed: {status}"
                )
        return "per-copy"

    def synchronize(self, stream: int) -> None:
        cudart = self._cudart
        status = cudart.cudaStreamSynchronize(int(stream))
        status = status[0] if isinstance(status, tuple) else status
        if status != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaStreamSynchronize failed: {status}")
