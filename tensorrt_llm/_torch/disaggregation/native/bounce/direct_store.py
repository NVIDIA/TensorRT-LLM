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
"""Direct store (opt-in, TRTLLM_KV_BOUNCE_DIRECT_STORE): the context writer copies each KV fragment
straight into the generation worker's cache pool over the fabric, so the generation worker needs no
receive bounce region and runs no scatter.

The receiver exports the fabric handles behind its registered cache pools once; each writer imports
and maps them, translates the destination fragment addresses it already computes into its own
mapping, and runs one CTA-capped copy kernel. The bytes that land are the same bytes the bounce path
lands: the copy moves each fragment verbatim.

The mapping stays valid because the pools are fixed once they are registered with the transfer
agent; the per-fragment agent path relies on the same invariant."""

import os
import struct
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from tensorrt_llm import logger

try:
    from cuda.bindings import driver as cu
except ImportError:  # older cuda-python layout
    from cuda import cuda as cu

_ENV = "TRTLLM_KV_BOUNCE_DIRECT_STORE"
_CTAS_ENV = "TRTLLM_KV_BOUNCE_DIRECT_STORE_CTAS"
# A small grid keeps the writer's SM share low: the store rate over the fabric saturates well below
# a full grid, and a capped grid leaves the forward pass its SMs.
DEFAULT_CTAS = 64

# The probe step over a pool: the smallest physical granularity the cache pools are built from.
_PROBE_BYTES = 2 << 20
_FABRIC_HANDLE_BYTES = 64
_RANGE_HEADER = struct.Struct("<QQQQI")  # base, size, chunk, first-chunk offset, handle count
_PAYLOAD_HEADER = struct.Struct("<II")  # format version, range count
_PAYLOAD_VERSION = 1


def direct_store_from_env() -> bool:
    """Whether direct store is on. Unset or empty is off; anything other than 0 or 1 raises
    ValueError, so a typo cannot silently change the transfer path."""
    raw = os.environ.get(_ENV)
    if raw is None or raw.strip() == "":
        return False
    value = raw.strip()
    if value not in ("0", "1"):
        raise ValueError(f"{_ENV}={raw!r} is not supported; expected 0 or 1")
    return value == "1"


def direct_store_ctas_from_env() -> int:
    """The copy kernel's program count. Unset or empty is DEFAULT_CTAS; a value below 1 or not an
    integer raises ValueError."""
    raw = os.environ.get(_CTAS_ENV)
    if raw is None or raw.strip() == "":
        return DEFAULT_CTAS
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{_CTAS_ENV}={raw!r} is not an integer") from None
    if value < 1:
        raise ValueError(f"{_CTAS_ENV}={value} must be >= 1")
    return value


def _ck(result):
    """Unpack a cuda-python driver result, raising on an error code."""
    if isinstance(result, tuple):
        err, *rest = result
    else:
        err, rest = result, []
    if err != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {err}")
    if not rest:
        return None
    return rest[0] if len(rest) == 1 else rest


def _handle_runs(handles: Sequence[int]) -> List[Tuple[int, int]]:
    """Group the probe-step handle values into runs of one allocation: (start step, step count)."""
    runs: List[Tuple[int, int]] = []
    for i, h in enumerate(handles):
        if runs and handles[runs[-1][0]] == h:
            runs[-1] = (runs[-1][0], runs[-1][1] + 1)
        else:
            runs.append((i, 1))
    return runs


def plan_chunks(handles: Sequence[int]) -> Tuple[int, int, List[int]]:
    """From the handle behind each probe step of one range, derive the chunk size in steps, the
    offset of the range start inside its first chunk (in steps), and the run start of every chunk.

    Every chunk is one allocation of the same size mapped whole at consecutive offsets, so only the
    first run may be short (the range starts inside a chunk) and only the last may be short (the
    range ends inside one). The chunk size is read from the inner runs, so a range needs at least
    three runs; a shorter range or any other shape raises ValueError and direct store is not used,
    because a wrongly placed mapping would land bytes in the wrong pages."""
    runs = _handle_runs(handles)
    if len(runs) < 3:
        raise ValueError(f"range spans {len(runs)} allocation(s); at least 3 are needed")
    inner = {n for _, n in runs[1:-1]}
    if len(inner) != 1:
        raise ValueError(f"inner runs span {sorted(inner)} steps, expected one size")
    chunk = inner.pop()
    if runs[0][1] > chunk or runs[-1][1] > chunk:
        raise ValueError("an edge run is longer than the inner chunk size")
    if len(set(handles[s] for s, _ in runs)) != len(runs):
        raise ValueError("one allocation backs two separate runs")
    return chunk, chunk - runs[0][1], [s for s, _ in runs]


def export_pool_handles(ranges: Sequence[Tuple[int, int]]) -> bytes:
    """Export the fabric handles behind each (base, size) pool range of this process. Raises if a
    range is not fabric-exportable or not built from uniform chunks."""
    ft = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    out = [_PAYLOAD_HEADER.pack(_PAYLOAD_VERSION, len(ranges))]
    for base, size in ranges:
        if base % _PROBE_BYTES or size <= 0:
            raise ValueError(f"pool range 0x{base:x}+{size} is not {_PROBE_BYTES}-aligned")
        steps = (size + _PROBE_BYTES - 1) // _PROBE_BYTES
        handles = []
        try:
            for i in range(steps):
                handles.append(_ck(cu.cuMemRetainAllocationHandle(base + i * _PROBE_BYTES)))
            values = [int(h) for h in handles]
            chunk_steps, first_steps, starts = plan_chunks(values)
            blobs = []
            for s in starts:
                exported = _ck(cu.cuMemExportToShareableHandle(handles[s], ft, 0))
                blob = bytes(exported.data) if hasattr(exported, "data") else bytes(exported)
                if len(blob) != _FABRIC_HANDLE_BYTES:
                    raise ValueError(f"fabric handle of {len(blob)} bytes")
                blobs.append(blob)
        finally:
            # each retain took a reference; give every one back
            for h in handles:
                cu.cuMemRelease(h)
        out.append(
            _RANGE_HEADER.pack(
                base,
                size,
                chunk_steps * _PROBE_BYTES,
                first_steps * _PROBE_BYTES,
                len(blobs),
            )
        )
        out.extend(blobs)
    return b"".join(out)


def parse_pool_handles(payload: bytes) -> List[Tuple[int, int, int, int, List[bytes]]]:
    """Inverse of export_pool_handles: (base, size, chunk, first offset, handle blobs) per range."""
    version, count = _PAYLOAD_HEADER.unpack_from(payload, 0)
    if version != _PAYLOAD_VERSION:
        raise ValueError(f"direct store payload version {version}, expected {_PAYLOAD_VERSION}")
    pos = _PAYLOAD_HEADER.size
    ranges = []
    for _ in range(count):
        base, size, chunk, first, n = _RANGE_HEADER.unpack_from(payload, pos)
        pos += _RANGE_HEADER.size
        blobs = [
            payload[pos + i * _FABRIC_HANDLE_BYTES : pos + (i + 1) * _FABRIC_HANDLE_BYTES]
            for i in range(n)
        ]
        pos += n * _FABRIC_HANDLE_BYTES
        if first + size > n * chunk:
            raise ValueError("direct store payload: range exceeds its chunks")
        ranges.append((base, size, chunk, first, blobs))
    if pos != len(payload):
        raise ValueError("direct store payload: trailing bytes")
    return ranges


class PeerPools:
    """One receiver's cache pools, imported and mapped into this process. translate() turns the
    receiver's fragment addresses into addresses this process can store to."""

    def __init__(self, payload: bytes, device_id: int):
        self._device_id = device_id
        self._reservations: List[Tuple[int, int, List[int]]] = []  # va, size, handles
        bases, ends, local = [], [], []
        try:
            for base, size, chunk, first, blobs in parse_pool_handles(payload):
                va = self._map(chunk, blobs)
                bases.append(base)
                ends.append(base + size)
                local.append(va + first)
        except Exception:
            self.close()
            raise
        order = np.argsort(np.asarray(bases, dtype=np.int64))
        self._bases = np.asarray(bases, dtype=np.int64)[order]
        self._ends = np.asarray(ends, dtype=np.int64)[order]
        self._local = np.asarray(local, dtype=np.int64)[order]
        if np.any(self._bases[1:] < self._ends[:-1]):
            self.close()
            raise ValueError("direct store: overlapping receiver pool ranges")

    def _map(self, chunk: int, blobs: List[bytes]) -> int:
        ft = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        size = chunk * len(blobs)
        va = int(_ck(cu.cuMemAddressReserve(size, chunk, 0, 0)))
        handles: List[int] = []
        self._reservations.append((va, size, handles))
        for i, blob in enumerate(blobs):
            h = _ck(cu.cuMemImportFromShareableHandle(blob, ft))
            handles.append(h)
            _ck(cu.cuMemMap(va + i * chunk, chunk, 0, h, 0))
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = self._device_id
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _ck(cu.cuMemSetAccess(va, size, [access], 1))
        return va

    def translate(self, dst_ptrs: np.ndarray, sizes: np.ndarray) -> Optional[np.ndarray]:
        """Local addresses for the receiver's fragments, or None if any fragment is outside the
        imported pools (the caller then takes another path)."""
        dst = np.asarray(dst_ptrs, dtype=np.int64)
        if dst.size == 0:
            return dst.copy()
        idx = np.searchsorted(self._bases, dst, side="right") - 1
        if np.any(idx < 0):
            return None
        if np.any(dst + np.asarray(sizes, dtype=np.int64) > self._ends[idx]):
            return None
        return self._local[idx] + (dst - self._bases[idx])

    def close(self) -> None:
        for va, size, handles in self._reservations:
            # unmap what was mapped, then drop the imported handles and the reservation
            cu.cuMemUnmap(va, size)
            for h in handles:
                cu.cuMemRelease(h)
            cu.cuMemAddressFree(va, size)
        self._reservations = []


class DirectStoreWriter:
    """The writer side: imports each receiver's pools on first use and copies fragments into them.
    Thread-safe; a receiver whose pools cannot be imported is remembered and never retried."""

    def __init__(self, device_id: int, ctas: int):
        self._device_id = device_id
        self._ctas = ctas
        self._lock = threading.Lock()
        self._peer_locks: Dict[str, threading.Lock] = {}
        self._peers: Dict[str, Optional[PeerPools]] = {}
        self._local = threading.local()

    def _peer(self, peer_name: str, fetch: Callable[[], Optional[bytes]]) -> Optional[PeerPools]:
        with self._lock:
            if peer_name in self._peers:
                return self._peers[peer_name]
            lock = self._peer_locks.setdefault(peer_name, threading.Lock())
        with lock:  # one import per receiver; other writers to it wait for the outcome
            with self._lock:
                if peer_name in self._peers:
                    return self._peers[peer_name]
            pools: Optional[PeerPools] = None
            try:
                payload = fetch()
                if payload:
                    pools = PeerPools(payload, self._device_id)
                    logger.info(f"[kv-bounce] direct store: mapped the cache pools of {peer_name}")
                else:
                    logger.warning(
                        f"[kv-bounce] direct store: {peer_name} did not export its cache pools; "
                        "its transfers keep the existing path"
                    )
            except (RuntimeError, ValueError, struct.error) as e:
                logger.warning(
                    f"[kv-bounce] direct store: importing the cache pools of {peer_name} failed "
                    f"({e}); its transfers keep the existing path"
                )
                pools = None
            with self._lock:
                self._peers[peer_name] = pools
            return pools

    def peer_pools(
        self, peer_name: str, fetch: Callable[[], Optional[bytes]]
    ) -> Optional[PeerPools]:
        """The receiver's imported pools, importing them on first use; None when the receiver
        exports nothing or the import failed (remembered, as for stores)."""
        return self._peer(peer_name, fetch)

    def _stream(self) -> int:
        stream = getattr(self._local, "stream", None)
        if stream is None:
            from cuda.bindings import runtime as cudart

            from tensorrt_llm._utils import CUASSERT

            stream = CUASSERT(cudart.cudaStreamCreateWithFlags(cudart.cudaStreamNonBlocking))[0]
            self._local.stream = stream
        return stream

    def store(
        self,
        peer_name: str,
        fetch: Callable[[], Optional[bytes]],
        src_ptrs: np.ndarray,
        dst_ptrs: np.ndarray,
        sizes: np.ndarray,
    ) -> bool:
        """Copy every fragment into the receiver's pool and wait for it. Returns False, having moved
        nothing, when the receiver's pools are not mapped or a fragment falls outside them."""
        pools = self._peer(peer_name, fetch)
        if pools is None:
            return False
        local_dst = pools.translate(dst_ptrs, sizes)
        if local_dst is None:
            logger.warning_once(
                f"[kv-bounce] direct store: a fragment of {peer_name} is outside its exported "
                "pools; that transfer keeps the existing path",
                key="kv-bounce-direct-store-out-of-range",
            )
            return False
        from cuda.bindings import runtime as cudart

        from tensorrt_llm._utils import CUASSERT

        from .gather_scatter import copy_fragments_capped

        stream = self._stream()
        try:
            copy_fragments_capped(
                local_dst,
                np.asarray(src_ptrs, dtype=np.int64),
                np.asarray(sizes, dtype=np.int64),
                stream,
                num_programs=self._ctas,
            )
        except BaseException:
            # Whatever reached the stream before the fault still writes the receiver's pages and
            # reads ours: drain it before the caller reports the failure or releases anything.
            cudart.cudaStreamSynchronize(stream)
            raise
        CUASSERT(cudart.cudaStreamSynchronize(stream))
        return True

    def close(self) -> None:
        with self._lock:
            for pools in self._peers.values():
                if pools is not None:
                    pools.close()
            self._peers.clear()
