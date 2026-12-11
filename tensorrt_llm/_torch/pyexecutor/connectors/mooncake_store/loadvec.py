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
"""GIL-free prefix loads through host staging (`LOAD_VEC_ENV`, off by default).

A loader thread used to hold the GIL for O(pages x regions) Python work per
load: a region loop per page to resolve its device buffers, a loop per page to
describe the staging slots, `np.fromiter` over nested lists to plan the scatter,
and cuda-python marshalling three P x R Python int lists into one
`cudaMemcpyBatchAsync`. At production page rates that starves the executor
thread's launches.

This module replaces that per-element work with numpy per layer group and one
driver call per batch:

- `plan_load_batch` builds, for one batch, the store-call targets that
  `staging.describe_batch_for_get` returns and the flat `(dst, src, size,
  position)` arrays describing exactly the copies `staging._plan_copies` plans,
  from the per-group `(bases, strides, sizes)` arrays of `PageAddressing`;
- `memcpy_batch_flat` issues those copies as one `cuMemcpyBatchAsync` through
  ctypes on the driver, which drops the GIL for the call and takes the numpy
  buffers as they are.

Nothing here imports torch or cuda-python: the module is pure numpy plus ctypes.
"""

import ctypes
import os
import threading
import weakref
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from tensorrt_llm.logger import logger

__all__ = [
    "LOAD_VEC_ENV",
    "LoadBatchPlan",
    "driver_path",
    "load_vec_enabled",
    "memcpy_batch_flat",
    "plan_load_batch",
]

#: GIL-free prefix loads. "0" (default) keeps the loader exactly as it
#: was. "1" makes a loader thread (host staging, its own stream) plan each batch with numpy and scatter it with one
#: `cuMemcpyBatchAsync` (CUDA 12.8 ABI, via ctypes on libcuda); see `MooncakeStoreConnectorWorker._load_pages_vec`.
#: Same keys, store calls, bytes, destinations and stream: only how the host builds the descriptors changes.
LOAD_VEC_ENV = "TRTLLM_MOONCAKE_STORE_LOAD_VEC"


def load_vec_enabled(value: Optional[str] = None) -> bool:
    """Whether `LOAD_VEC_ENV` (or `value`, when given) turns the vectorized loader on.

    Raises:
        ValueError: For a value that is neither off ("", "0", "off", "false") nor on ("1", "on", "true").
    """
    raw = (os.environ.get(LOAD_VEC_ENV, "0") if value is None else value).strip().lower()
    if raw in ("", "0", "off", "false"):
        return False
    if raw in ("1", "on", "true"):
        return True
    raise ValueError(f"{LOAD_VEC_ENV} must be 0 or 1; got {raw!r}")


# ---- planning ----


class LoadBatchPlan(NamedTuple):
    """One batch of a staged load, planned: what the store reads into, and how the slots go back to the device."""

    #: Per page `[slot address]`, as `describe_batch_for_get` returns.
    target_addresses: List[List[int]]
    #: Per page `[page total]`, as `describe_batch_for_get` returns.
    target_sizes: List[List[int]]
    #: Device address, host address, byte count and region position (index of the region within its page) of
    #: every non-empty region copy: the triples `_plan_copies` produces, grouped by layer group (first-seen order)
    #: and page-major within a group. int64, contiguous.
    dst: np.ndarray
    src: np.ndarray
    size: np.ndarray
    position: np.ndarray
    #: Bytes the batch loads: the sum of its pages' totals.
    total_bytes: int


def _empty_plan() -> LoadBatchPlan:
    empty = np.zeros(0, dtype=np.int64)
    return LoadBatchPlan([], [], empty, empty, empty, empty, 0)


class _GroupTable(NamedTuple):
    """A layer group's non-empty regions, fixed for the life of the layout: what each page's copies are built from."""

    #: `[1, K]` bases, strides and slot offsets of the K non-empty regions, in region order.
    bases: np.ndarray
    strides: np.ndarray
    offsets: np.ndarray
    #: `[K]` sizes and region positions (index among all of the group's regions, empty ones included).
    sizes: np.ndarray
    positions: np.ndarray
    #: The page's total bytes (`bytes_per_page`).
    total: int


#: Per addressing, per layer group: its `_GroupTable`, built on first use (a race builds the same table twice).
_GROUP_TABLES: "weakref.WeakKeyDictionary[Any, Dict[int, _GroupTable]]" = (
    weakref.WeakKeyDictionary()
)


def _group_table(addressing, layer_group_id: int) -> _GroupTable:
    tables = _GROUP_TABLES.get(addressing)
    if tables is None:
        tables = _GROUP_TABLES.setdefault(addressing, {})
    table = tables.get(layer_group_id)
    if table is None:
        bases, strides, sizes = addressing.region_arrays(layer_group_id)
        # A slot holds the page's regions back to back in region order; an empty region moves no bytes but keeps
        # its position, as in `_plan_copies` (which numbers positions before dropping empty regions).
        offsets = np.cumsum(sizes) - sizes
        keep = np.flatnonzero(sizes > 0)
        table = _GroupTable(
            bases=np.ascontiguousarray(bases[keep][None, :]),
            strides=np.ascontiguousarray(strides[keep][None, :]),
            offsets=np.ascontiguousarray(offsets[keep][None, :]),
            sizes=np.ascontiguousarray(sizes[keep]),
            positions=keep.astype(np.int64),
            total=int(sizes.sum()),
        )
        tables[layer_group_id] = table
    return table


def _group_copies(
    table: _GroupTable, group_pages: np.ndarray, group_slots: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(dst, src, size, position)` of a group's pages, page-major, each a flat contiguous int64 array."""
    shape = (int(group_pages.size), int(table.sizes.size))
    dst = (table.bases + table.strides * group_pages[:, None]).reshape(-1)
    src = (group_slots[:, None] + table.offsets).reshape(-1)
    # A broadcast reshaped can stay a stride-0 view (one region, or one page): copy it out.
    size = np.ascontiguousarray(np.broadcast_to(table.sizes, shape).reshape(-1))
    position = np.ascontiguousarray(np.broadcast_to(table.positions, shape).reshape(-1))
    return dst, src, size, position


def plan_load_batch(
    addressing,
    groups: np.ndarray,
    pages: np.ndarray,
    slot_base: int,
    slot_bytes: int,
    *,
    pool: Any = None,
) -> Optional[LoadBatchPlan]:
    """Plan one batch of a staged load: page `i` is read into slot `i` and scattered to its device regions.

    Equivalent, page for page, to `describe_batch_for_get(pool, sizes)` and to `_plan_copies(slots, addresses,
    sizes)` over `addresses, sizes = [addressing.buffers(g, p) for g, p in zip(groups, pages)]`, with
    `slots[i] = slot_base + i * slot_bytes`, and raising what those raise:

    - the KeyError of an unknown group or the IndexError of a page out of range, for the first such page;
    - with `pool`, the ValueError of a batch wider than its slots;
    - the ValueError of a page larger than a slot (`pool.reserve`'s own when `pool` is given).

    Args:
        addressing: The `PageAddressing` the pages belong to.
        groups: Layer group id per page, in batch order.
        pages: Page slot index per page, in batch order.
        slot_base: Address of staging slot 0.
        slot_bytes: Slot width; slot `i` is at `slot_base + i * slot_bytes`.
        pool: The `HostStagingPool` the slots belong to, used only to raise its own errors.

    Returns:
        The plan, or None when the addressing has allocation cuts (a region of some page could be split, which the
        flat per-group arrays do not describe); the caller then uses the per-page path.
    """
    if addressing.has_cuts:
        return None
    group_ids, page_ids, present = addressing._checked(groups, pages)
    count = int(page_ids.size)
    if pool is not None and count > pool.num_slots:
        raise ValueError(f"batch of {count} pages exceeds {pool.num_slots} staging slots")
    if count == 0:
        return _empty_plan()

    slots = int(slot_base) + int(slot_bytes) * np.arange(count, dtype=np.int64)
    parts = []
    if len(present) == 1:
        table = _group_table(addressing, present[0])
        totals = np.full(count, table.total, dtype=np.int64)
        if table.sizes.size:
            parts.append(_group_copies(table, page_ids, slots))
    else:
        totals = np.empty(count, dtype=np.int64)
        for layer_group_id in present:
            table = _group_table(addressing, layer_group_id)
            rows = np.flatnonzero(group_ids == layer_group_id)
            totals[rows] = table.total
            if table.sizes.size:
                parts.append(_group_copies(table, page_ids[rows], slots[rows]))

    too_large = totals > int(slot_bytes)
    if too_large.any():
        total = int(totals[int(np.flatnonzero(too_large)[0])])
        if pool is not None:
            pool.reserve(total)  # raises the pool's own error
        raise ValueError(f"a {total} B page does not fit the {int(slot_bytes)} B staging slot")

    target_addresses = [[address] for address in slots.tolist()]
    target_sizes = [[total] for total in totals.tolist()]
    if not parts:
        empty = np.zeros(0, dtype=np.int64)
        return LoadBatchPlan(
            target_addresses, target_sizes, empty, empty, empty, empty, int(totals.sum())
        )
    if len(parts) == 1:
        dst, src, size, position = parts[0]
    else:
        dst, src, size, position = (np.concatenate(column) for column in zip(*parts))
    return LoadBatchPlan(
        target_addresses, target_sizes, dst, src, size, position, int(totals.sum())
    )


# ---- one GIL-free batched H2D copy through the driver ----

#: The driver ABI requested for `cuMemcpyBatchAsync`, on purpose: 12.8's prototype has the `failIdx` argument,
#: which CUDA 13's default (`cuMemcpyBatchAsync_v2`) dropped. Asking for 12080 pins the prototype below on any
#: driver that has the call, whatever toolkit the process was built against.
CUDA_ABI_VERSION = 12080
#: `CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM`: sources are read in stream order, as staging sets.
_SRC_ACCESS_ORDER_STREAM = 1
#: `CUmemcpyFlags::CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE`, as staging sets.
_FLAG_PREFER_OVERLAP_WITH_COMPUTE = 1
#: `CUdriverProcAddressQueryResult` names, for the engagement line.
_SYMBOL_STATUS = {0: "SUCCESS", 1: "SYMBOL_NOT_FOUND", 2: "VERSION_NOT_SUFFICIENT"}
#: `CUresult::CUDA_ERROR_NOT_INITIALIZED`: a lookup failing with it is retried on the next call, not cached.
_CUDA_ERROR_NOT_INITIALIZED = 3
#: `CUresult::CUDA_ERROR_INVALID_CONTEXT`: the calling thread has no current context yet. That batch falls back (the
#: runtime binds the primary context on its first call in the thread) and the next one tries the driver again.
_CUDA_ERROR_INVALID_CONTEXT = 201


class _CUmemLocation(ctypes.Structure):
    """`CUmemLocation` (cuda.h): `{CUmemLocationType type; int id;}`."""

    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemcpyAttributes(ctypes.Structure):
    """`CUmemcpyAttributes` (cuda.h, 12.8): `{srcAccessOrder; srcLocHint; dstLocHint; unsigned flags;}`."""

    _fields_ = [
        ("srcAccessOrder", ctypes.c_int),
        ("srcLocHint", _CUmemLocation),
        ("dstLocHint", _CUmemLocation),
        ("flags", ctypes.c_uint),
    ]


#: `CUresult cuMemcpyBatchAsync(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
#: CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs, size_t* failIdx, CUstream hStream)` (12.8 ABI).
#: A CFUNCTYPE foreign call releases the GIL for its duration.
_MEMCPY_BATCH_PROTO = ctypes.CFUNCTYPE(
    ctypes.c_int,  # CUresult
    ctypes.c_void_p,  # CUdeviceptr* dsts
    ctypes.c_void_p,  # CUdeviceptr* srcs
    ctypes.c_void_p,  # size_t* sizes
    ctypes.c_size_t,  # count
    ctypes.c_void_p,  # CUmemcpyAttributes* attrs
    ctypes.c_void_p,  # size_t* attrsIdxs
    ctypes.c_size_t,  # numAttrs
    ctypes.c_void_p,  # size_t* failIdx
    ctypes.c_void_p,  # CUstream
)


class _Driver:
    """The resolved `cuMemcpyBatchAsync`, its one attributes struct, and what the lookup found."""

    def __init__(self):
        self.lock = threading.Lock()
        self.resolved = False
        self.fn = None
        #: "cuGetProcAddress_v2", "cuGetProcAddress", or why neither was usable.
        self.path = "unresolved"
        self.lookup_result: Optional[int] = None
        self.symbol_status: Optional[int] = None
        self.driver_version: Optional[int] = None
        #: Set after a failing call: the batch path stays off for the process (the caller falls back).
        self.broken = False
        self.failure_logged = False
        attrs = _CUmemcpyAttributes()
        attrs.srcAccessOrder = _SRC_ACCESS_ORDER_STREAM
        attrs.srcLocHint = _CUmemLocation(0, 0)
        attrs.dstLocHint = _CUmemLocation(0, 0)
        attrs.flags = _FLAG_PREFER_OVERLAP_WITH_COMPUTE
        self.attrs = attrs
        self.attrs_idxs = (ctypes.c_size_t * 1)(0)

    def resolve(self):
        """The function pointer, resolved once (thread-safe); None when the driver does not offer it."""
        if self.resolved:
            return self.fn
        with self.lock:
            if not self.resolved:
                self._resolve_locked()
            return self.fn

    def _resolve_locked(self) -> None:
        try:
            lib = ctypes.CDLL("libcuda.so.1")
        except OSError as exc:
            self.path = f"libcuda.so.1 not loadable ({exc})"
            self.resolved = True
            return
        version = ctypes.c_int(0)
        get_version = getattr(lib, "cuDriverGetVersion", None)
        if get_version is not None:
            get_version.restype = ctypes.c_int
            get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
            if get_version(ctypes.byref(version)) == 0:
                self.driver_version = int(version.value)
        pfn = ctypes.c_void_p(0)
        status = ctypes.c_int(-1)
        lookup_v2 = getattr(lib, "cuGetProcAddress_v2", None)
        if lookup_v2 is not None:
            lookup_v2.restype = ctypes.c_int
            lookup_v2.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int),
            ]
            result = lookup_v2(
                b"cuMemcpyBatchAsync", ctypes.byref(pfn), CUDA_ABI_VERSION, 0, ctypes.byref(status)
            )
            self.path = "cuGetProcAddress_v2"
            self.symbol_status = int(status.value)
        else:
            lookup = getattr(lib, "cuGetProcAddress", None)
            if lookup is None:
                self.path = "libcuda has no cuGetProcAddress"
                self.resolved = True
                return
            lookup.restype = ctypes.c_int
            lookup.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            result = lookup(b"cuMemcpyBatchAsync", ctypes.byref(pfn), CUDA_ABI_VERSION, 0)
            self.path = "cuGetProcAddress"
        self.lookup_result = int(result)
        if result == 0 and pfn.value:
            self.fn = _MEMCPY_BATCH_PROTO(pfn.value)
        elif result == _CUDA_ERROR_NOT_INITIALIZED:
            return  # not cached: the next call looks again, once the process has initialized the driver
        self.resolved = True


_DRIVER = _Driver()


def driver_path() -> Dict[str, Any]:
    """How `memcpy_batch_flat` reaches the driver, for a one-line engagement log (resolves the symbol once).

    Keys: `available` (bool), `path` (the lookup used, or why none was usable), `abi` (the version requested),
    `lookup_result` (its CUresult), `symbol_status` (`CUdriverProcAddressQueryResult` name, `_v2` only),
    `driver_version` (`cuDriverGetVersion`), `broken` (a call has failed since).
    """
    fn = _DRIVER.resolve()
    status = _DRIVER.symbol_status
    return {
        "available": fn is not None,
        "path": _DRIVER.path,
        "abi": CUDA_ABI_VERSION,
        "lookup_result": _DRIVER.lookup_result,
        "symbol_status": None if status is None else _SYMBOL_STATUS.get(status, str(status)),
        "driver_version": _DRIVER.driver_version,
        "broken": _DRIVER.broken,
    }


def _as_u64(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    if array.dtype == np.uint64:
        return array
    if array.dtype == np.int64:
        return array.view(np.uint64)
    return array.astype(np.uint64)


def _log_failure_once(message: str) -> None:
    with _DRIVER.lock:
        if _DRIVER.failure_logged:
            return
        _DRIVER.failure_logged = True
    logger.warning(f"mooncake-store {LOAD_VEC_ENV}: {message}; falling back to the runtime copies")


def memcpy_batch_flat(
    dst: np.ndarray, src: np.ndarray, size: np.ndarray, stream_handle: int
) -> bool:
    """Issue `count` host-to-device copies `size[i]` bytes from `src[i]` to `dst[i]` as one `cuMemcpyBatchAsync`.

    One attributes struct covers every copy: stream-ordered source access, prefer overlap with compute (what
    `staging._memcpy_batch_async` sets through cuda-python). The arrays are handed to the driver as they are
    (uint64, contiguous), and the foreign call releases the GIL, so the GIL is held for O(1) work per batch.

    Returns:
        True when the copies are queued on `stream_handle` (or there are none). False, without raising, when the
        caller must issue them another way: no libcuda or no `cuMemcpyBatchAsync` (driver older than 12.8), the
        legacy NULL stream (the batch API refuses it), mismatched arrays, or a failing call (logged once; the
        batch path then stays off for the process, except after CUDA_ERROR_INVALID_CONTEXT, which only this
        thread's first calls can hit; copies are idempotent, so the caller may re-issue all of them even if some
        were queued).
    """
    handle = int(stream_handle or 0)
    if handle == 0 or _DRIVER.broken:
        return False
    count = int(np.size(dst))
    if int(np.size(src)) != count or int(np.size(size)) != count:
        _log_failure_once(
            f"{count} destinations for {np.size(src)} sources and {np.size(size)} sizes"
        )
        return False
    if count == 0:
        return True
    fn = _DRIVER.resolve()
    if fn is None:
        return False
    dsts = _as_u64(dst)
    srcs = _as_u64(src)
    sizes = _as_u64(size)
    fail_index = ctypes.c_size_t(0)
    result = fn(
        dsts.ctypes.data,
        srcs.ctypes.data,
        sizes.ctypes.data,
        count,
        ctypes.addressof(_DRIVER.attrs),
        ctypes.addressof(_DRIVER.attrs_idxs),
        1,
        ctypes.addressof(fail_index),
        handle,
    )
    if result == 0:
        return True
    if result != _CUDA_ERROR_INVALID_CONTEXT:
        _DRIVER.broken = True
    _log_failure_once(
        f"cuMemcpyBatchAsync of {count} copies failed with CUresult {result} (failIdx {fail_index.value}, "
        f"stream {handle:#x}, {driver_path()})"
    )
    return False
