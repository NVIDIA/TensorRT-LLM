# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-mix: the ONE interface between KV cache manager V2 and the attention code that reads two GPU cache levels.

A block of a request lives in exactly one of two GPU cache levels: level 0 (``gpu.hi``: the model's KV dtype,
every (layer, role) buffer in its own pool; new tokens are always written here) or the read-in-place level
(``gpu.lo``, cache level 1: one low-precision page per block). Everything in the GPU level group is read where it
is: nothing is pulled back to level 0 in order to be read, nothing is quantized twice.

**The reader.** A manager that has a low GPU level carries ONE :class:`LevelMixReader` in its attribute
``level_mix_reader`` (:data:`MANAGER_ATTRIBUTE`); attention finds it with :func:`get_level_mix_reader`. The model
family attaches it once, from ``manager.attach_level_mix_reader(codec_provider)``. Three readers derive from the
base class and compute what they computed before it existed:

- :class:`LevelMixRead` (this file; GLM-5.2 / the DSA family): ``kind = "gather"``;
- ``Dsv4LevelMixRead`` (``attention/backends/sparse/deepseek_v4/level_mix.py``; DeepSeek-V4): ``kind = "gather"``;
- ``LevelMixStagingReader`` (``level_mix_staging.py``; dense K / V, dense MLA, the attention layers of a hybrid
  manager): ``kind = "staging"``.

**The two connections** (``TRTLLM_KV_LEVEL_MIX_READ``, an engineering switch; there is no user configuration field
for it: the user configures the shares of the levels only):

- ``convert``, THE DEFAULT and the fallback of every family: the kernels are unchanged and read rows the framework
  prepared: the selected rows gathered after top-k into a scratch (piece "gather", sparse attention), or every
  cached row of the step's requests staged in the level-0 dtype (piece "staging", main's mixed-precision staging);
- ``direct``: what a family's own kernel offers on request (GLM-5.2: level-0 rows where they lie, gpu.lo rows
  through a scratch on the same row lattice; DeepSeek-V4: two pools and two index lists). Where ``direct`` is
  asked and a reader or a step cannot take it, the reader takes ``convert`` and logs why once.

**State is on the reader, not in the process.** Everything a reader decides from the environment (the connection,
the debug check, a family's private choices inside ``direct``) is decided ONCE, when the reader is attached
(:meth:`LevelMixReader.decide_from_environment`), and kept on the reader. No function of a step asks a
process-wide variable, so two managers of one process (two executors with different settings, a draft manager
beside a target manager) each read their own rows.

**What an executor announces is on its model, not in the process.** An attention library that chooses a kernel
per LAYER before the manager with a low GPU level exists (the KV estimation build runs first) asks the layer
which connection that manager will be read through: :func:`announce_level_mix_read` leaves it on the attention
backends of the executor's own model, :func:`announced_level_mix_read` reads it. A model whose executor
configured nothing carries no announcement and is served exactly as on main, whatever another executor of the
same process configured.

The first reader's page format: 352-byte ``fp8rope`` records of the latent KV
(``kv_cache_compression/level_mix_record_codec.py``), layers back to back, then every other buffer of the page
(the DSA indexer keys) unchanged. Nothing here moves or copies a page.
"""

from __future__ import annotations

import ctypes
import math
import os
import weakref
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import (
    KEY_ROLE,
    RECORD_BYTES,
    RECORD_RESIDUAL_DIM,
    RecordPageLayout,
)
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.logger import logger

from .level_mix_switch import env_flag, policy_moves_blocks

__all__ = [
    "ANNOUNCED_ATTRIBUTE",
    "KIND_GATHER",
    "KIND_STAGING",
    "LEVEL_MIX_CHECK_ENV",
    "LEVEL_MIX_READ_ENV",
    "MANAGER_ATTRIBUTE",
    "POOL_SCRATCH_ENV",
    "READ_CONVERT",
    "READ_DIRECT",
    "RECORD_RESIDUAL_DIM",
    "AddressLattice",
    "LayerGroupPages",
    "LevelMixRead",
    "LevelMixReadLayout",
    "LevelMixReader",
    "NearScratch",
    "UnifiedPages",
    "announce_level_mix_read",
    "announced_level_mix_read",
    "attach_level_mix_read",
    "build_read_layout",
    "check_step_tables",
    "check_written_blocks",
    "common_lattice",
    "fill_page_tables",
    "get_level_mix_reader",
    "level_mix_read_mode",
    "place_scratch",
    "reserve_scratch_range",
    "span_view",
    "unify_page_views",
]

#: Page index of a block that has no page in a level.
NO_PAGE = -1
#: The ONE attribute of a KV cache manager that holds its :class:`LevelMixReader`.
MANAGER_ATTRIBUTE = "level_mix_reader"
#: The attribute of an attention backend object (one per attention layer of a model) that holds what the
#: executor of its model announced (:func:`announce_level_mix_read`). Absent on a model whose executor
#: configured no low GPU level.
ANNOUNCED_ATTRIBUTE = "level_mix_read_announced"

#: The connection a deployment asks for (an engineering switch: no user configuration field names it):
#:   ``convert`` (default; the fallback of every family): the kernels are unchanged and read rows the framework
#:       prepared: the selected rows gathered after top-k into an FP8 scratch (sparse attention; the indexer reads
#:       the keys once per level), or main's staging copy (dense attention);
#:   ``direct``: what a family's own kernel offers on request: a kernel reads a row where it lies whenever it can
#:       (GLM-5.2: level-0 rows by attention, the keys of both levels by the indexer in one pass; DeepSeek-V4: the
#:       records by PrimTS, two pools and two index lists). A reader that does not offer it, and a step in which
#:       it does not fit, take ``convert`` and say why once.
#: Read once per reader, when the reader is attached (``LevelMixReader.decide_from_environment``).
LEVEL_MIX_READ_ENV = "TRTLLM_KV_LEVEL_MIX_READ"
READ_DIRECT = "direct"
READ_CONVERT = "convert"
#: Any value other than "", "0" or "off" adds checks that synchronize the device (every selected row must have
#: exactly one source row). The host-side checks of the page tables are always on. Read once per reader.
LEVEL_MIX_CHECK_ENV = "TRTLLM_KV_LEVEL_MIX_CHECK"
#: A family-private choice inside ``direct`` (GLM-5.2). "0": never take the scratch of the gpu.lo rows from
#: slots of the level-0 pool. Read once per reader.
POOL_SCRATCH_ENV = "TRTLLM_KV_LEVEL_MIX_POOL_SCRATCH"
#: The piece a reader's default connection is: every cached row of the step's requests staged for the unchanged
#: kernel (dense attention), or the rows selected after top-k gathered for it (sparse attention).
KIND_STAGING = "staging"
KIND_GATHER = "gather"
#: A row or page index a kernel takes is a non-negative int32.
MAX_INDEX = 2**31 - 1


def level_mix_read_mode() -> str:
    """The connection the environment asks for now: ``convert`` (unset) or ``direct``
    (:data:`LEVEL_MIX_READ_ENV`); any other value is an error.

    Called when a reader is attached. A step never calls it: it asks its reader (``reader.read_mode``).
    """
    mode = os.environ.get(LEVEL_MIX_READ_ENV, "").strip().lower() or READ_CONVERT
    if mode not in (READ_DIRECT, READ_CONVERT):
        raise ValueError(
            f"{LEVEL_MIX_READ_ENV}={mode!r}: expected {READ_DIRECT!r} or {READ_CONVERT!r}"
        )
    return mode


# ---- one base and one stride for memory in two places -----------------------------------------------------------
#
# The kernels that read KV take ONE base pointer (or one tensor) and an int32 row / page index. Two pools (level 0
# and the read-in-place level, or a pool and a scratch) can be read by one such kernel when every row of both is a
# whole number of one stride away from one base: then a row of either pool is just an index. Nothing is copied;
# the memory between the pools is never touched (an index only ever names a row of one of the pools).


@dataclass(frozen=True)
class AddressLattice:
    """Several memory ranges addressed from one base in units of one stride."""

    base: int  # address of unit 0: the lowest start
    stride: int  # bytes per unit
    offsets: tuple[int, ...]  # unit of each range's start, in the order the ranges were given
    units: int  # units from the base to the end of the highest range (rounded up)


def common_lattice(
    ranges: Sequence[tuple[int, int]], stride: int, max_units: int = MAX_INDEX
) -> Optional[AddressLattice]:
    """Put memory ranges on one lattice of ``stride`` bytes, or say it cannot be done.

    Args:
        ranges: ``(start address, bytes)`` of each range.
        stride: Bytes per unit; every start must be a whole number of units above the lowest start.
        max_units: The largest index the reader can take.

    Returns:
        The lattice, or None when a start is off the lattice or the span needs more than ``max_units`` units.
    """
    base = min(start for start, _ in ranges)
    if stride <= 0 or any((start - base) % stride for start, _ in ranges):
        return None
    end = max(start + nbytes for start, nbytes in ranges)
    units = -(-(end - base) // stride)
    if units > max_units:
        return None
    return AddressLattice(
        base=base,
        stride=stride,
        offsets=tuple((start - base) // stride for start, _ in ranges),
        units=units,
    )


def span_view(base: int, nbytes: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """``[nbytes]`` uint8 over device memory starting at ``base``.

    The span may cover memory between two pools that is not ours: a reader only ever follows an index that names
    a row of one of the pools, so the view is an addressing device, not a buffer to read through.
    """
    del device  # the pointer names the device
    return convert_to_torch_tensor(TensorWrapper(base, torch.uint8, [nbytes]))


@dataclass(frozen=True)
class UnifiedPages:
    """One strided view through which a paged reader reaches the pages of two pools.

    Page ``p`` of the level-0 view is page ``p * scale0 + offset0`` of :attr:`view`, slot ``s`` of the
    read-in-place view is page ``s * scale1 + offset1``. Pages of the view overlap in memory (its dim-0 stride is
    the lattice stride, usually smaller than a page); only the pages those two formulas name are real.
    """

    view: torch.Tensor  # [lattice units, rows per page, 1, row bytes] uint8, dim-0 stride = lattice stride
    scale0: int
    offset0: int
    scale1: int
    offset1: int

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.scale0, self.offset0, self.scale1, self.offset1)


def unify_page_views(
    view0: torch.Tensor, view1: torch.Tensor, stride_multiple: int = 16
) -> Optional[UnifiedPages]:
    """One view over the pages of ``view0`` (level 0) and ``view1`` (the read-in-place level), or None.

    Both views are ``[pages, rows per page, 1, row bytes]`` of one-byte elements, strided in dimension 0 only
    (dimension 0 = page), with the same page shape. The unified view has the greatest stride that puts both on
    one lattice.

    Args:
        view0: The level-0 view (page index = what the level-0 page table holds).
        view1: The read-in-place view (page index = the slot in that level's pool).
        stride_multiple: The lattice stride must be a multiple of this (TMA descriptors need 16 bytes).

    Returns:
        None when the views differ in page shape, when the lattice stride is not a multiple of
        ``stride_multiple``, or when a page index would not fit an int32.
    """
    if view0.shape[1:] != view1.shape[1:] or view0.element_size() != 1 or view1.element_size() != 1:
        return None
    if view0.stride()[1:] != view1.stride()[1:]:
        return None
    page_bytes = int(view0.shape[1] * view0.shape[2] * view0.shape[3])
    start0, start1 = int(view0.data_ptr()), int(view1.data_ptr())
    stride0, stride1 = int(view0.stride(0)), int(view1.stride(0))
    stride = math.gcd(math.gcd(stride0, stride1), abs(start1 - start0))
    if stride <= 0 or stride % stride_multiple:
        return None
    # The ranges end at the START of each view's last page: `units` is then the number of pages of the lattice.
    lattice = common_lattice(
        [
            (start0, (int(view0.shape[0]) - 1) * stride0 + 1),
            (start1, (int(view1.shape[0]) - 1) * stride1 + 1),
        ],
        stride,
    )
    if lattice is None:
        return None
    pages = lattice.units
    span = span_view(lattice.base, (pages - 1) * stride + page_bytes)
    view = torch.as_strided(
        span,
        (pages, int(view0.shape[1]), int(view0.shape[2]), int(view0.shape[3])),
        (stride, int(view0.stride(1)), int(view0.stride(2)), int(view0.stride(3))),
        0,
    )
    return UnifiedPages(
        view=view,
        scale0=stride0 // stride,
        offset0=lattice.offsets[0],
        scale1=stride1 // stride,
        offset1=lattice.offsets[1],
    )


# ---- device memory at a chosen address --------------------------------------------------------------------------
#
# A scratch a kernel reads together with a pool must lie within an int32 row index of the pool base. The pools of
# KV cache manager V2 reserve address ranges of many terabytes (`maxSlots * slotSize` per pool, cudaVirtMem.cpp),
# so memory from torch's allocator is usually out of reach. `NearScratch` maps device memory at an address next to
# the pool, with the CUDA virtual memory calls the manager itself uses for its pools.


class _CuMemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CuMemAllocFlags(ctypes.Structure):
    _fields_ = [
        ("compressionType", ctypes.c_ubyte),
        ("gpuDirectRDMACapable", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _CuMemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CuMemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags", _CuMemAllocFlags),
    ]


class _CuMemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CuMemLocation), ("flags", ctypes.c_int)]


_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_cuda_driver = None


def _driver():
    """libcuda with the argument types of the virtual memory calls (64-bit addresses and sizes)."""
    global _cuda_driver
    if _cuda_driver is None:
        lib = ctypes.CDLL("libcuda.so.1")
        u64, size_t, ptr = ctypes.c_ulonglong, ctypes.c_size_t, ctypes.POINTER
        lib.cuMemGetAllocationGranularity.argtypes = [ptr(size_t), ptr(_CuMemAllocationProp), ctypes.c_int]
        lib.cuMemAddressReserve.argtypes = [ptr(u64), size_t, size_t, u64, u64]
        lib.cuMemCreate.argtypes = [ptr(u64), size_t, ptr(_CuMemAllocationProp), u64]
        lib.cuMemMap.argtypes = [u64, size_t, size_t, u64, u64]
        lib.cuMemSetAccess.argtypes = [u64, size_t, ptr(_CuMemAccessDesc), size_t]
        lib.cuMemUnmap.argtypes = [u64, size_t]
        lib.cuMemRelease.argtypes = [u64]
        lib.cuMemAddressFree.argtypes = [u64, size_t]
        lib.cuMemAlloc_v2.argtypes = [ptr(u64), size_t]
        lib.cuMemFree_v2.argtypes = [u64]
        for name in (
            "cuMemAlloc_v2",
            "cuMemFree_v2",
            "cuMemGetAllocationGranularity",
            "cuMemAddressReserve",
            "cuMemCreate",
            "cuMemMap",
            "cuMemSetAccess",
            "cuMemUnmap",
            "cuMemRelease",
            "cuMemAddressFree",
        ):
            getattr(lib, name).restype = ctypes.c_int
        _cuda_driver = lib
    return _cuda_driver


#: Address range held per device before a manager reserves its pools: device ordinal -> [address, bytes, used].
_early_ranges: dict[int, list[int]] = {}
#: Address space of an early range. It costs no memory: only what a scratch maps into it is backed.
EARLY_RANGE_BYTES = 1 << 30


def reserve_scratch_range(device: Optional[int] = None) -> Optional[int]:
    """Hold a small address range on the device, once per process and device; call before the pools are reserved.

    The driver hands out the lowest free address range that fits. A range held before a manager reserves its
    pools therefore lies just below a pool whose own reservation is small (a pool that reserves terabytes is
    placed elsewhere; :meth:`NearScratch.near` then asks for an address below that pool instead).

    Returns:
        The address of the range, or None when the driver gave none (nothing depends on it: the scratch then
        falls back, see ``LevelMixRead.near_scratch``).
    """
    if not torch.cuda.is_available():
        return None
    device = torch.cuda.current_device() if device is None else device
    if device in _early_ranges:
        return _early_ranges[device][0]
    try:
        lib = _driver()
    except OSError:
        return None
    address = ctypes.c_ulonglong(0)
    with torch.cuda.device(device):
        torch.cuda.current_stream().synchronize()  # the context exists and is current on this thread
        if lib.cuMemAddressReserve(ctypes.byref(address), EARLY_RANGE_BYTES, 0, 0, 0):
            return None
    _early_ranges[device] = [int(address.value), EARLY_RANGE_BYTES, 0]
    return int(address.value)


class NearScratch:
    """Device memory mapped within ``reach`` bytes of an anchor address; ``tensor`` is its uint8 view."""

    #: Distances below the anchor at which an address range is asked for, nearest first.
    _STEPS = (0, 1 << 30, 1 << 32, 1 << 34, 1 << 36, 1 << 38)
    #: What the driver answered in the last :meth:`near` call that mapped nothing: (call, CUresult, address).
    last_failure: list = []

    def __init__(self, address: int, nbytes: int, handle: Optional[int], owns_range: bool = True) -> None:
        #: ``handle`` None: a plain device allocation (``cuMemAlloc``); else memory mapped into a reserved range.
        self.address, self.nbytes, self._handle = address, nbytes, handle
        #: Whether the address range is this mapping's own (else a piece of the device's early range).
        self._owns_range = owns_range
        self._open = True
        self.tensor: Optional[torch.Tensor] = span_view(address, nbytes)

    @classmethod
    def near(cls, anchor: int, nbytes: int, reach: int, device: int) -> Optional["NearScratch"]:
        """Map ``nbytes`` (rounded up to the allocation granularity) of device memory near ``anchor``.

        Args:
            anchor: The address to stay close to (a pool base).
            nbytes: Bytes needed.
            reach: Every byte of the mapping must be less than this many bytes from the anchor.
            device: CUDA device ordinal of the current context.

        Returns:
            None when no address range within reach could be reserved or a driver call failed.
        """
        failure = cls.last_failure = []
        try:
            lib = _driver()
        except OSError as error:
            failure.append(("libcuda.so.1", str(error), 0))
            return None
        prop = _CuMemAllocationProp()
        prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device
        granularity = ctypes.c_size_t(0)
        code = lib.cuMemGetAllocationGranularity(ctypes.byref(granularity), ctypes.byref(prop), 0)
        if code:
            failure.append(("cuMemGetAllocationGranularity", code, 0))
            return None
        grain = max(int(granularity.value), 1)
        size = -(-nbytes // grain) * grain
        address = ctypes.c_ulonglong(0)
        # 0. A plain device allocation made now. Once the pools hold their address ranges the driver places
        #    new allocations in the same low part of the address space (seen with GLM-5.2 on 4 GPUs: 179 GiB
        #    above the level-0 pool, where buffers allocated before the pools were 130 TB away).
        code = lib.cuMemAlloc_v2(ctypes.byref(address), size)
        if code:
            failure.append(("cuMemAlloc", code, 0))
        else:
            got = int(address.value)
            if max(abs(got - anchor), abs(got + size - anchor)) < reach:
                return cls(got, size, None)
            failure.append(("cuMemAlloc gave", got, 0))
            lib.cuMemFree_v2(got)
        reserved = None
        owns_range = True
        # 1. The range held before the pools were reserved (reserve_scratch_range), when it is in reach.
        early = _early_ranges.get(device)
        if early is not None and early[2] + size <= early[1]:
            start = early[0] + early[2]
            if max(abs(start - anchor), abs(start + size - anchor)) < reach:
                reserved, owns_range = start, False
                early[2] += size
            else:
                failure.append(("early range out of reach", early[0], anchor))
        else:
            failure.append(("no early range" if early is None else "early range used up", 0, 0))
        # 2. A range just below the anchor. The address is a request: the driver may hand out another range.
        for step in cls._STEPS if reserved is None else ():
            hint = (anchor - step - size) // grain * grain
            if hint <= 0 or anchor - hint >= reach:
                break
            code = lib.cuMemAddressReserve(ctypes.byref(address), size, grain, hint, 0)
            if code:
                failure.append(("cuMemAddressReserve", code, hint))
                continue
            got = int(address.value)
            if max(abs(got - anchor), abs(got + size - anchor)) < reach:
                reserved = got
                break
            failure.append(("cuMemAddressReserve gave", got, hint))
            lib.cuMemAddressFree(got, size)
        if reserved is None:
            # 3. No address asked for: the lowest free range that fits, which may well be in reach.
            code = lib.cuMemAddressReserve(ctypes.byref(address), size, 0, 0, 0)
            got = int(address.value)
            if code:
                failure.append(("cuMemAddressReserve", code, 0))
            elif max(abs(got - anchor), abs(got + size - anchor)) < reach:
                reserved = got
            else:
                failure.append(("cuMemAddressReserve gave", got, 0))
                lib.cuMemAddressFree(got, size)
        if reserved is None:
            return None

        def give_back() -> None:
            if owns_range:
                lib.cuMemAddressFree(reserved, size)

        handle = ctypes.c_ulonglong(0)
        code = lib.cuMemCreate(ctypes.byref(handle), size, ctypes.byref(prop), 0)
        if code:
            failure.append(("cuMemCreate", code, reserved))
            give_back()
            return None
        access = _CuMemAccessDesc()
        access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device
        access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        code = lib.cuMemMap(reserved, size, 0, handle.value, 0)
        if code:
            failure.append(("cuMemMap", code, reserved))
            lib.cuMemRelease(handle.value)
            give_back()
            return None
        code = lib.cuMemSetAccess(reserved, size, ctypes.byref(access), 1)
        if code:
            failure.append(("cuMemSetAccess", code, reserved))
            lib.cuMemUnmap(reserved, size)
            lib.cuMemRelease(handle.value)
            give_back()
            return None
        return cls(reserved, size, int(handle.value), owns_range)

    def close(self) -> None:
        """Unmap and free; the view must not be used afterwards."""
        if not self._open:
            return
        self._open = False
        lib = _driver()
        self.tensor = None
        if self._handle is None:
            lib.cuMemFree_v2(self.address)
            return
        lib.cuMemUnmap(self.address, self.nbytes)
        lib.cuMemRelease(self._handle)
        if self._owns_range:
            lib.cuMemAddressFree(self.address, self.nbytes)
        # A piece of the early range stays reserved (and is not handed out again) for the life of the process.


def place_scratch(pool_base: int, pool_rows: int, raw: torch.Tensor, row_bytes: int) -> Optional[tuple]:
    """Put a scratch on the row lattice of a pool, so that one base pointer and a row index reach both.

    Args:
        pool_base: Address of row 0 of the pool.
        pool_rows: Rows of the pool.
        raw: uint8 buffer the scratch lives in; it holds at least one row more than the scratch needs.
        row_bytes: Bytes per row of both.

    Returns:
        ``(scratch, base, pool_bias, scratch_bias, scratch_rows)``: the scratch as a uint8 view that starts a
        whole number of rows away from the pool; the base pointer for the attention kernel; the row index of
        pool row 0 and of scratch row 0 from that base; the rows the view holds. None when a row index would
        not fit an int32.
    """
    pad = (pool_base - raw.data_ptr()) % row_bytes
    scratch = raw[pad:]
    scratch_rows = scratch.numel() // row_bytes
    start = scratch.data_ptr()
    base = min(pool_base, start)
    pool_bias = (pool_base - base) // row_bytes
    scratch_bias = (start - base) // row_bytes
    if max(pool_bias + pool_rows, scratch_bias + scratch_rows) > MAX_INDEX:
        return None
    return scratch, base, pool_bias, scratch_bias, scratch_rows


def nvfp4_decode_table(device: torch.device) -> torch.Tensor:
    """``[16 * 256]`` uint8: the E4M3 byte of (E2M1 nibble) x (E4M3 scale byte), at ``nibble * 256 + scale``.

    The product is exact in float32 and is rounded to nearest, ties to the even code, saturating: the result of
    the NVFP4 gather kernels (``cvt.rn.satfinite``) for the same record bytes. Both record formats (352-byte
    ``fp8rope`` and 288-byte D512) decode a value this way.
    """
    from tensorrt_llm._torch.kv_cache_compression.level_mix_record_codec import (
        _round_to_e4m3,
        _Tables,
    )

    tables = _Tables(device)
    product = tables.e2m1.view(16, 1) * torch.nan_to_num(tables.e4m3, nan=0.0).view(1, 256)
    code = _round_to_e4m3(product.abs(), tables).to(torch.uint8)
    code = code | (torch.signbit(product).to(torch.uint8) << 7)
    return code.reshape(-1).contiguous()


@dataclass(frozen=True)
class LayerGroupPages:
    """The ``gpu.lo`` pool of one layer group (life cycle): what every reader's layout says per layer group."""

    layer_group_id: int
    pool_base: int  # address of slot 0
    page_bytes: int  # bytes from one slot to the next
    num_slots: int


class _OneLayerGroup:
    """``groups`` of a layout that reads ONE layer group at gpu.lo (the two record formats)."""

    @property
    def groups(self) -> Mapping[int, LayerGroupPages]:
        """Layer group id -> its gpu.lo pool (one entry)."""
        group = int(self.layer_group_id)
        return {group: LayerGroupPages(group, int(self.pool_base), int(self.page_bytes), int(self.num_slots))}


@dataclass(frozen=True)
class LevelMixReadLayout(_OneLayerGroup):
    """Where a reader finds things in the read-in-place level. Fixed for the life of a manager."""

    level: int  # cache level that is read in place
    layer_group_id: int  # the layer group (life cycle) of the latent layers
    tokens_per_block: int
    pool_base: int  # address of slot 0 of the level's pool
    page_bytes: int  # bytes from one slot to the next (one page of the codec)
    num_slots: int
    #: Records per page: the page stride of the NVFP4 MLA gather ops, in rows of 352 bytes.
    rows_per_page: int
    #: Manager layer id -> row, inside a page, of the layer's token 0 (layer position * tokens_per_block).
    key_row_offsets: Mapping[int, int]
    #: (manager layer id, role) -> (byte offset inside a page, bytes) of a buffer the codec copies unchanged.
    buffer_offsets: Mapping[tuple[int, str], tuple[int, int]]

    @property
    def num_pool_rows(self) -> int:
        """Record rows from the pool base to its end: the ``num_pool_tokens`` bound of the gather ops."""
        return self.num_slots * self.rows_per_page

    def key_row(self, slot: int, layer_id: int, token: int = 0) -> int:
        """Record row, counted from the pool base, of ``token`` of ``layer_id`` in level-1 slot ``slot``."""
        return slot * self.rows_per_page + self.key_row_offsets[int(layer_id)] + token


def build_read_layout(native_manager: object, record_layout: RecordPageLayout) -> LevelMixReadLayout:
    """Combine the codec's page layout with where the native manager put the read-in-place pool.

    Args:
        native_manager: ``tensorrt_llm.runtime.kv_cache_manager_v2.KVCacheManager`` built with a GPU tier that has
            ``read_in_place=True`` and with the record codec.
        record_layout: The page the codec writes for the latent layers' life cycle.

    Raises:
        ValueError: The manager and the codec disagree, or a reader could not address the pool.
    """
    from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

    level = native_manager.read_in_place_level
    if level is None:
        raise ValueError("Level-mix read: the KV cache manager has no read-in-place cache level")
    level = int(level)
    key_layers = record_layout.key_layer_ids
    groups = {int(native_manager.get_layer_group_id(layer_id)) for layer_id in key_layers}
    if len(groups) != 1:
        raise ValueError(f"Level-mix read: the latent layers are in several layer groups {sorted(groups)}")
    layer_group_id = groups.pop()
    page_bytes = int(native_manager.get_in_place_page_bytes(layer_group_id))
    if page_bytes != record_layout.cold_page_bytes:
        raise ValueError(
            f"Level-mix read: the read-in-place level holds pages of {page_bytes} bytes but the record codec "
            f"writes {record_layout.cold_page_bytes} bytes for layer group {layer_group_id}"
        )
    pool_base = int(native_manager.get_in_place_pool_base_address(layer_group_id))
    # The gather reads 16-byte vectors from a record, and a row index must reach every record of the pool.
    if page_bytes % RECORD_BYTES or page_bytes % 16 or pool_base % 16:
        raise ValueError(
            f"Level-mix read: page of {page_bytes} bytes at {pool_base:#x} is not a whole number of "
            f"{RECORD_BYTES}-byte records on a 16-byte boundary"
        )
    pool_group = native_manager.get_life_cycle_pool_group_indices(CacheLevel(level))[layer_group_id]
    num_slots = int(native_manager.get_storage_statistics(CacheLevel(level))[pool_group].total)
    rows_per_page = page_bytes // RECORD_BYTES
    if num_slots * rows_per_page >= 2**31 - 1:
        raise ValueError(
            f"Level-mix read: {num_slots} pages of {rows_per_page} rows do not fit a 32-bit row index"
        )
    return LevelMixReadLayout(
        level=level,
        layer_group_id=layer_group_id,
        tokens_per_block=record_layout.tokens_per_block,
        pool_base=pool_base,
        page_bytes=page_bytes,
        num_slots=num_slots,
        rows_per_page=rows_per_page,
        key_row_offsets={
            int(layer_id): record_layout.layer_row_offset(layer_id) for layer_id in key_layers
        },
        buffer_offsets={
            (int(layer_id), str(role)): (int(offset), int(nbytes))
            for layer_id, role, offset, nbytes in record_layout.other_buffers
        },
    )


def fill_page_tables(
    kv_caches: Sequence[object],
    layer_group_id: int,
    level0: np.ndarray,
    level1: np.ndarray,
    request_ids: Optional[Sequence[int]] = None,
) -> None:
    """Write the two page tables of a batch: the slot of each block in its level, :data:`NO_PAGE` elsewhere.

    The two native calls every reader's tables come from: ``get_base_page_indices`` (a block that sits in the
    read-in-place level is already -1 there) and ``get_in_place_page_indices``.

    Args:
        kv_caches: The native KV cache of each request, in batch order; None for a request the manager does
            not know (its row stays :data:`NO_PAGE`).
        layer_group_id: The layer group (life cycle) whose pages are asked for.
        level0: ``(batch, blocks)`` int32, filled with level-0 slots (unscaled: the manager's base page index).
        level1: ``(batch, blocks)`` int32, filled with read-in-place slots.
        request_ids: The request of each row, for the error message.

    Raises:
        RuntimeError: A block has a page in both levels.
    """
    level0.fill(NO_PAGE)
    level1.fill(NO_PAGE)
    width = level0.shape[1]
    for row, kv_cache in enumerate(kv_caches):
        if kv_cache is None:
            continue
        count = min(int(kv_cache.num_blocks), width)
        if count == 0:
            continue
        level0[row, :count] = np.frombuffer(
            kv_cache.get_base_page_indices(layer_group_id), dtype=np.int32, count=count
        )
        level1[row, :count] = kv_cache.get_in_place_page_indices(layer_group_id)[:count]
    both = (level0 >= 0) & (level1 >= 0)
    if both.any():
        row, block = (int(index) for index in np.argwhere(both)[0])
        request = f"batch row {row}" if request_ids is None else f"request {request_ids[row]}"
        raise RuntimeError(
            f"Level-mix read: block {block} of {request} has a page in level 0 (slot "
            f"{int(level0[row, block])}) and in the read-in-place level (slot {int(level1[row, block])}); "
            f"batch row {row}, layer group {int(layer_group_id)}: a block is in exactly one GPU level"
        )


def check_step_tables(
    request_ids: Sequence[int],
    level0: np.ndarray,
    level1: np.ndarray,
    *,
    used_blocks: Sequence[int],
    first_written_block: Optional[Sequence[int]] = None,
    layer_group_id: Optional[int] = None,
) -> np.ndarray:
    """The one host check of a step, before its page tables go to the device. Always on.

    Every reader's step hook calls it with the two tables of :meth:`LevelMixReader.page_tables`.

    Args:
        request_ids: The requests of the batch, in batch order.
        level0: ``(batch, blocks)`` int: the level-0 page of each block, negative when it is not there.
        level1: ``(batch, blocks)`` int: the gpu.lo slot of each block, negative when it is not there.
        used_blocks: Per request, the blocks that hold KV of this step (cached and new tokens), capped at the
            blocks the request's cache holds. Every one of them must have a page in one of the two levels.
        first_written_block: Per request, the first block the kernels write in this step
            (``cached tokens // tokens_per_block``); None: the write is not checked. New tokens are always
            written at gpu.hi (``kernel_writes = (gpu.hi,)``), so no block from there on may be in gpu.lo.
        layer_group_id: The layer group of the tables, for the messages.

    Returns:
        ``(batch, blocks)`` bool: the used blocks that are in gpu.lo.

    Raises:
        RuntimeError: A used block is in no level ("Level-mix read: ..."), or a block the step writes is in
            gpu.lo ("Level-mix write: ...").
    """
    columns = np.arange(level0.shape[1])[None, :]
    used = columns < np.asarray(used_blocks, dtype=np.int64).reshape(-1, 1)
    group = "" if layer_group_id is None else f" (layer group {int(layer_group_id)})"
    missing = used & (level0 < 0) & (level1 < 0)
    if missing.any():
        row, block = (int(index) for index in np.argwhere(missing)[0])
        raise RuntimeError(
            f"Level-mix read: block {block} of request {request_ids[row]}{group} has no page in gpu.hi and "
            f"none in gpu.lo (batch row {row}, {int(np.asarray(used_blocks).reshape(-1)[row])} blocks in use): "
            "attention would read another page for it"
        )
    in_low = used & (level1 >= 0)
    if first_written_block is not None:
        check_written_blocks(request_ids, np.where(used, level1, NO_PAGE), first_written_block, layer_group_id)
    return in_low


def check_written_blocks(
    request_ids: Sequence[int],
    level1: np.ndarray,
    first_written_block: Sequence[int],
    layer_group_id: Optional[int] = None,
) -> None:
    """The write half of :func:`check_step_tables`: no block a step writes may be in gpu.lo.

    For a step hook that has checked its level-0 table itself and holds the gpu.lo table only.

    Args:
        request_ids: The requests of the batch, in batch order.
        level1: ``(batch, blocks)`` int: the gpu.lo slot of each block, negative when it is not there.
        first_written_block: Per request, the first block the kernels write in this step
            (``cached tokens // tokens_per_block``).
        layer_group_id: The layer group of the table, for the message.

    Raises:
        RuntimeError: "Level-mix write: ...".
    """
    columns = np.arange(level1.shape[1])[None, :]
    written = (level1 >= 0) & (columns >= np.asarray(first_written_block, dtype=np.int64).reshape(-1, 1))
    if written.any():
        row, block = (int(index) for index in np.argwhere(written)[0])
        group = "" if layer_group_id is None else f" (layer group {int(layer_group_id)})"
        raise RuntimeError(
            f"Level-mix write: block {block} of request {request_ids[row]}{group} is written in this step "
            f"but is in gpu.lo (slot {int(level1[row, block])}; batch row {row}): new tokens are written at "
            "gpu.hi only, and a block that still takes tokens must not have been moved"
        )


_logged_reader_lines: set = set()


class LevelMixReader:
    """What attention needs of ONE KV cache manager to read its low GPU level (gpu.lo) where the pages are.

    The base class of the three readers; it holds what they repeat. A subclass sets :attr:`kind` and
    :attr:`connections`, builds its own layout and keeps the row placement inside a gpu.lo page that only its
    kernels read. Level-0 pools and level-0 tables never come from a reader: a family keeps its own accessors.

    Members every reader has (``notes/census/API-DESIGN.md`` 9.2):

    - ``kind``: ``"staging"`` or ``"gather"``, the piece its default connection is;
    - ``connections``: ``{"convert"}`` or ``{"convert", "direct"}``;
    - ``manager``: the KV cache manager it reads (set by :meth:`attach`);
    - ``layout``: ``.level``, ``.tokens_per_block``, ``.groups[layer group]`` -> :class:`LayerGroupPages`;
    - ``layer_group_ids``: the layer groups it reads at gpu.lo;
    - ``requested_read_mode`` / ``read_mode``: the connection asked for when the reader was attached, and the
      one it takes (``convert`` when ``direct`` is asked and not offered);
    - ``check``: the debug check, as asked when the reader was attached;
    - :meth:`reads_layer`, :meth:`pool_bytes`, :meth:`page_tables`, :meth:`read_taken`, :meth:`read_counts`,
      :meth:`release`.
    """

    #: The piece this reader's default connection is (:data:`KIND_STAGING` or :data:`KIND_GATHER`).
    kind: str = ""
    #: The connections this reader offers. ``convert`` is always one of them.
    connections: FrozenSet[str] = frozenset({READ_CONVERT})

    def __init__(
        self,
        layout: object,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        """
        Args:
            layout: Where things are in the read-in-place level (``level``, ``tokens_per_block``, ``groups``).
            kv_cache_of: Request id -> the request's native KV cache (None for a request the manager does not
                know); taken from ``manager.kv_cache_map`` when not given.
            manager: The KV cache manager; :meth:`attach` sets it when the reader is built before it is known.
        """
        self.layout = layout
        self.manager = manager
        self._kv_cache_of = kv_cache_of
        #: The layer groups whose gpu.lo pages this reader reads.
        self.layer_group_ids: FrozenSet[int] = frozenset(int(group) for group in layout.groups)
        #: The per-metadata read states that read through this object (every CUDA graph has a metadata of its
        #: own); each offers ``read_counts()``. Empty for a reader whose counters are its own.
        self.batches: weakref.WeakSet = weakref.WeakSet()
        self._pools: Dict[int, torch.Tensor] = {}
        self._taken: Optional[str] = None
        self._said: set = set()
        self.decide_from_environment()

    # ---- decided once, when the reader is attached ------------------------------------------------------------

    def decide_from_environment(self) -> None:
        """Take from the environment, NOW, everything this reader decides from it, and keep it on the reader.

        Called once, by the constructor (a reader is built when it is attached). No function of a step reads
        the environment again: a metadata takes ``read_mode`` and ``check`` from its reader. (A test that
        changes a variable after it built its reader calls this again; nothing in the product does.)
        """
        #: The connection the deployment asked for when the reader was attached.
        self.requested_read_mode: str = level_mix_read_mode()
        #: The connection this reader takes: the one asked for when it offers it, else ``convert``.
        self.read_mode: str = (
            self.requested_read_mode if self.requested_read_mode in self.connections else READ_CONVERT
        )
        #: Whether the device checks of the read path run.
        self.check: bool = env_flag(LEVEL_MIX_CHECK_ENV)
        self._taken = None

    def attach(self, manager: object) -> "LevelMixReader":
        """Make this the reader of ``manager`` (its attribute :data:`MANAGER_ATTRIBUTE`) and say once per
        manager class and setting which connection reads its low GPU level."""
        self.manager = manager
        setattr(manager, MANAGER_ATTRIBUTE, self)
        name = type(manager).__name__
        line = (
            f"Level-mix read: {name}: the {self.kind!r} reader reads gpu.lo (cache level "
            f"{getattr(self.layout, 'level', '?')}, layer groups {sorted(self.layer_group_ids)}) through the "
            f"{self.read_mode!r} connection (asked: {self.requested_read_mode!r}"
            f"{'' if os.environ.get(LEVEL_MIX_READ_ENV, '').strip() else ', the default'}; offered: "
            f"{sorted(self.connections)}). "
            + (
                "convert = the kernels are unchanged and read rows prepared for them ("
                + (
                    "every cached row of the step's requests staged in the level-0 dtype"
                    if self.kind == KIND_STAGING
                    else "the rows selected after top-k gathered into a scratch"
                )
                + ")"
                if self.read_mode == READ_CONVERT
                else "direct = the family's kernel reads both GPU levels; a step in which it does not fit "
                "takes convert and says why once"
            )
        )
        if self.read_mode != self.requested_read_mode:
            line += (
                f". {self.requested_read_mode!r} was asked and this reader does not offer it: it takes "
                f"{READ_CONVERT!r}, the default connection"
            )
        if line not in _logged_reader_lines:
            _logged_reader_lines.add(line)
            logger.info(line)
        return self

    # ---- what a step asks ------------------------------------------------------------------------------------

    def _group(self, layer_group_id: Optional[int]) -> int:
        """``layer_group_id``, or the reader's only layer group when None."""
        if layer_group_id is not None:
            return int(layer_group_id)
        if len(self.layer_group_ids) != 1:
            raise ValueError(
                f"Level-mix read: this reader reads the layer groups {sorted(self.layer_group_ids)}; name one"
            )
        return next(iter(self.layer_group_ids))

    def manager_layer_ids(self, layer_idx: int) -> Tuple[int, ...]:
        """The manager's layer ids of a (model) layer; empty for a layer the manager does not hold.

        One id for a manager that keeps one buffer set per model layer (``manager.layer_offsets``). A family
        whose manager keeps several layers per model layer (DeepSeek-V4: the sliding window, the compressed
        rows, the indexer keys) overrides this and names them all.
        """
        local_layer = getattr(self.manager, "layer_offsets", {}).get(layer_idx)
        return () if local_layer is None else (int(local_layer),)

    def reads_layer(self, layer_idx: int) -> bool:
        """Whether this reader reads pages of the (model) layer at gpu.lo: one of the layer's manager layer
        ids (:meth:`manager_layer_ids`) is in a layer group of :attr:`layer_group_ids`. False for a layer
        the manager does not hold."""
        own = set(self.manager_layer_ids(layer_idx))
        if not own:
            return False
        # A layer whose buffers are split over several layer groups has a reader when one of them has.
        return any(
            group in self.layer_group_ids and not own.isdisjoint(int(layer_id) for layer_id in layer_ids)
            for group, layer_ids in enumerate(self.manager._layer_ids_by_group)
        )

    def pool_bytes(self, layer_group_id: Optional[int] = None) -> torch.Tensor:
        """The gpu.lo pool of a layer group as ``[slots * page_bytes]`` uint8 (None: the only layer group)."""
        group = self._group(layer_group_id)
        pool = self._pools.get(group)
        if pool is None:
            pages = self.layout.groups[group]
            pool = self._pools[group] = span_view(pages.pool_base, pages.num_slots * pages.page_bytes)
        return pool

    def kv_cache_of(self, request_id: int) -> Optional[object]:
        """The request's native KV cache; None for a request the manager does not know."""
        if self._kv_cache_of is not None:
            return self._kv_cache_of(request_id)
        return self.manager.kv_cache_map.get(request_id)

    def page_tables(
        self, request_ids: Sequence[int], num_blocks: int, layer_group_id: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """The level-0 and the gpu.lo page table of a batch, each ``(len(request_ids), num_blocks)`` int32.

        An entry is the block's slot in that level's pool (UNSCALED: the manager's base page index; a consumer
        scales the tables itself), or -1 when the block is not in that level or the request has no such block.
        Read once per forward step, after the last page move of the step before.

        Args:
            request_ids: The requests of the batch.
            num_blocks: Columns of the tables.
            layer_group_id: The layer group asked for; None: the reader's only layer group.

        Raises:
            RuntimeError: A block has a page in both levels.
        """
        level0 = np.empty((len(request_ids), num_blocks), dtype=np.int32)
        level1 = np.empty_like(level0)
        fill_page_tables(
            [self.kv_cache_of(request_id) for request_id in request_ids],
            self._group(layer_group_id),
            level0,
            level1,
            request_ids,
        )
        return level0, level1

    # ---- which connection ran --------------------------------------------------------------------------------

    def note_read(self, connection: str, why: str = "") -> None:
        """A step read through ``connection``. ``why``: the reason it is not the reader's ``read_mode``
        (``direct`` was asked and the step could not take it); logged once per reason."""
        self._taken = connection
        if why and why not in self._said:
            self._said.add(why)
            logger.info(f"Level-mix read: {why}")

    def read_taken(self) -> str:
        """The connection the last step that ran took (``read_mode`` before any step ran)."""
        return self._taken or self.read_mode

    def read_counts(self) -> Dict[str, int]:
        """Rows the kernels were given so far, by the GPU level they came from: ``level0_rows``,
        ``level1_rows`` (plus what the family adds), summed over every metadata that reads this manager; a
        metadata that was destroyed no longer counts. May synchronize the device."""
        total: Dict[str, int] = {"level0_rows": 0, "level1_rows": 0}
        for batch in list(self.batches):
            for name, rows in batch.read_counts().items():
                total[name] = total.get(name, 0) + rows
        return total

    def release(self) -> None:
        """Drop the views of the gpu.lo pools; call before the manager frees them."""
        self._pools.clear()


class LevelMixRead(LevelMixReader):
    """The reader of the DSA family (GLM-5.2): 352-byte ``fp8rope`` records of the latent KV at gpu.lo.

    Piece "gather": after top-k the selected rows are copied (level 0) or dequantized (gpu.lo) into an FP8
    scratch (``convert``); on request (``direct``) attention reads level-0 rows where they lie and the indexer
    reads the keys of both levels in one pass. The per-metadata state is the DSA backend's ``LevelMixBatch``.
    """

    kind = KIND_GATHER
    connections = frozenset({READ_CONVERT, READ_DIRECT})

    def __init__(
        self,
        layout: LevelMixReadLayout,
        kv_cache_of: Optional[Callable[[int], object]] = None,
        manager: Optional[object] = None,
    ) -> None:
        """
        Args:
            layout: Where things are in the read-in-place level.
            kv_cache_of: Request id -> the request's native KV cache.
            manager: The KV cache manager, when it is known already (its own switch then says whether a
                policy moves blocks: :meth:`decide_from_environment`).
        """
        super().__init__(layout, kv_cache_of, manager)
        self._pool_pointers: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._views: dict[tuple[int, str, int], torch.Tensor] = {}
        self._decode_tables: dict[torch.device, torch.Tensor] = {}
        self._near_scratches: list[NearScratch] = []
        # Pool base -> [rows the mapped scratch holds (0: none could be mapped), place_scratch of it].
        self._near_placed: dict[tuple[int, int], list] = {}
        #: Why the last attempt to map a scratch near a pool gave nothing (for the log).
        self.near_scratch_failure: str = ""
        # Scratch rows inside the level-0 pool: see pool_scratch.
        self._native: Optional[object] = None
        self._stream: Optional[object] = None
        self._scratch_cache: Optional[object] = None
        self._scratch_slots: Optional[torch.Tensor] = None
        self._scratch_refused = False

    def decide_from_environment(self) -> None:
        """The base class's decisions, and the family-private choice inside ``direct``: whether the scratch of
        the gpu.lo rows may be slots of the level-0 pool (:data:`POOL_SCRATCH_ENV`; with the policy settings
        of the level-mix switch only: with the memory-pressure settings level 0 is full by design when the
        first block reaches gpu.lo, and the scratch slots would be taken at that very moment). Whether a
        policy moves blocks is the manager's own switch (``manager._level_mix``, resolved when the manager
        was built); only a reader built without a manager (a test) asks the process-wide switch."""
        super().decide_from_environment()
        switch = getattr(self.manager, "_level_mix", None)
        moves_by_policy = getattr(switch, "moves_by_policy", None)
        if not isinstance(moves_by_policy, bool):
            moves_by_policy = policy_moves_blocks()
        #: Whether a ``direct`` read may take its scratch from slots of the level-0 pool.
        self.pool_scratch_wanted: bool = (
            self.read_mode == READ_DIRECT and os.environ.get(POOL_SCRATCH_ENV, "1") != "0" and moves_by_policy
        )

    def bind(self, native: object, stream: object) -> None:
        """Give the reader the native manager and the stream its caches use (for :meth:`pool_scratch`)."""
        self._native, self._stream = native, stream

    def pool_scratch_fits(self, slots: int) -> bool:
        """Whether :meth:`pool_scratch` may take ``slots`` slots: at most 1/128 of GPU level 0 (at least one).
        Never with the default connection: ``convert`` keeps its scratch outside the KV pools, so no level-0
        slot is set aside for it."""
        if self._native is None or self._scratch_refused or not self.pool_scratch_wanted:
            return False
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel

        native = self._native
        pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(0))[self.layout.layer_group_id]
        total = int(native.get_storage_statistics(CacheLevel(0))[pool_group].total)
        return 0 < slots <= max(1, total // 128)

    def pool_scratch(
        self, slot_rows: int, rows: int, min_rows: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Slots of the level-0 latent pool to use as scratch rows, or None when the pool cannot spare them.

        A scratch the attention kernel reads together with the level-0 rows must be reachable from the pool
        base with an int32 row index. Rows of the pool itself always are: the reader keeps a cache of the
        manager's that is never committed (as the manager does for its guard page), and its level-0 pages are
        the scratch. Scratch row ``r`` is pool row ``slots[r // slot_rows] * slot_rows + r % slot_rows``.

        At most 1/128 of the level-0 slots are taken, and none when that holds fewer than ``min_rows`` rows
        (a small pool keeps all its pages; the caller then uses another scratch or converts every row).

        Args:
            slot_rows: Latent rows of one slot (every layer's rows of a block).
            rows: Scratch rows wanted.
            min_rows: The fewest rows that are of any use (one query row's selection).
            device: The device of the pool.

        Returns:
            ``[n]`` int32 on the device: the slots, holding ``n * slot_rows`` rows (possibly fewer than
            ``rows``; grown, never moved, when a later caller wants more).
        """
        if self._native is None or self._scratch_refused:
            return None
        from tensorrt_llm.runtime.kv_cache_manager_v2 import CacheLevel, ReuseScope

        native, layout = self._native, self.layout
        held = 0 if self._scratch_slots is None else int(self._scratch_slots.numel())
        if held * slot_rows >= rows:
            return self._scratch_slots
        pool_group = native.get_life_cycle_pool_group_indices(CacheLevel(0))[layout.layer_group_id]
        total = int(native.get_storage_statistics(CacheLevel(0))[pool_group].total)
        wanted = min(-(-rows // slot_rows), max(1, total // 128))
        if wanted * slot_rows < min_rows:
            self._scratch_refused = held == 0
            return self._scratch_slots
        if wanted <= held:
            return self._scratch_slots
        if self._scratch_cache is None:
            cache = native.create_kv_cache(ReuseScope(lora_id=None), None)
            if not cache.resume(self._stream):
                cache.close()
                self._scratch_refused = True
                return None
            # Never committed: the reuse tree never hands these pages to a request, and nothing moves them.
            cache.stop_committing()
            self._scratch_cache = cache
        if not self._scratch_cache.resize(wanted * layout.tokens_per_block):
            if held == 0:
                self._scratch_cache.close()
                self._scratch_cache = None
                self._scratch_refused = True
            return self._scratch_slots
        slots = np.frombuffer(
            self._scratch_cache.get_base_page_indices(layout.layer_group_id), dtype=np.int32, count=wanted
        )
        if (slots < 0).any():
            raise RuntimeError("Level-mix read: a scratch page of the level-0 pool has no slot")
        self._scratch_slots = torch.from_numpy(slots.copy()).to(device)
        return self._scratch_slots

    def near_scratch(
        self, pool_base: int, pool_rows: int, row_bytes: int, rows: int, device: torch.device
    ) -> Optional[tuple]:
        """A zeroed scratch of at least ``rows`` rows that one base pointer reaches together with a level-0 pool.

        One per pool and size, kept until :meth:`release`: every metadata of the manager (each CUDA graph has
        one) gets the same memory, which the attention layers use one after the other.

        Args:
            pool_base: Address of row 0 of the pool.
            pool_rows: Rows of the pool.
            row_bytes: Bytes per row of the pool and of the scratch.
            rows: Scratch rows needed (the caller adds what it wants as a tail).
            device: The device of the pool.

        Returns:
            What :func:`place_scratch` returns, or None when no memory could be mapped within reach of the pool.
        """
        # One scratch per pool, grown when a metadata needs more rows (the old one stays mapped: a captured
        # graph may still read it).
        key = (pool_base, row_bytes)
        held = self._near_placed.get(key)
        if held is not None and (held[0] >= rows or held[1] is None):
            return held[1]
        placed = None
        # An int32 row index from the lower of the two bases; half of it keeps the pool's own rows in reach.
        reach = (MAX_INDEX // 2 - pool_rows) * row_bytes
        mapping = None
        if reach > 0:
            index = device.index if device.index is not None else torch.cuda.current_device()
            with torch.cuda.device(index):
                torch.cuda.current_stream().synchronize()  # the context is current on this thread
                mapping = NearScratch.near(pool_base, (rows + 1) * row_bytes, reach, index)
            if mapping is None:
                self.near_scratch_failure = (
                    f"device {index}, early range {_early_ranges.get(index)}, driver: "
                    f"{NearScratch.last_failure[:6]}"
                )
        if mapping is not None:
            self._near_scratches.append(mapping)
            mapping.tensor.zero_()
            placed = place_scratch(pool_base, pool_rows, mapping.tensor, row_bytes)
        self._near_placed[key] = [rows, placed]
        return placed

    def decode_table(self, device: torch.device) -> torch.Tensor:
        """:func:`nvfp4_decode_table` on ``device`` (one per device)."""
        table = self._decode_tables.get(device)
        if table is None:
            table = self._decode_tables[device] = nvfp4_decode_table(device)
        return table

    # pool_bytes, page_tables, read_taken and read_counts are the base class's.

    def key_pool_pointers(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``host_pool_pointers`` ``[1, 2, 2]`` and ``host_pool_mapping`` ``[1, 2]`` for the NVFP4 MLA gather ops.

        They name one pool that starts at the read-in-place pool base and has no scale pool (the records carry
        their scales); the ops are called with ``layer_idx=0`` and ``residual_dim=RECORD_RESIDUAL_DIM``, and the
        layer is chosen by the row index (:meth:`LevelMixReadLayout.key_row`).
        """
        if self._pool_pointers is None:
            pointers = torch.tensor([[[self.layout.pool_base, 0], [0, 0]]], dtype=torch.int64)
            self._pool_pointers = (pointers, torch.zeros((1, 2), dtype=torch.int32))
        return self._pool_pointers

    def buffer_view(self, layer_id: int, role: str, row_bytes: int) -> torch.Tensor:
        """A buffer the codec copies unchanged, seen in place: ``[slots, tokens_per_block, 1, row_bytes]`` uint8.

        The view is strided: slot ``s`` starts ``s * page_bytes`` after slot 0, so only readers that honour the
        stride of dimension 0 may take it. It is the same shape as the level-0 view of that buffer.
        """
        key = (int(layer_id), str(role), int(row_bytes))
        view = self._views.get(key)
        if view is None:
            layout = self.layout
            offset, nbytes = layout.buffer_offsets[key[:2]]
            if nbytes != layout.tokens_per_block * row_bytes:
                raise ValueError(
                    f"Level-mix read: buffer {role!r} of layer {layer_id} holds {nbytes} bytes per page, "
                    f"not {layout.tokens_per_block} rows of {row_bytes} bytes"
                )
            view = self._views[key] = torch.as_strided(
                self.pool_bytes(),
                (layout.num_slots, layout.tokens_per_block, 1, row_bytes),
                (layout.page_bytes, row_bytes, row_bytes, 1),
                offset,
            )
        return view

    def unified_view(
        self, layer_id: int, role: str, row_bytes: int, level0_view: torch.Tensor
    ) -> Optional[UnifiedPages]:
        """One view over a buffer's pages in level 0 and in the read-in-place level, for a one-pass reader.

        Args:
            layer_id: Manager layer id of the buffer.
            role: Its role (a buffer the codec copies unchanged, e.g. the indexer keys).
            row_bytes: Bytes per row.
            level0_view: The level-0 view of the buffer, ``[pages, rows per page, 1, row_bytes]``.

        Returns:
            None when the two pools do not fit one lattice (see :func:`unify_page_views`).
        """
        return unify_page_views(
            level0_view.view(torch.uint8), self.buffer_view(layer_id, role, row_bytes)
        )

    def release(self) -> None:
        """Drop the views of the pool and the scratch mapped next to it; call before the manager frees it."""
        super().release()
        self._views.clear()
        self._near_placed.clear()
        for mapping in self._near_scratches:
            mapping.close()
        self._near_scratches.clear()
        if self._scratch_cache is not None:
            self._scratch_cache.close()
            self._scratch_cache = None
        self._scratch_slots = None
        self._native = None


def attach_level_mix_read(manager: object, codec_provider: object) -> Optional[LevelMixRead]:
    """Give a KV cache manager V2 its :class:`LevelMixRead`, when it has a read-in-place level.

    Called once by the manager's level-mix runtime (``manager.attach_level_mix_reader``), which decided from
    the manager's OWN switch that it has a low GPU level, after the native manager (``manager.impl``) and
    ``manager.kv_cache_map`` exist. It asks the manager and never the process: a manager that has a
    read-in-place level gets its reader whatever ``TRTLLM_KV_LEVEL_MIX`` says at this moment. Does nothing and
    returns None when the manager has no read-in-place level, or when ``codec_provider`` is not the level-mix
    record codec provider.

    Args:
        manager: The ``KVCacheManagerV2`` (its ``impl`` is the native manager).
        codec_provider: The cold-page codec provider the manager was built with.

    Raises:
        ValueError: The provider holds no page layout that matches the manager's read-in-place level.
    """
    native = manager.impl
    if getattr(native, "read_in_place_level", None) is None:
        return None
    states = getattr(codec_provider, "states", None)
    if not states:
        return None
    # The provider keeps one state per codec it created; the manager's is the one whose page has its size.
    matches = []
    for state in states:
        for record_layout in state.layouts:
            group = int(native.get_layer_group_id(record_layout.key_layer_ids[0]))
            if int(native.get_in_place_page_bytes(group)) == record_layout.cold_page_bytes:
                matches.append(record_layout)
    if not matches:
        raise ValueError(
            "Level-mix read: the record codec provider holds no page layout for this manager's "
            "read-in-place level"
        )
    # A manager's latent layers are one life cycle; a later codec of the same provider wins.
    # No lookup of its own: a request the manager does not know has no page in either table.
    reader = LevelMixRead(build_read_layout(native, matches[-1]), manager=manager)
    stream = getattr(manager, "_stream", None)
    if stream is not None:
        reader.bind(native, stream.cuda_stream)
    reader.attach(manager)
    return reader


def get_level_mix_reader(manager: object) -> Optional[LevelMixReader]:
    """The :class:`LevelMixReader` attached to ``manager``; None when the manager reads one GPU level.

    The ONE lookup of the attention code. It asks the manager and never the process: a manager that was built
    with a low GPU level keeps reading both levels whatever a later executor of the same process exports, and
    a manager built without one (a draft manager, the KV estimation build, another executor) reads level 0 as
    on main. It never attaches.

    Returns:
        None for: no manager, a V1 manager, a mock, a manager without a read-in-place level (level-mix off, or
        a family that runs with high-precision levels only).

    Raises:
        RuntimeError: The manager has a read-in-place level and no reader was attached: attention would take
            the blocks of that level for level-0 blocks.
    """
    reader = getattr(manager, MANAGER_ATTRIBUTE, None)
    if isinstance(reader, LevelMixReader):
        return reader
    # A mock manager's attributes are mocks: only a real level number counts.
    level = getattr(getattr(manager, "impl", None), "read_in_place_level", None)
    if type(level) is int:
        raise RuntimeError(
            f"Level-mix read: {type(manager).__name__} has a read-in-place level (cache level {level}) but no "
            "reader is attached (manager.attach_level_mix_reader(codec_provider), called once by the level-mix "
            "runtime; for the DSA family: attach_level_mix_read): attention would read the blocks of that "
            "level as level-0 blocks"
        )
    return None


# ---- what an executor announces for the layers of its own model ------------------------------------------------
#
# An attention library chooses a kernel for a request shape once per LAYER (the FMHA manager caches the choice,
# and its key holds no KV cache manager), and the first forwards of a model run on a manager with one GPU level
# (the KV estimation build) before the manager with a low GPU level exists. A choice that depends on the
# connection that manager will be read through must therefore be known per layer before the manager exists. The
# executor leaves it ON THE ATTENTION BACKENDS OF ITS OWN MODEL. No function of a forward asks a process-wide
# variable for it, so a second executor of the process (another model, with or without level-mix) never
# changes what the first one's layers do, and a model whose executor configured nothing carries no announcement.


def _attention_backends(model: object):
    """Every attention backend object a module of ``model`` holds as an attribute (``Attention.attn``,
    ``MLA.mqa`` / ``MLA.mha``, a model's own modules), each once."""
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend

    seen = set()
    for module in model.modules() if isinstance(model, torch.nn.Module) else ():
        for value in vars(module).values():
            if isinstance(value, AttentionBackend) and id(value) not in seen:
                seen.add(id(value))
                yield value


def announce_level_mix_read(model: object, connection: Optional[str]) -> int:
    """The executor of ``model`` says through which connection the KV cache manager with a low GPU level that
    it is about to build will be read; ``None``: it builds no low GPU level.

    Called once per executor, before its first KV cache manager exists
    (``level_mix_wiring.export_effective_level_mix``). Kept on every attention backend of the model
    (:data:`ANNOUNCED_ATTRIBUTE`); ``None`` removes an earlier announcement.

    Args:
        model: The model of the executor's engine (a ``torch.nn.Module``); anything else announces nothing.
        connection: :data:`READ_CONVERT`, :data:`READ_DIRECT` or None.

    Returns:
        The number of attention backends that carry the announcement now.
    """
    if connection not in (None, READ_CONVERT, READ_DIRECT):
        raise ValueError(f"Level-mix read: {connection!r} is not a connection")
    count = 0
    for backend in _attention_backends(model):
        if connection is None:
            if ANNOUNCED_ATTRIBUTE in vars(backend):
                delattr(backend, ANNOUNCED_ATTRIBUTE)
            continue
        setattr(backend, ANNOUNCED_ATTRIBUTE, connection)
        count += 1
    return count


def announced_level_mix_read(attn: object) -> Optional[str]:
    """What the executor of this attention layer's model announced (:func:`announce_level_mix_read`): the
    connection its manager with a low GPU level is read through, or None when it builds none. One attribute
    of the layer's backend object; a mock's attribute is not a connection."""
    connection = getattr(attn, ANNOUNCED_ATTRIBUTE, None)
    return connection if connection in (READ_CONVERT, READ_DIRECT) else None


# The role name of the latent KV in the codec's layout; kept here so readers import one module.
LATENT_ROLE = KEY_ROLE
