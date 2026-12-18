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
"""Lend this rank's spare HBM to the shared Mooncake pool (TRTLLM_MOONCAKE_STORE_LEND_HBM=1; unset = off).

Why. On a context server the GPU KV cache only duplicates pages the pool already holds (saves are write-through), and
under load-balanced routing few requests hit it locally, so its HBM is worth more as pool capacity. The recipe shrinks
the KV cache (kv_cache_config.free_gpu_memory_fraction) and the rank lends what is then left over, as a device segment
of the pool that every server can read.

When. Once, at the end of `MooncakeStoreConnectorWorker.register_kv_cache_layout`. `PyExecutor.__init__` registers the
layout (`_maybe_init_kv_connector_manager`) only after `model_engine.warmup` has returned: torch.compile, the autotuner,
CUDA graph capture, DFlash's lazily allocated buffers and the max-shape prepopulation of PyTorch's memory pool have run,
so what warmup keeps is already resident and only growth past it has to fit in the reserve. The connector's own staging
buffers and threads exist by then too. It is also before `_adjust_torch_mem_fraction`, which caps PyTorch at the free
memory it then sees plus what it holds, so after a lend PyTorch can grow by the reserve and no more.

How much. Free device memory (cudaMemGetInfo after a device synchronize) minus
TRTLLM_MOONCAKE_STORE_LEND_HBM_RESERVE_GIB (default 8), at most TRTLLM_MOONCAKE_STORE_LEND_HBM_GIB when that is set,
rounded down to 2 MiB; nothing when that comes to less than TRTLLM_MOONCAKE_STORE_LEND_HBM_MIN_GIB (default 1).
PyTorch's cache is not emptied first: warmup sized it for the largest step, and anything released here the first such
step would allocate again, out of the lent memory.

With what. A buffer outside PyTorch's caching allocator, starting on a 2 MiB boundary: cuMemAlloc by default,
cuMemCreate on request (TRTLLM_MOONCAKE_STORE_LEND_HBM_ALLOCATOR=vmm, or vmm_fabric for a FABRIC-exportable handle),
or the mount API's own buffer (devseg, devseg_vmm, devseg_vmm_fabric), mounted through
`device_segment.mount_device_segment` and unmounted at shutdown through `unmount_device_segment` before the store
closes. The buffer itself is freed only after the store has closed, like the staging buffers, since the store may hold
a registration of it until then.

Never fatal. Failing to measure, allocate or mount logs a WARNING and the rank serves without lending. What this cannot
catch is runtime growth past the reserve: that is a CUDA out-of-memory error in whatever allocates next. To size the
reserve from evidence, TRTLLM_MOONCAKE_STORE_LEND_HBM_WATCH_S (default 60, 0 = off) logs free device memory (sampled on
the executor thread at most once a second) and PyTorch's reserved peak since the lend (exact: the peak counters are
reset at the lend).
"""

import importlib
import math
import os
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Tuple

from tensorrt_llm.logger import logger

__all__ = [
    "HbmLender",
    "LendSettings",
    "lend_hbm_enabled",
    "make_allocator",
    "plan_lend_bytes",
]

#: Set to 1 to lend free HBM to the pool after warmup. Anything else, or unset, is off.
LEND_HBM_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM"
#: GiB of free device memory kept back for runtime growth past warmup (activations of shapes warmup did not run, lazily
#: created library workspaces, cuBLAS handles of threads started later).
LEND_HBM_RESERVE_GIB_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_RESERVE_GIB"
DEFAULT_LEND_HBM_RESERVE_GIB = 8.0
#: At most this many GiB are lent (unset or 0: no cap). A fixed figure makes the pool independent of how much each rank
#: happens to have free, which is what the evictor's --capacity-cap-gib is for on the host side.
LEND_HBM_GIB_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_GIB"
#: Below this many GiB nothing is lent.
LEND_HBM_MIN_GIB_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_MIN_GIB"
DEFAULT_LEND_HBM_MIN_GIB = 1.0
#: How the buffer is allocated; see `ALLOCATORS`.
LEND_HBM_ALLOCATOR_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_ALLOCATOR"
DEFAULT_LEND_HBM_ALLOCATOR = "cudamalloc"
#: Seconds between two watch lines while lending (0: no watch, and PyTorch's peak counters are left alone).
LEND_HBM_WATCH_S_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_WATCH_S"
DEFAULT_LEND_HBM_WATCH_S = 60.0

#: The lend size is a multiple of this (cudaMalloc's and the usual VMM granularity on Blackwell).
LEND_ALIGN_BYTES = 2 << 20
#: Seconds between two samples of free device memory for the watch line.
WATCH_SAMPLE_S = 1.0

#: DIAGNOSTIC (objects on 4 of 32 lent-HBM segments came back as foreign bytes). MiB of guard band kept
#: at each end of the lent buffer and NOT mounted (0 or unset: off). The bands are filled with GUARD_BYTE at the lend
#: and checked on the executor thread every GUARD_CHECK_S: nothing of the store ever writes there, so any change is a
#: foreign writer (this process or another), logged with band, byte count, first offset and the first bytes there,
#: then the band is refilled and the watch goes on.
LEND_HBM_GUARD_MIB_ENV = "TRTLLM_MOONCAKE_STORE_LEND_HBM_GUARD_MIB"
GUARD_BYTE = 0xA5
GUARD_CHECK_S = 5.0


def _guard_bytes() -> int:
    mib = _env_number(LEND_HBM_GUARD_MIB_ENV, 0.0)
    return int(mib * (1 << 20)) // LEND_ALIGN_BYTES * LEND_ALIGN_BYTES


def _device_view(ptr: int, size: int):
    """A uint8 torch view of device memory [ptr, ptr+size) of the current device."""
    import torch

    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor

    return convert_to_torch_tensor(
        TensorWrapper(int(ptr), torch.uint8, shape=(int(size),), strides=(1,))
    )


_GIB = 1 << 30


def _gib(nbytes: int) -> str:
    return f"{nbytes / _GIB:.2f}"


def lend_hbm_enabled() -> bool:
    """LEND_HBM_ENV, the only setting read when lending is off."""
    return os.environ.get(LEND_HBM_ENV, "0") == "1"


def _env_number(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}={raw!r} must be a finite number >= 0")
    return value


@dataclass(frozen=True)
class LendSettings:
    """What the environment asks of a lend."""

    reserve_bytes: int
    #: 0: no cap.
    cap_bytes: int
    min_bytes: int
    allocator: str
    watch_s: float

    @classmethod
    def from_env(cls) -> "LendSettings":
        """The settings, or ValueError naming the variable that is malformed."""
        allocator = (
            os.environ.get(LEND_HBM_ALLOCATOR_ENV, "").strip().lower() or DEFAULT_LEND_HBM_ALLOCATOR
        )
        if allocator not in ALLOCATORS:
            raise ValueError(
                f"{LEND_HBM_ALLOCATOR_ENV}={allocator!r} is not one of {sorted(ALLOCATORS)}"
            )
        return cls(
            reserve_bytes=int(
                _env_number(LEND_HBM_RESERVE_GIB_ENV, DEFAULT_LEND_HBM_RESERVE_GIB) * _GIB
            ),
            cap_bytes=int(_env_number(LEND_HBM_GIB_ENV, 0.0) * _GIB),
            min_bytes=int(_env_number(LEND_HBM_MIN_GIB_ENV, DEFAULT_LEND_HBM_MIN_GIB) * _GIB),
            allocator=allocator,
            watch_s=_env_number(LEND_HBM_WATCH_S_ENV, DEFAULT_LEND_HBM_WATCH_S),
        )

    def describe(self) -> str:
        cap = f"{_gib(self.cap_bytes)} GiB" if self.cap_bytes > 0 else "none"
        return (
            f"reserve {_gib(self.reserve_bytes)} GiB, cap {cap}, min {_gib(self.min_bytes)} GiB, "
            f"allocator {self.allocator}"
        )


def plan_lend_bytes(
    free_bytes: int, settings: LendSettings, align: int = LEND_ALIGN_BYTES
) -> Tuple[int, str]:
    """Bytes to lend out of `free_bytes` free device memory, or 0 and why not.

    free - reserve, at most the cap, rounded down to `align`; 0 below the minimum (and always for 0 bytes).
    """
    size = free_bytes - settings.reserve_bytes
    if settings.cap_bytes > 0:
        size = min(size, settings.cap_bytes)
    size = max(0, size) // align * align
    if size <= 0 or size < settings.min_bytes:
        return 0, (
            f"{_gib(free_bytes)} GiB free leaves {_gib(max(0, size))} GiB above the reserve, "
            f"under the {_gib(max(settings.min_bytes, 1))} GiB minimum"
        )
    return size, ""


# ---- device memory (module-level so tests can stand in for the device) ----


@dataclass(frozen=True)
class DeviceMemory:
    """One reading of a device's memory, in bytes."""

    free: int
    total: int
    torch_allocated: int
    torch_reserved: int
    #: PyTorch's reserved peak since the process started or the counters were last reset.
    torch_peak_reserved: int

    def describe(self) -> str:
        return (
            f"free {_gib(self.free)} of {_gib(self.total)} GiB; torch allocated {_gib(self.torch_allocated)}, "
            f"reserved {_gib(self.torch_reserved)} (peak {_gib(self.torch_peak_reserved)}) GiB"
        )


def _resolve_device(device_index: Optional[int]) -> Optional[int]:
    """The rank's device: the one the worker captured, else torch's current one, else None (no CUDA)."""
    if device_index is not None:
        return int(device_index)
    import torch

    return torch.cuda.current_device() if torch.cuda.is_available() else None


def _read_device_memory(device_index: int, synchronize: bool = False) -> DeviceMemory:
    import torch

    if synchronize:
        # Frees queued behind work still running would otherwise read as used.
        torch.cuda.synchronize(device_index)
    free, total = torch.cuda.mem_get_info(device_index)
    return DeviceMemory(
        free=int(free),
        total=int(total),
        torch_allocated=int(torch.cuda.memory_allocated(device_index)),
        torch_reserved=int(torch.cuda.memory_reserved(device_index)),
        torch_peak_reserved=int(torch.cuda.max_memory_reserved(device_index)),
    )


def _reset_torch_peaks(device_index: int) -> None:
    import torch

    torch.cuda.reset_peak_memory_stats(device_index)


def _device_segment_api() -> Tuple[Callable, Callable]:
    """(mount_device_segment, unmount_device_segment), imported when a lend is about to happen."""
    module = importlib.import_module(f"{__package__}.device_segment")
    return module.mount_device_segment, module.unmount_device_segment


def _pointer_device(ptr: int, device_index: int) -> Optional[int]:
    """The ordinal of the device that owns `ptr`, read by the device_segment extension's own cuPointerGetAttribute.

    Not cuda-python's: cuda-python 13.4.1 `cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, ptr)` returns 0
    for memory on every device of a 4-GPU process (GB300: the allocation lands on the
    right device - its free memory drops and the extension reports the right ordinal - yet the binding says 0),
    which refused every lend off device 0.
    """
    module = importlib.import_module(f"{__package__}.device_segment")
    ordinal = module.pointer_info(int(ptr), device_index).get("device_ordinal")
    return ordinal if isinstance(ordinal, int) else None


# ---- allocators ----


@dataclass
class DeviceBuffer:
    """A lent buffer: where it is, and how to give it back."""

    ptr: int
    size: int
    device_index: int
    allocator: str
    release: Callable[[], None] = field(repr=False)


def _cu(result, what: str):
    """The value(s) of a cuda-python driver call, or RuntimeError naming the call."""
    from cuda.bindings import driver

    err, *values = result if isinstance(result, tuple) else (result,)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: {err}")
    if not values:
        return None
    return values[0] if len(values) == 1 else tuple(values)


def _current_context(device_index: int):
    """The context current on this thread, checked to belong to the rank's device."""
    from cuda.bindings import driver

    context = _cu(driver.cuCtxGetCurrent(), "cuCtxGetCurrent")
    if context is None or int(context) == 0:
        raise RuntimeError("no CUDA context is current on this thread")
    device = int(_cu(driver.cuCtxGetDevice(), "cuCtxGetDevice"))
    if device != device_index:
        raise RuntimeError(
            f"the current CUDA context belongs to device {device}, not this rank's device {device_index}"
        )
    return context


def _in_context(context, fn: Callable[[], None]) -> None:
    """Run `fn` with `context` current: a free at shutdown may run on a thread that never bound the device."""
    from cuda.bindings import driver

    _cu(driver.cuCtxPushCurrent(context), "cuCtxPushCurrent")
    try:
        fn()
    finally:
        _cu(driver.cuCtxPopCurrent(), "cuCtxPopCurrent")


class CuMemAllocAllocator:
    """cuMemAlloc: plain device memory, registrable for GPUDirect RDMA like any cudaMalloc allocation.

    cuMemAlloc promises 256-byte alignment only, and the mount wants the range to start on a 2 MiB boundary, so the
    allocation is one alignment unit larger and the lent range starts at its first aligned address (still inside the
    one allocation, which is what the transfer engine registers).
    """

    name = "cudamalloc"

    def allocate(self, size: int, device_index: int) -> DeviceBuffer:
        from cuda.bindings import driver

        context = _current_context(device_index)
        dptr = _cu(driver.cuMemAlloc(size + LEND_ALIGN_BYTES), f"cuMemAlloc({size} + alignment)")
        base = int(dptr)
        ptr = (base + LEND_ALIGN_BYTES - 1) // LEND_ALIGN_BYTES * LEND_ALIGN_BYTES

        def release() -> None:
            _in_context(context, lambda: _cu(driver.cuMemFree(dptr), "cuMemFree"))

        try:
            ordinal = _pointer_device(base, device_index)
            if ordinal != device_index:
                raise RuntimeError(
                    f"cuMemAlloc placed the buffer on device {ordinal}, not {device_index}"
                )
        except BaseException:
            release()
            raise
        return DeviceBuffer(ptr, size, device_index, self.name, release)


class VmmAllocator:
    """cuMemCreate + cuMemMap, GPUDirect-RDMA capable, optionally exportable as a FABRIC handle (MNNVL).

    UNVERIFIED on hardware; for a mount that needs a VMM allocation. The size is rounded down to the granularity.
    """

    def __init__(self, fabric: bool):
        self._fabric = fabric
        self.name = "vmm_fabric" if fabric else "vmm"

    def allocate(self, size: int, device_index: int) -> DeviceBuffer:
        from cuda.bindings import driver

        context = _current_context(device_index)
        location = driver.CUmemLocation()
        location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        location.id = device_index
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location = location
        prop.requestedHandleTypes = (
            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
            if self._fabric
            else driver.CUmemAllocationHandleType(0)
        )
        try:
            prop.allocFlags.gpuDirectRDMACapable = 1
        except TypeError:  # the binding types the unsigned char field as bytes
            prop.allocFlags.gpuDirectRDMACapable = b"\x01"
        granularity = int(
            _cu(
                driver.cuMemGetAllocationGranularity(
                    prop,
                    driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                ),
                "cuMemGetAllocationGranularity",
            )
        )
        size = size // granularity * granularity
        if size <= 0:
            raise RuntimeError(f"less than one {granularity}-byte granule to lend")

        undo = []
        try:
            handle = _cu(driver.cuMemCreate(size, prop, 0), f"cuMemCreate({size})")
            undo.append(lambda: driver.cuMemRelease(handle))
            alignment = max(granularity, LEND_ALIGN_BYTES)
            ptr = int(_cu(driver.cuMemAddressReserve(size, alignment, 0, 0), "cuMemAddressReserve"))
            undo.append(lambda: driver.cuMemAddressFree(driver.CUdeviceptr(ptr), size))
            _cu(driver.cuMemMap(ptr, size, 0, handle, 0), "cuMemMap")
            undo.append(lambda: driver.cuMemUnmap(ptr, size))
            access = driver.CUmemAccessDesc()
            access.location = location
            access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _cu(driver.cuMemSetAccess(ptr, size, [access], 1), "cuMemSetAccess")
        except BaseException:
            for step in reversed(undo):
                try:
                    step()
                except Exception:  # noqa: BLE001 - unwinding a failed allocation; the original error is raised
                    pass
            raise

        def release() -> None:
            def run() -> None:
                _cu(driver.cuMemUnmap(ptr, size), "cuMemUnmap")
                _cu(driver.cuMemAddressFree(driver.CUdeviceptr(ptr), size), "cuMemAddressFree")
                _cu(driver.cuMemRelease(handle), "cuMemRelease")

            _in_context(context, run)

        return DeviceBuffer(ptr, size, device_index, self.name, release)


class MountApiAllocator:
    """The mount API's own `device_segment.DeviceBuffer`, which allocates exactly what its mount checks for.

    Beyond the mount/unmount contract (it relies on `DeviceBuffer(size, device_index, kind=...)`, `.ptr`, `.size`
    and `.free()`), so opt-in only.
    """

    def __init__(self, kind: str):
        self._kind = kind
        self.name = "devseg" if kind == "cumemalloc" else f"devseg_{kind}"

    def allocate(self, size: int, device_index: int) -> DeviceBuffer:
        module = importlib.import_module(f"{__package__}.device_segment")
        buffer = module.DeviceBuffer(size, device_index, kind=self._kind)
        return DeviceBuffer(int(buffer.ptr), int(buffer.size), device_index, self.name, buffer.free)


#: TRTLLM_MOONCAKE_STORE_LEND_HBM_ALLOCATOR values. Each makes an object with `name` and
#: `allocate(size, device_index) -> DeviceBuffer`; the buffer may differ from the size asked by its granularity.
ALLOCATORS = {
    "cudamalloc": CuMemAllocAllocator,
    "vmm": lambda: VmmAllocator(fabric=False),
    "vmm_fabric": lambda: VmmAllocator(fabric=True),
    "devseg": lambda: MountApiAllocator("cumemalloc"),
    "devseg_vmm": lambda: MountApiAllocator("vmm"),
    "devseg_vmm_fabric": lambda: MountApiAllocator("vmm_fabric"),
}


def make_allocator(name: str):
    return ALLOCATORS[name]()


# ---- the lend ----


class HbmLender:
    """One rank's lent HBM: the buffer, its mount, and the watch line."""

    def __init__(
        self,
        *,
        rank: int,
        buffer: DeviceBuffer,
        handle: object,
        unmount: Callable[[object], None],
        settings: LendSettings,
        after: DeviceMemory,
    ):
        self._rank = rank
        self._buffer = buffer
        self._handle = handle
        self._unmount = unmount
        self._settings = settings
        self._unmounted = False
        self._freed = False
        # Watch state: samples on the executor thread (`maybe_report`), at most one per WATCH_SAMPLE_S.
        self._watch_s = settings.watch_s
        self._torch_reserved_at_lend = after.torch_reserved
        self._min_free = after.free
        self._window_min_free = after.free
        self._samples = 0
        now = time.monotonic()
        self._next_sample = now
        self._next_report = now + self._watch_s
        #: LEND_HBM_GUARD_MIB_ENV: bytes of guard band at each end (0: none), the mounted range, and the watch state.
        self._guard = 0
        self.mounted_range = (buffer.ptr, buffer.size)
        self._next_guard_check = now + GUARD_CHECK_S
        self.guard_hits = 0

    @property
    def lent_bytes(self) -> int:
        return self._buffer.size

    @property
    def mounted(self) -> bool:
        return not self._unmounted

    @classmethod
    def lend(cls, store, *, rank: int, device_index: Optional[int]) -> Optional["HbmLender"]:
        """Measure, allocate and mount; None when nothing was lent. Never raises (a failure is a WARNING)."""
        try:
            return cls._lend(store, rank=rank, device_index=device_index)
        except Exception as exc:  # noqa: BLE001 - a rank that cannot lend serves without lending
            logger.warning(
                f"mooncake-store rank {rank}: not lending HBM to the pool ({LEND_HBM_ENV}=1): "
                f"{type(exc).__name__}: {exc}. Serving without it."
            )
            return None

    @classmethod
    def _lend(cls, store, *, rank: int, device_index: Optional[int]) -> Optional["HbmLender"]:
        settings = LendSettings.from_env()
        if store is None:
            raise RuntimeError("the store handle is already closed")
        device = _resolve_device(device_index)
        if device is None:
            raise RuntimeError("this rank has no CUDA device")
        # Resolved before anything is allocated, so a build without the mount API allocates nothing.
        mount, unmount = _device_segment_api()
        allocator = make_allocator(settings.allocator)

        before = _read_device_memory(device, synchronize=True)
        size, why_not = plan_lend_bytes(before.free, settings)
        if size == 0:
            logger.warning(
                f"mooncake-store rank {rank}: not lending HBM to the pool: {why_not} "
                f"(device {device}: {before.describe()}; {settings.describe()})"
            )
            return None

        started = time.monotonic()
        buffer = allocator.allocate(size, device)
        guard = _guard_bytes()
        if guard and buffer.size <= 4 * guard:
            guard = 0
        mounted = (buffer.ptr + guard, buffer.size - 2 * guard)
        try:
            if guard:
                for start in (buffer.ptr, buffer.ptr + buffer.size - guard):
                    _device_view(start, guard).fill_(GUARD_BYTE)
                import torch

                torch.cuda.synchronize(device)
            handle = mount(store, mounted[0], mounted[1], device)
        except BaseException:
            cls._release_after_failed_mount(buffer, rank)
            raise
        elapsed = time.monotonic() - started
        # The segment is in the pool from here on, so nothing below may fail the lend: the worker has to hold the
        # lender to unmount it at shutdown.
        try:
            after = _read_device_memory(device)
            if settings.watch_s > 0:
                _reset_torch_peaks(device)
                after = _read_device_memory(device)
            after_text = after.describe()
        except Exception as exc:  # noqa: BLE001 - only the log line and the watch depend on it
            after, after_text = before, f"unreadable ({type(exc).__name__}: {exc}; watch off)"
            settings = replace(settings, watch_s=0.0)
        logger.warning(
            f"mooncake-store rank {rank}: lent {_gib(buffer.size)} GiB of HBM to the pool as a device segment "
            f"(device {device}, {buffer.allocator} @ {buffer.ptr:#x}, mounted in {elapsed:.1f} s; "
            f"{settings.describe()}). Before: {before.describe()}. After: {after_text}. "
            "Measured after warmup and CUDA graph capture, at layout registration."
            + (
                f" Guard bands of {guard >> 20} MiB at both ends ({LEND_HBM_GUARD_MIB_ENV}); mounted "
                f"{mounted[0]:#x}+{mounted[1]:#x}."
                if guard
                else ""
            )
        )
        lender = cls(
            rank=rank, buffer=buffer, handle=handle, unmount=unmount, settings=settings, after=after
        )
        lender._guard = guard
        lender.mounted_range = mounted
        return lender

    @staticmethod
    def _release_after_failed_mount(buffer: DeviceBuffer, rank: int) -> None:
        try:
            buffer.release()
        except Exception as exc:  # noqa: BLE001 - reported; the mount failure is what propagates
            logger.warning(
                f"mooncake-store rank {rank}: freeing the {_gib(buffer.size)} GiB HBM buffer after its mount "
                f"failed also failed ({type(exc).__name__}: {exc}); it stays allocated until the process exits."
            )

    def unmount(self) -> bool:
        """Take the segment out of the pool, through the store that is still open. Idempotent; never raises.

        Returns:
            Whether the segment is unmounted, which is what `free` waits for.
        """
        if self._unmounted:
            return True
        try:
            self._unmount(self._handle)
        except Exception as exc:  # noqa: BLE001 - shutdown continues; the buffer is then not freed
            logger.warning(
                f"mooncake-store rank {self._rank}: unmounting the {_gib(self._buffer.size)} GiB HBM segment "
                f"failed ({type(exc).__name__}: {exc}); the buffer stays allocated until the process exits "
                "rather than being freed under a segment the pool may still address."
            )
            return False
        self._unmounted = True
        return True

    def free(self) -> None:
        """Free the buffer once it is unmounted; call after the store has closed. Idempotent; never raises."""
        if self._freed or not self._unmounted:
            return
        try:
            self._buffer.release()
        except Exception as exc:  # noqa: BLE001 - the process is going down; the driver reclaims it at exit
            logger.warning(
                f"mooncake-store rank {self._rank}: freeing the {_gib(self._buffer.size)} GiB HBM buffer failed "
                f"({type(exc).__name__}: {exc})."
            )
            return
        self._freed = True
        logger.info(
            f"mooncake-store rank {self._rank}: unmounted and freed {_gib(self._buffer.size)} GiB of lent HBM"
        )

    def _check_guards(self) -> None:
        """LEND_HBM_GUARD_MIB_ENV: report and refill a guard band that something wrote."""
        try:
            import torch

            high = self._buffer.ptr + self._buffer.size - self._guard
            for name, start in (("low", self._buffer.ptr), ("high", high)):
                view = _device_view(start, self._guard)
                changed = view != GUARD_BYTE
                count = int(changed.sum().item())
                if not count:
                    continue
                self.guard_hits += 1
                first = int(torch.nonzero(changed)[0].item())
                last = int(torch.nonzero(changed)[-1].item())
                sample = bytes(view[first : first + 64].cpu().numpy().tobytes()).hex()
                logger.warning(
                    f"MOONCAKE LENT-HBM GUARD HIT on rank {self._rank} (device {self._buffer.device_index}): "
                    f"{count} bytes of the {name} guard band [{start:#x}, +{self._guard:#x}) changed, offsets "
                    f"{first}..{last} (address {start + first:#x}); first bytes {sample}. Nothing of the store "
                    "writes there: a foreign writer reaches the lent buffer. Band refilled."
                )
                view.fill_(GUARD_BYTE)
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            self._guard = 0
            logger.warning(
                f"mooncake-store rank {self._rank}: lent-HBM guard watch off: {type(exc).__name__}: {exc}"
            )

    def maybe_report(self, now: Optional[float] = None) -> None:
        """Sample free device memory (at most once per WATCH_SAMPLE_S) and log the watch line every watch_s.

        Called on the executor thread, between steps. Never raises: a failing sample turns the watch off.
        """
        now = time.monotonic() if now is None else now
        if self._guard and now >= self._next_guard_check and not self._unmounted:
            self._next_guard_check = now + GUARD_CHECK_S
            self._check_guards()
        if self._watch_s <= 0:
            return
        if now < self._next_sample:
            return
        self._next_sample = now + WATCH_SAMPLE_S
        try:
            memory = _read_device_memory(self._buffer.device_index)
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            self._watch_s = 0
            logger.warning(
                f"mooncake-store rank {self._rank}: HBM lend watch off, cannot read device memory: {exc}"
            )
            return
        self._samples += 1
        self._min_free = min(self._min_free, memory.free)
        self._window_min_free = min(self._window_min_free, memory.free)
        if now < self._next_report:
            return
        self._next_report = now + self._watch_s
        logger.info(
            f"mooncake-store rank {self._rank} HBM lend watch: lent {_gib(self._buffer.size)} GiB, "
            f"reserve {_gib(self._settings.reserve_bytes)} GiB; free {_gib(memory.free)} GiB now, min "
            f"{_gib(self._window_min_free)} in the last {self._watch_s:g} s, min {_gib(self._min_free)} since the "
            f"lend ({self._samples} samples); torch reserved {_gib(memory.torch_reserved)} GiB now, peak "
            f"{_gib(memory.torch_peak_reserved)} since the lend (at the lend {_gib(self._torch_reserved_at_lend)})"
        )
        self._window_min_free = memory.free
