# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Best-effort NUMA-local pinned host memory allocation helpers for multi-socket GPU servers.

On multi-socket systems, pinned host buffers allocated before executor thread pinning can
land on a remote NUMA node, adding cross-socket latency on every host-to-device copy or
zero-copy kernel read.

Two complementary mechanisms are used (both opt out when ``TLLM_NUMA_AWARE_WORKER_AFFINITY``
is set to a value other than ``"1"`` or when the calling thread already holds an explicit
``numactl`` memory policy):

1. Small buffers (up to 2 MiB) use a process-lifetime CUDA VMM bump arena backed by
   ``cuMemCreate`` with ``CU_MEM_LOCATION_TYPE_HOST_NUMA`` so the CUDA driver's 2 MiB
   host-allocation sub-allocator cannot carve them from an earlier off-node chunk.
   Arena mappings stay mapped until process exit to avoid unmap races with queued async
   copies or ``cudaDeviceSynchronize`` calls during CUDA graph capture.
2. Larger buffers (and any fallback when host-NUMA VMM is unavailable, the node is full,
   or the arena cap is reached) run ``torch.empty(..., pin_memory=...)`` inside
   :func:`numa_local_pin_context`, which temporarily narrows thread CPU affinity and sets
   Linux ``MPOL_PREFERRED`` to the GPU's host NUMA node (spilling to other nodes if full)
   before any zero-fill runs outside the scope.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import math
import os
import platform
import threading
from contextlib import ExitStack
from typing import Any, Iterator, Optional

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.llmapi.utils import parse_cpu_list
from tensorrt_llm.logger import logger

__all__ = [
    "gpu_numa_node",
    "numa_local_pin_context",
    "numa_node_cpus",
    "numa_pinned_empty",
    "numa_pinned_zeros",
]

# Linux set_mempolicy / get_mempolicy constants (from <linux/mempolicy.h>).
_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_MPOL_LOCAL = 4
_MPOL_MODE_MASK = 0xFF
# Multi-word nodemask buffer covering up to 1024 NUMA nodes (16 x 64-bit unsigned longs):
# - get_mempolicy passes maxnode == _MEMPOLICY_MAX_NODES (1024) so copy_nodes_to_user copies all
#   128 bytes for nr_node_ids <= 1024 and returns -EINVAL (never silently truncating) for
#   nr_node_ids > 1024.
# - set_mempolicy passes maxnode == _MEMPOLICY_MAX_NODES + 1 (1025) because get_nodes decrements
#   maxnode by 1 before computing the bit limit, keeping all 1024 bits (0..1023) intact.
_ULONG_BITS = ctypes.sizeof(ctypes.c_ulong) * 8
_MEMPOLICY_MASK_WORDS = 16
_MEMPOLICY_MAX_NODES = _MEMPOLICY_MASK_WORDS * _ULONG_BITS
_MEMPOLICY_GET_MAXNODE = _MEMPOLICY_MAX_NODES
_MEMPOLICY_SET_MAXNODE = _MEMPOLICY_MAX_NODES + 1
_MempolicyMaskArray = ctypes.c_ulong * _MEMPOLICY_MASK_WORDS

_SYS_SET_MEMPOLICY_BY_ARCH: dict[str, int] = {
    "aarch64": 237,
    "x86_64": 238,
}
_SYS_GET_MEMPOLICY_BY_ARCH: dict[str, int] = {
    "aarch64": 236,
    "x86_64": 239,
}

_SYSFS_PCI_DEVICES_ROOT = "/sys/bus/pci/devices"
_SYSFS_NODE_ROOT = "/sys/devices/system/node"
_NUMA_AFFINITY_ENV = "TLLM_NUMA_AWARE_WORKER_AFFINITY"

# Sub-2 MiB cudaHostAlloc requests are carved by the CUDA driver out of an already-open 2 MiB
# chunk; route allocations up to this threshold through a per-(device, node) HOST_NUMA VMM arena.
_VMM_ARENA_ALIGN = 256
_VMM_ARENA_MAX_ALLOC_BYTES = 2 << 20
# Cap retained process-lifetime VMM arena mappings per (device, node) to avoid unbounded growth
# across repeated setup/teardown cycles (e.g., long unit-test sessions).
_VMM_ARENA_MAX_BYTES_PER_DEVICE = 32 << 20


@functools.cache
def _get_libc() -> Optional[ctypes.CDLL]:
    """Return a cached ``libc.so.6`` handle with errno tracking, or None."""
    try:
        return ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None


def _numa_placement_enabled() -> bool:
    """Return whether automatic NUMA placement is enabled (same gate as ``PyExecutor.start_worker``)."""
    return os.environ.get(_NUMA_AFFINITY_ENV) in (None, "1")


def _resolve_cuda_device_index(device: Optional[int | torch.device]) -> Optional[int]:
    """Resolve ``device`` (or current CUDA device when None) to an integer CUDA ordinal, or None."""
    try:
        if not torch.cuda.is_available():
            return None
        if device is None:
            return int(torch.cuda.current_device())
        if isinstance(device, torch.device):
            if device.type != "cuda":
                return None
            return int(torch.cuda.current_device() if device.index is None else device.index)
        return int(device)
    except (RuntimeError, ValueError):
        return None


def _normalize_shape(shape: tuple[Any, ...]) -> tuple[int, ...]:
    """Normalize varargs or single-sequence tensor shape arguments to a tuple of ints."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
        return tuple(int(dim) for dim in shape[0])
    return tuple(int(dim) for dim in shape)


def gpu_numa_node(device: Optional[int | torch.device] = None) -> Optional[int]:
    """Return the host NUMA node closest to a CUDA device, or None when unavailable.

    Queries ``CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`` first (matching ``host_numa_node_of`` and
    Engram's host-memory helper), then falls back to PCI sysfs ``numa_node``.

    Args:
        device: CUDA device ordinal or ``torch.device``. ``None`` selects the current CUDA
            device; a non-CUDA ``torch.device`` returns ``None``.

    Returns:
        Non-negative host NUMA node id, or ``None`` if CUDA is unavailable or the node cannot
        be determined.
    """
    dev = _resolve_cuda_device_index(device)
    if dev is None:
        return None
    try:
        from cuda.bindings import driver

        err, cu_dev = driver.cuDeviceGet(dev)
        if err == driver.CUresult.CUDA_SUCCESS:
            err, host_numa = driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu_dev
            )
            if err == driver.CUresult.CUDA_SUCCESS and int(host_numa) >= 0:
                return int(host_numa)
    except (ImportError, AttributeError, RuntimeError, ValueError):
        pass
    try:
        props = torch.cuda.get_device_properties(dev)
    except (RuntimeError, ValueError):
        return None
    domain = getattr(props, "pci_domain_id", None)
    bus = getattr(props, "pci_bus_id", None)
    slot = getattr(props, "pci_device_id", None)
    if domain is not None and bus is not None and slot is not None:
        bdf = f"{int(domain):04x}:{int(bus):02x}:{int(slot):02x}.0"
        path = os.path.join(_SYSFS_PCI_DEVICES_ROOT, bdf, "numa_node")
        try:
            with open(path) as f:
                node = int(f.read().strip())
            if node >= 0:
                return node
        except (OSError, ValueError):
            pass
    return None


def numa_node_cpus(numa_node: int) -> Optional[set[int]]:
    """Return the CPU set belonging to ``numa_node`` from sysfs ``cpulist``, or None.

    Args:
        numa_node: Non-negative host NUMA node id.

    Returns:
        Non-empty set of CPU ids for ``numa_node``, or ``None`` when unavailable.
    """
    if numa_node < 0:
        return None
    path = os.path.join(_SYSFS_NODE_ROOT, f"node{int(numa_node)}", "cpulist")
    try:
        with open(path) as f:
            cpus = set(parse_cpu_list(f.read().strip()))
    except (OSError, ValueError):
        return None
    return cpus or None


def _get_mempolicy() -> Optional[tuple[int, tuple[int, ...]]]:
    """Return the current thread's ``(mode, nodemask_words)`` mempolicy, or None."""
    sysno = _SYS_GET_MEMPOLICY_BY_ARCH.get(platform.machine().lower())
    if sysno is None:
        return None
    libc = _get_libc()
    if libc is None:
        return None
    try:
        mode = ctypes.c_int(-1)
        mask = _MempolicyMaskArray()
        ctypes.set_errno(0)
        rc = libc.syscall(
            ctypes.c_long(sysno),
            ctypes.byref(mode),
            mask,
            ctypes.c_ulong(_MEMPOLICY_GET_MAXNODE),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
        if int(rc) == 0 and int(mode.value) >= 0:
            return int(mode.value), tuple(int(w) for w in mask)
        logger.debug(
            f"numa_pinned: get_mempolicy skipped (rc={int(rc)}, errno={ctypes.get_errno()})"
        )
    except (OSError, ValueError):
        return None
    return None


def _restore_mempolicy(mode: int) -> bool:
    """Restore ``MPOL_DEFAULT`` or ``MPOL_LOCAL`` on the current thread via ``set_mempolicy``."""
    sysno = _SYS_SET_MEMPOLICY_BY_ARCH.get(platform.machine().lower())
    if sysno is None:
        return False
    libc = _get_libc()
    if libc is None:
        return False
    try:
        ctypes.set_errno(0)
        rc = libc.syscall(
            ctypes.c_long(sysno),
            ctypes.c_int(mode),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
        if int(rc) == 0:
            return True
        logger.debug(
            f"numa_pinned: set_mempolicy restore failed (mode={mode}, errno={ctypes.get_errno()})"
        )
        return False
    except (OSError, ValueError):
        return False


def _set_mempolicy_node(numa_node: int) -> bool:
    """Set the current thread's allocation policy to ``MPOL_PREFERRED`` for ``numa_node``."""
    if numa_node < 0 or numa_node >= _MEMPOLICY_MAX_NODES:
        return False
    sysno = _SYS_SET_MEMPOLICY_BY_ARCH.get(platform.machine().lower())
    if sysno is None:
        return False
    libc = _get_libc()
    if libc is None:
        return False
    try:
        mask = _MempolicyMaskArray()
        word_idx, bit_idx = divmod(int(numa_node), _ULONG_BITS)
        mask[word_idx] = 1 << bit_idx
        ctypes.set_errno(0)
        # MPOL_PREFERRED places pages on the GPU's node while it has room and spills to other
        # nodes when full, avoiding startup OOM failures when a node is saturated.
        rc = libc.syscall(
            ctypes.c_long(sysno),
            ctypes.c_int(_MPOL_PREFERRED),
            mask,
            ctypes.c_ulong(_MEMPOLICY_SET_MAXNODE),
        )
        if int(rc) == 0:
            return True
        logger.debug(
            f"numa_pinned: set_mempolicy(MPOL_PREFERRED, node={numa_node}) skipped "
            f"(errno={ctypes.get_errno()})"
        )
    except (OSError, ValueError):
        return False
    return False


def _has_explicit_caller_mempolicy(policy: Optional[tuple[int, tuple[int, ...]]]) -> bool:
    """Return True when ``policy`` indicates an explicit non-default launcher policy."""
    if policy is None:
        return False
    return (policy[0] & _MPOL_MODE_MASK) not in (_MPOL_DEFAULT, _MPOL_LOCAL)


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _cu_check(driver: Any, result: tuple[Any, ...], call: str) -> Any:
    if result[0] != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{call} failed: {result[0]}")
    return result[1] if len(result) > 1 else None


def _vmm_host_numa_node(device_index: int) -> Optional[int]:
    """Return ``device_index``'s host NUMA node if CUDA host-NUMA VMM is supported, else None."""
    try:
        from cuda.bindings import driver

        attr = driver.CUdevice_attribute
        err, cu_dev = driver.cuDeviceGet(device_index)
        if err != driver.CUresult.CUDA_SUCCESS:
            return None
        err, supported = driver.cuDeviceGetAttribute(
            attr.CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            cu_dev,
        )
        if err != driver.CUresult.CUDA_SUCCESS or not supported:
            return None
        err, node = driver.cuDeviceGetAttribute(attr.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu_dev)
        if err != driver.CUresult.CUDA_SUCCESS or int(node) < 0:
            return None
        return int(node)
    except (ImportError, AttributeError, RuntimeError, ValueError):
        return None


class _HostNumaMapping:
    """Process-lifetime CUDA VMM host mapping pinned on ``numa_node``.

    The mapping intentionally stays alive until process exit so releasing Python tensors
    never races queued async copies or calls ``cudaDeviceSynchronize`` during graph capture.
    """

    def __init__(self, min_size: int, device_index: int, numa_node: int) -> None:
        from cuda.bindings import driver

        self.device_index = device_index
        self.numa_node = numa_node
        props = driver.CUmemAllocationProp()
        props.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        props.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
        props.location.id = numa_node
        granularity = int(
            _cu_check(
                driver,
                driver.cuMemGetAllocationGranularity(
                    props,
                    driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                ),
                "cuMemGetAllocationGranularity",
            )
        )
        self.size = _round_up(max(min_size, granularity), granularity)
        with ExitStack() as cleanup:
            self.address = int(
                _cu_check(
                    driver,
                    driver.cuMemAddressReserve(self.size, granularity, 0, 0),
                    "cuMemAddressReserve",
                )
            )
            cleanup.callback(driver.cuMemAddressFree, self.address, self.size)
            res = driver.cuMemCreate(self.size, props, 0)
            if res[0] == driver.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
                raise MemoryError(
                    f"cuMemCreate OOM: device={device_index}, numa_node={numa_node}, "
                    f"bytes={self.size}"
                )
            handle = _cu_check(driver, res, "cuMemCreate")
            cleanup.callback(driver.cuMemRelease, handle)
            _cu_check(driver, driver.cuMemMap(self.address, self.size, 0, handle, 0), "cuMemMap")
            cleanup.callback(driver.cuMemUnmap, self.address, self.size)
            access = []
            for loc_type, loc_id in (
                (driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, device_index),
                (driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST, 0),
            ):
                desc = driver.CUmemAccessDesc()
                desc.location.type = loc_type
                desc.location.id = loc_id
                desc.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
                access.append(desc)
            _cu_check(
                driver,
                driver.cuMemSetAccess(self.address, self.size, access, len(access)),
                "cuMemSetAccess",
            )
            self._handle = handle
            cleanup.pop_all()


class _HostNumaArena:
    """Thread-safe bump allocator backed by process-lifetime :class:`_HostNumaMapping` chunks."""

    def __init__(
        self,
        device_index: int,
        numa_node: int,
        max_bytes: int = _VMM_ARENA_MAX_BYTES_PER_DEVICE,
    ) -> None:
        self.device_index = device_index
        self.numa_node = numa_node
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._mappings: list[_HostNumaMapping] = []
        self._total_bytes = 0
        self._offset = 0

    def alloc(self, nbytes: int) -> Optional[tuple[_HostNumaMapping, int]]:
        """Carve an aligned ``nbytes`` slice from this arena, opening a new chunk when needed."""
        aligned = _round_up(nbytes, _VMM_ARENA_ALIGN)
        with self._lock:
            if self._mappings:
                current = self._mappings[-1]
                if self._offset + aligned <= current.size:
                    addr = current.address + self._offset
                    self._offset += aligned
                    return current, addr
            if self._total_bytes + aligned > self._max_bytes:
                logger.debug(
                    f"numa_pinned: VMM arena cap reached for device={self.device_index} "
                    f"node={self.numa_node} (allocated={self._total_bytes})"
                )
                return None
            mapping = _HostNumaMapping(aligned, self.device_index, self.numa_node)
            if self._total_bytes == 0:
                logger.info(
                    f"numa_pinned: opened host-NUMA VMM arena chunk "
                    f"(device={self.device_index}, numa_node={self.numa_node}, bytes={mapping.size})"
                )
            self._mappings.append(mapping)
            self._total_bytes += mapping.size
            self._offset = aligned
            return mapping, mapping.address


_VMM_ARENAS_LOCK = threading.Lock()
_VMM_ARENAS: dict[tuple[int, int], _HostNumaArena] = {}


def _get_vmm_arena(device_index: int, numa_node: int) -> _HostNumaArena:
    key = (device_index, numa_node)
    with _VMM_ARENAS_LOCK:
        arena = _VMM_ARENAS.get(key)
        if arena is None:
            arena = _HostNumaArena(device_index, numa_node)
            _VMM_ARENAS[key] = arena
        return arena


def _try_alloc_vmm_numa(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: Optional[int | torch.device],
) -> Optional[torch.Tensor]:
    """Allocate a small pinned CPU tensor from a host-NUMA VMM arena, or None on fallback."""
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes <= 0 or nbytes > _VMM_ARENA_MAX_ALLOC_BYTES:
        return None
    if not _numa_placement_enabled():
        return None
    dev_idx = _resolve_cuda_device_index(device)
    if dev_idx is None:
        return None
    if _has_explicit_caller_mempolicy(_get_mempolicy()):
        logger.debug("numa_pinned: skipping VMM arena to respect explicit caller mempolicy")
        return None
    numa_node = _vmm_host_numa_node(dev_idx)
    if numa_node is None:
        return None
    try:
        with torch.cuda.device(dev_idx):
            allocated = _get_vmm_arena(dev_idx, numa_node).alloc(nbytes)
    except (MemoryError, RuntimeError, OSError) as exc:
        logger.debug(
            f"numa_pinned: VMM arena allocation failed for device={dev_idx} node={numa_node} "
            f"nbytes={nbytes}, falling back to torch pinned allocator ({exc})"
        )
        return None
    if allocated is None:
        return None
    mapping, address = allocated
    raw = (ctypes.c_uint8 * nbytes).from_address(address)
    # Keep the backing VMM mapping alive through the tensor's underlying buffer reference.
    raw._numa_mapping = mapping  # type: ignore[attr-defined]
    return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).view(shape)


@contextlib.contextmanager
def numa_local_pin_context(device: Optional[int | torch.device] = None) -> Iterator[Optional[int]]:
    """Temporarily scope thread CPU affinity and ``MPOL_PREFERRED`` to ``device``'s NUMA node.

    Honors ``TLLM_NUMA_AWARE_WORKER_AFFINITY`` (hands off unless unset or ``"1"``) and leaves
    any explicit launcher memory policy (such as ``numactl --membind`` / ``--interleave`` /
    ``--preferred``) untouched. Only ``MPOL_DEFAULT`` and ``MPOL_LOCAL`` are replaced and
    restored on exit.

    Args:
        device: CUDA device ordinal or ``torch.device``. ``None`` selects the current CUDA
            device; a non-CUDA ``torch.device`` yields ``None`` without modifying thread state.

    Yields:
        The resolved host NUMA node id when active, or ``None`` when skipped or unavailable.
    """
    if not _numa_placement_enabled():
        yield None
        return
    node = gpu_numa_node(device)
    if node is None:
        yield None
        return
    prev_affinity: Optional[set[int]] = None
    prev_mode: Optional[int] = None
    try:
        node_cpus = numa_node_cpus(node)
        if node_cpus:
            try:
                avail = os.sched_getaffinity(0)
                scoped = avail & node_cpus
                if scoped and scoped != avail:
                    prev_affinity = avail
                    os.sched_setaffinity(0, scoped)
            except OSError as exc:
                logger.debug(f"numa_pinned: sched_setaffinity skipped ({exc})")
                prev_affinity = None
        prev_mempolicy = _get_mempolicy()
        # Leave an explicit launcher policy (numactl --membind/--preferred/--interleave) alone.
        if prev_mempolicy is not None and not _has_explicit_caller_mempolicy(prev_mempolicy):
            if _set_mempolicy_node(node):
                prev_mode = prev_mempolicy[0]
        yield node
    finally:
        if prev_mode is not None and not _restore_mempolicy(prev_mode):
            logger.warning(
                f"numa_pinned: failed to restore thread memory policy (mode={prev_mode})"
            )
        if prev_affinity is not None:
            try:
                os.sched_setaffinity(0, prev_affinity)
            except OSError as exc:
                logger.warning(f"numa_pinned: failed to restore thread CPU affinity ({exc})")


def numa_pinned_zeros(
    *shape: int,
    dtype: torch.dtype,
    device: Optional[int | torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """Allocate a zero-initialized CPU tensor, best-effort pinned on ``device``'s NUMA node.

    Args:
        *shape: Dimensions of the tensor (varargs or a single shape tuple/list/``torch.Size``).
        dtype: Data type of the returned tensor.
        device: Target CUDA device ordinal or ``torch.device``. ``None`` selects the current
            CUDA device; a non-CUDA ``torch.device`` disables NUMA placement.
        pin_memory: Whether to allocate page-locked memory. ``None`` defaults to
            :func:`tensorrt_llm._utils.prefer_pinned`.

    Returns:
        Zero-filled CPU tensor of shape ``shape`` and dtype ``dtype``.
    """
    pin = prefer_pinned() if pin_memory is None else bool(pin_memory)
    if not pin:
        return torch.zeros(*shape, dtype=dtype, device="cpu", pin_memory=False)
    resolved_shape = _normalize_shape(shape)
    if math.prod(resolved_shape) == 0:
        return torch.empty(resolved_shape, dtype=dtype, device="cpu")
    tensor = _try_alloc_vmm_numa(resolved_shape, dtype, device)
    if tensor is None:
        with numa_local_pin_context(device):
            # Only the allocation runs in the scope: a fill here could start OpenMP helper
            # threads that inherit the narrowed CPU mask and memory policy for the process.
            tensor = torch.empty(resolved_shape, dtype=dtype, device="cpu", pin_memory=pin)
    return tensor.zero_()


def numa_pinned_empty(
    *shape: int,
    dtype: torch.dtype,
    device: Optional[int | torch.device] = None,
    pin_memory: Optional[bool] = None,
) -> torch.Tensor:
    """Allocate an uninitialized CPU tensor, best-effort pinned on ``device``'s NUMA node.

    Args:
        *shape: Dimensions of the tensor (varargs or a single shape tuple/list/``torch.Size``).
        dtype: Data type of the returned tensor.
        device: Target CUDA device ordinal or ``torch.device``. ``None`` selects the current
            CUDA device; a non-CUDA ``torch.device`` disables NUMA placement.
        pin_memory: Whether to allocate page-locked memory. ``None`` defaults to
            :func:`tensorrt_llm._utils.prefer_pinned`.

    Returns:
        Uninitialized CPU tensor of shape ``shape`` and dtype ``dtype``.
    """
    pin = prefer_pinned() if pin_memory is None else bool(pin_memory)
    if not pin:
        return torch.empty(*shape, dtype=dtype, device="cpu", pin_memory=False)
    resolved_shape = _normalize_shape(shape)
    if math.prod(resolved_shape) == 0:
        return torch.empty(resolved_shape, dtype=dtype, device="cpu")
    tensor = _try_alloc_vmm_numa(resolved_shape, dtype, device)
    if tensor is not None:
        return tensor
    with numa_local_pin_context(device):
        return torch.empty(resolved_shape, dtype=dtype, device="cpu", pin_memory=pin)
