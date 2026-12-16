# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Allocate executor staging tensors near the GPU that reads them.

Small CUDA host allocations can share an existing off-node driver allocation.
A bounded VMM arena gives these tensors their own local backing. Larger tensors
and VMM misses use a separate registered mapping with a range-local preference.
Neither path changes the calling thread's affinity or memory policy.
"""

from __future__ import annotations

import ctypes
import math
import mmap
import threading
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.llmapi.utils import parse_cpu_list, worker_affinity_managed
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.host_numa import HostNumaMem, HostRegisteredMem

__all__ = [
    "gpu_numa_node",
    "numa_node_cpus",
    "numa_pinned_empty",
    "numa_pinned_zeros",
    "pinned_buffer_factories",
]

_VMM_ARENA_ALIGN = 256
_VMM_ARENA_MAX_ALLOC_BYTES = 2 << 20
_VMM_ARENA_MAX_BYTES_PER_DEVICE = 32 << 20
_SYSFS_NODE_ROOT = Path("/sys/devices/system/node")


def _device_index(device: int | torch.device | None) -> int | None:
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return None
        device = device.index
    try:
        if not torch.cuda.is_available():
            return None
        return torch.cuda.current_device() if device is None else device
    except RuntimeError:
        return None


def gpu_numa_node(device: int | torch.device | None = None) -> int | None:
    """Return the nearest host node for a CUDA ordinal or device, if known."""
    from .host_stall import _gpu_numa

    index = _device_index(device)
    if index is None:
        return None
    try:
        from tensorrt_llm._torch.host_numa import host_numa_node

        node = host_numa_node(index, require_vmm=False)
        if node is not None:
            return node
    except (ImportError, AttributeError, RuntimeError, ValueError):
        pass
    return _gpu_numa(index)


def numa_node_cpus(numa_node: int) -> set[int] | None:
    """Return the CPU IDs on a host node, or None if the node has no known CPUs."""
    try:
        spec = (_SYSFS_NODE_ROOT / f"node{numa_node}" / "cpulist").read_text()
        return parse_cpu_list(spec.strip()) or None
    except (OSError, ValueError):
        return None


class _HostNumaArena:
    """Keep small, non-reusable slices mapped for the life of the process.

    The last Python view can disappear before an asynchronous copy or graph replay.
    Retaining a bounded set of mappings avoids synchronizing during capture.
    """

    def __init__(self) -> None:
        self._mappings: list[HostNumaMem] = []
        self._total_bytes = 0
        self._offset = 0

    def alloc(self, nbytes: int, device: int, node: int) -> tuple[HostNumaMem, int] | None:
        """Reserve an aligned slice under the arena lock."""
        from tensorrt_llm._torch.host_numa import HostNumaMem, host_numa_granularity, round_up

        aligned = round_up(nbytes, _VMM_ARENA_ALIGN)
        if not self._mappings or self._offset + aligned > self._mappings[-1].size:
            size = round_up(aligned, host_numa_granularity(node))
            if self._total_bytes + size > _VMM_ARENA_MAX_BYTES_PER_DEVICE:
                return None
            chunk = HostNumaMem(size, device, node)
            self._mappings.append(chunk)
            self._total_bytes += chunk.size
            self._offset = 0
        chunk = self._mappings[-1]
        address = chunk.address + self._offset
        self._offset += aligned
        return chunk, address


_VMM_ARENAS: dict[tuple[int, int], _HostNumaArena] = {}
_VMM_ARENAS_LOCK = threading.Lock()


def _vmm_slice(nbytes: int, device: int, node: int) -> tuple[HostNumaMem, int] | None:
    from tensorrt_llm._torch.host_numa import host_numa_node

    if host_numa_node(device) != node:
        return None
    with _VMM_ARENAS_LOCK:
        arena = _VMM_ARENAS.get((device, node))
        if arena is None:
            arena = _VMM_ARENAS[(device, node)] = _HostNumaArena()
        return arena.alloc(nbytes, device, node)


def _registered_slice(nbytes: int, device: int, node: int) -> tuple[HostRegisteredMem, int]:
    from cuda.bindings import driver

    from tensorrt_llm._torch.host_numa import HostRegisteredMem

    from .kv_cache.host_memory import MPOL_PREFERRED, mbind_numa_node, populate

    def place(mapping: mmap.mmap, address: int, size: int) -> None:
        # Prefer the local node but let the kernel use other nodes under pressure.
        if not mbind_numa_node(address, size, node, MPOL_PREFERRED):
            raise OSError(f"Cannot prefer NUMA node {node} for {size} host bytes")
        populate(mapping, address, size)

    owner = HostRegisteredMem(nbytes, device, before_register=place)
    # The page-table and steady-input kernels dereference the CPU pointer directly.
    result, pointer = driver.cuMemHostGetDevicePointer(owner.address, 0)
    if result != driver.CUresult.CUDA_SUCCESS or int(pointer) != owner.address:
        raise RuntimeError("CUDA did not map registered host pages at their CPU address")
    return owner, owner.address


def _local_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, device: int | torch.device | None
) -> torch.Tensor | None:
    if not worker_affinity_managed() or not prefer_pinned() or any(dim <= 0 for dim in shape):
        return None
    index = _device_index(device)
    if index is None:
        return None
    try:
        from .kv_cache.host_memory import host_numa_nodes, launcher_allows_auto_numa

        nodes = host_numa_nodes()
        if len(nodes) < 2:
            return None
        node = gpu_numa_node(index)
        if node is None or node not in nodes:
            return None
        if launcher_allows_auto_numa(node, nodes, allow_full_mask=False) is not True:
            return None

        nbytes = math.prod(shape) * dtype.itemsize
        with torch.cuda.device(index):
            if torch.cuda.is_current_stream_capturing():
                return None
            allocation = None
            if nbytes <= _VMM_ARENA_MAX_ALLOC_BYTES:
                try:
                    allocation = _vmm_slice(nbytes, index, node)
                except (AttributeError, MemoryError, OSError, RuntimeError) as exc:
                    logger.debug(f"NUMA VMM allocation unavailable: {exc}")
            if allocation is None:
                allocation = _registered_slice(nbytes, index, node)
            owner, address = allocation
            # frombuffer keeps this object alive for the lifetime of the storage, including views.
            raw = (ctypes.c_uint8 * nbytes).from_address(address)
            raw.__dict__["_numa_mapping"] = owner
            tensor = torch.frombuffer(raw, dtype=dtype).view(shape)
            if tensor.is_pinned():
                return tensor
    except (ImportError, AttributeError, MemoryError, OSError, RuntimeError) as exc:
        logger.debug(f"NUMA host allocation unavailable on device {index}: {exc}")
    return None


def _allocate(
    shape: tuple[int | tuple[int, ...] | list[int], ...],
    dtype: torch.dtype,
    device: int | torch.device | None,
    pin_memory: bool | None,
    enabled: bool,
    *,
    zero: bool,
) -> torch.Tensor:
    pin = prefer_pinned() if pin_memory is None else pin_memory
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        dims = tuple(shape[0])
    else:
        dims = tuple(int(dim) for dim in shape)
    if enabled and pin:
        tensor = _local_tensor(dims, dtype, device)
        if tensor is not None:
            return tensor.zero_() if zero else tensor
    factory = torch.zeros if zero else torch.empty
    return factory(dims, dtype=dtype, device="cpu", pin_memory=pin)


def numa_pinned_empty(
    *shape: int | tuple[int, ...] | list[int],
    dtype: torch.dtype,
    device: int | torch.device | None = None,
    pin_memory: bool | None = None,
    enabled: bool = False,
) -> torch.Tensor:
    """Allocate an uninitialized CPU tensor.

    Args:
        *shape: Dimensions of the staging buffer, separately or as one sequence.
        dtype: Element type of the buffer.
        device: Target CUDA ordinal or device. Defaults to the current GPU.
        pin_memory: Request page-locked memory. Defaults to prefer_pinned().
        enabled: Request NUMA placement for this model's pinned buffers.
    """
    return _allocate(shape, dtype, device, pin_memory, enabled, zero=False)


def numa_pinned_zeros(
    *shape: int | tuple[int, ...] | list[int],
    dtype: torch.dtype,
    device: int | torch.device | None = None,
    pin_memory: bool | None = None,
    enabled: bool = False,
) -> torch.Tensor:
    """Allocate a zero-filled CPU tensor with the same options as numa_pinned_empty."""
    return _allocate(shape, dtype, device, pin_memory, enabled, zero=True)


def pinned_buffer_factories(
    device: torch.device,
) -> tuple[partial[torch.Tensor], partial[torch.Tensor]]:
    """Return the empty and zero-filled staging factories for an opted-in copy pack."""
    return (
        partial(numa_pinned_empty, device=device, enabled=True),
        partial(numa_pinned_zeros, device=device, enabled=True),
    )
