# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in NUMA placement for the executor's long-lived pinned staging buffers."""

from __future__ import annotations

import ctypes
import math
import mmap
import os
import threading
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import CUASSERT, prefer_pinned
from tensorrt_llm.llmapi.utils import parse_cpu_list, worker_affinity_managed
from tensorrt_llm.logger import logger

if TYPE_CHECKING:
    from tensorrt_llm._torch.modules.engram._host_memory import HostNumaMem, HostRegisteredMem

__all__ = [
    "gpu_numa_node",
    "numa_node_cpus",
    "numa_pinned_empty",
    "numa_pinned_zeros",
    "pinned_buffer_factories",
]

_CHUNK_BYTES = 2 << 20
_ARENA_LIMIT = 32 << 20
_SYSFS_NODE_ROOT = Path("/sys/devices/system/node")


def gpu_numa_node(device: int | None = None) -> int | None:
    """Return the host node closest to a CUDA ordinal, defaulting to the current GPU."""
    from .host_stall import _gpu_numa

    if not torch.cuda.is_available():
        return None
    if device is None:
        device = torch.cuda.current_device()
    try:
        from cuda.bindings import driver

        attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID
        result, node = driver.cuDeviceGetAttribute(attr, device)
        if result == driver.CUresult.CUDA_SUCCESS and node >= 0:
            return node
    except (ImportError, AttributeError, RuntimeError):
        pass
    return _gpu_numa(device)


def numa_node_cpus(numa_node: int) -> set[int] | None:
    """Read the CPUs associated with a host NUMA node."""
    try:
        spec = (_SYSFS_NODE_ROOT / f"node{numa_node}" / "cpulist").read_text()
        return parse_cpu_list(spec.strip()) or None
    except (OSError, ValueError):
        return None


class _Arena:
    """Retain small slices for outstanding asynchronous copies and graph replays."""

    def __init__(self) -> None:
        self.chunks: list[HostNumaMem] = []
        self.offset = 0
        self.capacity = 0

    def allocate(self, size: int, device: int, node: int) -> tuple[HostNumaMem, int] | None:
        from tensorrt_llm._torch.modules.engram._host_memory import HostNumaMem, round_up

        size = round_up(size, 256)
        if not 0 < size <= _CHUNK_BYTES:
            return None
        if not self.chunks or self.offset + size > self.chunks[-1].size:
            chunk_bytes = self.chunks[-1].size if self.chunks else _CHUNK_BYTES
            if self.capacity + chunk_bytes > _ARENA_LIMIT:
                return None
            # Use the mapping directly. Staging must never evict the host's page cache.
            chunk = HostNumaMem(_CHUNK_BYTES, device, node)
            if self.capacity + chunk.size > _ARENA_LIMIT:
                return None
            self.chunks.append(chunk)
            self.capacity += chunk.size
            self.offset = 0
        chunk = self.chunks[-1]
        address = chunk.address + self.offset
        self.offset += size
        return chunk, address


_ARENAS: dict[tuple[int, int], _Arena] = {}
_ARENA_LOCK = threading.Lock()


def _vmm_slice(size: int, device: int, node: int) -> tuple[HostNumaMem, int] | None:
    from tensorrt_llm._torch.modules.engram._host_memory import host_numa_node

    if host_numa_node(device) != node:
        return None
    with _ARENA_LOCK:
        arena = _ARENAS.setdefault((device, node), _Arena())
        return arena.allocate(size, device, node)


def _registered_buffer(nbytes: int, device: int, node: int) -> tuple[HostRegisteredMem, int]:
    """Register host pages for the lifetime of the tensor storage.

    The last tensor or NumPy view can release the mapping during garbage collection.
    The finalizer synchronizes the device before unregistering the pages.
    Keep the storage alive through graph replay. Release the last view outside graph capture.
    """
    from cuda.bindings import driver

    from tensorrt_llm._torch.modules.engram._host_memory import HostRegisteredMem, round_up

    from .kv_cache.host_memory import MADV_HUGEPAGE, populate
    from .kv_cache.remote_donor import _MPOL_PREFERRED, _mbind_numa_node

    # The temporary mapping sets the NUMA policy before the first page fault.
    # HostRegisteredMem then registers the same pages through the file descriptor.
    size = round_up(nbytes, mmap.PAGESIZE)
    fd = os.memfd_create("trtllm-staging", os.MFD_CLOEXEC)
    try:
        os.ftruncate(fd, size)
        with mmap.mmap(fd, size, flags=mmap.MAP_SHARED) as region:
            address = ctypes.addressof(ctypes.c_char.from_buffer(region))
            with suppress(OSError):
                region.madvise(MADV_HUGEPAGE)
            if not _mbind_numa_node(address, size, node, _MPOL_PREFERRED):
                raise OSError(f"Cannot prefer NUMA node {node} for host staging")
            populate(region, address, size)
            owner = HostRegisteredMem(size, device, fd=fd)
    finally:
        os.close(fd)

    # The block-offset and MTP kernels dereference the CPU pointer directly.
    result, pointer = driver.cuMemHostGetDevicePointer(owner.address, 0)
    if result != driver.CUresult.CUDA_SUCCESS or int(pointer) != owner.address:
        raise RuntimeError("Registered staging pages have no matching CUDA address")
    return owner, owner.address


def _fallback(reason: str) -> None:
    """Log each refusal once. A None result selects the PyTorch allocator."""
    logger.info_once(
        f"NUMA staging falls back to PyTorch because {reason}.", key=f"numa_pinned:{reason}"
    )


def _ensure_cuda_context(device: int) -> None:
    """Bind the selected GPU's primary context only if the calling thread has no context."""
    from cuda.bindings import driver
    from cuda.bindings import runtime as cudart

    result, context = driver.cuCtxGetCurrent()
    if result != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuCtxGetCurrent failed: {result}")
    if context is None or int(context) == 0:
        CUASSERT(cudart.cudaSetDevice(device))


def _local_tensor(
    shape: tuple[int, ...], dtype: torch.dtype, device: int | str | torch.device | None
) -> torch.Tensor | None:
    if not worker_affinity_managed():
        return _fallback("TLLM_NUMA_AWARE_WORKER_AFFINITY disables worker affinity management")
    if not prefer_pinned():
        return _fallback("the runtime prefers pageable memory")
    if any(dim <= 0 for dim in shape):
        return _fallback("the buffer has a nonpositive dimension")
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return _fallback("the target device is not a CUDA device")
        device = device.index
    if not torch.cuda.is_available():
        return _fallback("CUDA is unavailable")
    try:
        from .kv_cache.host_memory import host_numa_nodes
        from .kv_cache.remote_donor import _launcher_allows_auto_numa

        nodes = host_numa_nodes()
        if len(nodes) < 2:
            return _fallback("the host has fewer than two NUMA nodes with memory")
        index = torch.cuda.current_device() if device is None else device
        node = gpu_numa_node(index)
        if node is None:
            return _fallback("the GPU's NUMA node is unknown")
        if node not in nodes:
            return _fallback("the GPU's NUMA node has no available host memory")
        allowed = _launcher_allows_auto_numa(node, nodes)
        if allowed is None:
            return _fallback("the runtime could not read the launcher memory policy")
        if not allowed:
            return _fallback("the launcher memory policy prevents automatic placement")

        nbytes = math.prod(shape) * dtype.itemsize
        with torch.cuda.device(index):
            if torch.cuda.is_current_stream_capturing():
                return _fallback("the CUDA stream is capturing a graph")
            _ensure_cuda_context(index)
            allocation = None
            if nbytes <= _CHUNK_BYTES:
                try:
                    allocation = _vmm_slice(nbytes, index, node)
                except (AttributeError, MemoryError, OSError, RuntimeError) as exc:
                    logger.warning_once(
                        f"NUMA staging could not allocate VMM memory ({type(exc).__name__}: {exc}). "
                        "Trying registered host memory.",
                        key=f"numa_pinned:vmm:{type(exc).__name__}",
                    )
            owner, address = allocation or _registered_buffer(nbytes, index, node)
            # frombuffer retains the buffer object across Tensor and NumPy views.
            raw = (ctypes.c_ubyte * nbytes).from_address(address)
            raw.__dict__["_numa_mapping"] = owner
            tensor = torch.frombuffer(raw, dtype=dtype).view(shape)
            if tensor.is_pinned():
                return tensor
    except (ImportError, AttributeError, MemoryError, OSError, RuntimeError) as exc:
        logger.warning_once(
            f"NUMA staging fell back to PyTorch ({type(exc).__name__}: {exc}).",
            key=f"numa_pinned:allocation:{type(exc).__name__}",
        )
        return None
    return _fallback("PyTorch does not recognize the host buffer as pinned")


def numa_pinned_empty(
    *shape: int,
    dtype: torch.dtype,
    device: int | str | torch.device | None = None,
    pin_memory: bool | None = None,
    enabled: bool = False,
) -> torch.Tensor:
    """Allocate a CPU staging tensor, optionally preferring the target GPU's host node.

    Args:
        *shape: Buffer dimensions.
        dtype: Staging element type.
        device: CUDA device, device string or ordinal. The default is the current GPU.
            A non-CUDA device selects the PyTorch fallback.
        pin_memory: Whether to pin the tensor. Defaults to prefer_pinned().
        enabled: Model opt-in to NUMA placement.
    """
    pin = prefer_pinned() if pin_memory is None else pin_memory
    if enabled and pin:
        tensor = _local_tensor(shape, dtype, device)
        if tensor is not None:
            return tensor
    elif enabled:
        _fallback("the allocation requests pageable memory")
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin)


def numa_pinned_zeros(
    *shape: int,
    dtype: torch.dtype,
    device: int | str | torch.device | None = None,
    pin_memory: bool | None = None,
    enabled: bool = False,
) -> torch.Tensor:
    """Allocate a zero-filled staging tensor with the same options as numa_pinned_empty."""
    return numa_pinned_empty(
        *shape, dtype=dtype, device=device, pin_memory=pin_memory, enabled=enabled
    ).zero_()


def pinned_buffer_factories(
    device: torch.device,
) -> tuple[partial[torch.Tensor], partial[torch.Tensor]]:
    """Return host buffer factories for a copy pack with NUMA placement enabled."""
    return (
        partial(numa_pinned_empty, device=device, enabled=True),
        partial(numa_pinned_zeros, device=device, enabled=True),
    )
