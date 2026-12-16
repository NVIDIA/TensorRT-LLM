# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA mappings of page-locked host memory for CPU and GPU access."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from typing import TypeVar, overload

import torch
from cuda.bindings import driver as cuda

from tensorrt_llm.logger import logger

__all__ = [
    "HostNumaMem",
    "HostNumaOutOfMemoryError",
    "HostRegisteredMem",
    "ImportedHostMem",
    "host_numa_granularity",
    "host_numa_node",
    "round_up",
]

_T = TypeVar("_T")
_POSIX_FD = cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR


class HostNumaOutOfMemoryError(MemoryError):
    """CUDA could not allocate physical host memory on the requested NUMA node."""


def round_up(value: int, alignment: int) -> int:
    """Round up to the next multiple of ``alignment``, including ``value`` itself."""
    return (value + alignment - 1) // alignment * alignment


@overload
def _check(result: tuple[cuda.CUresult, _T], call: str) -> _T: ...


@overload
def _check(result: tuple[cuda.CUresult], call: str) -> None: ...


def _check(result: tuple, call: str) -> object:
    if result[0] != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{call} failed: {result[0]}")
    return result[1] if len(result) > 1 else None


def host_numa_node(device: int, *, require_vmm: bool = True) -> int | None:
    """Return the host NUMA node of ``device`` or None if the GPU has no affinity.

    By default, return None if the device lacks host NUMA VMM support.
    Set ``require_vmm=False`` to query affinity alone.
    """
    attribute = cuda.CUdevice_attribute
    if require_vmm:
        supported = _check(
            cuda.cuDeviceGetAttribute(
                attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device
            ),
            "cuDeviceGetAttribute",
        )
        if not supported:
            return None
    node = _check(
        cuda.cuDeviceGetAttribute(attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device),
        "cuDeviceGetAttribute",
    )
    # -1: the device has no host NUMA affinity.
    return node if node >= 0 else None


def _allocation_params(numa_node: int, shareable: bool) -> tuple[cuda.CUmemAllocationProp, int]:
    properties = cuda.CUmemAllocationProp()
    properties.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    properties.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
    properties.location.id = numa_node
    if shareable:
        properties.requestedHandleTypes = _POSIX_FD
    granularity = _check(
        cuda.cuMemGetAllocationGranularity(
            properties,
            cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        ),
        "cuMemGetAllocationGranularity",
    )
    return properties, granularity


def host_numa_granularity(numa_node: int) -> int:
    """Return the recommended allocation size alignment in bytes for a private mapping."""
    _, granularity = _allocation_params(numa_node, shareable=False)
    return granularity


def _set_access(address: int, size: int, device: int, flags: cuda.CUmemAccess_flags) -> tuple:
    """Set access flags for the device and the host. Return the CUDA result."""
    access = []
    for location_type, location_id in (
        (cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE, device),
        (cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST, 0),
    ):
        descriptor = cuda.CUmemAccessDesc()
        descriptor.location.type = location_type
        descriptor.location.id = location_id
        descriptor.flags = flags
        access.append(descriptor)
    return cuda.cuMemSetAccess(address, size, access, len(access))


def _release(
    device: int, address: int, size: int, handle: cuda.CUmemGenericAllocationHandle
) -> None:
    torch.cuda.synchronize(device)
    _check(cuda.cuMemUnmap(address, size), "cuMemUnmap")
    _check(cuda.cuMemRelease(handle), "cuMemRelease")
    _check(cuda.cuMemAddressFree(address, size), "cuMemAddressFree")


class HostNumaMem:
    """Map page-locked memory on ``numa_node`` at one address for the host and ``device``.

    Other processes can map ``shareable`` memory through ``export_fd``.
    Keep the owner alive for as long as the CPU or GPU can use the mapping.
    """

    def __init__(self, size: int, device: int, numa_node: int, shareable: bool = False) -> None:
        self.numa_node = numa_node
        properties, self.granularity = _allocation_params(numa_node, shareable)
        self.size = round_up(size, self.granularity)
        with ExitStack() as cleanup:
            self.address = int(
                _check(
                    cuda.cuMemAddressReserve(self.size, self.granularity, 0, 0),
                    "cuMemAddressReserve",
                )
            )
            cleanup.callback(
                lambda: _check(cuda.cuMemAddressFree(self.address, self.size), "cuMemAddressFree")
            )
            result = cuda.cuMemCreate(self.size, properties, 0)
            if result[0] == cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
                raise HostNumaOutOfMemoryError(
                    f"cuMemCreate failed: {result[0]}; device={device}, numa_node={numa_node}, "
                    f"requested_bytes={size}, aligned_bytes={self.size}"
                )
            handle = _check(result, "cuMemCreate")
            cleanup.callback(lambda: _check(cuda.cuMemRelease(handle), "cuMemRelease"))
            _check(cuda.cuMemMap(self.address, self.size, 0, handle, 0), "cuMemMap")
            cleanup.callback(lambda: _check(cuda.cuMemUnmap(self.address, self.size), "cuMemUnmap"))
            _check(
                _set_access(
                    self.address,
                    self.size,
                    device,
                    cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
                ),
                "cuMemSetAccess",
            )
            self._handle = handle
            finalizer = weakref.finalize(self, _release, device, self.address, self.size, handle)
            # The OS reclaims the mapping at exit. Explicit cleanup could race driver teardown.
            finalizer.atexit = False
            cleanup.pop_all()

    def export_fd(self) -> int:
        """Return a new POSIX descriptor for this mapping. The caller closes it."""
        return int(
            _check(
                cuda.cuMemExportToShareableHandle(self._handle, _POSIX_FD, 0),
                "cuMemExportToShareableHandle",
            )
        )


class ImportedHostMem:
    """Map a descriptor from ``HostNumaMem.export_fd`` read-only for the host and ``device``.

    The mapping keeps the memory alive after the exporter exits.
    """

    def __init__(self, fd: int, size: int, granularity: int, device: int) -> None:
        self.size = size
        with ExitStack() as cleanup:
            self.address = int(
                _check(cuda.cuMemAddressReserve(size, granularity, 0, 0), "cuMemAddressReserve")
            )
            cleanup.callback(
                lambda: _check(cuda.cuMemAddressFree(self.address, size), "cuMemAddressFree")
            )
            handle = _check(
                cuda.cuMemImportFromShareableHandle(fd, _POSIX_FD),
                "cuMemImportFromShareableHandle",
            )
            cleanup.callback(lambda: _check(cuda.cuMemRelease(handle), "cuMemRelease"))
            _check(cuda.cuMemMap(self.address, size, 0, handle, 0), "cuMemMap")
            cleanup.callback(lambda: _check(cuda.cuMemUnmap(self.address, size), "cuMemUnmap"))
            _check(
                _set_access(
                    self.address, size, device, cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
                ),
                "cuMemSetAccess",
            )
            finalizer = weakref.finalize(self, _release, device, self.address, size, handle)
            finalizer.atexit = False
            cleanup.pop_all()


def _unregister(mapping: mmap.mmap, addresses: list[int]) -> None:
    for address in reversed(addresses):
        _check(cuda.cuMemHostUnregister(address), "cuMemHostUnregister")
    mapping.close()


def _release_registered(
    device: int, mapping: mmap.mmap, addresses: list[int], fd: int | None
) -> None:
    torch.cuda.synchronize(device)
    _unregister(mapping, addresses)
    if fd is not None:
        os.close(fd)


class HostRegisteredMem:
    """Register an anonymous mapping or a shared memory file with CUDA.

    Pass ``shareable=True`` to create a file or ``fd`` to map an existing file.
    The optional ``before_register`` callback receives the mapping, address and page-aligned size
    in bytes. It can place the pages before CUDA pins them.
    """

    def __init__(
        self,
        size: int,
        device: int,
        shareable: bool = False,
        fd: int | None = None,
        *,
        before_register: Callable[[mmap.mmap, int, int], None] | None = None,
    ) -> None:
        if size <= 0:
            raise ValueError("Host mapping size must be positive")
        self.size = round_up(size, mmap.PAGESIZE)
        self._fd = None
        addresses = []
        with ExitStack() as cleanup:
            if fd is not None:
                # Not every device can register read-only host memory, so the mapping is writable.
                mapping = mmap.mmap(
                    fd, self.size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
                )
            elif shareable:
                self._fd = os.memfd_create(
                    "trtllm-engram-table", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
                )
                cleanup.callback(os.close, self._fd)
                os.ftruncate(self._fd, self.size)
                # Importers must not resize the memory this process maps.
                fcntl.fcntl(
                    self._fd,
                    fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL,
                )
                mapping = mmap.mmap(
                    self._fd,
                    self.size,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
            else:
                mapping = mmap.mmap(
                    -1,
                    self.size,
                    flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
            cleanup.callback(_unregister, mapping, addresses)
            self.address = ctypes.addressof(ctypes.c_uint8.from_buffer(mapping))
            try:
                mapping.madvise(mmap.MADV_HUGEPAGE)
            except (AttributeError, OSError) as error:
                logger.debug(f"Registered host mapping could not request huge pages: {error}")
            if before_register is not None:
                before_register(mapping, self.address, self.size)
            # Bound registration size for kernels that cannot register >2 GiB at once.
            chunk = 2 << 30
            flags = cuda.CU_MEMHOSTREGISTER_PORTABLE | cuda.CU_MEMHOSTREGISTER_DEVICEMAP
            for offset in range(0, self.size, chunk):
                address = self.address + offset
                _check(
                    cuda.cuMemHostRegister(address, min(chunk, self.size - offset), flags),
                    "cuMemHostRegister",
                )
                addresses.append(address)
            finalizer = weakref.finalize(
                self, _release_registered, device, mapping, addresses, self._fd
            )
            finalizer.atexit = False
            cleanup.pop_all()

    def export_fd(self) -> int:
        """Return a new descriptor for ``shareable`` memory. The caller closes it."""
        return os.dup(self._fd)
