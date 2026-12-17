# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only contiguous identity rotation coefficients backed by a repeated CUDA allocation."""

import sys
import threading
import warnings

import numpy as np
import torch


class _CudaMapError(RuntimeError):
    def __init__(self, operation, status):
        super().__init__(f"{operation} failed with {status}")
        self.status = status


def _check(operation, *args):
    status, *result = operation(*args)
    if int(status):
        raise _CudaMapError(operation.__name__, status)
    return result[0] if result else None


class _IdentityMapping:
    """The Tensor storage owns this object via the CUDA array interface."""

    def __init__(self, driver, device: int, context, num_floats: int) -> None:
        self.driver = driver
        self.device = device
        self.context = None
        self.address = 0
        self.handle = None
        self.mapped_bytes = 0
        d = self.driver
        try:
            # The serving runtime uses the device's primary context. Keep it alive while a
            # Tensor can launch native reads from its virtual addresses.
            self.context = _check(d.cuDevicePrimaryCtxRetain, device)
            if int(self.context) != int(context):
                raise _CudaMapError("secondary CUDA context", d.CUresult.CUDA_ERROR_NOT_SUPPORTED)
            prop = d.CUmemAllocationProp()
            prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            prop.location.id = device
            prop.requestedHandleTypes = d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE
            minimum = d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
            self.page_bytes = int(_check(d.cuMemGetAllocationGranularity, prop, minimum))
            self.virtual_bytes = (
                (num_floats * 4 + self.page_bytes - 1) // self.page_bytes * self.page_bytes
            )
            if self.page_bytes % 8:
                raise ValueError("The CUDA allocation granularity must cover whole FP32 pairs")
            self.address = int(_check(d.cuMemAddressReserve, self.virtual_bytes, 0, 0, 0))
            self.handle = _check(d.cuMemCreate, self.page_bytes, prop, 0)
            while self.mapped_bytes < self.virtual_bytes:
                _check(
                    d.cuMemMap, self.address + self.mapped_bytes, self.page_bytes, 0, self.handle, 0
                )
                self.mapped_bytes += self.page_bytes
            access = d.CUmemAccessDesc()
            access.location = prop.location
            access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            _check(d.cuMemSetAccess, self.address, self.page_bytes, [access], 1)
            values = np.empty(self.page_bytes // 4, dtype=np.float32)
            values[::2] = 1.0
            values[1::2] = 0.0
            _check(d.cuMemcpyHtoD, self.address, values.ctypes.data, self.page_bytes)
            _check(d.cuCtxSynchronize)
            # No writable alias is kept, including the address used to initialize the page.
            access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
            _check(d.cuMemSetAccess, self.address, self.virtual_bytes, [access], 1)
            self.__cuda_array_interface__ = {
                "shape": (1, num_floats),
                "typestr": "<f4",
                # PyTorch rejects the array-interface read-only flag. The driver still
                # enforces PROT_READ on this entire private coefficient mapping.
                "data": (self.address, False),
                "strides": None,
                "stream": None,
                "version": 3,
            }
        except (_CudaMapError, MemoryError, OverflowError, ValueError):
            self.close()
            raise

    def close(self) -> None:
        if self.context is None:
            return
        d = self.driver
        if self.address or self.handle is not None:
            _check(d.cuCtxPushCurrent, self.context)
            try:
                # External storage is independent of PyTorch's stream-ordering allocator.
                _check(d.cuCtxSynchronize)
                while self.mapped_bytes:
                    off = self.mapped_bytes - self.page_bytes
                    _check(d.cuMemUnmap, self.address + off, self.page_bytes)
                    self.mapped_bytes = off
                if self.address:
                    _check(d.cuMemAddressFree, self.address, self.virtual_bytes)
                    self.address = 0
                if self.handle is not None:
                    _check(d.cuMemRelease, self.handle)
                    self.handle = None
            finally:
                _check(d.cuCtxPopCurrent)
        _check(d.cuDevicePrimaryCtxRelease, self.device)
        self.context = None

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter shutdown can clear module globals before storage finalizers run.
        # CUDA releases the process's virtual addresses and physical allocations on exit.
        if _is_finalizing():
            return
        try:
            self.close()
        except _CudaMapError as error:
            results = self.driver.CUresult
            if error.status not in (
                results.CUDA_ERROR_DEINITIALIZED,
                results.CUDA_ERROR_INVALID_CONTEXT,
                results.CUDA_ERROR_CONTEXT_IS_DESTROYED,
            ):
                warnings.warn(str(error), ResourceWarning, stacklevel=2)


_lock = threading.Lock()


def get_identity_rope_table(tables: dict, max_positions: int, dim: int) -> torch.Tensor | None:
    """Get a table retained by this model for the lifetime of its captured graph addresses."""
    try:
        from cuda.bindings import driver
    except ImportError:
        return None

    device = torch.cuda.current_device()
    if torch.cuda.get_device_capability(device) != (10, 3):
        return None
    try:
        attribute = (
            driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        )
        if not _check(driver.cuDeviceGetAttribute, attribute, device):
            return None
        context = _check(driver.cuCtxGetCurrent)
        if not int(context):
            # Install PyTorch's primary context on a CUDA-lazy host thread.
            torch.empty(1, dtype=torch.uint8, device=torch.device("cuda", device))
            context = _check(driver.cuCtxGetCurrent)
            if not int(context):
                return None
        key = (int(context), device, max_positions, dim)
        with _lock:
            table = tables.get(key)
            if table is None:
                if torch.cuda.is_current_stream_capturing():
                    return None
                owner = _IdentityMapping(driver, device, context, max_positions * dim * 2)
                table = torch.as_tensor(owner, device=torch.device("cuda", device))
                table._k31_identity_mapping = owner
                tables[key] = table
            return table
    except _CudaMapError as error:
        if error.status in (
            driver.CUresult.CUDA_ERROR_NOT_SUPPORTED,
            driver.CUresult.CUDA_ERROR_NOT_PERMITTED,
            driver.CUresult.CUDA_ERROR_OUT_OF_MEMORY,
        ):
            return None
        raise
