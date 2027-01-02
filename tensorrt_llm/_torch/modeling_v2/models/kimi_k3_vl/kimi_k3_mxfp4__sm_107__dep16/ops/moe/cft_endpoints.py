# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Logical endpoints with counted operations bound to a symmetric MNNVL allocation (host setup, CUDA 13.4+ driver).

``fabric.try_put.counted`` (the counted writes of ``kernels/moe/comm.py``) addresses a peer by a logical endpoint id
and a byte offset into the memory bound to it, and adds the byte count to a counter in that memory. Every rank
reserves the same block of ``ep`` ids, creates the unicast endpoint ``base + rank`` with counted operations, binds its
own allocation of the workspace to it (offset 0, the allocation's size), exports a fabric handle, gathers the group's
handles and imports each peer's endpoint at ``base + peer``. A kernel then writes to rank ``r`` through ``base + r``.

The driver entry points are looked up with ``cuGetProcAddress`` (the CUDA Python bindings of the image do not export
them). The endpoints are destroyed (:meth:`LogicalEndpoints.close`) before the allocation is freed.
"""

from __future__ import annotations

import ctypes
import time
from typing import Any, Callable, Dict

import torch

_CUDA_VERSION = 13030
_FABRIC_HANDLE_BYTES = 64
_UNICAST = 1
_IPC_FABRIC = 1
_FLAG_COUNTED_OPS = 1
_READY_TIMEOUT_S = 10.0

_u32 = ctypes.c_uint32
_u64 = ctypes.c_uint64


class _LogicalEndpointProp(ctypes.Structure):
    """``CUlogicalEndpointProp`` (``cuda.h`` 13.4): the union holds the unicast owner device."""

    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("size", ctypes.c_ulonglong),
        ("ipcHandleTypes", ctypes.c_uint),
        ("flags", ctypes.c_uint),
    ]


_SIGNATURES = {
    "cuLogicalEndpointIdReserve": (ctypes.POINTER(_u32), _u32),
    "cuLogicalEndpointIdRelease": (_u32, _u32),
    "cuLogicalEndpointCreate": (_u32, ctypes.POINTER(_LogicalEndpointProp)),
    "cuLogicalEndpointDestroy": (_u32,),
    "cuLogicalEndpointBindMem": (_u32, ctypes.c_int, _u64, _u64, _u64, _u64, ctypes.c_ulonglong),
    "cuLogicalEndpointUnbind": (_u32, ctypes.c_int, _u64, _u64),
    "cuLogicalEndpointQuery": (_u32, _u32, ctypes.POINTER(ctypes.c_int)),
    "cuLogicalEndpointExport": (ctypes.c_void_p, _u32, ctypes.c_int),
    "cuLogicalEndpointImport": (_u32, ctypes.c_void_p, ctypes.c_int),
    "cuDeviceGet": (ctypes.POINTER(ctypes.c_int), ctypes.c_int),
}


def _driver() -> Dict[str, Callable[..., int]]:
    """The driver entry points of :data:`_SIGNATURES`; raises when the driver does not export them."""
    lib = ctypes.CDLL("libcuda.so.1")
    get = lib.cuGetProcAddress_v2
    get.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
    ]
    fns = {}
    for name, argtypes in _SIGNATURES.items():
        ptr, status = ctypes.c_void_p(), ctypes.c_int()
        rc = get(name.encode(), ctypes.byref(ptr), _CUDA_VERSION, 0, ctypes.byref(status))
        if rc != 0 or not ptr.value:
            raise RuntimeError(
                f"{name} is not exported by the driver (rc {rc}): counted writes need the CUDA 13.4 logical "
                "endpoint API"
            )
        fns[name] = ctypes.CFUNCTYPE(ctypes.c_int, *argtypes)(ptr.value)
    return fns


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


class LogicalEndpoints:
    """The group's logical endpoints over one symmetric allocation; ``base + r`` addresses rank ``r``'s allocation.

    Collective over ``comm`` (an MNNVL communicator: ``allgather`` of Python objects and ``barrier``): every rank of
    the group constructs it at the same point. ``mem_handle`` is this rank's ``CUmemGenericAllocationHandle`` of the
    allocation, ``size`` its bound bytes (the allocation's aligned size)."""

    def __init__(self, mem_handle: int, size: int, rank: int, ep: int, comm: Any) -> None:
        self._fn = _driver()
        self.rank, self.ep, self.size = rank, ep, size
        dev = ctypes.c_int()
        _check(
            self._fn["cuDeviceGet"](ctypes.byref(dev), torch.cuda.current_device()), "cuDeviceGet"
        )
        self._device = dev.value
        base = _u32()
        _check(
            self._fn["cuLogicalEndpointIdReserve"](ctypes.byref(base), ep),
            "cuLogicalEndpointIdReserve",
        )
        self.base = base.value
        self._imported = []
        self._local = self.base + rank
        self._bound = False
        prop = _LogicalEndpointProp(_UNICAST, self._device, size, _IPC_FABRIC, _FLAG_COUNTED_OPS)
        _check(
            self._fn["cuLogicalEndpointCreate"](self._local, ctypes.byref(prop)),
            "cuLogicalEndpointCreate",
        )
        self._created = True
        self._wait_ready(self._local, 1)
        _check(
            self._fn["cuLogicalEndpointBindMem"](
                self._local, self._device, 0, mem_handle, 0, size, 0
            ),
            "cuLogicalEndpointBindMem",
        )
        self._bound = True
        handle = (ctypes.c_ubyte * _FABRIC_HANDLE_BYTES)()
        _check(
            self._fn["cuLogicalEndpointExport"](ctypes.byref(handle), self._local, _IPC_FABRIC),
            "cuLogicalEndpointExport",
        )
        handles = comm.allgather(bytes(handle))
        for peer, data in enumerate(handles):
            if peer == rank:
                continue
            buf = (ctypes.c_ubyte * _FABRIC_HANDLE_BYTES).from_buffer_copy(data)
            _check(
                self._fn["cuLogicalEndpointImport"](
                    self.base + peer, ctypes.byref(buf), _IPC_FABRIC
                ),
                "cuLogicalEndpointImport",
            )
            self._imported.append(self.base + peer)
        self._wait_ready(self.base, ep)
        torch.cuda.synchronize()
        comm.barrier()

    def _wait_ready(self, first: int, count: int) -> None:
        deadline = time.monotonic() + _READY_TIMEOUT_S
        status = ctypes.c_int(0)
        while True:
            _check(
                self._fn["cuLogicalEndpointQuery"](first, count, ctypes.byref(status)),
                "cuLogicalEndpointQuery",
            )
            if status.value:
                return
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"logical endpoints {first}..{first + count - 1} not ready after {_READY_TIMEOUT_S} s"
                )
            time.sleep(0.001)

    def close(self) -> None:
        """Destroy the endpoints and release the ids, before the bound allocation is freed."""
        for le in self._imported:
            self._fn["cuLogicalEndpointDestroy"](le)
        self._imported = []
        if self._bound:
            self._fn["cuLogicalEndpointUnbind"](self._local, self._device, 0, self.size)
            self._bound = False
        if self._created:
            self._fn["cuLogicalEndpointDestroy"](self._local)
            self._created = False
            self._fn["cuLogicalEndpointIdRelease"](self.base, self.ep)


__all__ = ["LogicalEndpoints"]
