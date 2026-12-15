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
"""Lend part of a GPU's memory to an NVLink Mooncake pool.

Configured by ``store_host_donor.gpu_lend``. Once the final executor has sized
its KV cache and captured its CUDA graphs, each rank allocates a fabric buffer
(``cuMemCreate`` with a FABRIC handle, through Mooncake's
``nvlink_allocator.so``) from the GPU memory that sizing left free and mounts it
as a store segment on a client of its own. Context servers can then place pool
blocks in that memory over NVLink. The executor itself stays free of any KV
connector.

The Python bindings cannot mount a buffer the caller owns, so the mount goes
through a small native bridge built against the exact Mooncake release the
process imports (``examples/disaggregated/mooncake_gpu_lend/``). The bridge is
refused unless the record its build wrote next to it names the Mooncake store
library this process loaded.

Sizing: ``size_per_gpu`` is a target. A target above ``min_size_per_gpu``
shrinks in whole GiB, never below that floor, so that ``reserve`` plus
``margin`` stays free; ``reserve`` is mandatory (the lend is refused below it,
before and after the mount), ``margin`` is best effort.
"""

import contextlib
import ctypes
import hashlib
import json
import os
import socket
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from tensorrt_llm.logger import logger

from .nvlink import NVLINK_PROTOCOL, note_nvlink_client

__all__ = ["GpuLend", "GpuLendPlan", "gpu_lend_bytes"]

_GIB = 1 << 30
LOG_TAG = "STORE_HOST_DONOR_GPU_LEND"
#: Suffix of the record the bridge build writes next to the bridge: the sha256
#: and path of the Mooncake store library it links.
STORE_RECORD_SUFFIX = ".mooncake_store.sha256"
NVLINK_ALLOCATOR = "nvlink_allocator.so"
_ERROR_BYTES = 4096


@dataclass(frozen=True)
class GpuLendPlan:
    """Byte values of ``store_host_donor.gpu_lend``."""

    size: int
    min_size: int
    reserve: int
    margin: int
    bridge_path: str
    allocator_path: Optional[str] = None


def gpu_lend_bytes(plan: GpuLendPlan, free: int) -> int:
    """Bytes to lend when the device has ``free`` bytes free.

    Raises:
        RuntimeError: When even the floor would leave less than the reserve.
    """
    size = plan.size // _GIB * _GIB
    floor = min(size, plan.min_size // _GIB * _GIB)
    if size > floor:
        room = (free - plan.reserve - plan.margin) // _GIB * _GIB
        size = max(floor, min(size, room))
    if size <= 0 or free < size + plan.reserve:
        raise RuntimeError(
            f"{LOG_TAG}: {free / _GIB:.1f} GiB free on the GPU cannot back a "
            f"{size / _GIB:.0f} GiB lend and keep the {plan.reserve / _GIB:.1f} GiB reserve"
        )
    return size


def _default_allocator_path() -> str:
    import mooncake

    return os.path.join(os.path.dirname(os.path.abspath(mooncake.__file__)), NVLINK_ALLOCATOR)


class FabricBuffer:
    """A fabric allocation from Mooncake's ``mc_nvlink_malloc``; freed only by `free`."""

    def __init__(self, nbytes: int, device: int, path: Optional[str] = None) -> None:
        lib = ctypes.CDLL(path or _default_allocator_path())
        lib.mc_nvlink_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
        lib.mc_nvlink_malloc.restype = ctypes.c_void_p
        lib.mc_nvlink_free.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mc_nvlink_free.restype = None
        self._lib, self.bytes, self.device = lib, nbytes, device
        self.pointer = lib.mc_nvlink_malloc(nbytes, device, None) or 0
        if not self.pointer:
            raise RuntimeError(
                f"{LOG_TAG}: fabric allocation of {nbytes} bytes failed on device {device}"
            )

    def free(self) -> None:
        if self.pointer:
            self._lib.mc_nvlink_free(self.pointer, self.bytes, self.device, None)
            self.pointer = 0


def _store_library(store: Any) -> str:
    """The extension library that defines ``store``'s type."""
    module = sys.modules.get(type(store).__module__)
    path = getattr(module, "__file__", None)
    if not path:
        raise RuntimeError(f"{LOG_TAG}: cannot locate the Mooncake store library of {store!r}")
    return os.path.realpath(path)


def load_bridge(path: str, store: Any) -> Any:
    """Load the native bridge after checking it was built for ``store``'s library.

    The bridge calls into the store client of the library it links, so it is
    only safe in a process that loaded exactly that library.
    """
    loaded = _store_library(store)
    with open(loaded, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    record = path + STORE_RECORD_SUFFIX
    try:
        with open(record) as handle:
            built_for = {
                (line.split()[0], os.path.realpath(line.split(None, 1)[1].strip()))
                for line in handle
                if len(line.split()) >= 2
            }
    except FileNotFoundError:
        raise RuntimeError(
            f"{LOG_TAG}: {record} is missing; build the bridge with "
            "examples/disaggregated/mooncake_gpu_lend/build_bridge.sh"
        ) from None
    if (digest, loaded) not in built_for:
        raise RuntimeError(
            f"{LOG_TAG}: this process loaded the Mooncake store library {loaded} "
            f"(sha256 {digest}); the bridge {path} was built for {sorted(built_for)}"
        )
    lib = ctypes.PyDLL(path)
    u64 = ctypes.c_uint64
    lib.gpu_lend_mount.argtypes = [
        ctypes.py_object,
        u64,
        u64,
        ctypes.c_char_p,
        ctypes.POINTER(u64),
        ctypes.POINTER(u64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gpu_lend_mount.restype = ctypes.c_int
    lib.gpu_lend_retire.argtypes = [ctypes.py_object, u64, u64, ctypes.c_char_p, ctypes.c_size_t]
    lib.gpu_lend_retire.restype = ctypes.c_int
    lib.gpu_lend_endpoint.argtypes = [
        ctypes.py_object,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.gpu_lend_endpoint.restype = ctypes.c_int
    return lib


def _default_store_factory() -> Any:
    from mooncake.store import MooncakeDistributedStore

    return MooncakeDistributedStore()


def _default_mem_get_info(device: int) -> Tuple[int, int]:
    import torch

    return torch.cuda.mem_get_info(device)


def _default_synchronize(device: int) -> None:
    import torch

    torch.cuda.synchronize(device)


class GpuLend:
    """One rank's GPU memory mounted in an NVLink pool, until `close`."""

    def __init__(
        self,
        plan: GpuLendPlan,
        *,
        master: str,
        metadata_server: str,
        hostname: str,
        device: int,
        rank: int,
        store_factory: Callable[[], Any] = _default_store_factory,
        bridge_loader: Callable[[str, Any], Any] = load_bridge,
        allocate: Callable[[int, int, Optional[str]], Any] = FabricBuffer,
        mem_get_info: Callable[[int], Tuple[int, int]] = _default_mem_get_info,
        synchronize: Callable[[int], None] = _default_synchronize,
    ) -> None:
        self.plan = plan
        self.master = master
        self.metadata_server = metadata_server
        self.hostname = hostname
        self.device = device
        self.rank = rank
        self._store_factory = store_factory
        self._bridge_loader = bridge_loader
        self._allocate = allocate
        self._mem_get_info = mem_get_info
        self._synchronize = synchronize
        self.bytes = 0
        self.mounted = False
        self.identity: Optional[Tuple[int, int]] = None
        self.endpoint = ""
        self.free_before: Optional[int] = None
        self.free_after: Optional[int] = None
        self._store: Any = None
        self._bridge: Any = None
        self._capsule: Any = None
        self._buffer: Any = None

    def mount(self) -> None:
        """Allocate the lend and mount it as a store segment."""
        if self._store is not None:
            raise RuntimeError(f"{LOG_TAG}: already mounted")
        self._synchronize(self.device)
        store = self._store_factory()
        note_nvlink_client()
        # The client provides no host segment and transfers nothing itself.
        status = store.setup(
            self.hostname, self.metadata_server, 0, 0, NVLINK_PROTOCOL, "", self.master
        )
        if status != 0:
            # A failed setup is never kept, so nothing else would release it.
            with contextlib.suppress(Exception):
                store.close()
            raise RuntimeError(
                f"{LOG_TAG}: MooncakeDistributedStore.setup failed with status {status} "
                f"(master={self.master})"
            )
        self._store = store
        try:
            self._bridge = self._bridge_loader(self.plan.bridge_path, store)
            self._capsule = store._get_pyclient_capsule()
            self.free_before = self._mem_get_info(self.device)[0]
            size = gpu_lend_bytes(self.plan, self.free_before)
            self._buffer = self._allocate(size, self.device, self.plan.allocator_path)
            self.bytes = size
            high, low = ctypes.c_uint64(), ctypes.c_uint64()
            error = ctypes.create_string_buffer(_ERROR_BYTES)
            status = self._bridge.gpu_lend_mount(
                self._capsule,
                self._buffer.pointer,
                size,
                NVLINK_PROTOCOL.encode(),
                ctypes.byref(high),
                ctypes.byref(low),
                error,
                len(error),
            )
            if status != 0:
                raise RuntimeError(
                    f"{LOG_TAG}: mounting {size} bytes failed ({status}): "
                    f"{error.value.decode(errors='replace')}"
                )
            self.mounted = True
            self.identity = (high.value, low.value)
            endpoint = ctypes.create_string_buffer(1024)
            status = self._bridge.gpu_lend_endpoint(
                self._capsule, endpoint, len(endpoint), error, len(error)
            )
            if status != 0:
                raise RuntimeError(
                    f"{LOG_TAG}: endpoint query failed ({status}): "
                    f"{error.value.decode(errors='replace')}"
                )
            self.endpoint = endpoint.value.decode()
            self._synchronize(self.device)
            self.free_after = self._mem_get_info(self.device)[0]
            if self.free_after < self.plan.reserve:
                raise RuntimeError(
                    f"{LOG_TAG}: {self.free_after / _GIB:.1f} GiB left free on the GPU after "
                    f"the lend, below the {self.plan.reserve / _GIB:.1f} GiB reserve"
                )
        except BaseException:
            # Release what this mount took; memory that cannot be released is
            # kept for the process's lifetime.
            self.close()
            raise
        logger.info(f"{LOG_TAG}_MOUNTED {json.dumps(self.record(), sort_keys=True)}")

    def record(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "host": socket.gethostname(),
            "device": self.device,
            "protocol": NVLINK_PROTOCOL,
            "bytes": self.bytes,
            "gib": round(self.bytes / _GIB, 3),
            "requested_bytes": self.plan.size,
            "segment_id": list(self.identity) if self.identity else None,
            "endpoint": self.endpoint,
            "free_before": self.free_before,
            "free_after": self.free_after,
        }

    def close(self) -> bool:
        """Retire the segment, then free the buffer and close the client. Idempotent.

        Returns False when the segment could not be retired; the buffer and
        the client are then kept, since the pool may still write to it.
        """
        if self.mounted:
            error = ctypes.create_string_buffer(_ERROR_BYTES)
            status = self._bridge.gpu_lend_retire(self._capsule, *self.identity, error, len(error))
            if status != 0:
                logger.error(
                    f"{LOG_TAG}_RETIRE_FAILED rank={self.rank} status={status}: "
                    f"{error.value.decode(errors='replace')}; GPU memory retained until "
                    "process exit"
                )
                return False
            self.mounted = False
            logger.info(f"{LOG_TAG}_RETIRED {json.dumps(self.record(), sort_keys=True)}")
        if self._buffer is not None:
            self._buffer.free()
            self._buffer = None
        if self._store is not None:
            status = self._store.close()
            self._store = None
            self._capsule = None
            if status not in (0, None):
                logger.error(f"{LOG_TAG}: closing the lend client failed with status {status}")
                return False
        return True
