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
"""Lend GPU memory (HBM) to a Mooncake store pool.

``store_host_donor.hbm_lend_size_per_gpu`` makes every rank lend that many
bytes of its GPU's memory to the pool, next to the host memory the donor
lends. The rank allocates the buffer after the final executor captured its
CUDA graphs and before PyTorch's memory cap is set. It opens its own Mooncake
client and mounts the buffer with the ``mount_segment`` overload that takes
caller memory (``buffer_ptr``). The buffer stays allocated until the segment
is unmounted at shutdown. If unmounting fails, the process keeps the buffer
until it exits, so the store never points at freed memory.

The KV cache does not plan for the lend: it takes its share of GPU memory
first. Lower ``kv_cache_config.free_gpu_memory_fraction`` so that the lend
and a reserve stay free.

The segment uses the transport of the store it joins: RDMA, where a CUDA
buffer is registered for GPUDirect RDMA, or NVLink under
``TLLM_MOONCAKE_STORE_EGM=1``, where the buffer is a FABRIC allocation from
Mooncake's NVLink allocator so that peers can map it.

A Mooncake binding without that overload cannot mount caller memory. The
donor then refuses the setting at startup, before the model loads.
"""

import contextlib
import ctypes
import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from tensorrt_llm.logger import logger

LOG_TAG = "STORE_HBM_LEND"
#: GPU memory that must stay free after the lend.
RESERVE_BYTES = 8 << 30
#: Mooncake's FABRIC allocator, shipped in the ``mooncake`` package.
NVLINK_ALLOCATOR = "nvlink_allocator.so"


class CudaBuffer:
    """One cudaMalloc allocation, for RDMA.

    Not from the PyTorch allocator: with expandable segments a large tensor
    can span several cuMemCreate allocations, and RDMA registration refuses a
    range that crosses them.
    """

    def __init__(self, size: int, device: int) -> None:
        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart

        self._cudart, self._device = cudart, device
        (error,) = cudart.cudaSetDevice(device)
        pointer = 0
        if error == cudart.cudaError_t.cudaSuccess:
            error, pointer = cudart.cudaMalloc(size)
        if error != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"{LOG_TAG}: cudaMalloc of {size} bytes on device {device}: {error}")
        self.pointer = int(pointer)

    def free(self) -> bool:
        """Free the allocation; False, keeping it, when CUDA refuses."""
        if self.pointer:
            self._cudart.cudaSetDevice(self._device)
            (error,) = self._cudart.cudaFree(self.pointer)
            if error != self._cudart.cudaError_t.cudaSuccess:
                logger.error(f"{LOG_TAG}: cudaFree on device {self._device} failed: {error}")
                return False
            self.pointer = 0
        return True


class FabricBuffer:
    """A FABRIC allocation from Mooncake's NVLink allocator, for NVLink."""

    def __init__(self, size: int, device: int, path: Optional[str] = None) -> None:
        if path is None:
            import mooncake

            path = os.path.join(
                os.path.dirname(os.path.abspath(mooncake.__file__)), NVLINK_ALLOCATOR
            )
        lib = ctypes.CDLL(path)
        lib.mc_nvlink_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
        lib.mc_nvlink_malloc.restype = ctypes.c_void_p
        lib.mc_nvlink_free.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.mc_nvlink_free.restype = None
        self._lib, self._size, self._device = lib, size, device
        self.pointer = lib.mc_nvlink_malloc(size, device, None) or 0
        if not self.pointer:
            raise RuntimeError(
                f"{LOG_TAG}: FABRIC allocation of {size} bytes failed on device {device}"
            )

    def free(self) -> bool:
        if self.pointer:
            self._lib.mc_nvlink_free(self.pointer, self._size, self._device, None)
            self.pointer = 0
        return True


def hbm_lend_binding_check(store_type: Any = None, protocol: str = "rdma") -> None:
    """Raise unless the Mooncake binding can mount GPU memory the caller owns.

    Args:
        store_type: The store class to check; None checks the installed binding.
        protocol: The lend's transport. ``nvlink`` also needs Mooncake's
            FABRIC allocator, checked only for the installed binding.

    Raises:
        ValueError: The binding cannot lend, naming the setting that asked for it.
    """
    installed = store_type is None
    if installed:
        try:
            from mooncake.store import MooncakeDistributedStore as store_type
        except ImportError as error:
            raise ValueError(
                "store_host_donor.hbm_lend_size_per_gpu needs the Mooncake Python bindings"
            ) from error
    doc = getattr(getattr(store_type, "mount_segment", None), "__doc__", None) or ""
    if "buffer_ptr" not in doc:
        raise ValueError(
            "store_host_donor.hbm_lend_size_per_gpu needs a Mooncake binding whose "
            "MooncakeDistributedStore.mount_segment takes caller memory (buffer_ptr); "
            "the installed one does not. Set it to 0 or upgrade Mooncake."
        )
    doc = getattr(getattr(store_type, "unmount_segment", None), "__doc__", None) or ""
    if "segment_ids" not in doc or "grace_period_seconds" not in doc:
        raise ValueError(
            "store_host_donor.hbm_lend_size_per_gpu needs a Mooncake binding whose "
            "MooncakeDistributedStore.unmount_segment takes segment_ids and "
            "grace_period_seconds; the installed one does not. Set it to 0 or upgrade "
            "Mooncake."
        )
    if installed and protocol == "nvlink":
        import mooncake

        path = os.path.join(os.path.dirname(os.path.abspath(mooncake.__file__)), NVLINK_ALLOCATOR)
        if not os.path.exists(path):
            raise ValueError(
                "store_host_donor.hbm_lend_size_per_gpu over NVLink needs Mooncake's "
                f"{NVLINK_ALLOCATOR}, which is missing from {os.path.dirname(path)}"
            )


def _default_allocate(size: int, device: int, protocol: str) -> Any:
    if protocol == "nvlink":
        return FabricBuffer(size, device)
    return CudaBuffer(size, device)


def _default_free_memory(device: int) -> int:
    import torch

    torch.cuda.synchronize(device)
    return torch.cuda.mem_get_info(device)[0]


def _default_device() -> int:
    import torch

    return torch.cuda.current_device()


def _unmounted(status: Any) -> bool:
    """Whether an ``unmount_segment`` status confirms the release: integer 0 only."""
    return isinstance(status, int) and not isinstance(status, bool) and status == 0


class StoreHbmLend:
    """One rank's GPU memory lent to the store: a client and a mounted buffer.

    Args:
        size: Bytes of GPU memory to lend.
        master: The Mooncake master address.
        protocol: The transport of the store the lend joins (``rdma`` or ``nvlink``).
        device_name: RDMA devices for the client; empty over NVLink.
        metadata_server: The pool's metadata server.
        rank: This rank, for the log lines.
        store_factory: Builds a Mooncake client.
        allocate: Allocates the buffer from (size, device, protocol).
        free_memory: Free bytes on a device.
        device: This rank's CUDA device.
        reserve: GPU memory that must stay free after the lend.
    """

    def __init__(
        self,
        *,
        size: int,
        master: str,
        protocol: str,
        device_name: str,
        metadata_server: str,
        rank: int,
        store_factory: Callable[[], Any],
        allocate: Callable[[int, int, str], Any] = _default_allocate,
        free_memory: Callable[[int], int] = _default_free_memory,
        device: Callable[[], int] = _default_device,
        reserve: int = RESERVE_BYTES,
    ) -> None:
        self.size = size
        self.master = master
        self.protocol = protocol
        self.device_name = device_name
        self.metadata_server = metadata_server
        self.rank = rank
        self._store_factory = store_factory
        self._allocate = allocate
        self._free_memory = free_memory
        self._device = device
        self._reserve = reserve
        self.store: Any = None
        self.buffer: Any = None
        self.segment_ids: List[str] = []
        self.record: Optional[Dict[str, Any]] = None
        #: A mount call raised, so whether the store points at the buffer is unknown.
        self._mount_unknown = False

    def mount(self, hostname: str) -> None:
        """Lend the buffer under ``hostname``."""
        if self.store is not None:
            raise RuntimeError(f"{LOG_TAG}: already lent")
        device = self._device()
        free_before = self._free_memory(device)
        if free_before < self.size + self._reserve:
            raise RuntimeError(
                f"{LOG_TAG}: device {device} has {free_before} bytes free; lending "
                f"{self.size} bytes needs {self.size + self._reserve} including a "
                f"{self._reserve}-byte reserve. Lower kv_cache_config."
                "free_gpu_memory_fraction or hbm_lend_size_per_gpu."
            )
        store = self._store_factory()
        try:
            status = store.setup(
                hostname, self.metadata_server, 0, 0, self.protocol, self.device_name, self.master
            )
            if status != 0:
                raise RuntimeError(
                    f"{LOG_TAG}: MooncakeDistributedStore.setup failed with "
                    f"status {status} (master={self.master})"
                )
        except BaseException:
            with contextlib.suppress(Exception):
                store.close()
            raise
        self.store = store
        try:
            self.buffer = self._allocate(self.size, device, self.protocol)
        except BaseException:
            self._release()
            raise
        try:
            result = store.mount_segment(
                buffer_ptr=self.buffer.pointer, size=self.size, protocol=self.protocol
            )
        except BaseException:
            # The outcome is unknown, so the store may point at the buffer:
            # keep it and the client until the process exits.
            self._mount_unknown = True
            logger.error(
                f"{LOG_TAG}_RETIRE_FAILED "
                + json.dumps({"rank": self.rank, "reason": "mount raised"}, sort_keys=True)
                + "; GPU memory retained until process exit"
            )
            raise
        ret = result.get("ret") if isinstance(result, dict) else None
        ids = result.get("segment_ids") if isinstance(result, dict) else None
        if (
            not isinstance(ret, int)
            or isinstance(ret, bool)
            or not isinstance(ids, (list, tuple))
            or not all(isinstance(i, str) and i for i in ids)
            or len(set(ids)) != len(ids)
        ):
            # Unreadable: the store may point at the buffer, so it is kept.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment returned {result!r}, which is not a status "
                "and a list of segment ids; GPU memory retained until process exit"
            )
        # Recorded first: a failed mount may still have mounted some of them.
        self.segment_ids = list(ids)
        if ret == 0 and not self.segment_ids:
            # Mounted, but under ids this lend cannot name to unmount.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment succeeded without segment ids; GPU memory "
                "retained until process exit"
            )
        if ret != 0 and not self.segment_ids:
            # Mooncake drops the ids of a failed mount even when it could not
            # unmount the chunks it had mounted, so the store may still point
            # at the buffer: keep it.
            self._mount_unknown = True
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment failed with status {ret} without naming its "
                "segments; GPU memory retained until process exit"
            )
        if ret != 0:
            if self.close():
                raise RuntimeError(f"{LOG_TAG}: mount_segment failed with status {ret}")
            raise RuntimeError(
                f"{LOG_TAG}: mount_segment failed with status {ret}, and its segments "
                "could not be unmounted; GPU memory retained until process exit"
            )
        free_after = self._free_memory(device)
        get_hostname = getattr(store, "get_hostname", None)
        self.record = {
            "rank": self.rank,
            "device": device,
            "bytes": self.size,
            "protocol": self.protocol,
            "segment": str(get_hostname()) if callable(get_hostname) else hostname,
            "segment_ids": self.segment_ids,
            "free_before": free_before,
            "free_after": free_after,
        }
        logger.info(f"{LOG_TAG}_MOUNTED {json.dumps(self.record, sort_keys=True)}")
        if free_after < self._reserve:
            # Something else took the memory meanwhile: give the lend back
            # rather than leave the device below its reserve.
            released = self.close()
            raise RuntimeError(
                f"{LOG_TAG}: device {device} has {free_after} bytes free after the lend, "
                f"below the {self._reserve}-byte reserve; the lend was "
                + ("released" if released else "not fully released (cleanup incomplete)")
            )

    def _release(self) -> Tuple[bool, str]:
        """Free the buffer, then close the client; only call with nothing mounted."""
        if self.buffer is not None:
            if self.buffer.free() is False:
                # Kept, with the client, until the process exits.
                return False, "freeing the GPU buffer failed"
            self.buffer = None
        status: Any = 0
        if self.store is not None:
            try:
                status = self.store.close()
            except Exception as error:  # noqa: BLE001 - reported by the caller
                status = f"{type(error).__name__}: {error}"
            self.store = None
        return status in (0, None), str(status)

    def close(self) -> bool:
        """Unmount the segment, then free the buffer. Idempotent.

        Returns False when the segment could not be unmounted; the buffer and
        the client are then kept until the process exits.
        """
        if self.store is None:
            return True
        if self._mount_unknown:
            return False
        status: Any = 0
        # One call per segment: a batch can free some and still fail, and a
        # retry must not name the ones already gone.
        for segment_id in list(self.segment_ids):
            try:
                # No grace period: the master drops the segment and its
                # replicas before it returns, so no new read can find them.
                status = self.store.unmount_segment([segment_id], grace_period_seconds=0)
            except Exception as error:  # noqa: BLE001 - reported, memory retained
                status = f"{type(error).__name__}: {error}"
            if not _unmounted(status):
                break
            self.segment_ids.remove(segment_id)
        record = {"rank": self.rank, "segment_ids": self.segment_ids, "status": str(status)}
        if not _unmounted(status):
            logger.error(
                f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}; "
                "GPU memory retained until process exit"
            )
            return False
        self.segment_ids = []
        closed, close_status = self._release()
        if self.buffer is not None:
            # The buffer could not be freed; it and the client are kept.
            logger.error(f"{LOG_TAG}_RETIRE_FAILED {json.dumps(record, sort_keys=True)}")
            return False
        if not closed:
            # The segment is gone and the buffer freed; only the client is left.
            logger.error(f"{LOG_TAG}: closing the lend client failed: {close_status}")
        logger.info(f"{LOG_TAG}_RETIRED {json.dumps(record, sort_keys=True)}")
        return True
